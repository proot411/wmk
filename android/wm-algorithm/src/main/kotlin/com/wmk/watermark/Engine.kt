package com.wmk.watermark

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/** Core watermark engine operating on single-channel (luma) arrays.
 *
 * Embedding uses dithered QIM on mid-frequency DCT coefficients normalised by
 * low-frequency block energy (gain invariance), with flat blocks skipped for
 * imperceptibility.  Decoding searches (offset, b, shift) using correlation
 * against the sync sequence, reconstructs the soft frame and decodes the
 * Reed-Solomon protected payload.
 *
 * Port of `core/watermark_core/engine.py`.
 */
class EngineException(message: String) : RuntimeException(message)

/** Per-offset soft bits for one image configuration. `soft[ch][block]`. */
data class SoftExtract(
    val soft: Array<DoubleArray>, // (3, N) +1 => bit 0, -1 => bit 1
    val valid: BooleanArray, // (N,)
    val nBlocks: Int,
    val h8: Int = 0,
    val w8: Int = 0,
)

data class EngineResult(
    val found: Boolean,
    val confidence: Double = 0.0,
    val payloadBytes: ByteArray? = null,
    val rsCorrections: Int = 0,
    val meanSoft: Double = 0.0,
    val b: Int = 0,
    val nsym: Int = 0,
    val nchunks: Int = 0,
    val scale: Double = 1.0,
    val angle: Double = 0.0,
    val offset: Pair<Int, Int> = 0 to 0,
    val shift: Int = 0,
    val error: String? = null,
    val attempts: Int = 0,
) {
    override fun equals(other: Any?): Boolean =
        other is EngineResult && found == other.found &&
            payloadBytes.contentEquals(other.payloadBytes)

    override fun hashCode(): Int = (if (found) 1 else 0) * 31 + (payloadBytes?.contentHashCode() ?: 0)
}

internal data class TryParseResult(
    val data: ByteArray,
    val corrections: Int,
    val meanSoft: Double,
    val error: String?,
)

internal data class Cand(
    val score: Double,
    val b: Int,
    val dx: Int,
    val dy: Int,
    val ex: SoftExtract,
)

object Engine {
    // ------------------------------------------------------------------- DCT
    // Orthonormal DCT-II basis: C[k][n] = a_k * cos(pi*(2n+1)*k/16),
    // a_0 = sqrt(1/8), a_k = sqrt(2/8).  Matches scipy.fft.dctn(norm="ortho")
    // for 8x8 blocks (matrix form of the separable transform).
    private val DCT_C: Array<DoubleArray> = Array(8) { k ->
        val alpha = if (k == 0) sqrt(1.0 / 8.0) else sqrt(2.0 / 8.0)
        DoubleArray(8) { n -> alpha * cos(Math.PI * (2 * n + 1) * k / 16.0) }
    }

    /** In-place-less 2D DCT-II (orthonormal) of an 8x8 block (row-major). */
    fun blockDct(block: DoubleArray): DoubleArray {
        val c = DCT_C
        val tmp = DoubleArray(64)
        // tmp[n][l] = sum_m block[n][m] * C[l][m]
        for (n in 0 until 8) {
            val rowOff = n * 8
            for (l in 0 until 8) {
                var acc = 0.0
                val cl = c[l]
                for (m in 0 until 8) acc += block[rowOff + m] * cl[m]
                tmp[n * 8 + l] = acc
            }
        }
        // out[k][l] = sum_n C[k][n] * tmp[n][l]
        val out = DoubleArray(64)
        for (k in 0 until 8) {
            val ck = c[k]
            for (l in 0 until 8) {
                var acc = 0.0
                for (n in 0 until 8) acc += ck[n] * tmp[n * 8 + l]
                out[k * 8 + l] = acc
            }
        }
        return out
    }

    /** Inverse of [blockDct] (C transpose on both sides). */
    fun blockIdct(coeffs: DoubleArray): DoubleArray {
        val c = DCT_C
        val tmp = DoubleArray(64)
        // tmp[n][l] = sum_k C[k][n] * coeffs[k][l]
        for (n in 0 until 8) {
            for (l in 0 until 8) {
                var acc = 0.0
                for (k in 0 until 8) acc += c[k][n] * coeffs[k * 8 + l]
                tmp[n * 8 + l] = acc
            }
        }
        // out[n][m] = sum_l tmp[n][l] * C[l][m]
        val out = DoubleArray(64)
        for (n in 0 until 8) {
            for (m in 0 until 8) {
                var acc = 0.0
                for (l in 0 until 8) acc += tmp[n * 8 + l] * c[l][m]
                out[n * 8 + m] = acc
            }
        }
        return out
    }

    // ---------------------------------------------------------------- blocks
    internal data class Blocks(val blocks: Array<DoubleArray>, val h8: Int, val w8: Int)

    /** Extract 8x8 blocks starting at offset (dx, dy). Row-major order. */
    internal fun blockify(y: DoubleArray, width: Int, height: Int, dx: Int, dy: Int): Blocks {
        val h8 = (height - dy) / Spec.BLOCK
        val w8 = (width - dx) / Spec.BLOCK
        if (h8 < 1 || w8 < 1) throw EngineException("image too small for watermark blocks")
        val blocks = Array(h8 * w8) { DoubleArray(64) }
        for (by in 0 until h8) {
            for (bx in 0 until w8) {
                val blk = blocks[by * w8 + bx]
                for (u in 0 until 8) {
                    val srcRow = (dy + by * 8 + u) * width + dx + bx * 8
                    val dstRow = u * 8
                    for (v in 0 until 8) blk[dstRow + v] = y[srcRow + v]
                }
            }
        }
        return Blocks(blocks, h8, w8)
    }

    /** Rebuild a luma array from blocks at offset (dx, dy); rest preserved. */
    private fun rebuild(
        blocks: Array<DoubleArray>,
        h8: Int,
        w8: Int,
        dx: Int,
        dy: Int,
        y: DoubleArray,
        width: Int,
    ): DoubleArray {
        val out = y.copyOf()
        for (by in 0 until h8) {
            for (bx in 0 until w8) {
                val blk = blocks[by * w8 + bx]
                for (u in 0 until 8) {
                    val dstRow = (dy + by * 8 + u) * width + dx + bx * 8
                    val srcRow = u * 8
                    for (v in 0 until 8) out[dstRow + v] = blk[srcRow + v]
                }
            }
        }
        return out
    }

    internal data class Energy(val s: DoubleArray, val busy: DoubleArray, val valid: BooleanArray)

    /** Energy S / busy estimate from DCT coefficient planes (mirrors engine.py). */
    internal fun energy(coeffs: Array<DoubleArray>, sMin: Double, tBusy: Double): Energy {
        val n = coeffs.size
        val s = DoubleArray(n)
        val busy = DoubleArray(n)
        val valid = BooleanArray(n)
        for (i in 0 until n) {
            val flat = coeffs[i]
            var acc = 0.0
            for (idx in Spec.LOW_FLAT) acc += flat[idx] * flat[idx]
            s[i] = sqrt(acc)
            var bacc = 0.0
            for (idx in Spec.BUSY_FLAT) bacc += flat[idx] * flat[idx]
            busy[i] = sqrt(bacc)
            valid[i] = s[i] >= sMin && busy[i] <= tBusy
        }
        return Energy(s, busy, valid)
    }

    // -------------------------------------------------------------- embedding
    /** Embed [frm] into luma array `y` (float, 0..255). Returns a new array. */
    fun embedY(
        y: DoubleArray,
        width: Int,
        height: Int,
        frm: Frame,
        delta: Double = Spec.DELTA,
        sMin: Double = Spec.S_MIN,
        tBusy: Double = Spec.T_BUSY_ENC,
    ): DoubleArray {
        val h8 = height / Spec.BLOCK
        val w8 = width / Spec.BLOCK
        val nBlocks = h8 * w8
        val L = frm.L
        if (nBlocks * Spec.BITS_PER_BLOCK < L) {
            throw EngineException(
                "image too small: $nBlocks blocks give ${nBlocks * 3} bit slots but frame needs $L",
            )
        }

        val (blocks, _, _) = blockify(y, width, height, 0, 0)
        val coeffs = Array(nBlocks) { blockDct(blocks[it]) }
        val (sArr, _, valid) = energy(coeffs, sMin, tBusy)
        val sSafe = DoubleArray(nBlocks) { if (valid[it]) sArr[it] else 1.0 }

        for (ch in 0 until Spec.N_CHANNELS) {
            val flatIdx = Spec.EMBED_FLAT[ch]
            val dither = DoubleArray(Spec.K_COEFFS) { k -> Spec.DITHER_U[ch][k] * delta }
            for (bi in 0 until nBlocks) {
                if (!valid[bi]) continue
                val coeff = coeffs[bi]
                val s = sSafe[bi]
                val row = bi / w8
                val col = bi % w8
                val q = row * Spec.Q_STRIDE + col
                val p = (Spec.BITS_PER_BLOCK * q + ch) % L
                // frame bit: +1 -> logical 0 -> target parity 0; -1 -> 1
                val frameBit = frm.bits[p]
                val target = (1.0 - frameBit) / 2.0
                for (k in 0 until Spec.K_COEFFS) {
                    val idx = flatIdx[k]
                    val c = coeff[idx]
                    val nrm = c / s
                    val d = dither[k]
                    val r = (nrm - d) / delta
                    val rd = Math.rint(r) // ties-to-even, mirrors np.round
                    val parity = ((rd.toLong() % 2) + 2) % 2 // mirrors np.mod(rd, 2)
                    val mismatch = parity.toDouble() != target
                    val direction = if (r >= rd) 1.0 else -1.0
                    val rd2 = rd + (if (mismatch) direction else 0.0)
                    val nNew = rd2 * delta + d
                    coeff[idx] = nNew * s
                }
            }
        }

        val newBlocks = Array(nBlocks) { blockIdct(coeffs[it]) }
        val rebuilt = rebuild(newBlocks, h8, w8, 0, 0, y, width)
        for (i in rebuilt.indices) {
            if (rebuilt[i] < 0.0) rebuilt[i] = 0.0 else if (rebuilt[i] > 255.0) rebuilt[i] = 255.0
        }
        return rebuilt
    }

    // ------------------------------------------------------------- extraction
    fun extractSoft(
        y: DoubleArray,
        width: Int,
        height: Int,
        dx: Int,
        dy: Int,
        sMin: Double = Spec.S_MIN,
        tBusy: Double = Spec.T_BUSY_DEC,
    ): SoftExtract {
        val (blocks, h8, w8) = blockify(y, width, height, dx, dy)
        val n = blocks.size
        val coeffs = Array(n) { blockDct(blocks[it]) }
        val (sArr, _, valid) = energy(coeffs, sMin, tBusy)
        val sSafe = DoubleArray(n) { if (valid[it]) sArr[it] else 1.0 }

        val soft = Array(Spec.N_CHANNELS) { DoubleArray(n) }
        for (ch in 0 until Spec.N_CHANNELS) {
            val flatIdx = Spec.EMBED_FLAT[ch]
            for (bi in 0 until n) {
                if (!valid[bi]) continue
                val s = sSafe[bi]
                var acc = 0.0
                val coeff = coeffs[bi]
                for (k in 0 until Spec.K_COEFFS) {
                    val c = coeff[flatIdx[k]]
                    val nrm = c / s
                    val d = Spec.DITHER_U[ch][k] * Spec.DELTA
                    val r = (nrm - d) / Spec.DELTA
                    val rd = Math.rint(r)
                    val f = r - rd
                    val conf = (1.0 - 2.0 * abs(f)).coerceIn(0.0, 1.0)
                    val parity = ((rd.toLong() % 2) + 2) % 2
                    val sign = 1.0 - 2.0 * parity
                    acc += conf * sign
                }
                soft[ch][bi] = acc / Spec.K_COEFFS
            }
        }
        return SoftExtract(soft, valid, n, h8, w8)
    }

    /** Accumulate soft values by (channel, block index mod L/3). */
    internal fun groupSoft(ex: SoftExtract, L: Int): Pair<Array<DoubleArray>, DoubleArray> {
        if (L % Spec.BITS_PER_BLOCK != 0) throw EngineException("L not divisible by bits-per-block")
        val l3 = L / Spec.BITS_PER_BLOCK
        val a = Array(Spec.N_CHANNELS) { DoubleArray(l3) }
        val cnt = DoubleArray(l3)
        val w8 = ex.w8
        for (j in 0 until ex.nBlocks) {
            if (!ex.valid[j]) continue
            val r = (((j / w8) * Spec.Q_STRIDE + (j % w8)) % l3 + l3) % l3
            cnt[r] += 1.0
            for (ch in 0 until Spec.N_CHANNELS) a[ch][r] += ex.soft[ch][j]
        }
        return a to cnt
    }

    /**
     * Circular cross-correlation of the averaged soft stream with the sync.
     *
     * Returns scores indexed by block shift `s` in [0, L/3).  Computed
     * directly (the sync weight vector is sparse: only the first 43 taps per
     * channel are non-zero) instead of via FFT — same maths, ~1e-12 close.
     */
    internal fun syncScores(a: Array<DoubleArray>, cnt: DoubleArray, L: Int): DoubleArray {
        val l3 = L / Spec.BITS_PER_BLOCK
        val avg = Array(Spec.N_CHANNELS) { ch ->
            DoubleArray(l3) { u -> a[ch][u] / max(cnt[u], 1.0) }
        }
        // taps[ch] = list of (u, sync value) with 3u+ch < SYNC_BITS
        val taps = Array(Spec.N_CHANNELS) { ch ->
            val list = ArrayList<Pair<Int, Double>>()
            var u = 0
            while (Spec.BITS_PER_BLOCK * u + ch < Spec.SYNC_BITS) {
                list.add(u to Spec.SYNC[Spec.BITS_PER_BLOCK * u + ch].toDouble())
                u++
            }
            list
        }
        val scores = DoubleArray(l3)
        for (s in 0 until l3) {
            var acc = 0.0
            for (ch in 0 until Spec.N_CHANNELS) {
                val avgCh = avg[ch]
                for ((u, w) in taps[ch]) {
                    val idx = u - s
                    val j = if (idx >= 0) idx else idx + l3
                    acc += w * avgCh[j]
                }
            }
            scores[s] = acc
        }
        return scores
    }

    /** Reconstruct the full soft frame for shift `s`. */
    internal fun softframeFrom(a: Array<DoubleArray>, cnt: DoubleArray, L: Int, s: Int): DoubleArray {
        val l3 = L / Spec.BITS_PER_BLOCK
        val avg = Array(Spec.N_CHANNELS) { ch ->
            DoubleArray(l3) { u -> a[ch][u] / max(cnt[u], 1.0) }
        }
        val out = DoubleArray(L)
        for (p in 0 until L) {
            val ch = p % Spec.BITS_PER_BLOCK
            val u = (p - ch) / Spec.BITS_PER_BLOCK
            var r = (u - s) % l3
            if (r < 0) r += l3
            out[p] = avg[ch][r]
        }
        return out
    }

    internal fun normalizeScore(score: Double, softPrefix: DoubleArray): Double {
        val normW = sqrt(Spec.SYNC_BITS.toDouble())
        var sumSq = 0.0
        for (v in softPrefix) sumSq += v * v
        val normS = sqrt(sumSq)
        if (normS <= 1e-12) return 0.0
        return score / (normW * normS)
    }

    // --------------------------------------------------------------- decoding
    private fun tryParse(softFull: DoubleArray, b: Int): TryParseResult {
        // hard decisions MSB first, per-byte confidence = mean |soft|
        val paySoftSize = softFull.size - Spec.PREFIX_BITS
        if (paySoftSize != 8 * b) {
            return TryParseResult(ByteArray(0), 0, 0.0, "payload region size mismatch")
        }
        val packed = ByteArray(b)
        val byteConf = DoubleArray(b)
        for (i in 0 until b) {
            var byte = 0
            var conf = 0.0
            for (j in 0 until 8) {
                val v = softFull[Spec.PREFIX_BITS + i * 8 + j]
                val bit = if (v > 0) 0 else 1 // np.where(pay_soft > 0, 0, 1)
                byte = (byte shl 1) or bit
                conf += abs(v)
            }
            packed[i] = byte.toByte()
            byteConf[i] = conf / 8.0
        }

        // candidate (nsym, nchunks) layouts, header first
        val layouts = ArrayList<Pair<Int, Int>>()
        val header = FrameBuilder.parseHeader(softFull.copyOfRange(0, Spec.PREFIX_BITS))
        if (header != null && header.b == b) layouts.add(header.nsym to header.nchunks)
        for (nsym in Spec.ALLOWED_NSYM.sortedDescending()) {
            for (nchunks in 1..6) {
                if ((nsym to nchunks) !in layouts && b - nsym * nchunks >= 16) {
                    layouts.add(nsym to nchunks)
                }
            }
        }

        var lastErr = "header decode failed"
        for ((nsym, nchunks) in layouts) {
            for (thr in doubleArrayOf(Spec.ERASURE_SOFT, 0.25, 0.45, 0.7)) {
                val erasures = (0 until b).filter { byteConf[it] < thr }
                var res: ECCResult? = null
                try {
                    res = Ecc.decode(packed, nsym, nchunks, erasures)
                } catch (e: ECCException) {
                    lastErr = "rs decode failed: ${e.message}"
                    try {
                        res = Ecc.decode(packed, nsym, nchunks, null)
                    } catch (e2: ECCException) {
                        lastErr = "rs decode failed: ${e2.message}"
                        continue
                    }
                }
                // authoritative validation: payload structure + CRC
                val data = res.data.copyOfRange(0, min(res.data.size, Spec.MAX_PAYLOAD_BYTES))
                val parsed = try {
                    Payload.parse(data)
                } catch (e: PayloadException) {
                    lastErr = "payload invalid: ${e.message}"
                    continue
                }
                var mean = 0.0
                for (v in byteConf) mean += v
                return TryParseResult(parsed.raw, res.corrections, mean / b, null)
            }
        }
        var mean = 0.0
        for (v in byteConf) mean += v
        return TryParseResult(ByteArray(0), 0, mean / b, lastErr)
    }

    private fun searchConfig(
        y: DoubleArray,
        width: Int,
        height: Int,
        bCandidates: IntArray,
        sMin: Double,
        topK: Int,
        tBusy: Double,
    ): List<Cand> {
        val results = ArrayList<Cand>()
        for (dy in 0 until Spec.BLOCK) {
            for (dx in 0 until Spec.BLOCK) {
                val ex = try {
                    extractSoft(y, width, height, dx, dy, sMin, tBusy)
                } catch (e: EngineException) {
                    continue
                }
                for (b in bCandidates) {
                    val L = Spec.frameLength(b)
                    if (ex.nBlocks * Spec.BITS_PER_BLOCK < L) continue
                    val (a, cnt) = groupSoft(ex, L)
                    val scores = syncScores(a, cnt, L)
                    var sBest = 0
                    var bestV = scores[0]
                    for (s in 1 until scores.size) {
                        if (scores[s] > bestV) {
                            bestV = scores[s]
                            sBest = s
                        }
                    }
                    results.add(Cand(bestV, b, dx, dy, ex))
                }
            }
        }
        results.sortWith(compareByDescending<Cand> { it.score }) // stable, like Python
        return results.subList(0, min(topK, results.size))
    }

    /**
     * Search for and decode a watermark in luma array `y` (row-major,
     * `width * height`).
     *
     * `scales`/`angles` mirror the Python auto-search hypotheses; the
     * identity configuration searches all `bCandidates`, other
     * configurations use the coarse set (220, 337) to stay affordable.
     */
    fun decodeY(
        y: DoubleArray,
        width: Int,
        height: Int,
        scales: DoubleArray = doubleArrayOf(1.0),
        angles: DoubleArray = doubleArrayOf(0.0),
        sMin: Double = Spec.S_MIN,
        tBusy: Double = Spec.T_BUSY_DEC,
        syncThreshold: Double = Spec.SYNC_THRESHOLD,
        topK: Int = 3,
        bCandidates: IntArray = Spec.ALLOWED_B,
    ): EngineResult {
        var attempts = 0
        var bestScore = Double.NEGATIVE_INFINITY
        var bestCand: Cand? = null
        var bestImg: DoubleArray? = null
        var bestW = 0
        var bestH = 0
        var bestScale = 1.0
        var bestAng = 0.0
        var bestIdentity = true
        var bestCands: List<Cand>? = null

        val coarseFiltered = intArrayOf(220, 337).filter { it in bCandidates }
        val coarseB = if (coarseFiltered.isEmpty()) {
            intArrayOf(bCandidates[0])
        } else {
            coarseFiltered.toIntArray()
        }

        for (scale in scales) {
            val (img0, w0, h0) = if (abs(scale - 1.0) > 1e-6) {
                resizeBicubic(y, width, height, scale)
            } else {
                Triple(y, width, height)
            }
            for (ang in angles) {
                val (img, w1, h1) = if (abs(ang) > 1e-9) {
                    rotateBicubic(img0, w0, h0, ang)
                } else {
                    Triple(img0, w0, h0)
                }
                val identity = abs(scale - 1.0) < 1e-6 && abs(ang) < 1e-9
                val bSet = if (identity) bCandidates else coarseB
                val cands = searchConfig(img, w1, h1, bSet, sMin, topK, tBusy)
                attempts += 64 * bCandidates.size
                if (cands.isNotEmpty() && (bestCand == null || cands[0].score > bestScore)) {
                    bestScore = cands[0].score
                    bestCand = cands[0]
                    bestCands = cands
                    bestImg = img
                    bestW = w1
                    bestH = h1
                    bestScale = scale
                    bestAng = ang
                    bestIdentity = identity
                }
            }
        }

        if (bestCand == null || bestImg == null) {
            return EngineResult(found = false, error = "image too small for search", attempts = attempts)
        }

        // attempt decode on the top candidates (score order) at the winner
        val ordered: List<Cand> = if (bestIdentity && bestCands != null) {
            bestCands
        } else {
            // re-run with all b candidates at the winning (scale, angle)
            searchConfig(bestImg, bestW, bestH, bCandidates, sMin, topK, tBusy)
        }

        var lastError = "no watermark detected"
        var bestNorm = 0.0
        var firstError: String? = null
        for (cand in ordered) {
            val L = Spec.frameLength(cand.b)
            val (a, cnt) = groupSoft(cand.ex, L)
            val scores = syncScores(a, cnt, L)
            var sBest = 0
            var bestV = scores[0]
            for (s in 1 until scores.size) {
                if (scores[s] > bestV) {
                    bestV = scores[s]
                    sBest = s
                }
            }
            val softFull = softframeFrom(a, cnt, L, sBest)
            val norm = normalizeScore(bestV, softFull.copyOfRange(0, Spec.SYNC_BITS))
            if (norm > bestNorm) bestNorm = norm
            if (norm < syncThreshold) {
                lastError = "sync correlation below threshold"
                continue
            }
            val res = tryParse(softFull, cand.b)
            if (res.error == null) {
                return EngineResult(
                    found = true,
                    confidence = norm,
                    payloadBytes = res.data,
                    rsCorrections = res.corrections,
                    meanSoft = res.meanSoft,
                    b = cand.b,
                    scale = bestScale,
                    angle = bestAng,
                    offset = cand.dx to cand.dy,
                    shift = sBest,
                    attempts = attempts,
                )
            }
            if (firstError == null) firstError = res.error
        }

        if (firstError != null) lastError = firstError
        return EngineResult(found = false, confidence = bestNorm, error = lastError, attempts = attempts)
    }

    // ------------------------------------------------------- image transforms
    /** Bicubic (Catmull-Rom) resize by `scale` (>0), preserving aspect. */
    fun resizeBicubic(
        y: DoubleArray,
        width: Int,
        height: Int,
        scale: Double,
    ): Triple<DoubleArray, Int, Int> {
        val nw = max(1, Math.rint(width * scale).toInt())
        val nh = max(1, Math.rint(height * scale).toInt())
        val out = DoubleArray(nw * nh)
        for (dy in 0 until nh) {
            val sy = (dy + 0.5) / scale - 0.5
            for (dx in 0 until nw) {
                val sx = (dx + 0.5) / scale - 0.5
                out[dy * nw + dx] = sampleCubic(y, width, height, sx, sy)
            }
        }
        return Triple(out, nw, nh)
    }

    /** Rotate CCW by [angleDeg] degrees (mirrors cv2 positive-angle CCW). */
    fun rotateBicubic(
        y: DoubleArray,
        width: Int,
        height: Int,
        angleDeg: Double,
    ): Triple<DoubleArray, Int, Int> {
        val theta = Math.toRadians(angleDeg)
        val c = kotlin.math.cos(theta)
        val s = kotlin.math.sin(theta)
        val cx = width / 2.0
        val cy = height / 2.0
        val out = DoubleArray(width * height) // border value 0, like warpAffine
        for (dy in 0 until height) {
            for (dx in 0 until width) {
                val rx = dx - cx
                val ry = dy - cy
                // sample source at the inverse-rotated position
                val sx = cx + c * rx - s * ry
                val sy = cy + s * rx + c * ry
                if (sx >= -0.5 && sx <= width - 0.5 && sy >= -0.5 && sy <= height - 0.5) {
                    out[dy * width + dx] = sampleCubic(y, width, height, sx, sy)
                }
            }
        }
        return Triple(out, width, height)
    }

    private fun cubicWeight(t: Double): Double {
        val a = -0.5
        val at = abs(t)
        return when {
            at <= 1.0 -> (a + 2) * at * at * at - (a + 3) * at * at + 1.0
            at < 2.0 -> a * at * at * at - 5 * a * at * at + 8 * a * at - 4 * a
            else -> 0.0
        }
    }

    private fun sampleCubic(y: DoubleArray, width: Int, height: Int, sx: Double, sy: Double): Double {
        val x0 = kotlin.math.floor(sx).toInt()
        val y0 = kotlin.math.floor(sy).toInt()
        val fx = sx - x0
        val fy = sy - y0
        var acc = 0.0
        for (m in -1..2) {
            val wy = cubicWeight(fy - m)
            if (wy == 0.0) continue
            val yy = (y0 + m).coerceIn(0, height - 1)
            for (n in -1..2) {
                val wx = cubicWeight(fx - n)
                if (wx == 0.0) continue
                val xx = (x0 + n).coerceIn(0, width - 1)
                acc += wy * wx * y[yy * width + xx]
            }
        }
        return acc
    }
}
