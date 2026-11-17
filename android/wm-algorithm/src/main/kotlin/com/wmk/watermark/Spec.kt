package com.wmk.watermark

/**
 * Shared watermark specification constants (spec v1).
 *
 * Mirrors `core/watermark_core/spec.py` exactly — the Python implementation
 * is the source of truth and `tests/fixtures/interop/spec.json` is the
 * executable contract (see `SpecTest`).
 *
 * Frame layout (bit stream tiled across image blocks):
 *
 *     [ sync: 128 bits ][ header: 128 bits ][ payload region: 8*B bits ]
 *     L = 256 + 8*B   (B chosen from ALLOWED_B, B % 3 == 1 so L % 3 == 0)
 *
 * Block (r, c) contributes 3 bits at frame positions
 * `(3*q) % L, (3*q+1) % L, (3*q+2) % L` where `q = r * Q_STRIDE + c`.
 */
object Spec {
    const val SPEC_VERSION = 1
    val MAGIC: ByteArray = byteArrayOf('W'.code.toByte(), 'M'.code.toByte(), 'K'.code.toByte(), '1'.code.toByte())

    // ---------------------------------------------------------------- frames
    const val SYNC_BITS = 128
    const val HEADER_UNIQUE_BITS = 32
    const val HEADER_REPEAT = 4
    const val HEADER_BITS = HEADER_UNIQUE_BITS * HEADER_REPEAT
    const val PREFIX_BITS = SYNC_BITS + HEADER_BITS

    val ALLOWED_B = intArrayOf(49, 97, 145, 193, 220, 250, 289, 337, 385, 445, 496)
    const val Q_STRIDE = 8192
    val ALLOWED_NSYM = intArrayOf(32, 48, 64)
    const val RS_CODEWORD_MAX = 255

    // -------------------------------------------------------- block geometry
    const val BLOCK = 8
    const val BITS_PER_BLOCK = 3
    const val N_CHANNELS = 3
    const val K_COEFFS = 6
    const val TOTAL_EMBED_COEFFS = N_CHANNELS * K_COEFFS

    /** Low-frequency AC coefficients used to normalise block energy (S). */
    val LOW_FREQ_POSITIONS = arrayOf(intArrayOf(1, 0), intArrayOf(0, 1), intArrayOf(1, 1), intArrayOf(2, 0), intArrayOf(0, 2))

    /** High-frequency band (u+v in 8..12) used as busy-block estimator. */
    val BUSY_POSITIONS: Array<IntArray> = run {
        val out = ArrayList<IntArray>()
        for (s in 8..12) for (u in 1..7) {
            val v = s - u
            if (v in 1..7) out.add(intArrayOf(u, v))
        }
        out.toTypedArray()
    }

    /** Mid-band candidates 3 <= u+v <= 7, u,v >= 1, sorted by (u+v, u). */
    private val ALL_MID: Array<IntArray> = run {
        val out = ArrayList<IntArray>()
        for (s in 3..7) for (u in 1..6) {
            val v = s - u
            if (v in 1..7) out.add(intArrayOf(u, v))
        }
        out.toTypedArray()
    }

    /** Deal positions round-robin over channels (spectrally spread sets). */
    val EMBED_POSITIONS: Array<Array<IntArray>> = Array(N_CHANNELS) { c ->
        val ch = ArrayList<IntArray>()
        var i = c
        while (i < ALL_MID.size && ch.size < K_COEFFS) {
            ch.add(ALL_MID[i])
            i += N_CHANNELS
        }
        ch.toTypedArray()
    }

    // -------------------------------------------------------- QIM parameters
    const val DELTA = 0.17
    const val S_MIN = 45.0
    const val T_BUSY_ENC = 120.0
    const val T_BUSY_DEC = 120.0
    const val ERASURE_SOFT = 0.08
    const val SYNC_THRESHOLD = 0.10

    // -------------------------------------------------------------- TLV types
    const val TLV_OWNER = 0x01
    const val TLV_WEBSITE = 0x02
    const val TLV_SOCIALS = 0x03
    const val TLV_EMAIL = 0x04
    const val TLV_MESSAGE = 0x05
    const val TLV_IDENTIFIER = 0x06
    const val TLV_KEY_ID = 0x07
    const val TLV_PUBKEY = 0x08
    const val TLV_SIGNATURE = 0x10
    const val TLV_PADDING = 0x7F

    /** Hard cap enforced by the spec (mirrors spec.py); payloads use a tighter 400. */
    const val MAX_PAYLOAD_BYTES = 4096

    // ------------------------------------------------------- deterministic PRNG
    const val PRNG_SEED = 0x574D4B31u

    /** Flat (row-major) index of each embed coefficient per channel. */
    val EMBED_FLAT: Array<IntArray> = Array(N_CHANNELS) { ch ->
        IntArray(K_COEFFS) { k -> val p = EMBED_POSITIONS[ch][k]; p[0] * BLOCK + p[1] }
    }

    val LOW_FLAT: IntArray = IntArray(LOW_FREQ_POSITIONS.size) { i ->
        LOW_FREQ_POSITIONS[i][0] * BLOCK + LOW_FREQ_POSITIONS[i][1]
    }

    val BUSY_FLAT: IntArray = IntArray(BUSY_POSITIONS.size) { i ->
        BUSY_POSITIONS[i][0] * BLOCK + BUSY_POSITIONS[i][1]
    }

    /**
     * Balanced sync sequence (+-1, length 128).
     *
     * Derived from `SplitMix64(seed ^ 0x53594E43)` then balanced to sum 0.
     * The balance step in Python uses `np.argsort` tie-breaking, so the final
     * array is pinned by the spec fixture rather than re-derived here.
     */
    val SYNC: FloatArray = floatArrayOf(
        -1f, -1f, -1f, 1f, -1f, 1f, 1f, 1f, -1f, 1f, -1f, 1f, -1f, -1f, -1f, -1f,
        -1f, -1f, 1f, 1f, -1f, 1f, -1f, 1f, 1f, 1f, -1f, 1f, 1f, -1f, -1f, -1f,
        1f, 1f, 1f, 1f, -1f, -1f, 1f, 1f, 1f, 1f, -1f, 1f, -1f, 1f, 1f, -1f,
        -1f, -1f, 1f, 1f, 1f, -1f, -1f, 1f, -1f, -1f, 1f, 1f, -1f, -1f, -1f, 1f,
        -1f, 1f, -1f, 1f, -1f, -1f, -1f, 1f, -1f, -1f, 1f, -1f, -1f, 1f, -1f, -1f,
        1f, -1f, 1f, 1f, -1f, 1f, -1f, -1f, -1f, 1f, 1f, -1f, 1f, 1f, -1f, 1f,
        -1f, -1f, 1f, 1f, -1f, 1f, -1f, 1f, 1f, -1f, -1f, 1f, 1f, 1f, 1f, 1f,
        1f, 1f, -1f, -1f, -1f, 1f, 1f, -1f, 1f, -1f, -1f, 1f, 1f, -1f, 1f, -1f,
    )

    /** Chip signs per (channel, coeff): +-1. */
    val CHIPS: Array<FloatArray> = run {
        val rng = SplitMix64((PRNG_SEED xor 0x43484950u).toULong())
        val bits = rng.nextBits(N_CHANNELS * K_COEFFS)
        // mirrors spec.py: `bits * 2.0 - 1.0` (bit 1 -> +1, bit 0 -> -1)
        Array(N_CHANNELS) { ch ->
            FloatArray(K_COEFFS) { k -> 2f * bits[ch * K_COEFFS + k] - 1f }
        }
    }

    /** Dither fractions per (channel, coeff) in [0, 1); actual dither = u * DELTA. */
    val DITHER_U: Array<DoubleArray> = run {
        val rng = SplitMix64((PRNG_SEED xor 0x44495448u).toULong())
        Array(N_CHANNELS) { ch -> DoubleArray(K_COEFFS) { rng.nextFloat() } }
    }

    // -------------------------------------------------------- frame utilities
    fun frameLength(b: Int): Int = PREFIX_BITS + 8 * b

    /** Smallest allowed payload-region size that fits the codewords. */
    fun chooseB(dataLen: Int, nsym: Int, nchunks: Int): Int? {
        val need = dataLen + nsym * nchunks
        for (b in ALLOWED_B) {
            if (b >= need && (b - nsym * nchunks) >= dataLen) return b
        }
        return null
    }

    /** Deterministic split of `total` data bytes into `nchunks` sizes. */
    fun splitChunks(total: Int, nchunks: Int): IntArray {
        require(nchunks > 0) { "nchunks must be positive" }
        val base = total / nchunks
        val rem = total % nchunks
        return IntArray(nchunks) { i -> base + (if (i < rem) 1 else 0) }
    }
}

/**
 * SplitMix64 — identical algorithm in Python and Kotlin.
 * All arithmetic is unsigned 64-bit.
 */
class SplitMix64(seed: ULong = Spec.PRNG_SEED.toULong()) {
    var state: ULong = seed and MASK
        private set

    fun nextU64(): ULong {
        state += GAMMA
        var z = state
        z = ((z xor (z shr 30)) * M1)
        z = ((z xor (z shr 27)) * M2)
        return z xor (z shr 31)
    }

    /** Next `n` bits, MSB-first out of each 64-bit word. */
    fun nextBits(n: Int): IntArray {
        val out = IntArray(n)
        var produced = 0
        while (produced < n) {
            val v = nextU64()
            for (i in 63 downTo 0) {
                out[produced++] = ((v shr i) and 1uL).toInt()
                if (produced == n) break
            }
        }
        return out
    }

    /** Uniform double in [0, 1) from the top 53 bits. */
    fun nextFloat(): Double = (nextU64() shr 11).toDouble() / (1L shl 53).toDouble()

    companion object {
        const val MASK: ULong = 0xFFFFFFFFFFFFFFFFuL
        private const val GAMMA: ULong = 0x9E3779B97F4A7C15uL
        private const val M1: ULong = 0xBF58476D1CE4E5B9uL
        private const val M2: ULong = 0x94D049BB133111EBuL
    }
}
