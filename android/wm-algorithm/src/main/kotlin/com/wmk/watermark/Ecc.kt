package com.wmk.watermark

/**
 * Reed-Solomon error correction with byte-level interleaving
 * (port of `core/watermark_core/ecc.py`).
 *
 * The payload byte string is split round-robin into `nchunks` chunks (sizes
 * computed by [Spec.splitChunks]).  Each chunk is protected by `nsym` RS
 * parity symbols (codeword <= 255 bytes).  Codeword bytes are then
 * interleaved round-robin so a localized burst of damage is spread across
 * all chunks instead of destroying one.
 *
 * Erasures are indexed against the interleaved block (the layout seen on the
 * wire); [Ecc.decode] maps them onto per-chunk indices internally.
 */
class ECCException(message: String) : IllegalArgumentException(message)

data class ECCResult(
    val data: ByteArray,
    val corrections: Int, // symbols corrected across all chunks
    val failedChunks: Int,
) {
    override fun equals(other: Any?): Boolean =
        other is ECCResult &&
            data.contentEquals(other.data) &&
            corrections == other.corrections &&
            failedChunks == other.failedChunks

    override fun hashCode(): Int = data.contentHashCode() * 31 + corrections
}

object Ecc {
    fun encode(data: ByteArray, nsym: Int, nchunks: Int): ByteArray {
        if (nsym !in Spec.ALLOWED_NSYM) throw ECCException("nsym $nsym not allowed")
        if (data.size !in 0..Spec.MAX_PAYLOAD_BYTES) throw ECCException("data length out of range")
        if (nchunks <= 0) throw ECCException("nchunks must be positive")
        val sizes = Spec.splitChunks(data.size, nchunks)
        if (sizes.sum() != data.size) throw ECCException("chunk split mismatch")
        if (sizes.any { it + nsym > Spec.RS_CODEWORD_MAX }) throw ECCException("codeword would exceed 255 bytes")

        // round-robin data distribution: chunk k gets data[k::nchunks]
        val cws = ArrayList<IntArray>(nchunks)
        for (k in 0 until nchunks) {
            val chunk = ArrayList<Byte>()
            var i = k
            while (i < data.size) {
                chunk.add(data[i])
                i += nchunks
            }
            cws.add(ReedSolomon.encodeMsg(chunk.toByteArray().map { it.toInt() and 0xFF }.toIntArray(), nsym))
        }

        // interleaved codeword stream, identical walk at decode time
        val out = ByteArray(data.size + nsym * nchunks)
        var pos = 0
        val maxLen = cws.maxOf { it.size }
        for (i in 0 until maxLen) {
            for (k in 0 until nchunks) {
                if (i < cws[k].size) out[pos++] = cws[k][i].toByte()
            }
        }
        if (pos != out.size) throw ECCException("interleave length mismatch")
        return out
    }

    private data class Layout(val cws: List<IntArray>, val indexMap: Map<Int, Pair<Int, Int>>)

    /** Reconstruct per-chunk codewords from the interleaved block. */
    private fun layout(block: ByteArray, nsym: Int, nchunks: Int): Layout {
        val dataTotal = block.size - nsym * nchunks
        if (dataTotal < 0) throw ECCException("codeword block too short")
        val sizes = Spec.splitChunks(dataTotal, nchunks)
        if (sizes.any { it + nsym > Spec.RS_CODEWORD_MAX }) throw ECCException("invalid codeword layout")
        val lens = sizes.map { it + nsym }
        val cws = List(nchunks) { IntArray(lens[it]) }
        val indexMap = HashMap<Int, Pair<Int, Int>>()
        var pos = 0
        val maxLen = lens.max()
        for (i in 0 until maxLen) {
            for (k in 0 until nchunks) {
                if (i < lens[k]) {
                    indexMap[pos] = k to i
                    cws[k][i] = block[pos].toInt() and 0xFF
                    pos++
                }
            }
        }
        if (pos != block.size) throw ECCException("layout consumed wrong number of bytes")
        return Layout(cws, indexMap)
    }

    /**
     * Decode the interleaved codeword block.
     *
     * `erasures` are byte indices into `codewords` (interleaved layout).
     * Throws [ECCException] if any chunk fails to decode.
     */
    fun decode(codewords: ByteArray, nsym: Int, nchunks: Int, erasures: List<Int>?): ECCResult {
        if (nsym !in Spec.ALLOWED_NSYM) throw ECCException("nsym $nsym not allowed")
        val (cws, indexMap) = layout(codewords, nsym, nchunks)
        val dataTotal = codewords.size - nsym * nchunks
        val sizes = Spec.splitChunks(dataTotal, nchunks)

        val perChunkErasures = List(nchunks) { ArrayList<Int>() }
        for (idx in erasures.orEmpty()) {
            val loc = indexMap[idx] ?: continue
            perChunkErasures[loc.first].add(loc.second)
        }

        val decodedChunks = ArrayList<ByteArray>(nchunks)
        var corrections = 0
        var failed = 0
        for (k in 0 until nchunks) {
            val er = perChunkErasures[k].sorted()
            try {
                val (decoded, errata) = ReedSolomon.decodeChunk(cws[k], nsym, er)
                corrections += errata.size
                decodedChunks.add(decoded.copyOfRange(0, sizes[k]).map { it.toByte() }.toByteArray())
            } catch (e: ReedSolomonException) {
                failed++
                decodedChunks.add(ByteArray(sizes[k]))
            }
        }
        if (failed > 0) throw ECCException("$failed of $nchunks codewords failed to decode")

        // reassemble payload in original round-robin order
        val out = ByteArray(dataTotal)
        for (i in 0 until dataTotal) {
            val k = i % nchunks
            out[i] = decodedChunks[k][i / nchunks]
        }
        return ECCResult(out, corrections, failed)
    }
}
