package com.wmk.watermark

import kotlin.math.ceil
import kotlin.math.max

/** Frame construction: sync + header + RS-protected payload -> bit frame. */
class FrameException(message: String) : IllegalArgumentException(message)

/** One frame: `bits` are +-1 floats of length [L] (convention: +1 <-> bit 0). */
data class Frame(
    val bits: FloatArray,
    val b: Int,
    val nsym: Int,
    val nchunks: Int,
    val L: Int,
    val dataLen: Int,
) {
    override fun equals(other: Any?): Boolean =
        other is Frame && bits.contentEquals(other.bits) && b == other.b &&
            nsym == other.nsym && nchunks == other.nchunks && L == other.L && dataLen == other.dataLen

    override fun hashCode(): Int = bits.contentHashCode()
}

data class HeaderInfo(val b: Int, val nsym: Int, val nchunks: Int)

object FrameBuilder {
    /**
     * Pick (nsym, nchunks, b) for a payload of `dataLen` bytes.
     *
     * Prefers the strongest parity (nsym=64) that still fits, then the
     * smallest allowed payload region (which maximises repetition factor M).
     */
    fun chooseEcParams(dataLen: Int): Triple<Int, Int, Int> {
        for (nsym in Spec.ALLOWED_NSYM.sortedDescending()) {
            val maxDataPerCw = Spec.RS_CODEWORD_MAX - nsym
            val minChunks = max(1, ceil(dataLen.toDouble() / maxDataPerCw).toInt())
            for (nchunks in minChunks until minChunks + 3) {
                val b = Spec.chooseB(dataLen, nsym, nchunks) ?: continue
                // verify codeword sizes fit
                val total = dataLen + nsym * nchunks
                val sizes = Spec.splitChunks(total - nsym * nchunks, nchunks)
                if (sizes.all { it + nsym <= Spec.RS_CODEWORD_MAX }) {
                    return Triple(nsym, nchunks, b)
                }
            }
        }
        throw FrameException("payload of $dataLen bytes too large to encode")
    }

    /** Deterministic padding bytes from the spec PRNG (mirrors SplitMixPad). */
    fun paddingBytes(n: Int): ByteArray {
        val rng = SplitMix64((Spec.PRNG_SEED xor 0x504144u).toULong())
        val out = ByteArray(n)
        var produced = 0
        while (produced < n) {
            val v = rng.nextU64()
            for (i in 7 downTo 0) {
                out[produced++] = ((v shr (8 * i)) and 0xFFu).toByte()
                if (produced == n) break
            }
        }
        return out
    }

    fun buildFrame(payload: ByteArray): Frame {
        val (nsym, nchunks, b) = chooseEcParams(payload.size)
        val dataTotal = b - nsym * nchunks
        if (dataTotal < payload.size) throw FrameException("payload region too small")
        // pad the *data* (not the codewords) so encoder/decoder chunk splits match
        val payloadData = if (dataTotal > payload.size) {
            payload + paddingBytes(dataTotal - payload.size)
        } else {
            payload
        }
        val codewords = Ecc.encode(payloadData, nsym, nchunks)
        if (codewords.size != b) {
            throw FrameException("codeword length ${codewords.size} != payload region $b")
        }

        val L = Spec.frameLength(b)
        if (L % Spec.BITS_PER_BLOCK != 0) throw FrameException("frame length not divisible by bits-per-block")

        val bits = FloatArray(L)
        // sync
        for (i in 0 until Spec.SYNC_BITS) bits[i] = Spec.SYNC[i]
        // header: 32 unique bits x HEADER_REPEAT, repetition code
        val unique = bitsFromU16(b) + bitsFromU8(nsym) + bitsFromU8(nchunks)
        for (t in 0 until Spec.HEADER_UNIQUE_BITS) {
            val v = 1f - 2f * unique[t] // +1 <-> bit 0
            for (r in 0 until Spec.HEADER_REPEAT) {
                bits[Spec.SYNC_BITS + Spec.HEADER_REPEAT * t + r] = v
            }
        }
        // payload region: bytes -> MSB-first bits -> +-1
        for (i in codewords.indices) {
            val byte = codewords[i].toInt() and 0xFF
            for (j in 0 until 8) {
                val bit = (byte shr (7 - j)) and 1
                bits[Spec.PREFIX_BITS + i * 8 + j] = 1f - 2f * bit
            }
        }
        return Frame(bits, b, nsym, nchunks, L, payload.size)
    }

    /**
     * Decode the repeated header from soft frame values (positions 0..255).
     * Returns null if repetition voting is inconsistent.
     */
    fun parseHeader(softPrefix: DoubleArray): HeaderInfo? {
        val start = Spec.SYNC_BITS
        val rep = Spec.HEADER_REPEAT
        val uniqueBits = IntArray(Spec.HEADER_UNIQUE_BITS)
        val votes = DoubleArray(Spec.HEADER_UNIQUE_BITS)
        for (t in 0 until Spec.HEADER_UNIQUE_BITS) {
            val segStart = start + rep * t
            if (segStart + rep > softPrefix.size) return null
            var s = 0.0
            for (r in 0 until rep) s += softPrefix[segStart + r]
            uniqueBits[t] = if (s > 0) 0 else 1
            votes[t] = kotlin.math.abs(s) / rep
        }
        val b = u16FromBits(uniqueBits, 0)
        val nsym = u8FromBits(uniqueBits, 16)
        val nchunks = u8FromBits(uniqueBits, 24)
        if (b !in Spec.ALLOWED_B) return null
        if (nsym !in Spec.ALLOWED_NSYM) return null
        if (nchunks !in 1..8) return null
        if (b < nsym * nchunks) return null
        if (votes.average() < 0.15) return null
        return HeaderInfo(b, nsym, nchunks)
    }

    private fun bitsFromU16(v: Int): IntArray = IntArray(16) { i -> (v shr (15 - i)) and 1 }
    private fun bitsFromU8(v: Int): IntArray = IntArray(8) { i -> (v shr (7 - i)) and 1 }

    private fun u16FromBits(bits: IntArray, off: Int): Int {
        var v = 0
        for (i in 0 until 16) v = (v shl 1) or (bits[off + i] and 1)
        return v
    }

    private fun u8FromBits(bits: IntArray, off: Int): Int {
        var v = 0
        for (i in 0 until 8) v = (v shl 1) or (bits[off + i] and 1)
        return v
    }
}
