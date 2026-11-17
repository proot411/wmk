package com.wmk.watermark

import java.math.BigInteger
import java.security.MessageDigest

/**
 * Ed25519 public-key derivation from a private seed (RFC 8032).
 *
 * JCA can *sign* with a PKCS#8 Ed25519 key but cannot tell us the matching
 * public key: OpenJDK encodes such keys as `30 2e 02 01 00 30 05 06 03 2b
 * 65 70 04 22 04 20 <seed>` with no public-key field (some other toolkits
 * do embed it).  A watermark payload must carry the public key next to the
 * signature, so we derive it here — offline, deterministic, no dependencies.
 *
 * This is a fallback path: when the PKCS#8 encoding *does* contain the
 * public key, [Crypto.publicRawFromPkcs8] reads it directly instead.
 *
 * Arithmetic is plain affine Edwards addition over `p = 2^255 - 19` with
 * BigInteger: ~400 points, two modular inversions each — a few ms, which is
 * irrelevant next to the signature operation itself.
 */
internal object Ed25519 {
    /** p = 2^255 - 19 */
    private val P: BigInteger = BigInteger.ONE.shiftLeft(255).subtract(BigInteger.valueOf(19))

    /** d = -121665 / 121666 mod p */
    private val D: BigInteger =
        BigInteger.valueOf(-121665).multiply(BigInteger.valueOf(121666).modInverse(P)).mod(P)

    /** Base point B of Ed25519 (RFC 8032 §5.1). */
    private val BX =
        BigInteger("15112221349535400772501151409588531511454012693041857206046113283949847762202")
    private val BY =
        BigInteger("46316835694926478169428394003475163141307993866256225615783033603165251855960")

    private class Point(val x: BigInteger, val y: BigInteger)

    /** Derive the 32-byte raw public key from a 32-byte private seed. */
    fun publicKeyFromSeed(seed: ByteArray): ByteArray {
        if (seed.size != 32) throw CryptoException("private seed must be 32 bytes")
        val h = MessageDigest.getInstance("SHA-512").digest(seed)
        val a = h.copyOfRange(0, 32)
        a[0] = (a[0].toInt() and 0xF8).toByte() // clamp: clear low 3 bits
        a[31] = ((a[31].toInt() and 0x7F) or 0x40).toByte() // clear top, set bit 254
        val scalar = BigInteger(1, a.reversedArray()) // seed bytes are little-endian

        var acc: Point? = null
        for (i in scalar.bitLength() - 1 downTo 0) {
            acc = acc?.let { double(it) }
            if (scalar.testBit(i)) {
                acc = if (acc == null) Point(BX, BY) else add(acc, Point(BX, BY))
            }
        }
        val point = acc ?: throw CryptoException("ed25519 derivation produced the identity")
        return encode(point)
    }

    /**
     * Unified Edwards addition for the twisted curve `a·x² + y² = 1 + d·x²y²`
     * with **a = −1** (Ed25519): x3 = (x1y2+x2y1)/(1+d·x1x2y1y2),
     * y3 = (y1y2+x1x2)/(1−d·x1x2y1y2).  Unified means it is also the
     * doubling formula, so [double] reuses it.
     */
    private fun add(p1: Point, p2: Point): Point {
        val prod = D.multiply(p1.x).mod(P).multiply(p2.x).mod(P)
            .multiply(p1.y).mod(P).multiply(p2.y).mod(P)
        val xNum = p1.x.multiply(p2.y).add(p2.x.multiply(p1.y)).mod(P)
        val yNum = p1.y.multiply(p2.y).add(p1.x.multiply(p2.x)).mod(P)
        val x = xNum.multiply(prod.add(BigInteger.ONE).mod(P).modInverse(P)).mod(P)
        val y = yNum.multiply(BigInteger.ONE.subtract(prod).mod(P).modInverse(P)).mod(P)
        return Point(x, y)
    }

    private fun double(p: Point): Point = add(p, p)

    /** Encode a point: y little-endian, sign of x in bit 255. */
    private fun encode(p: Point): ByteArray {
        val y = p.y.mod(P)
        val out = ByteArray(32)
        val byteMask = BigInteger.valueOf(0xFF)
        for (i in 0 until 32) {
            out[i] = y.shiftRight(8 * i).and(byteMask).toByte()
        }
        if (p.x.testBit(0)) out[31] = (out[31].toInt() or 0x80).toByte()
        return out
    }
}
