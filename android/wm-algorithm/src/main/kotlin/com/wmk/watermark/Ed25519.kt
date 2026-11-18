package com.wmk.watermark

import java.math.BigInteger
import java.security.MessageDigest

/**
 * Pure-Kotlin Ed25519 (RFC 8032): key derivation, signing, verification.
 *
 * Why not JCA: probed empirically on an API 34 emulator (`app_process`
 * provider dump) — Android exposes **zero** Ed25519 JCA services.  There is
 * no `KeyPairGenerator`, no `KeyFactory` and no `Signature` for Ed25519
 * (nor EdDSA/X25519) under any provider; only SHA-512 works.  The Android
 * reference tables suggest otherwise, so the probe is the authority here.
 * On the JVM this code is equally valid — the same implementation runs the
 * test suite, so what Android executes is exactly what is tested.
 *
 * Everything here is deterministic and offline: a watermark payload carries
 * its own public key next to the signature, so verification needs no
 * database, network, or provider.
 *
 * Arithmetic is plain affine Edwards addition over `p = 2^255 - 19` with
 * BigInteger: each addition costs two modular inversions (~µs each), so a
 * full scalar multiplication is a few ms — irrelevant next to the image
 * processing this rides along with.
 */
internal object Ed25519 {
    /** p = 2^255 - 19 */
    private val P: BigInteger = BigInteger.ONE.shiftLeft(255).subtract(BigInteger.valueOf(19))

    /** d = -121665 / 121666 mod p */
    private val D: BigInteger =
        BigInteger.valueOf(-121665).multiply(BigInteger.valueOf(121666).modInverse(P)).mod(P)

    /** L = 2^252 + 27742317777372353535851937790883648493 (group order) */
    private val L: BigInteger =
        BigInteger.ONE.shiftLeft(252).add(BigInteger("27742317777372353535851937790883648493"))

    /** Base point B of Ed25519 (RFC 8032 §5.1). */
    private val BX =
        BigInteger("15112221349535400772501151409588531511454012693041857206046113283949847762202")
    private val BY =
        BigInteger("46316835694926478169428394003475163141307993866256225615783033603165251855960")

    internal class Point(val x: BigInteger, val y: BigInteger) {
        val isIdentity: Boolean get() = x.signum() == 0 && y == BigInteger.ONE
    }

    private fun base(): Point = Point(BX, BY)

    // ------------------------------------------------------------------ keys

    /** Derive the 32-byte raw public key from a 32-byte private seed. */
    fun publicKeyFromSeed(seed: ByteArray): ByteArray {
        if (seed.size != 32) throw CryptoException("private seed must be 32 bytes")
        return encode(scalarMult(base(), clamp(sha512(seed).copyOfRange(0, 32))))
    }

    /** True when [bytes] is a canonical 32-byte encoding of a curve point. */
    fun isValidPointEncoding(bytes: ByteArray): Boolean = decompress(bytes) != null

    /** Clamp per RFC 8032 §5.1: clear low 3 bits, clear bit 255, set bit 254. */
    private fun clamp(h32: ByteArray): BigInteger {
        val a = h32.copyOf()
        a[0] = (a[0].toInt() and 0xF8).toByte()
        a[31] = ((a[31].toInt() and 0x7F) or 0x40).toByte()
        return BigInteger(1, a.reversedArray()) // little-endian
    }

    // ------------------------------------------------------------------ sign

    /**
     * RFC 8032 Ed25519 signature (pure/deterministic variant).
     * Returns the 64-byte signature `R || S`.
     */
    fun sign(seed: ByteArray, message: ByteArray): ByteArray {
        if (seed.size != 32) throw CryptoException("private seed must be 32 bytes")
        val h = sha512(seed)
        val a = clamp(h.copyOfRange(0, 32))
        val prefix = h.copyOfRange(32, 64)

        // r = H(prefix || M) mod L ; R = [r]B
        val r = leToBig(sha512(prefix + message)).mod(L)
        val rEnc = encode(scalarMult(base(), r))

        // S = (r + H(R || A || M) * a) mod L
        val pub = encode(scalarMult(base(), a))
        val k = leToBig(sha512(rEnc + pub + message)).mod(L)
        val s = r.add(k.multiply(a)).mod(L)
        return rEnc + le32(s)
    }

    // --------------------------------------------------------------- verify

    /**
     * Verify a 64-byte signature over [message] for a 32-byte raw public key.
     *
     * Never throws: malformed encodings, non-canonical points, `S >= L`,
     * identity keys, and arithmetic edge cases all return false.
     */
    fun verify(publicKey: ByteArray, message: ByteArray, signature: ByteArray): Boolean {
        if (publicKey.size != 32 || signature.size != 64) return false
        return try {
            val rEnc = signature.copyOfRange(0, 32)
            val s = leToBig(signature.copyOfRange(32, 64))
            if (s >= L) return false // malleability guard
            val bigR = decompress(rEnc) ?: return false
            val pointA = decompress(publicKey) ?: return false
            if (pointA.isIdentity) return false // identity key would "verify" anything forged
            val k = leToBig(sha512(rEnc + publicKey + message)).mod(L)
            val lhs = scalarMult(base(), s)
            val rhs = add(bigR, scalarMult(pointA, k))
            lhs.x == rhs.x && lhs.y == rhs.y
        } catch (e: Exception) {
            false
        }
    }

    // ------------------------------------------------------------- arithmetic

    /** Double-and-add scalar multiplication (MSB first). */
    private fun scalarMult(p: Point, k: BigInteger): Point {
        var acc: Point? = null
        for (i in k.bitLength() - 1 downTo 0) {
            acc = acc?.let { double(it) }
            if (k.testBit(i)) acc = if (acc == null) p else add(acc, p)
        }
        return acc ?: Point(BigInteger.ZERO, BigInteger.ONE) // identity for k = 0
    }

    /**
     * Unified Edwards addition for the twisted curve `a·x² + y² = 1 + d·x²y²`
     * with **a = −1** (Ed25519): x3 = (x1y2+x2y1)/(1+d·x1x2y1y2),
     * y3 = (y1y2+x1x2)/(1−d·x1x2y1y2).  Unified means it is also the
     * doubling formula, so [double] reuses it.
     *
     * Throws [ArithmeticException] when a denominator vanishes — callers
     * treat that as "not a valid combination" (i.e. a bad signature).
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

    /**
     * Decompress a 32-byte encoding.  Returns null for anything that is not
     * a canonical encoding of a curve point (bad size, y >= p, non-square
     * x², non-canonical x = 0 with the sign bit set).
     */
    private fun decompress(bytes: ByteArray): Point? {
        if (bytes.size != 32) return null
        val signSet = (bytes[31].toInt() and 0x80) != 0
        val yBytes = bytes.copyOf()
        yBytes[31] = (yBytes[31].toInt() and 0x7F).toByte()
        val y = BigInteger(1, yBytes.reversedArray())
        if (y >= P) return null
        // curve: -x² + y² = 1 + d·x²·y²  →  x² = (y² - 1) / (d·y² + 1)
        val y2 = y.multiply(y).mod(P)
        val num = y2.subtract(BigInteger.ONE).mod(P)
        val den = D.multiply(y2).mod(P).add(BigInteger.ONE).mod(P)
        val x2 = try {
            num.multiply(den.modInverse(P)).mod(P)
        } catch (e: ArithmeticException) {
            return null
        }
        var x = sqrtMod(x2) ?: return null
        if (x.signum() == 0 && signSet) return null // non-canonical
        if (x.testBit(0) != signSet) x = P.subtract(x)
        return Point(x, y)
    }

    /**
     * Square root mod p, where p = 8m+5 (p = 2^255-19 qualifies).
     *
     * No plain exponent `a^k` can hit sqrt for p ≡ 5 mod 8 (the order of a
     * QR divides (p-1)/2 = 4m+2, which is even — 2k ≡ 1 has no solution),
     * so: candidate r = a^((p+3)/8); if r² ≠ a, multiply by √−1
     * (2^((p-1)/4), valid because 2 is a non-residue exactly when p ≡ 5
     * mod 8) and try once more.  Null = not a quadratic residue.
     */
    private fun sqrtMod(a: BigInteger): BigInteger? {
        if (a.signum() == 0) return BigInteger.ZERO
        var r = a.modPow(P.add(BigInteger.valueOf(3)).shiftRight(3), P)
        if (r.multiply(r).mod(P) == a) return r
        val sqrtMinusOne = BigInteger.TWO.modPow(P.subtract(BigInteger.ONE).shiftRight(2), P)
        r = r.multiply(sqrtMinusOne).mod(P)
        return if (r.multiply(r).mod(P) == a) r else null
    }

    // ----------------------------------------------------------- conversions

    /** Little-endian bytes → BigInteger. */
    private fun leToBig(bytes: ByteArray): BigInteger = BigInteger(1, bytes.reversedArray())

    /** BigInteger (< 2^256) → 32 little-endian bytes. */
    private fun le32(v: BigInteger): ByteArray {
        val be = v.toByteArray()
        val out = ByteArray(32)
        val n = minOf(32, be.size)
        for (i in 0 until n) out[i] = be[be.size - 1 - i]
        return out
    }

    private fun sha512(data: ByteArray): ByteArray =
        MessageDigest.getInstance("SHA-512").digest(data)
}
