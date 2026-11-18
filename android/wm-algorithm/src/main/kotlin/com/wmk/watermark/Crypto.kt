package com.wmk.watermark

import java.security.MessageDigest
import java.security.PrivateKey
import java.security.PublicKey
import java.security.SecureRandom
import java.util.Base64

/**
 * Digital signatures over the payload (Ed25519).
 *
 * Design rules mirrored from `core/watermark_core/crypto.py`:
 *  - the **private** key never enters a watermark, a file written by the
 *    encoder, or any decoder response — only raw public keys (32 bytes);
 *  - verification is fully offline: the payload carries its own public key,
 *    so a verifier needs no database or network lookup;
 *  - a tampered payload is reported as "signature present but invalid",
 *    never as an unparseable blob, so callers can distinguish *extraction*
 *    failures from *verification* failures.
 *
 * Keys and signatures use the pure-Kotlin RFC 8032 implementation in
 * [Ed25519].  Android exposes **no** JCA Ed25519 at all (probed on an
 * API 34 image: zero Ed25519 services under every provider — no
 * `KeyPairGenerator`, no `KeyFactory`, no `Signature`), so JCA is not an
 * option on the platform we ship to.  The same code runs on the JVM test
 * suite, which means exactly what Android executes is what is tested.
 * Keys still travel as standard PKCS#8 PEM / raw 32-byte public keys, so
 * files interoperate with `cryptography`, OpenSSL, and the Python server.
 */
class CryptoException(message: String) : IllegalArgumentException(message)

/** In-memory Ed25519 key pair. [privatePem] must stay out of watermarks. */
data class KeyPairMaterial(
    val privatePem: ByteArray,
    val publicRaw: ByteArray,
) {
    val keyId: String get() = Payload.keyIdFor(publicRaw)

    fun privateKey(): PrivateKey = Crypto.parsePkcs8Pem(privatePem)

    fun publicKey(): PublicKey = Crypto.publicKeyFromRaw(publicRaw)

    override fun equals(other: Any?): Boolean =
        other is KeyPairMaterial &&
            privatePem.contentEquals(other.privatePem) &&
            publicRaw.contentEquals(other.publicRaw)

    override fun hashCode(): Int = privatePem.contentHashCode() * 31 + publicRaw.contentHashCode()
}

/**
 * Outcome of offline signature verification.
 *
 * `signatureValid` is null when no signature is present at all, so callers
 * can tell "unsigned" apart from "signed but bad".
 */
data class VerifyResult(
    val valid: Boolean,
    val error: String? = null,
    val hasSignature: Boolean = false,
    val signatureValid: Boolean? = null,
    val pubkeySource: String? = null, // "payload" | "provided" | null
    val keyIdMatch: Boolean? = null, // embedded key vs provided key
    val publicKey: ByteArray? = null,
) {
    override fun equals(other: Any?): Boolean =
        other is VerifyResult && valid == other.valid && error == other.error &&
            hasSignature == other.hasSignature && signatureValid == other.signatureValid &&
            pubkeySource == other.pubkeySource && keyIdMatch == other.keyIdMatch &&
            publicKey.contentEquals(other.publicKey)

    override fun hashCode(): Int = valid.hashCode() * 31 + (error?.hashCode() ?: 0)
}

object Crypto {
    private const val ED25519_SPKI_PREFIX_HEX = "302a300506032b6570032100"

    /** PKCS#8 (RFC 8410) prefix for a bare 32-byte Ed25519 seed. */
    private const val PKCS8_SEED_PREFIX_HEX = "302e020100300506032b657004220420"

    private val SECURE_RANDOM = SecureRandom()

    // ------------------------------------------------------------------ keys
    fun generateKeyPair(): KeyPairMaterial {
        // A PKCS#8 Ed25519 key *is* its 32-byte seed; no provider needed.
        val seed = ByteArray(32).also { SECURE_RANDOM.nextBytes(it) }
        val publicRaw = Ed25519.publicKeyFromSeed(seed)
        val der = hexToBytes(PKCS8_SEED_PREFIX_HEX) + seed
        val pem = "-----BEGIN PRIVATE KEY-----\n" +
            Base64.getEncoder().encodeToString(der)
                .chunked(64).joinToString("\n") +
            "\n-----END PRIVATE KEY-----\n"
        return KeyPairMaterial(pem.toByteArray(Charsets.US_ASCII), publicRaw)
    }

    /** Parse a PKCS#8 PEM private key (the only private format we accept). */
    fun parsePkcs8Pem(pem: ByteArray): PrivateKey {
        val text = String(pem, Charsets.US_ASCII)
        val body = text
            .lineSequence()
            .filter { !it.startsWith("-----") }
            .joinToString("")
            .trim()
        if (body.isEmpty()) throw CryptoException("empty private key PEM")
        val der = try {
            Base64.getDecoder().decode(body)
        } catch (e: IllegalArgumentException) {
            throw CryptoException("invalid private key PEM")
        }
        // We do the signing ourselves, so all we need is the RFC 8410
        // seed structure — anything else (RSA, EC, truncated) is rejected.
        pkcs8Seed(der) ?: throw CryptoException("not an Ed25519 private key")
        return SeedPrivateKey(der)
    }

    /** Build a PublicKey from a 32-byte raw Ed25519 key. */
    fun publicKeyFromRaw(raw: ByteArray): PublicKey {
        if (raw.size != 32) throw CryptoException("public key must be 32 bytes")
        if (!Ed25519.isValidPointEncoding(raw)) throw CryptoException("invalid raw public key")
        return RawPublicKey(raw)
    }

    /** Extract the 32-byte raw key from a 44-byte X.509 SPKI encoding. */
    fun rawFromX509(spki: ByteArray): ByteArray {
        if (spki.size != 44 || !bytesToHex(spki.copyOfRange(0, 12)).equals(ED25519_SPKI_PREFIX_HEX, true)) {
            throw CryptoException("unexpected Ed25519 public key encoding")
        }
        return spki.copyOfRange(12, 44)
    }

    // ----------------------------------------------------------- sign/verify
    /**
     * Return a copy of [payload] carrying an Ed25519 signature and its
     * public key.  The input payload is never mutated.
     */
    fun signPayload(payload: Payload, keyPair: KeyPairMaterial): Payload {
        val out = Payload(
            owner = payload.owner,
            website = payload.website,
            socials = payload.socials.toMutableList(),
            email = payload.email,
            message = payload.message,
            identifier = payload.identifier,
            flags = payload.flags,
            version = payload.version,
            pubkey = keyPair.publicRaw.copyOf(),
        )
        out.signature = signBytes(out.signedRegion(), keyPair.privateKey())
        return out
    }

    /** Sign with a bare PKCS#8 private key (public key recovered from it). */
    fun signPayload(payload: Payload, privateKey: PrivateKey): Payload {
        val out = Payload(
            owner = payload.owner,
            website = payload.website,
            socials = payload.socials.toMutableList(),
            email = payload.email,
            message = payload.message,
            identifier = payload.identifier,
            flags = payload.flags,
            version = payload.version,
            pubkey = publicRawFromPkcs8(privateKey),
        )
        out.signature = signBytes(out.signedRegion(), privateKey)
        return out
    }

    /**
     * Recover the raw public key from a JCA Ed25519 private key.
     *
     * RFC 8410 *allows* PKCS#8 Ed25519 keys to embed the public key as
     * `... 04 22 <seed32> a1 22 03 20 <pub32>`; when present we read it
     * directly.  OpenJDK omits it (`30 2e ... 04 22 04 20 <seed>` only), so
     * otherwise we extract the seed and derive the public key offline per
     * RFC 8032.  Keys with no encoding at all still fail loudly.
     */
    fun publicRawFromPkcs8(privateKey: PrivateKey): ByteArray {
        val der = privateKey.encoded
            ?: throw CryptoException("private key has no encoding; use signPayload(p, keyPair)")
        val hex = bytesToHex(der)
        val marker = "a1220320"
        val idx = hex.indexOf(marker, ignoreCase = true)
        if (idx >= 0) {
            val byteIdx = idx / 2 + marker.length / 2
            if (byteIdx + 32 <= der.size) return der.copyOfRange(byteIdx, byteIdx + 32)
        }
        val seed = pkcs8Seed(der)
            ?: throw CryptoException("cannot derive public key from this private key encoding")
        return Ed25519.publicKeyFromSeed(seed)
    }

    /** Pull the 32-byte private seed out of a PKCS#8 Ed25519 encoding. */
    private fun pkcs8Seed(der: ByteArray): ByteArray? {
        // AlgorithmIdentifier for id-Ed25519: 06 03 2b 65 70
        val oid = byteArrayOf(0x06, 0x03, 0x2b, 0x65, 0x70)
        val oidIdx = indexOfSub(der, oid) ?: return null
        var i = oidIdx + oid.size
        // privateKey OCTET STRING (RFC 8410 wraps the seed in a second one)
        if (i >= der.size || der[i].toInt() and 0xFF != 0x04) return null
        i++
        val (outerLen, afterOuter) = derLength(der, i) ?: return null
        val outerEnd = afterOuter + outerLen
        if (outerEnd > der.size) return null
        var j = afterOuter
        if (j < outerEnd && der[j].toInt() and 0xFF == 0x04) {
            j++
            val (innerLen, afterInner) = derLength(der, j) ?: return null
            if (innerLen == 32 && afterInner + 32 <= outerEnd) {
                return der.copyOfRange(afterInner, afterInner + 32)
            }
        }
        // tolerate a single-wrapped seed
        if (outerLen == 32) return der.copyOfRange(afterOuter, afterOuter + 32)
        return null
    }

    private fun derLength(b: ByteArray, at: Int): Pair<Int, Int>? {
        if (at >= b.size) return null
        val first = b[at].toInt() and 0xFF
        if (first < 0x80) return first to (at + 1)
        val n = first and 0x7F
        if (n == 0 || n > 4 || at + 1 + n > b.size) return null
        var len = 0
        for (k in 0 until n) len = (len shl 8) or (b[at + 1 + k].toInt() and 0xFF)
        return len to (at + 1 + n)
    }

    private fun indexOfSub(haystack: ByteArray, needle: ByteArray): Int? {
        outer@ for (i in 0..haystack.size - needle.size) {
            for (j in needle.indices) if (haystack[i + j] != needle[j]) continue@outer
            return i
        }
        return null
    }

    fun signBytes(data: ByteArray, privateKey: PrivateKey): ByteArray {
        val der = privateKey.encoded
            ?: throw CryptoException("private key has no encoding; use signPayload(p, keyPair)")
        val seed = pkcs8Seed(der)
            ?: throw CryptoException("not an Ed25519 private key")
        return Ed25519.sign(seed, data)
    }

    fun verifyBytes(data: ByteArray, signature: ByteArray, publicKey: ByteArray): Boolean {
        if (publicKey.size != 32 || signature.size != 64) return false
        return try {
            Ed25519.verify(publicKey, data, signature)
        } catch (e: Exception) {
            false
        }
    }

    /**
     * Verify the signature carried by raw payload bytes.
     *
     * Never throws: malformed input yields `valid=false` with an error string.
     */
    fun verifyPayloadBytes(raw: ByteArray, providedPubkey: ByteArray? = null): VerifyResult {
        val (region, sig) = try {
            Payload.signedRegionAndSignature(raw)
        } catch (e: PayloadException) {
            return VerifyResult(valid = false, error = e.message, hasSignature = false)
        } catch (e: Exception) {
            return VerifyResult(valid = false, error = "malformed payload: ${e.message}")
        }

        if (sig == null) {
            return VerifyResult(valid = false, error = "signature not present", hasSignature = false)
        }
        if (sig.size != 64) {
            return VerifyResult(
                valid = false,
                error = "bad signature length",
                hasSignature = true,
                signatureValid = false,
            )
        }

        val embedded = try {
            Payload.parse(raw).pubkey
        } catch (e: Exception) {
            null // CRC may be broken by tampering
        }

        val key: ByteArray
        val source: String
        val keyIdMatch: Boolean?
        if (providedPubkey != null) {
            key = providedPubkey
            source = "provided"
            keyIdMatch = if (embedded != null) Payload.keyIdFor(key) == Payload.keyIdFor(embedded) else null
        } else if (embedded != null) {
            key = embedded
            source = "payload"
            keyIdMatch = null
        } else {
            return VerifyResult(
                valid = false,
                error = "no public key available to verify signature",
                hasSignature = true,
                signatureValid = false,
                pubkeySource = null,
                keyIdMatch = null,
            )
        }

        val ok = verifyBytes(region, sig, key)
        return if (!ok) {
            VerifyResult(
                valid = false,
                error = "signature mismatch (payload altered or wrong key)",
                hasSignature = true,
                signatureValid = false,
                pubkeySource = source,
                keyIdMatch = keyIdMatch,
                publicKey = key,
            )
        } else {
            VerifyResult(
                valid = true,
                error = null,
                hasSignature = true,
                signatureValid = true,
                pubkeySource = source,
                keyIdMatch = keyIdMatch,
                publicKey = key,
            )
        }
    }

    /**
     * Full offline check: parse the payload, then verify its signature.
     * Distinguishes extraction (parse) failures from verification failures.
     */
    fun verify(raw: ByteArray, providedPubkey: ByteArray? = null): VerifyResult {
        val payload = try {
            Payload.parse(raw)
        } catch (e: PayloadException) {
            return VerifyResult(valid = false, error = "unparseable payload: ${e.message}")
        }
        if (!payload.hasSignature) {
            return VerifyResult(valid = false, error = "signature not present", hasSignature = false)
        }
        return verifyPayloadBytes(raw, providedPubkey)
    }

    /**
     * Reader-facing verdict: pinned key first, embedded key as fallback.
     *
     * [verifyPayloadBytes] answers the strict question "valid under exactly
     * this key?" — right for callers that pass an explicit key (CLI `--pubkey`,
     * `POST /verify`). A person scanning an image needs more: the stamp may be
     * authentic under a key this device does not pin. Reporting that as
     * "signature invalid" would call a valid foreign signature a forgery.
     *
     * - pin verifies → `signatureValid=true`, `keyIdMatch` per embedded key.
     * - pin fails, embedded key verifies → `signatureValid=true`,
     *   `keyIdMatch=false`, `pubkeySource="payload"`: authentic as that key's
     *   stamp, untrusted here (the SCAN screen's "signed · foreign key").
     * - both fail (tampered/forged) → strict result unchanged, invalid.
     */
    fun verifyWithPin(raw: ByteArray, pinned: ByteArray?): VerifyResult {
        val direct = verifyPayloadBytes(raw, pinned)
        if (direct.signatureValid != false || pinned == null) return direct
        val embedded = verifyPayloadBytes(raw, null)
        return if (embedded.signatureValid == true) {
            embedded.copy(keyIdMatch = false, pubkeySource = "payload")
        } else {
            direct
        }
    }

    private fun hexToBytes(hex: String): ByteArray =
        ByteArray(hex.length / 2) { i -> hex.substring(i * 2, i * 2 + 2).toInt(16).toByte() }

    private fun bytesToHex(bytes: ByteArray): String =
        bytes.joinToString("") { "%02x".format(it) }

    /** SHA-256 helper used by key ids elsewhere. */
    fun sha256(data: ByteArray): ByteArray = MessageDigest.getInstance("SHA-256").digest(data)
}

/**
 * A PKCS#8 Ed25519 seed key we can sign with, without any provider.
 *
 * Android ships no JCA Ed25519, so this is the only `PrivateKey`
 * implementation the app ever holds; [getEncoded] returns the standard
 * RFC 8410 DER, so tools that *do* have JCA (any JDK 15+) can still load
 * the same PEM file.
 */
private class SeedPrivateKey(private val der: ByteArray) : PrivateKey {
    override fun getAlgorithm(): String = "Ed25519"
    override fun getFormat(): String? = "PKCS#8"
    override fun getEncoded(): ByteArray = der.copyOf()
}

/** Raw 32-byte Ed25519 public key with a standard X.509 SPKI encoding. */
private class RawPublicKey(private val raw: ByteArray) : PublicKey {
    override fun getAlgorithm(): String = "Ed25519"
    override fun getFormat(): String? = "X.509"
    override fun getEncoded(): ByteArray {
        // SPKI = 12-byte AlgorithmIdentifier prefix || raw key
        val prefix = "302a300506032b6570032100"
        val out = ByteArray(44)
        for (i in 0 until 12) out[i] = prefix.substring(i * 2, i * 2 + 2).toInt(16).toByte()
        System.arraycopy(raw, 0, out, 12, 32)
        return out
    }
}
