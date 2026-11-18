package com.wmk.watermark

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.math.BigInteger

/**
 * Ed25519 signature semantics: keys stay out of payloads, verification is
 * offline, and tampering is reported as "signed but invalid" — never as an
 * unparseable blob, so callers can tell extraction failures from
 * verification failures.
 */
class CryptoTest {
    private val cases = Fixtures.json("payloads.json").getAsJsonArray("cases")

    private fun signedFixture(): Pair<ByteArray, ByteArray> {
        val c = cases.first { it.asJsonObject.get("name").asString == "signed" }.asJsonObject
        return Fixtures.hex(c.get("hex").asString) to Fixtures.hex(c.get("pubkey_hex").asString)
    }

    @Test
    fun `generate sign and verify round-trips`() {
        val kp = Crypto.generateKeyPair()
        assertEquals(32, kp.publicRaw.size)
        assertTrue(String(kp.privatePem, Charsets.US_ASCII).contains("BEGIN PRIVATE KEY"))

        val p = Payload(owner = "signer", website = "https://a.example", message = "hi")
        val signed = Crypto.signPayload(p, kp)

        // input payload is never mutated
        assertFalse(p.hasSignature)
        assertNull(p.pubkey)
        assertTrue(signed.hasSignature)
        assertArrayEquals(kp.publicRaw, signed.pubkey)
        assertEquals(kp.keyId, signed.keyId)

        val raw = signed.serialize()
        val res = Crypto.verifyPayloadBytes(raw, kp.publicRaw)
        assertTrue(res.valid, "signature should verify: ${res.error}")
        assertTrue(res.hasSignature)
        assertEquals(true, res.signatureValid)
        assertEquals("provided", res.pubkeySource)
        assertEquals(true, res.keyIdMatch)

        // verification without a pinned key uses the embedded one (offline)
        val res2 = Crypto.verifyPayloadBytes(raw)
        assertTrue(res2.valid, "embedded-key verify failed: ${res2.error}")
        assertEquals("payload", res2.pubkeySource)
        assertNull(res2.keyIdMatch)
    }

    @Test
    fun `python generated signature verifies on the jvm`() {
        val (raw, pubkey) = signedFixture()
        val res = Crypto.verifyPayloadBytes(raw, pubkey)
        assertTrue(res.valid, "cross-language verify failed: ${res.error}")
        assertEquals(true, res.signatureValid)

        val full = Crypto.verify(raw, pubkey)
        assertTrue(full.valid, "full verify failed: ${full.error}")
    }

    @Test
    fun `tampered payload is reported as signed but invalid`() {
        val (raw, pubkey) = signedFixture()
        val p = Payload.parse(raw)

        // flip one bit inside the owner TLV value (type 0x01, len u16, value)
        val ownerOff = run {
            var pos = 8
            val tlvLen = ((raw[6].toInt() and 0xFF) shl 8) or (raw[7].toInt() and 0xFF)
            while (pos < 8 + tlvLen) {
                val t = raw[pos].toInt() and 0xFF
                val ln = ((raw[pos + 1].toInt() and 0xFF) shl 8) or (raw[pos + 2].toInt() and 0xFF)
                if (t == Spec.TLV_OWNER) return@run pos + 3
                pos += 3 + ln
            }
            error("owner TLV not found")
        }
        val tampered = raw.copyOf()
        tampered[ownerOff] = (tampered[ownerOff].toInt() xor 0x01).toByte()

        // extraction (parse) fails on CRC — that's an extraction failure
        assertThrows(PayloadException::class.java) { Payload.parse(tampered) }

        // but signature checking deliberately skips CRC: callers must see
        // "signature present, invalid" instead of a parse error
        val res = Crypto.verifyPayloadBytes(tampered, pubkey)
        assertFalse(res.valid)
        assertTrue(res.hasSignature, "tampered payload still carries a signature")
        assertEquals(false, res.signatureValid)
        assertEquals("provided", res.pubkeySource)
        // embedded key unreadable (CRC broken), so key id comparison is unknown
        assertNull(res.keyIdMatch)
        assertEquals(p.owner, "signer")
    }

    @Test
    fun `wrong pinned key is detected`() {
        val (raw, _) = signedFixture()
        val other = Crypto.generateKeyPair()
        val res = Crypto.verifyPayloadBytes(raw, other.publicRaw)
        assertFalse(res.valid)
        assertTrue(res.hasSignature)
        assertEquals(false, res.signatureValid)
        assertEquals(false, res.keyIdMatch)
        assertNotEquals(Payload.parse(raw).keyId, other.keyId)
    }

    @Test
    fun `verifyWithPin reports a foreign signature as authentic but untrusted`() {
        val mine = Crypto.generateKeyPair()
        val theirs = Crypto.generateKeyPair()
        val raw = Crypto.signPayload(
            Payload(owner = "them", website = "https://them.example"),
            theirs,
        ).serialize()

        // strict contract is unchanged: the wrong key alone does not verify
        val strict = Crypto.verifyPayloadBytes(raw, mine.publicRaw)
        assertFalse(strict.valid)
        assertEquals(false, strict.signatureValid)

        // scan verdict: valid under the embedded key, not ours
        val scan = Crypto.verifyWithPin(raw, mine.publicRaw)
        assertTrue(scan.valid, scan.error ?: "")
        assertEquals(true, scan.signatureValid)
        assertEquals(false, scan.keyIdMatch)
        assertEquals("payload", scan.pubkeySource)
        assertArrayEquals(theirs.publicRaw, scan.publicKey)
        assertNotEquals(mine.keyId, Payload.parse(raw).keyId)

        // our own key still takes the direct path
        val ours = Crypto.verifyWithPin(raw, theirs.publicRaw)
        assertEquals(true, ours.signatureValid)
        assertEquals(true, ours.keyIdMatch)
        assertEquals("provided", ours.pubkeySource)

        // tampered content fails under both keys — stays invalid, no fallback
        val ownerOff = run {
            var pos = 8
            val tlvLen = ((raw[6].toInt() and 0xFF) shl 8) or (raw[7].toInt() and 0xFF)
            while (pos < 8 + tlvLen) {
                val t = raw[pos].toInt() and 0xFF
                val ln = ((raw[pos + 1].toInt() and 0xFF) shl 8) or (raw[pos + 2].toInt() and 0xFF)
                if (t == Spec.TLV_OWNER) return@run pos + 3
                pos += 3 + ln
            }
            error("owner TLV not found")
        }
        val tampered = raw.copyOf().also {
            it[ownerOff] = (it[ownerOff].toInt() xor 0x01).toByte()
        }
        val bad = Crypto.verifyWithPin(tampered, mine.publicRaw)
        assertFalse(bad.valid)
        assertTrue(bad.hasSignature)
        assertEquals(false, bad.signatureValid)
    }

    @Test
    fun `unsigned payload reports no signature rather than an error`() {
        val raw = Payload(owner = "plain", website = "https://plain.example").serialize()
        val res = Crypto.verifyPayloadBytes(raw)
        assertFalse(res.valid)
        assertFalse(res.hasSignature)
        assertNull(res.signatureValid)
        assertEquals("signature not present", res.error)

        val full = Crypto.verify(raw)
        assertFalse(full.valid)
        assertFalse(full.hasSignature)
    }

    @Test
    fun `malformed input never throws`() {
        // too short / bad magic / garbage
        for (bad in listOf(ByteArray(0), ByteArray(3) { 1 }, ByteArray(64) { 0x42 })) {
            val res = Crypto.verifyPayloadBytes(bad)
            assertFalse(res.valid)
        }
        val garbage = ByteArray(200) { (it * 37).toByte() }
        val res = Crypto.verifyPayloadBytes(garbage)
        assertFalse(res.valid)

        // full verify on an unparseable blob
        val full = Crypto.verify(garbage)
        assertFalse(full.valid)
        assertFalse(full.hasSignature)
        assertTrue(full.error!!.contains("unparseable"), "got: ${full.error}")

        // crypto accepts a valid payload with a garbage key
        val raw = Payload(owner = "x").serialize()
        val badKey = ByteArray(32) { 7 }
        val r2 = Crypto.verifyPayloadBytes(raw, badKey)
        assertFalse(r2.valid)
    }

    @Test
    fun `signature length and key size guards hold`() {
        assertFalse(Crypto.verifyBytes(ByteArray(4), ByteArray(64), ByteArray(31)))
        assertFalse(Crypto.verifyBytes(ByteArray(4), ByteArray(63), ByteArray(32)))
        assertThrows(CryptoException::class.java) {
            Crypto.publicKeyFromRaw(ByteArray(16))
        }
    }

    @Test
    fun `private key material never enters a serialized payload`() {
        val kp = Crypto.generateKeyPair()
        val signed = Crypto.signPayload(Payload(owner = "no leak", website = "https://leak.example"), kp)
        val raw = signed.serialize()

        // only public TLVs are allowed: owner/website/.../pubkey/signature
        val tlvTypes = ArrayList<Int>()
        var pos = 8
        val tlvLen = ((raw[6].toInt() and 0xFF) shl 8) or (raw[7].toInt() and 0xFF)
        while (pos < 8 + tlvLen) {
            val t = raw[pos].toInt() and 0xFF
            val ln = ((raw[pos + 1].toInt() and 0xFF) shl 8) or (raw[pos + 2].toInt() and 0xFF)
            tlvTypes.add(t)
            pos += 3 + ln
        }
        assertTrue(tlvTypes.contains(Spec.TLV_SIGNATURE))
        assertTrue(tlvTypes.contains(Spec.TLV_PUBKEY))
        assertFalse(tlvTypes.contains(Spec.TLV_KEY_ID), "key id must be derived, not embedded")
        assertEquals(Spec.TLV_SIGNATURE, tlvTypes.last(), "signature TLV must be last")

        // no PEM/der private key bytes anywhere in the payload
        val text = String(raw, Charsets.ISO_8859_1)
        assertFalse(text.contains("PRIVATE"))
        assertFalse(text.contains(kp.privatePem.decodeToString().substring(30, 70)))
    }

    @Test
    fun `key id is the first 8 hex chars of the public key hash`() {
        val kp = Crypto.generateKeyPair()
        val sha = java.security.MessageDigest.getInstance("SHA-256").digest(kp.publicRaw)
        val expected = sha.joinToString("") { "%02x".format(it) }.substring(0, 8)
        assertEquals(expected, kp.keyId)
        assertEquals(expected, Payload.keyIdFor(kp.publicRaw))
    }

    @Test
    fun `rfc 8032 test vector derives the expected public key`() {
        // RFC 8032 §7.1 TEST1
        val seed = Fixtures.hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        assertEquals(
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            Ed25519.publicKeyFromSeed(seed).toHex(),
        )
    }

    @Test
    fun `rfc 8032 test vector produces the canonical signature`() {
        // RFC 8032 §7.1 TEST1: empty message. Proves the pure-Kotlin sign
        // path is byte-identical to the reference — no provider involved.
        val seed = Fixtures.hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        val pub = Fixtures.hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        val expected = Fixtures.hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155" +
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        val sig = Ed25519.sign(seed, ByteArray(0))
        assertArrayEquals(expected, sig)
        assertTrue(Ed25519.verify(pub, ByteArray(0), sig))

        // tampered message and wrong key must not verify
        assertFalse(Ed25519.verify(pub, byteArrayOf(1), sig))
        assertFalse(Ed25519.verify(Crypto.generateKeyPair().publicRaw, ByteArray(0), sig))
    }

    @Test
    fun `signature malleability and malformed points are rejected`() {
        val seed = Fixtures.hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        val pub = Ed25519.publicKeyFromSeed(seed)
        val sig = Ed25519.sign(seed, byteArrayOf(7))
        assertTrue(Ed25519.verify(pub, byteArrayOf(7), sig))

        // bump S by L: still a "valid" equation modulo the group order for a
        // naive verifier, but RFC 8032 requires S < L — we reject it.
        val s = BigInteger(1, sig.copyOfRange(32, 64).reversedArray())
        val l = BigInteger.ONE.shiftLeft(252)
            .add(BigInteger("27742317777372353535851937790883648493"))
        val s2 = s.add(l)
        val s2le = s2.toByteArray().let { be ->
            val out = ByteArray(32)
            val n = minOf(32, be.size)
            for (i in 0 until n) out[i] = be[be.size - 1 - i]
            out
        }
        val malleable = sig.copyOfRange(0, 32) + s2le
        assertFalse(Ed25519.verify(pub, byteArrayOf(7), malleable))

        // a 32-byte value that is not a curve point never verifies
        assertFalse(Ed25519.verify(ByteArray(32) { 0x01 }, byteArrayOf(7), sig))
        // identity public key would trivially forge; reject it
        val identity = ByteArray(32).also { it[0] = 0x01 }
        assertFalse(Ed25519.verify(identity, byteArrayOf(7), sig))
    }

    @Test
    fun `derivation from jca generated keys matches the jca public key`() {
        // OpenJDK's PKCS#8 has no public-key field, so every generated key
        // exercises the RFC 8032 fallback path.
        repeat(8) {
            val kp = Crypto.generateKeyPair()
            assertEquals(
                kp.publicRaw.toHex(),
                Crypto.publicRawFromPkcs8(kp.privateKey()).toHex(),
                "derived public key must match JCA",
            )
        }
    }

    @Test
    fun `sign with bare private key derives the same public key`() {
        val kp = Crypto.generateKeyPair()
        val p = Payload(owner = "bare")
        val signed = Crypto.signPayload(p, kp.privateKey())
        assertArrayEquals(kp.publicRaw, signed.pubkey)
        assertTrue(Crypto.verifyPayloadBytes(signed.serialize()).valid)

        val unsigned = Payload(owner = "bare")
        assertThrows(CryptoException::class.java) {
            Crypto.publicRawFromPkcs8(object : java.security.PrivateKey {
                override fun getAlgorithm() = "Ed25519"
                override fun getFormat() = "PKCS#8"
                override fun getEncoded(): ByteArray? = null
            })
        }
        assertFalse(unsigned.hasSignature)
    }
}
