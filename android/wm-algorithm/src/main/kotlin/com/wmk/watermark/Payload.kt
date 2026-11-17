package com.wmk.watermark

import java.util.zip.CRC32

/**
 * Self-contained binary payload format (spec v1).
 *
 * Wire layout (big-endian):
 *
 *     magic   "WMK1"   4 bytes
 *     version uint8    1 byte
 *     flags   uint8    1 byte
 *     tlv_len uint16   2 bytes  (byte length of the TLV section)
 *     tlv...  {type:u8, len:u16, value}...
 *     crc32   uint32   4 bytes  (over every byte before it)
 *
 * Rules mirrored from `core/watermark_core/payload.py`:
 *  - the signature TLV (0x10, 64 raw Ed25519 bytes) MUST be the final TLV;
 *  - the signed region is `version || flags || <TLVs without signature>`;
 *  - a payload may be followed by frame padding — the parser validates the
 *    declared region and ignores trailing bytes;
 *  - no private key material is ever serialised here.
 */
class PayloadException(message: String) : IllegalArgumentException(message)

data class Payload(
    var owner: String = "",
    var website: String = "",
    var socials: MutableList<String> = mutableListOf(),
    var email: String = "",
    var message: String = "",
    var identifier: String = "",
    var flags: Int = 0,
    var version: Int = Spec.SPEC_VERSION,
    var signature: ByteArray? = null,
    var pubkey: ByteArray? = null,
    var raw: ByteArray = ByteArray(0),
) {
    /** True only when a full 64-byte signature is present. */
    val hasSignature: Boolean get() = signature?.size == 64

    /** 8-hex-char identifier of the embedded public key (if any). */
    val keyId: String? get() = pubkey?.let { keyIdFor(it) }

    fun fields(): Map<String, Any> {
        val out = LinkedHashMap<String, Any>()
        if (owner.isNotEmpty()) out["owner"] = owner
        if (website.isNotEmpty()) out["website"] = website
        if (socials.isNotEmpty()) out["socials"] = socials.toList()
        if (email.isNotEmpty()) out["email"] = email
        if (message.isNotEmpty()) out["message"] = message
        if (identifier.isNotEmpty()) out["identifier"] = identifier
        return out
    }

    fun summary(): Map<String, Any?> {
        val out = LinkedHashMap<String, Any?>()
        out.putAll(fields())
        out["version"] = version
        out["has_signature"] = hasSignature
        out["key_id"] = keyId
        return out
    }

    // ------------------------------------------------------------- encoding
    private fun tlvs(includeSignature: Boolean): List<Pair<Int, ByteArray>> {
        val out = ArrayList<Pair<Int, ByteArray>>()
        for ((t, v) in listOf(
            Spec.TLV_OWNER to owner,
            Spec.TLV_WEBSITE to website,
            Spec.TLV_EMAIL to email,
            Spec.TLV_MESSAGE to message,
            Spec.TLV_IDENTIFIER to identifier,
        )) {
            if (v.isNotEmpty()) out.add(t to v.toByteArray(Charsets.UTF_8))
        }
        for (s in socials) out.add(Spec.TLV_SOCIALS to s.toByteArray(Charsets.UTF_8))
        pubkey?.let {
            if (it.size != 32) throw PayloadException("public key must be 32 bytes")
            out.add(Spec.TLV_PUBKEY to it)
        }
        if (includeSignature && hasSignature) {
            out.add(Spec.TLV_SIGNATURE to signature!!)
        }
        return out
    }

    /** Bytes covered by the Ed25519 signature (signature TLV excluded). */
    fun signedRegion(): ByteArray =
        byteArrayOf((version and 0xFF).toByte(), (flags and 0xFF).toByte()) +
            packTlvs(tlvs(includeSignature = false))

    fun serialize(): ByteArray {
        val body = packTlvs(tlvs(includeSignature = true))
        if (body.size + HEAD_SIZE + CRC_SIZE > MAX_PAYLOAD_BYTES) {
            throw PayloadException(
                "payload too large: ${body.size + HEAD_SIZE + CRC_SIZE} > ${MAX_PAYLOAD_BYTES} bytes",
            )
        }
        val out = ByteArray(HEAD_SIZE + body.size)
        Spec.MAGIC.copyInto(out, 0)
        out[4] = (version and 0xFF).toByte()
        out[5] = (flags and 0xFF).toByte()
        out[6] = ((body.size shr 8) and 0xFF).toByte()
        out[7] = (body.size and 0xFF).toByte()
        body.copyInto(out, HEAD_SIZE)
        val crc = CRC32()
        crc.update(out)
        val crcValue = crc.value.toInt()
        val full = out.copyOf(out.size + CRC_SIZE)
        full[out.size] = ((crcValue ushr 24) and 0xFF).toByte()
        full[out.size + 1] = ((crcValue ushr 16) and 0xFF).toByte()
        full[out.size + 2] = ((crcValue ushr 8) and 0xFF).toByte()
        full[out.size + 3] = (crcValue and 0xFF).toByte()
        raw = full
        return full
    }

    // ------------------------------------------------------------- decoding
    companion object {
        const val HEAD_SIZE = 8
        const val CRC_SIZE = 4
        const val MIN_PAYLOAD_BYTES = 16

        /** Largest payload that can ever be framed (mirrors payload.py). */
        const val MAX_PAYLOAD_BYTES = 400

        fun parse(rawIn: ByteArray): Payload {
            val raw = rawIn
            if (raw.size < HEAD_SIZE + CRC_SIZE) throw PayloadException("payload too short")
            if (!raw.copyOfRange(0, 4).contentEquals(Spec.MAGIC)) throw PayloadException("bad magic")
            val version = raw[4].toInt() and 0xFF
            val flags = raw[5].toInt() and 0xFF
            val tlvLen = ((raw[6].toInt() and 0xFF) shl 8) or (raw[7].toInt() and 0xFF)
            if (version != Spec.SPEC_VERSION) throw PayloadException("unsupported version $version")
            if (tlvLen > MAX_PAYLOAD_BYTES) throw PayloadException("tlv section exceeds limit")
            val total = HEAD_SIZE + tlvLen + CRC_SIZE
            if (raw.size < total) throw PayloadException("length mismatch")
            val body = raw.copyOfRange(HEAD_SIZE, HEAD_SIZE + tlvLen)
            val crcStored = readU32(raw, HEAD_SIZE + tlvLen)
            val crc = CRC32()
            crc.update(raw, 0, HEAD_SIZE + tlvLen)
            if (crc.value.toInt() != crcStored) throw PayloadException("crc mismatch")

            val tlvs = walkTlvs(body)

            var owner = ""; var website = ""; var email = ""; var message = ""; var identifier = ""
            val socials = ArrayList<String>()
            var signature: ByteArray? = null
            var pubkey: ByteArray? = null
            val seen = HashSet<Int>()
            for ((t, value) in tlvs) {
                when (t) {
                    Spec.TLV_SOCIALS -> socials.add(decodeUtf8(value, "socials"))
                    Spec.TLV_SIGNATURE -> {
                        if (value.size != 64) throw PayloadException("bad signature length")
                        signature = value
                    }
                    Spec.TLV_PUBKEY -> {
                        if (value.size != 32) throw PayloadException("bad public key length")
                        pubkey = value
                    }
                    else -> {
                        if (t in seen) continue // first occurrence wins for scalar fields
                        seen.add(t)
                        when (t) {
                            Spec.TLV_OWNER -> owner = decodeUtf8(value, "owner")
                            Spec.TLV_WEBSITE -> website = decodeUtf8(value, "website")
                            Spec.TLV_EMAIL -> email = decodeUtf8(value, "email")
                            Spec.TLV_MESSAGE -> message = decodeUtf8(value, "message")
                            Spec.TLV_IDENTIFIER -> identifier = decodeUtf8(value, "identifier")
                            // unknown TLV types are skipped (forward compatibility)
                        }
                    }
                }
            }
            return Payload(
                owner = owner,
                website = website,
                socials = socials,
                email = email,
                message = message,
                identifier = identifier,
                flags = flags,
                version = version,
                signature = signature,
                pubkey = pubkey,
                raw = raw.copyOfRange(0, total), // canonical: padding trimmed
            )
        }

        /**
         * Rebuild `(signedRegion, signature)` from raw payload bytes.
         *
         * Deliberately does **not** check the CRC: a tampered payload must
         * still be reported as "signature present but invalid" rather than as
         * an unparseable blob.
         */
        fun signedRegionAndSignature(rawIn: ByteArray): Pair<ByteArray, ByteArray?> {
            val raw = rawIn
            if (raw.size < HEAD_SIZE + CRC_SIZE) throw PayloadException("payload too short")
            if (!raw.copyOfRange(0, 4).contentEquals(Spec.MAGIC)) throw PayloadException("bad magic")
            val tlvLen = ((raw[6].toInt() and 0xFF) shl 8) or (raw[7].toInt() and 0xFF)
            if (tlvLen > MAX_PAYLOAD_BYTES) throw PayloadException("tlv section exceeds limit")
            if (raw.size < HEAD_SIZE + tlvLen + CRC_SIZE) throw PayloadException("length mismatch")
            val tlvs = walkTlvs(raw.copyOfRange(HEAD_SIZE, HEAD_SIZE + tlvLen))
            val sig = tlvs.firstOrNull { it.first == Spec.TLV_SIGNATURE }?.second
            val region = byteArrayOf(
                raw[4], raw[5],
            ) + packTlvs(tlvs.filter { it.first != Spec.TLV_SIGNATURE })
            return region to sig
        }

        /** Stable 8-hex-char short id for a raw Ed25519 public key. */
        fun keyIdFor(publicRaw: ByteArray): String {
            val md = java.security.MessageDigest.getInstance("SHA-256")
            val digest = md.digest(publicRaw)
            return digest.joinToString("") { "%02x".format(it) }.substring(0, 8)
        }

        /** Validate `payload` for embedding and return its encoded length. */
        fun validateForEmbedding(payload: Payload): Int {
            if (payload.owner.isEmpty()) throw PayloadException("owner is required")
            val raw = payload.serialize()
            if (raw.size < MIN_PAYLOAD_BYTES) throw PayloadException("payload too small")
            if (raw.size > MAX_PAYLOAD_BYTES) throw PayloadException("payload too large")
            parse(raw) // round-trip check
            return raw.size
        }

        internal fun packTlvs(tlvs: List<Pair<Int, ByteArray>>): ByteArray {
            val out = ArrayList<Byte>(tlvs.size * 3)
            for ((t, v) in tlvs) {
                if (v.size > 0xFFFF) throw PayloadException("TLV value too long")
                out.add((t and 0xFF).toByte())
                out.add(((v.size shr 8) and 0xFF).toByte())
                out.add((v.size and 0xFF).toByte())
                for (b in v) out.add(b)
            }
            return out.toByteArray()
        }

        private fun walkTlvs(body: ByteArray): List<Pair<Int, ByteArray>> {
            val tlvs = ArrayList<Pair<Int, ByteArray>>()
            var pos = 0
            val n = body.size
            while (pos < n) {
                if (pos + 3 > n) throw PayloadException("truncated TLV header")
                val t = body[pos].toInt() and 0xFF
                val ln = ((body[pos + 1].toInt() and 0xFF) shl 8) or (body[pos + 2].toInt() and 0xFF)
                pos += 3
                if (pos + ln > n) throw PayloadException("truncated TLV value")
                val value = body.copyOfRange(pos, pos + ln)
                pos += ln
                if (t == Spec.TLV_SIGNATURE && pos != n) {
                    throw PayloadException("signature TLV must be last")
                }
                tlvs.add(t to value)
            }
            return tlvs
        }

        private fun decodeUtf8(value: ByteArray, what: String): String {
            val decoder = Charsets.UTF_8.newDecoder()
            return try {
                decoder.decode(java.nio.ByteBuffer.wrap(value)).toString()
            } catch (e: java.nio.charset.CharacterCodingException) {
                throw PayloadException("invalid utf-8 in $what TLV")
            }
        }

        private fun readU32(b: ByteArray, off: Int): Int =
            ((b[off].toInt() and 0xFF) shl 24) or
                ((b[off + 1].toInt() and 0xFF) shl 16) or
                ((b[off + 2].toInt() and 0xFF) shl 8) or
                (b[off + 3].toInt() and 0xFF)
    }
}
