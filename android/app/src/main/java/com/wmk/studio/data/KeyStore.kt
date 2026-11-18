package com.wmk.studio.data

import android.content.Context
import android.content.SharedPreferences
import androidx.core.content.edit
import com.wmk.watermark.Crypto
import com.wmk.watermark.KeyPairMaterial
import com.wmk.watermark.Payload
import java.io.File

/**
 * Device-local Ed25519 key custody.
 *
 * The private key is a PKCS#8 PEM written to the app's private files dir
 * (no backup, no export unless the user explicitly asks). Only the raw
 * public key and its 8-hex key id are kept in preferences for fast reads.
 * Nothing here is ever written into a watermark — the engine only sees
 * [KeyPairMaterial] at signing time.
 */
class KeyStore(context: Context) {
    private val appContext = context.applicationContext
    private val prefs: SharedPreferences =
        appContext.getSharedPreferences("wmk.keys", Context.MODE_PRIVATE)
    private val pemFile = File(appContext.filesDir, "signing_key.pkcs8.pem")

    val hasKey: Boolean get() = pemFile.exists() && prefs.contains(KEY_PUB)

    val keyId: String? get() = prefs.getString(KEY_ID, null)

    val createdAt: Long get() = prefs.getLong(KEY_CREATED, 0L)

    /** Raw 32-byte public key, or null when no key exists. */
    fun publicKeyRaw(): ByteArray? {
        val hex = prefs.getString(KEY_PUB, null) ?: return null
        return try {
            hexToBytes(hex)
        } catch (_: Exception) {
            null
        }
    }

    fun load(): KeyPairMaterial? {
        if (!hasKey) return null
        val pub = publicKeyRaw() ?: return null
        val pem = try {
            pemFile.readBytes()
        } catch (_: Exception) {
            return null
        }
        return KeyPairMaterial(pem, pub)
    }

    /** Generate a fresh key pair, replacing any existing one. */
    fun generate(): KeyPairMaterial {
        val material = Crypto.generateKeyPair()
        persist(material)
        return material
    }

    /**
     * Import a PKCS#8 PEM pasted by the user. The public half is derived
     * offline from the private key — no network, no lookup.
     */
    fun importPem(pemText: String): KeyPairMaterial {
        val normalized = pemText.trim().replace("\r\n", "\n")
        val priv = Crypto.parsePkcs8Pem(normalized.toByteArray(Charsets.US_ASCII))
        val pub = Crypto.publicRawFromPkcs8(priv)
        val pem = if (normalized.startsWith("-----BEGIN")) {
            normalized
        } else {
            buildString {
                append("-----BEGIN PRIVATE KEY-----\n")
                normalized.lineSequence()
                    .filter { it.isNotBlank() && !it.startsWith("-----") }
                    .forEach { line ->
                        line.chunked(64).forEach { append(it).append('\n') }
                    }
                append("-----END PRIVATE KEY-----\n")
            }
        }
        val material = KeyPairMaterial(pem.toByteArray(Charsets.US_ASCII), pub)
        persist(material)
        return material
    }

    fun exportPrivatePem(): String? =
        if (pemFile.exists()) pemFile.readText() else null

    fun exportPublicHex(): String? =
        publicKeyRaw()?.joinToString("") { "%02x".format(it) }

    fun delete() {
        pemFile.delete()
        prefs.edit { clear() }
    }

    private fun persist(material: KeyPairMaterial) {
        pemFile.writeBytes(material.privatePem)
        // Owner-only: the private key never leaves app-private storage
        // unless the user explicitly exports it from the Keys screen.
        pemFile.setReadable(false, false)
        pemFile.setReadable(true, true)
        prefs.edit {
            putString(KEY_PUB, material.publicRaw.joinToString("") { "%02x".format(it) })
            putString(KEY_ID, Payload.keyIdFor(material.publicRaw))
            putLong(KEY_CREATED, System.currentTimeMillis())
        }
    }

    private fun hexToBytes(hex: String): ByteArray {
        require(hex.length % 2 == 0) { "odd hex length" }
        return ByteArray(hex.length / 2) {
            hex.substring(it * 2, it * 2 + 2).toInt(16).toByte()
        }
    }

    companion object {
        private const val KEY_PUB = "pub_raw_hex"
        private const val KEY_ID = "key_id"
        private const val KEY_CREATED = "created_at"
    }
}
