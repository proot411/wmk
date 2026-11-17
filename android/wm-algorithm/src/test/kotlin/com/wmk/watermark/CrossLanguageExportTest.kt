package com.wmk.watermark

import com.google.gson.JsonObject
import java.io.File
import java.security.MessageDigest
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Exports a JVM-encoded, JVM-signed watermark for the Python verifier.
 *
 * The produced artifacts (`tests/fixtures/interop/out/kotlin_embedded.png`
 * + `.json`) are consumed by `tests/interoperability/test_kotlin_python.py`,
 * which proves the Android encoder speaks the same wire format as the
 * server: Python extracts the payload and verifies the Ed25519 signature
 * offline.  Run `scripts/interop.sh` for the full cross-language check.
 */
class CrossLanguageExportTest {
    @Test
    fun `export a signed kotlin embedded png for the python verifier`() {
        val base = FixtureSource.texturedRaster(512, 512)
        val kp = Crypto.generateKeyPair()
        val p = Payload(
            owner = "Kotlin Exporter",
            website = "https://kotlin.example",
            socials = mutableListOf("@kotlin", "https://social.example/kotlin"),
            email = "kotlin@example.com",
            message = "signed on the jvm, verified by python",
            identifier = "kotlin-0001",
        )
        val signed = Crypto.signPayload(p, kp)
        val (wm, frm) = WatermarkImage.embedArray(base, signed)
        val png = WatermarkImage.writePng(wm)

        // the jvm must decode its own artifact before we hand it to python
        val back = WatermarkImage.decodeBytes(png, providedPubkey = kp.publicRaw)
        assertTrue(back.found, "jvm self-decode failed: ${back.error}")
        assertArrayEquals(signed.serialize(), back.payloadBytes)
        assertEquals(true, back.verify?.signatureValid, "jvm self-verify")

        val outDir = File(Fixtures.dir, "out")
        assertTrue(outDir.isDirectory || outDir.mkdirs(), "cannot create $outDir")
        File(outDir, "kotlin_embedded.png").writeBytes(png)

        val meta = JsonObject()
        meta.addProperty("generator", "wm-algorithm (kotlin/jvm)")
        meta.addProperty("width", wm.width)
        meta.addProperty("height", wm.height)
        meta.addProperty("b", frm.b)
        meta.addProperty("nsym", frm.nsym)
        meta.addProperty("nchunks", frm.nchunks)
        meta.addProperty("L", frm.L)
        meta.addProperty("payload_hex", signed.serialize().toHex())
        meta.addProperty("pubkey_hex", kp.publicRaw.toHex())
        meta.addProperty("key_id", kp.keyId)
        meta.addProperty("owner", signed.owner)
        meta.addProperty("website", signed.website)
        meta.addProperty("email", signed.email)
        meta.addProperty("message", signed.message)
        meta.addProperty("identifier", signed.identifier)
        val socials = com.google.gson.JsonArray()
        signed.socials.forEach { socials.add(it) }
        meta.add("socials", socials)
        meta.addProperty(
            "png_sha256",
            MessageDigest.getInstance("SHA-256").digest(png).joinToString("") { "%02x".format(it) },
        )
        File(outDir, "kotlin_embedded.json").writeText(meta.toString())
    }
}
