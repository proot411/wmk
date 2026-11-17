package com.wmk.watermark

import java.security.MessageDigest
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Cross-format image interop: a PNG produced by the Python/OpenCV encoder
 * must decode on the JVM, and its luma plane must hash identically — that
 * hash is what proves both sides read pixels the same way.
 */
class ImageInteropTest {
    private val fx = Fixtures.json("image.json")

    private fun loadWatermark(): Raster {
        val bytes = Fixtures.file(fx.get("file").asString).readBytes()
        return WatermarkImage.read(bytes)
    }

    @Test
    fun `luma plane of the python png hashes identically on the jvm`() {
        val raster = loadWatermark()
        val y = ColorPlanes.toYPlane(raster.rgb)
        val bytes = ByteArray(y.size) { Math.rint(y[it]).toInt().coerceIn(0, 255).toByte() }
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        val hex = digest.joinToString("") { "%02x".format(it) }
        assertEquals(fx.get("y_sha256").asString, hex, "cv2 luma plane must match byte-exactly")
        assertTrue(raster.width > 0 && raster.height > 0)
    }

    @Test
    fun `python encoded png decodes to the fixture payload`() {
        val raster = loadWatermark()
        val res = WatermarkImage.decodeArray(raster)
        assertTrue(res.found, "decode failed: ${res.error} (conf=${res.confidence})")
        assertNotNull(res.payload)
        assertEquals(fx.get("payload_hex").asString, res.payloadBytes!!.toHex())

        val src = fx.getAsJsonObject("source_fields")
        val p = res.payload!!
        assertEquals(src.get("owner").asString, p.owner)
        assertEquals(src.get("website").asString, p.website)
        assertEquals(src.get("email").asString, p.email)
        assertEquals(src.get("message").asString, p.message)
        assertEquals(src.get("identifier").asString, p.identifier)

        assertEquals(fx.get("b").asInt, res.engine["b"], "frame b")
        assertEquals(fx.get("L").asInt, Spec.frameLength(fx.get("b").asInt))
        assertTrue(res.confidence > 0.9, "expected strong sync, got ${res.confidence}")
        assertFalse(p.hasSignature, "fixture payload is unsigned")
        assertNullSafe(res.verify)
    }

    private fun assertNullSafe(v: Any?) {
        // unsigned payload: verification must report "no signature", not an error
        if (v == null) return
        val verify = v as VerifyResult
        assertFalse(verify.valid)
        assertFalse(verify.hasSignature)
    }

    @Test
    fun `jvm embed then jvm decode round-trips the full field set`() {
        val base = FixtureSource.texturedRaster(320, 320)
        val p = Payload(
            owner = "Round Tripper",
            website = "https://round.example",
            socials = mutableListOf("@round", "https://social.example/round"),
            email = "round@example.com",
            message = "kotlin embed + kotlin decode",
            identifier = "round-0042",
        )
        val (wm, frm) = WatermarkImage.embedArray(base, p)
        assertTrue(frm.L <= wm.width / 8 * (wm.height / 8) * Spec.BITS_PER_BLOCK)

        val png = WatermarkImage.writePng(wm)
        assertEquals(".png", WatermarkImage.sniffExt(png))
        val decoded = WatermarkImage.decodeBytes(png)
        assertTrue(decoded.found, "decode failed: ${decoded.error}")

        val out = decoded.payload!!
        assertEquals(p.owner, out.owner)
        assertEquals(p.website, out.website)
        assertEquals(p.socials, out.socials)
        assertEquals(p.email, out.email)
        assertEquals(p.message, out.message)
        assertEquals(p.identifier, out.identifier)
        assertEquals(p.serialize().toHex(), decoded.payloadBytes!!.toHex())
    }

    @Test
    fun `jvm embed survives jvm jpeg encoding at quality 95`() {
        val base = FixtureSource.texturedRaster(320, 320)
        val p = Payload(owner = "JPEG Rider", website = "https://jpeg.example")
        val (wm, _) = WatermarkImage.embedArray(base, p)
        val jpeg = WatermarkImage.writeJpeg(wm, quality = 0.95f)
        assertEquals(".jpg", WatermarkImage.sniffExt(jpeg))

        val decoded = WatermarkImage.decodeBytes(jpeg)
        assertTrue(decoded.found, "jpeg95 decode failed: ${decoded.error}")
        assertEquals("JPEG Rider", decoded.payload!!.owner)
    }

    @Test
    fun `corrupt and unsupported image bytes fail cleanly`() {
        assertThrows(ImageException::class.java) { WatermarkImage.read(ByteArray(4)) }
        assertThrows(ImageException::class.java) {
            WatermarkImage.read(ByteArray(64) { 0x7F })
        }
        assertThrows(ImageException::class.java) {
            val png = WatermarkImage.writePng(FixtureSource.texturedRaster(64, 64))
            val broken = png.copyOf()
            // scramble the IDAT payload area
            for (i in 40 until minOf(broken.size, 400)) broken[i] = (broken[i].toInt() xor 0xFF).toByte()
            WatermarkImage.read(broken)
        }
    }

    @Test
    fun `plain image without a watermark reports not found`() {
        val plain = FixtureSource.texturedRaster(320, 320)
        val res = WatermarkImage.decodeArray(plain)
        assertFalse(res.found, "false positive on unwatermarked content")
    }
}
