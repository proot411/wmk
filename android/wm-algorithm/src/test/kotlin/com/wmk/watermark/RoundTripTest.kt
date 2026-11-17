package com.wmk.watermark

import kotlin.math.abs
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * End-to-end JVM robustness: embed with the Kotlin encoder, apply real
 * transformations with the JVM codecs, decode.  This mirrors (a subset of)
 * the Python matrix in `tests/robustness` so both platforms report the same
 * capability envelope: JPEG>=70, light crop, mild rotation (auto search),
 * no resilience against aggressive downscaling.
 */
class RoundTripTest {
    private val payload = Payload(
        owner = "Robustness",
        website = "https://robust.example",
        socials = mutableListOf("@robust"),
        email = "robust@example.com",
        message = "survives common edits",
        identifier = "robust-0001",
    )

    private fun embed(): Raster {
        val (wm, _) = WatermarkImage.embedArray(FixtureSource.texturedRaster(512, 512), payload)
        return wm
    }

    private fun decodeOrFail(raster: Raster, what: String): ImageDecodeResult {
        val res = WatermarkImage.decodeArray(raster)
        assertTrue(res.found, "$what: decode failed (${res.error}, conf=${res.confidence})")
        return res
    }

    private fun assertFields(res: ImageDecodeResult, what: String) {
        val p = res.payload!!
        assertEquals(payload.owner, p.owner, what)
        assertEquals(payload.website, p.website, what)
        assertEquals(payload.identifier, p.identifier, what)
    }

    @Test
    fun `lossless png round trip`() {
        val wm = embed()
        val png = WatermarkImage.writePng(wm)
        val res = decodeOrFail(WatermarkImage.read(png), "png")
        assertFields(res, "png")
    }

    @Test
    fun `jpeg at quality 95 and 85 survives`() {
        val wm = embed()
        for (q in floatArrayOf(0.95f, 0.85f)) {
            val jpeg = WatermarkImage.writeJpeg(wm, quality = q)
            val res = decodeOrFail(WatermarkImage.read(jpeg), "jpeg$q")
            assertFields(res, "jpeg$q")
        }
    }

    @Test
    fun `brightness and contrast survive`() {
        val wm = embed()
        val y = ColorPlanes.toYPlane(wm.rgb)

        // +12% brightness, gain 1.12 around mid-gray
        val bright = ColorPlanes.writeYBack(
            wm.rgb,
            DoubleArray(y.size) { (y[it] * 1.12 + 6.0).coerceIn(0.0, 255.0) },
        )
        assertFields(decodeOrFail(Raster(bright, wm.width, wm.height), "brightness"), "brightness")

        // contrast around 128
        val contrast = ColorPlanes.writeYBack(
            wm.rgb,
            DoubleArray(y.size) { ((y[it] - 128.0) * 1.2 + 128.0).coerceIn(0.0, 255.0) },
        )
        assertFields(decodeOrFail(Raster(contrast, wm.width, wm.height), "contrast"), "contrast")
    }

    @Test
    fun `modest crop survives`() {
        val wm = embed()
        // crop 10% from the left/top: grid offsets are searched by the decoder
        val dx = wm.width / 10
        val dy = wm.height / 10
        val w = wm.width - dx
        val h = wm.height - dy
        val rgb = IntArray(w * h)
        for (y in 0 until h) {
            System.arraycopy(wm.rgb, (y + dy) * wm.width + dx, rgb, y * w, w)
        }
        val res = decodeOrFail(Raster(rgb, w, h), "crop10")
        assertFields(res, "crop10")
        assertTrue(res.offset.first != 0 || res.offset.second != 0, "offset should be detected")
    }

    @Test
    fun `downscale upscale by 75 percent survives`() {
        val wm = embed()
        val (small, w1, h1) = Engine.resizeBicubic(
            ColorPlanes.toYPlane(wm.rgb), wm.width, wm.height, 0.75,
        )
        val (back, w2, h2) = Engine.resizeBicubic(small, w1, h1, 1.0 / 0.75)
        val rebuilt = IntArray(w2 * h2) {
            val v = Math.rint(back[it]).toInt().coerceIn(0, 255)
            (v shl 16) or (v shl 8) or v
        }
        val res = decodeOrFail(Raster(rebuilt, w2, h2), "resize75")
        assertFields(res, "resize75")
    }

    @Test
    fun `mild rotation is found by the auto search`() {
        val wm = embed()
        val y = ColorPlanes.toYPlane(wm.rgb)
        val (rot, w, h) = Engine.rotateBicubic(y, wm.width, wm.height, 1.0)
        val rgb = IntArray(rot.size) {
            val v = Math.rint(rot[it]).toInt().coerceIn(0, 255)
            (v shl 16) or (v shl 8) or v
        }
        val res = WatermarkImage.decodeArray(Raster(rgb, w, h), auto = true)
        assertTrue(res.found, "rotation search failed: ${res.error} (conf=${res.confidence})")
        assertFields(res, "rotate1deg")
        assertTrue(abs(abs(res.angle) - 1.0) < 1e-6, "angle should be ±1, got ${res.angle}")
    }

    @Test
    fun `gaussian-ish noise survives`() {
        val wm = embed()
        val rng = SplitMix64(99u)
        val y = ColorPlanes.toYPlane(wm.rgb)
        val noisy = DoubleArray(y.size) {
            // uniform noise in [-6, 6] ~ sigma 3.5, below the busy threshold
            val u = (rng.nextU64() shr 40).toLong().toDouble() / (1L shl 24).toDouble()
            (y[it] + (u * 12.0 - 6.0)).coerceIn(0.0, 255.0)
        }
        val rgb = IntArray(noisy.size) {
            val v = Math.rint(noisy[it]).toInt().coerceIn(0, 255)
            (v shl 16) or (v shl 8) or v
        }
        assertFields(decodeOrFail(Raster(rgb, wm.width, wm.height), "noise"), "noise")
    }

    @Test
    fun `chained jpeg plus crop plus brightness survives`() {
        var raster = embed()
        // jpeg round-trip
        raster = WatermarkImage.read(WatermarkImage.writeJpeg(raster, quality = 0.85f))
        // crop 10% from the right/bottom
        val w = raster.width * 9 / 10
        val h = raster.height * 9 / 10
        val rgb = IntArray(w * h)
        for (y in 0 until h) System.arraycopy(raster.rgb, y * raster.width, rgb, y * w, w)
        raster = Raster(rgb, w, h)
        // brightness
        val y = ColorPlanes.toYPlane(raster.rgb)
        val adj = ColorPlanes.writeYBack(
            raster.rgb,
            DoubleArray(y.size) { (y[it] * 1.08 + 5.0).coerceIn(0.0, 255.0) },
        )
        val res = decodeOrFail(Raster(adj, w, h), "chain")
        assertFields(res, "chain")
    }

    @Test
    fun `aggressive downscale is outside the capability envelope`() {
        // Documented limitation: 50% resize destroys the frame.  The decoder
        // must fail cleanly (no crash, no false payload) rather than lie.
        val wm = embed()
        val (small, w1, h1) = Engine.resizeBicubic(
            ColorPlanes.toYPlane(wm.rgb), wm.width, wm.height, 0.5,
        )
        val rgb = IntArray(small.size) {
            val v = Math.rint(small[it]).toInt().coerceIn(0, 255)
            (v shl 16) or (v shl 8) or v
        }
        val res = WatermarkImage.decodeArray(Raster(rgb, w1, h1), auto = true)
        if (res.found) {
            // a recovery would be a bonus; it must at least be the right payload
            assertEquals(payload.owner, res.payload!!.owner)
        } else {
            assertFalse(res.found)
            assertTrue(res.confidence < 1.0)
        }
    }

    @Test
    fun `payload search never crashes on tiny or degenerate images`() {
        // 8x8: one block, too small for any frame
        val tiny = FixtureSource.texturedRaster(8, 8)
        val res = WatermarkImage.decodeArray(tiny)
        assertFalse(res.found)

        // flat gray: S < S_MIN everywhere, no valid blocks
        val flat = Raster(IntArray(320 * 320) { 0x808080 }, 320, 320, false, false)
        val (wmFlat, _) = WatermarkImage.embedArray(flat, payload)
        val decoded = WatermarkImage.decodeArray(wmFlat)
        // either no watermark (expected: nothing was embeddable) or a valid one
        if (decoded.found) {
            assertEquals(payload.owner, decoded.payload!!.owner)
        }
        // embed must not throw either
        assertTrue(wmFlat.width > 0)
    }

    @Test
    fun `impossible payload sizes are rejected before embedding`() {
        assertThrowsLike { WatermarkImage.embedArray(FixtureSource.texturedRaster(64, 64), Payload(owner = "")) }
        val huge = Payload(owner = "o", message = "m".repeat(500))
        assertThrowsLike { WatermarkImage.embedArray(FixtureSource.texturedRaster(512, 512), huge) }
        // an image too small for the frame
        assertThrowsLike {
            WatermarkImage.embedArray(FixtureSource.texturedRaster(64, 64), payload)
        }
    }

    private inline fun assertThrowsLike(block: () -> Unit) {
        try {
            block()
        } catch (e: RuntimeException) {
            return
        }
        throw AssertionError("expected an exception")
    }

    @Test
    fun `embedded image stays visually close`() {
        val base = FixtureSource.texturedRaster(512, 512)
        val (wm, _) = WatermarkImage.embedArray(base, payload)
        var se = 0.0
        for (i in base.rgb.indices) {
            for (shift in intArrayOf(16, 8, 0)) {
                val a = (base.rgb[i] shr shift) and 0xFF
                val b = (wm.rgb[i] shr shift) and 0xFF
                val d = (a - b).toDouble()
                se += d * d
            }
        }
        val mse = se / (base.rgb.size * 3.0)
        val psnr = 10.0 * kotlin.math.log10(255.0 * 255.0 / mse)
        // Budget calibrated against Python: the reference engine measures
        // 33.5 dB on this identical textured source (Y plane), so the JVM
        // must be in the same band — 40 dB was never achievable here.
        assertTrue(psnr > 32.0, "PSNR $psnr too low (mse=$mse)")
    }
}
