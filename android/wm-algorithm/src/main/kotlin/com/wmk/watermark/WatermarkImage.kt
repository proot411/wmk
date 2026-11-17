package com.wmk.watermark

import java.awt.image.BufferedImage
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import javax.imageio.ImageIO
import javax.imageio.ImageWriteParam

/** Result of decoding a watermark from an image. */
data class ImageDecodeResult(
    val found: Boolean,
    val confidence: Double = 0.0,
    val payload: Payload? = null,
    val payloadBytes: ByteArray? = null,
    val verify: VerifyResult? = null,
    val rsCorrections: Int = 0,
    val meanSoft: Double = 0.0,
    val scale: Double = 1.0,
    val angle: Double = 0.0,
    val offset: Pair<Int, Int> = 0 to 0,
    val error: String? = null,
    val engine: Map<String, Any> = emptyMap(),
) {
    override fun equals(other: Any?): Boolean =
        other is ImageDecodeResult && found == other.found &&
            payloadBytes.contentEquals(other.payloadBytes)

    override fun hashCode(): Int = (if (found) 1 else 0) * 31 + (payloadBytes?.contentHashCode() ?: 0)
}

class ImageException(message: String) : RuntimeException(message)

/** A decoded raster: packed 0xRRGGBB(A) pixels + metadata. */
data class Raster(
    val rgb: IntArray,
    val width: Int,
    val height: Int,
    val hasAlpha: Boolean = false,
    /** True for single-channel (grayscale) sources — luma is the pixel. */
    val grayscale: Boolean = false,
) {
    override fun equals(other: Any?): Boolean =
        other is Raster && width == other.width && height == other.height &&
            rgb.contentEquals(other.rgb)

    override fun hashCode(): Int = rgb.contentHashCode()
}

/**
 * Image watermarking API: embed/decode payloads in PNG/JPEG/BMP images.
 *
 * Port of `core/watermark_core/image.py` for the formats the JVM supports
 * natively (PNG, JPEG, BMP; WebP is handled by the Android `Bitmap` API).
 * Decoding is fully offline: extraction, then optional Ed25519 verification.
 */
object WatermarkImage {
    private const val JPEG_QUALITY = 0.95f // mirrors cv2 quality 95

    // ------------------------------------------------------------------ I/O
    /** Decode encoded image bytes (PNG/JPEG/BMP/GIF) into packed pixels. */
    fun read(data: ByteArray): Raster {
        if (data.size < 8) throw ImageException("file too small")
        val img = try {
            ImageIO.read(ByteArrayInputStream(data)) ?: throw ImageException("could not decode image (unsupported or corrupt)")
        } catch (e: javax.imageio.IIOException) {
            throw ImageException("could not decode image (unsupported or corrupt)")
        }
        return fromBuffered(img)
    }

    fun fromBuffered(img: BufferedImage): Raster {
        val w = img.width
        val h = img.height
        val rgb = IntArray(w * h)
        when (img.type) {
            BufferedImage.TYPE_BYTE_GRAY -> {
                // single channel: the gray value IS the luma
                val data = (img.raster.dataBuffer as java.awt.image.DataBufferByte).data
                val stride = img.raster.sampleModel.width
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        val v = data[y * stride + x].toInt() and 0xFF
                        rgb[y * w + x] = (v shl 16) or (v shl 8) or v
                    }
                }
                return Raster(rgb, w, h, hasAlpha = false, grayscale = true)
            }
            else -> {
                img.getRGB(0, 0, w, h, rgb, 0, w)
                val hasAlpha = img.colorModel.hasAlpha()
                return Raster(rgb, w, h, hasAlpha = hasAlpha, grayscale = false)
            }
        }
    }

    /** Encode pixels as PNG (lossless). */
    fun writePng(raster: Raster): ByteArray = write(raster, "png", null)

    /** Encode pixels as JPEG at [quality] (0..1). */
    fun writeJpeg(raster: Raster, quality: Float = JPEG_QUALITY): ByteArray = write(raster, "jpg", quality)

    private fun write(raster: Raster, format: String, quality: Float?): ByteArray {
        val type = if (raster.hasAlpha) BufferedImage.TYPE_INT_ARGB else BufferedImage.TYPE_INT_RGB
        val img = BufferedImage(raster.width, raster.height, type)
        img.setRGB(0, 0, raster.width, raster.height, raster.rgb, 0, raster.width)
        val out = ByteArrayOutputStream()
        val writer = ImageIO.getImageWritersByFormatName(format).next()
        try {
            val params = writer.defaultWriteParam
            if (quality != null && params.canWriteCompressed()) {
                params.compressionMode = ImageWriteParam.MODE_EXPLICIT
                params.compressionQuality = quality
            }
            val ios = ImageIO.createImageOutputStream(out)
            writer.output = ios
            writer.write(null, javax.imageio.IIOImage(img, null, null), params)
            ios.close()
        } finally {
            writer.dispose()
        }
        return out.toByteArray()
    }

    // ---------------------------------------------------------------- embed
    /**
     * Embed [payload] into packed RGB pixels. Returns (new pixels, frame).
     *
     * The luma plane is modified with dithered QIM; the integer luma of the
     * output equals the embedded plane exactly ([ColorPlanes.writeYBack]).
     */
    fun embedArray(raster: Raster, payload: Payload): Pair<Raster, Frame> {
        val data = payload.serialize()
        val frm = FrameBuilder.buildFrame(data)
        val y = if (raster.grayscale) {
            DoubleArray(raster.rgb.size) { (raster.rgb[it] and 0xFF).toDouble() }
        } else {
            ColorPlanes.toYPlane(raster.rgb)
        }
        val y2 = Engine.embedY(y, raster.width, raster.height, frm)
        val outRgb = if (raster.grayscale) {
            IntArray(raster.rgb.size) {
                val v = Math.rint(y2[it]).toInt().coerceIn(0, 255)
                (v shl 16) or (v shl 8) or v
            }
        } else {
            ColorPlanes.writeYBack(raster.rgb, y2)
        }
        return Raster(outRgb, raster.width, raster.height, raster.hasAlpha, raster.grayscale) to frm
    }

    /**
     * Embed into encoded image bytes; returns (encoded bytes, extension).
     * Output keeps the input format (JPEG out for JPEG in, PNG otherwise).
     */
    fun embedBytes(imgBytes: ByteArray, payload: Payload): Pair<ByteArray, String> {
        val raster = read(imgBytes)
        val (out, _) = embedArray(raster, payload)
        val ext = sniffExt(imgBytes)
        return when (ext) {
            ".jpg", ".jpeg" -> writeJpeg(out, JPEG_QUALITY) to ext
            else -> writePng(out) to ".png"
        }
    }

    // --------------------------------------------------------------- decode
    /**
     * Decode a watermark from pixels.
     *
     * @param providedPubkey optional pinned public key for offline
     *   verification (reports `keyIdMatch` against the embedded one).
     * @param auto widen the search with scale/rotation hypotheses when the
     *   plain pass finds nothing (mirrors Python `auto=True`).
     */
    fun decodeArray(
        raster: Raster,
        providedPubkey: ByteArray? = null,
        auto: Boolean = false,
    ): ImageDecodeResult {
        val y = if (raster.grayscale) {
            DoubleArray(raster.rgb.size) { (raster.rgb[it] and 0xFF).toDouble() }
        } else {
            ColorPlanes.toYPlane(raster.rgb)
        }
        var res = Engine.decodeY(y, raster.width, raster.height)
        if (!res.found && auto) {
            res = Engine.decodeY(
                y,
                raster.width,
                raster.height,
                scales = doubleArrayOf(1.0, 4.0 / 3.0, 1.5, 2.0),
                angles = doubleArrayOf(0.0, 1.0, -1.0, 2.0, -2.0),
            )
        }
        val out = ImageDecodeResult(
            found = res.found,
            confidence = res.confidence,
            rsCorrections = res.rsCorrections,
            meanSoft = res.meanSoft,
            scale = res.scale,
            angle = res.angle,
            offset = res.offset,
            error = res.error,
            engine = mapOf("b" to res.b, "shift" to res.shift, "attempts" to res.attempts),
        )
        if (res.found && res.payloadBytes != null) {
            val parsed = try {
                Payload.parse(res.payloadBytes)
            } catch (e: PayloadException) {
                return out.copy(
                    payloadBytes = res.payloadBytes,
                    found = false,
                    error = "payload parse failed: ${e.message}",
                )
            }
            return out.copy(
                payloadBytes = res.payloadBytes,
                payload = parsed,
                verify = Crypto.verifyPayloadBytes(res.payloadBytes, providedPubkey),
            )
        }
        return out
    }

    fun decodeBytes(imgBytes: ByteArray, providedPubkey: ByteArray? = null, auto: Boolean = false): ImageDecodeResult =
        decodeArray(read(imgBytes), providedPubkey, auto)

    // ---------------------------------------------------------------- misc
    fun sniffExt(data: ByteArray): String = when {
        data.size >= 3 && data[0] == 0xFF.toByte() && data[1] == 0xD8.toByte() && data[2] == 0xFF.toByte() -> ".jpg"
        data.size >= 8 && data.copyOfRange(0, 8).contentEquals(byteArrayOf(0x89.toByte(), 'P'.code.toByte(), 'N'.code.toByte(), 'G'.code.toByte(), 0x0D, 0x0A, 0x1A, 0x0A)) -> ".png"
        data.size >= 4 && data.copyOfRange(0, 4).contentEquals("RIFF".toByteArray()) -> ".webp"
        data.size >= 2 && data[0] == 'B'.code.toByte() && data[1] == 'M'.code.toByte() -> ".bmp"
        else -> ".png"
    }
}
