package com.wmk.studio.data

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import com.wmk.watermark.Raster
import java.io.ByteArrayOutputStream
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Bitmap ⇄ [Raster] bridge plus the two I/O policies the engine needs:
 *
 *  - images are capped at [MAX_MP] megapixels on load (decode time grows
 *    roughly linearly with pixels: ~5 s at 0.8 MP, ~17 s at 3 MP measured on
 *    a laptop JVM — a phone needs the cap to stay interactive);
 *  - output is always re-encoded by the app itself, never through the AWT
 *    helpers in `WatermarkImage` (those do not exist on Android).
 */
object ImageCodec {
    // Decode time grows ~linearly with pixels (measured: 4.7 s @ 0.8 MP,
    // 17 s @ 3 MP on a laptop JVM). 6 MP keeps phone runs in the tens of
    // seconds while still accepting a useful fraction of gallery photos;
    // anything larger is downscaled on load and the readout says so.
    const val MAX_MP = 6.0
    const val MAX_PIXELS = (MAX_MP * 1_000_000).toLong()

    /** True when [w]×[h] would exceed the working cap. */
    fun overCap(w: Int, h: Int): Boolean = w.toLong() * h > MAX_PIXELS

    /** Smallest power-of-two sample that lands the image under the cap. */
    private fun sampleFor(width: Int, height: Int): Int {
        var sample = 1
        var w = width.toLong()
        var h = height.toLong()
        while (w * h > MAX_PIXELS && w > 1 && h > 1) {
            sample *= 2
            w = (width / sample).toLong()
            h = (height / sample).toLong()
        }
        return sample
    }

    /**
     * Decode [uri] to a bitmap, honouring EXIF orientation and downscaling
     * to the working cap. Returns null for unreadable/oversized input.
     */
    fun load(context: Context, uri: Uri): Bitmap? {
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        val probe = resolver.openInputStream(uri)
        if (probe == null) {
            android.util.Log.e("WMK", "openInputStream returned null: $uri")
            return null
        }
        probe.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            android.util.Log.e("WMK", "bounds decode failed (${bounds.outWidth}x${bounds.outHeight}): $uri")
            return null
        }

        val opts = BitmapFactory.Options().apply { inSampleSize = sampleFor(bounds.outWidth, bounds.outHeight) }
        val raw = resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
        if (raw == null) {
            android.util.Log.e("WMK", "decode failed for ${bounds.outWidth}x${bounds.outHeight}: $uri")
            return null
        }
        return applyOrientation(raw, uri, resolver)
    }

    /** Decode from a file path (camera captures). */
    fun loadFile(path: String): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null
        val raw = BitmapFactory.decodeFile(
            path,
            BitmapFactory.Options().apply { inSampleSize = sampleFor(bounds.outWidth, bounds.outHeight) },
        ) ?: return null
        val orientation = try {
            ExifInterface(path).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL,
            )
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return orient(raw, orientation)
    }

    private fun applyOrientation(raw: Bitmap, uri: Uri, resolver: android.content.ContentResolver): Bitmap {
        val orientation = try {
            resolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL,
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return orient(raw, orientation)
    }

    private fun orient(bmp: Bitmap, orientation: Int): Bitmap {
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            else -> return bmp
        }
        return try {
            Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true).also {
                if (it != bmp) bmp.recycle()
            }
        } catch (_: OutOfMemoryError) {
            bmp
        }
    }

    /** Bitmap → engine raster (alpha dropped, engine works on opaque RGB). */
    fun toRaster(bmp: Bitmap): Raster {
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val rgb = IntArray(px.size) { px[it] and 0x00FFFFFF }
        return Raster(rgb, w, h, hasAlpha = false, grayscale = false)
    }

    /** Engine raster → opaque bitmap. */
    fun toBitmap(raster: Raster): Bitmap {
        val bmp = Bitmap.createBitmap(raster.width, raster.height, Bitmap.Config.ARGB_8888)
        val px = IntArray(raster.rgb.size) { 0xFF000000.toInt() or raster.rgb[it] }
        bmp.setPixels(px, 0, raster.width, 0, 0, raster.width, raster.height)
        return bmp
    }

    /** Scale down so the pixel count fits [MAX_PIXELS]; identity if already under. */
    fun fit(bmp: Bitmap): Bitmap {
        val pixels = bmp.width.toLong() * bmp.height
        if (pixels <= MAX_PIXELS) return bmp
        val factor = sqrt(MAX_PIXELS.toDouble() / pixels)
        val w = max(1, (bmp.width * factor).toInt())
        val h = max(1, (bmp.height * factor).toInt())
        return Bitmap.createScaledBitmap(bmp, w, h, true).also {
            if (it != bmp) bmp.recycle()
        }
    }

    /** PNG bytes (lossless — the stamping default). */
    fun png(bmp: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
        return out.toByteArray()
    }

    /** JPEG bytes at [quality] 0..100. */
    fun jpeg(bmp: Bitmap, quality: Int = 95): ByteArray {
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.JPEG, quality, out)
        return out.toByteArray()
    }

    /** Insert into `Pictures/WMK` via MediaStore; returns the new uri. */
    fun saveToGallery(context: Context, bytes: ByteArray, mime: String, name: String): Uri? {
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, mime)
            put(
                MediaStore.Images.Media.RELATIVE_PATH,
                Environment.DIRECTORY_PICTURES + "/WMK",
            )
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = context.contentResolver.insert(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            values,
        ) ?: return null
        context.contentResolver.openOutputStream(uri)?.use { it.write(bytes) } ?: return null
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        context.contentResolver.update(uri, values, null, null)
        return uri
    }

    /** PSNR in dB between two same-size bitmaps (99.0 means identical). */
    fun psnr(a: Bitmap, b: Bitmap): Double {
        if (a.width != b.width || a.height != b.height) return 0.0
        val w = a.width
        val h = a.height
        val pa = IntArray(w * h)
        val pb = IntArray(w * h)
        a.getPixels(pa, 0, w, 0, 0, w, h)
        b.getPixels(pb, 0, w, 0, 0, w, h)
        var sum = 0.0
        for (i in pa.indices) {
            val p = pa[i]
            val q = pb[i]
            val dr = ((p shr 16) and 0xFF) - ((q shr 16) and 0xFF)
            val dg = ((p shr 8) and 0xFF) - ((q shr 8) and 0xFF)
            val db = (p and 0xFF) - (q and 0xFF)
            sum += dr * dr + dg * dg + db * db
        }
        val mse = sum / (pa.size * 3.0)
        if (mse <= 1e-12) return 99.0
        return 10.0 * log10(255.0 * 255.0 / mse)
    }

    /** Downscale a bitmap for quick thumbnails (never mutates the input). */
    fun thumb(bmp: Bitmap, maxEdge: Int): Bitmap {
        val longest = max(bmp.width, bmp.height)
        if (longest <= maxEdge) return bmp
        val scale = maxEdge.toFloat() / longest
        return Bitmap.createScaledBitmap(
            bmp,
            max(1, (bmp.width * scale).toInt()),
            max(1, (bmp.height * scale).toInt()),
            true,
        )
    }

    /** Copy into an opaque ARGB bitmap so previews never show stale alpha. */
    fun opaqueCopy(bmp: Bitmap): Bitmap {
        val out = Bitmap.createBitmap(bmp.width, bmp.height, Bitmap.Config.ARGB_8888)
        Canvas(out).drawBitmap(bmp, 0f, 0f, null)
        return out
    }

    /** Largest edge in pixels, for readouts. */
    fun describe(bmp: Bitmap): String {
        val mp = bmp.width.toDouble() * bmp.height / 1_000_000.0
        val capped = if (overCap(bmp.width, bmp.height)) " · capped" else ""
        return "${bmp.width}×${bmp.height} · %.1f MP%s".format(mp, capped)
    }

    /** A flat placeholder surface while a photo loads. */
    fun placeholder(w: Int = 4, h: Int = 4): Bitmap =
        Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.DKGRAY)
        }
}
