package com.wmk.watermark

import kotlin.math.cos
import kotlin.math.sin

/**
 * Deterministic synthetic image with real mid-frequency texture.
 *
 * The embedder skips blocks whose low-band AC energy `S` is below `S_MIN`
 * (45) and blocks whose high-band energy exceeds `T_BUSY_ENC` (120), so a
 * flat or purely noisy image carries no frame at all.  This generator builds
 * 14-24 px periodic components — the band that populates `S` — which is the
 * same recipe as the Python smoke image (`scripts/smoke.py`).
 */
object FixtureSource {
    fun texturedRaster(w: Int, h: Int, seed: Int = 7): Raster {
        val rgb = IntArray(w * h)
        val rng = SplitMix64(seed.toULong())
        for (y in 0 until h) {
            for (x in 0 until w) {
                val xx = x.toDouble()
                val yy = y.toDouble()
                var r = 128.0 + 50.0 * sin(xx / 9.0) * cos(yy / 11.0)
                var g = 126.0 + 48.0 * sin(xx / 10.5 + yy / 12.5)
                var b = 130.0 + 46.0 * cos(xx / 12.0 - yy / 9.5)
                // mid-scale texture (14-24 px periods): the S energy source
                r += 34.0 * sin(2 * Math.PI * xx / 18.0) * cos(2 * Math.PI * yy / 23.0)
                g += 30.0 * sin(2 * Math.PI * (xx + yy) / 15.0)
                b += 26.0 * cos(2 * Math.PI * xx / 14.0 - 2 * Math.PI * yy / 20.0)
                // mild grain, below the busy threshold
                val n = ((rng.nextU64() shr 40).toLong() % 17 - 8).toDouble()
                r += n; g += n; b += n
                val ri = r.toInt().coerceIn(0, 255)
                val gi = g.toInt().coerceIn(0, 255)
                val bi = b.toInt().coerceIn(0, 255)
                rgb[y * w + x] = (ri shl 16) or (gi shl 8) or bi
            }
        }
        return Raster(rgb, w, h, hasAlpha = false, grayscale = false)
    }
}
