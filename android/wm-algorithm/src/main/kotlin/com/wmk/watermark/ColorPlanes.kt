package com.wmk.watermark

/**
 * Luma plane helpers.
 *
 * [lumaY] is the exact integer form of OpenCV's `COLOR_BGR2YCrCb` channel 0
 * (verified byte-identical on random pixels), so a Kotlin-produced image is
 * read back by the Python/OpenCV decoder — and vice versa — through the same
 * arithmetic.
 */
object ColorPlanes {
    /** `Y = (R*4899 + G*9617 + B*1868 + 8192) >> 14` — matches cv2 exactly. */
    fun lumaY(r: Int, g: Int, b: Int): Int = (r * 4899 + g * 9617 + b * 1868 + 8192) shr 14

    /** Extract the luma plane of packed 0xRRGGBB pixels. */
    fun toYPlane(rgb: IntArray): DoubleArray {
        val out = DoubleArray(rgb.size)
        for (i in rgb.indices) {
            val p = rgb[i]
            out[i] = lumaY((p shr 16) and 0xFF, (p shr 8) and 0xFF, p and 0xFF).toDouble()
        }
        return out
    }

    /**
     * Write a modified luma plane back into packed RGB pixels, preserving
     * the original chroma as closely as possible.
     *
     * Guarantees `lumaY(newPixel) == round(newY[i])` exactly, so the Python
     * decoder recovers the same plane byte-for-byte from the saved file.
     */
    fun writeYBack(originalRgb: IntArray, newY: DoubleArray): IntArray {
        val out = IntArray(originalRgb.size)
        for (i in originalRgb.indices) {
            val p = originalRgb[i]
            val r0 = (p shr 16) and 0xFF
            val g0 = (p shr 8) and 0xFF
            val b0 = p and 0xFF
            val target = Math.rint(newY[i]).toInt().coerceIn(0, 255)
            val alpha = p and -0x1000000
            val (r, g, b) = composePixel(r0, g0, b0, target)
            out[i] = alpha or (r shl 16) or (g shl 8) or b
        }
        return out
    }

    /** Compose an RGB pixel with exact integer luma [y] and original chroma. */
    internal fun composePixel(r0: Int, g0: Int, b0: Int, y: Int): Triple<Int, Int, Int> {
        // chroma of the original pixel (BT.601 float YCrCb)
        val yf = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
        val cb = 128.0 + 0.564 * (b0 - yf)
        val cr = 128.0 + 0.713 * (r0 - yf)
        // float inverse with the target luma
        val rF = y + 1.402 * (cr - 128.0)
        val bF = y + 1.772 * (cb - 128.0)
        val gF = (y - 0.299 * rF - 0.114 * bF) / 0.587
        val rGuess = Math.rint(rF).toInt().coerceIn(0, 255)
        val gGuess = Math.rint(gF).toInt().coerceIn(0, 255)
        val bGuess = Math.rint(bF).toInt().coerceIn(0, 255)

        // Pick (r, g, b) near the chroma inverse whose *integer* luma is y:
        //   16384*y - 8192 - 9617*g - 1868*b <= 4899*r < ... + 16384
        fun tryG(g: Int): Triple<Int, Int, Int>? {
            if (g !in 0..255) return null
            val a = 16384L * y - 8192L - 9617L * g - 1868L * bGuess
            val rLo = kotlin.math.ceil(a / 4899.0).toLong()
            val rHi = kotlin.math.floor((a + 16383L) / 4899.0).toLong()
            val lo = maxOf(rLo, 0L)
            val hi = minOf(rHi, 255L)
            if (lo > hi) return null
            val r = rGuess.coerceIn(lo.toInt(), hi.toInt())
            return Triple(r, g, bGuess)
        }

        // phase 1: sweep G around the chroma inverse (usually step 0 hits)
        val gOrder = ArrayList<Int>(17)
        gOrder.add(gGuess)
        for (d in 1..8) {
            gOrder.add(gGuess + d)
            gOrder.add(gGuess - d)
        }
        for (g in gOrder) tryG(g)?.let { return it }

        // phase 2: sweep both G and B (clamped-chroma edge cases)
        for (d in 1..8) {
            for (g in intArrayOf(gGuess + d, gGuess - d, gGuess)) {
                for (b in intArrayOf(bGuess + d, bGuess - d)) {
                    if (b !in 0..255) continue
                    val a = 16384L * y - 8192L - 9617L * g - 1868L * b
                    if (a > 4899L * 255 || a + 16383L < 0) continue
                    val rLo = kotlin.math.ceil(a / 4899.0).toLong()
                    val rHi = kotlin.math.floor((a + 16383L) / 4899.0).toLong()
                    val lo = maxOf(rLo, 0L)
                    val hi = minOf(rHi, 255L)
                    if (lo > hi) continue
                    val r = rGuess.coerceIn(lo.toInt(), hi.toInt())
                    return Triple(r, g, b)
                }
            }
        }

        // guaranteed fallback: gray always maps to itself exactly
        return Triple(y, y, y)
    }
}
