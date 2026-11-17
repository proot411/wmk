package com.wmk.watermark

import kotlin.math.abs
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * DCT/QIM engine against `engine.json`: a fixed 320x320 grid, its Python
 * embedded plane and every intermediate (S, busy mask, chip parities, sync
 * scores, soft frame).  Re-running embed in Kotlin must reproduce the
 * Python plane to float64 noise, and decoding it must recover the payload.
 */
class EngineTest {
    private val fx = Fixtures.json("engine.json")
    private val width = fx.getAsJsonObject("image").get("width").asInt
    private val height = fx.getAsJsonObject("image").get("height").asInt
    private val ySrc = Fixtures.f64Le(fx.get("y_src_f64_le_b64").asString)
    private val yEmbedded = Fixtures.f64Le(fx.get("y_embedded_f64_le_b64").asString)
    private val payload = Fixtures.hex(fx.get("payload_hex").asString)
    private val frm = FrameBuilder.buildFrame(payload)

    @Test
    fun `frame parameters match the fixture`() {
        assertEquals(fx.get("b").asInt, frm.b)
        assertEquals(fx.get("nsym").asInt, frm.nsym)
        assertEquals(fx.get("nchunks").asInt, frm.nchunks)
        assertEquals(fx.get("L").asInt, frm.L)
        assertEquals(fx.get("n_blocks").asInt, (width / 8) * (height / 8))
        assertEquals(fx.get("h8").asInt, height / 8)
        assertEquals(fx.get("w8").asInt, width / 8)
        assertEquals(ySrc.size, width * height)
        assertEquals(yEmbedded.size, width * height)
    }

    @Test
    fun `re-embedding the source grid reproduces the python plane`() {
        val out = Engine.embedY(ySrc, width, height, frm)
        var maxDiff = 0.0
        var nOver1e6 = 0
        for (i in out.indices) {
            val d = abs(out[i] - yEmbedded[i])
            if (d > maxDiff) maxDiff = d
            if (d > 1e-6) nOver1e6++
        }
        assertTrue(
            nOver1e6 == 0,
            "kotlin embed diverges from python: $nOver1e6 samples > 1e-6 (max $maxDiff)",
        )
    }

    @Test
    fun `energy mask and busy estimator match the fixture`() {
        val (blocks, h8, w8) = Engine.blockify(yEmbedded, width, height, 0, 0)
        assertEquals(fx.get("h8").asInt, h8)
        assertEquals(fx.get("w8").asInt, w8)
        val coeffs = Array(blocks.size) { Engine.blockDct(blocks[it]) }
        val energy = Engine.energy(coeffs, Spec.S_MIN, Spec.T_BUSY_ENC)

        val sExpected = Fixtures.doubles(fx, "S")
        val busyExpected = Fixtures.doubles(fx, "busy")
        val validExpected = Fixtures.bools(fx, "valid_mask")
        assertEquals(sExpected.size, energy.s.size)

        for (i in sExpected.indices) {
            assertEquals(sExpected[i], energy.s[i], 1e-6, "S[$i]")
            assertEquals(busyExpected[i], energy.busy[i], 1e-6, "busy[$i]")
            if (validExpected[i] != energy.valid[i]) {
                throw AssertionError(
                    "valid[$i] expected ${validExpected[i]} got ${energy.valid[i]} " +
                        "(S=${energy.s[i]} busy=${energy.busy[i]})",
                )
            }
        }
    }

    @Test
    fun `chip parities and bit positions match the fixture`() {
        val (blocks, h8, _) = Engine.blockify(yEmbedded, width, height, 0, 0)
        val chips = fx.getAsJsonArray("chips")
        assertTrue(chips.size() >= 12 * Spec.N_CHANNELS)
        var checked = 0
        for (el in chips) {
            val ch = el.asJsonObject.get("ch").asInt
            val block = el.asJsonObject.get("block").asInt
            val row = el.asJsonObject.get("row").asInt
            val col = el.asJsonObject.get("col").asInt
            assertEquals(block / w8Of(fx), row, "row for block $block")
            assertEquals(block % w8Of(fx), col, "col for block $block")

            val coeffs = Engine.blockDct(blocks[block])
            val sExpected = el.asJsonObject.get("S").asDouble
            // recompute S from low-band coefficients
            var acc = 0.0
            for (idx in Spec.LOW_FLAT) acc += coeffs[idx] * coeffs[idx]
            val s = kotlin.math.sqrt(acc)
            assertEquals(sExpected, s, 1e-6, "S block=$block")

            // parities from the fixture coefficients (Kotlin math must agree)
            val cFx = Fixtures.doubles(el.asJsonObject, "coeffs")
            val parityFx = Fixtures.ints(el.asJsonObject, "parity")
            val expectedFx = Fixtures.ints(el.asJsonObject, "expected_bits")
            val bitpos = el.asJsonObject.get("bitpos").asInt
            val expectedFromFrame = if (frm.bits[bitpos] < 0f) 1 else 0
            assertEquals(expectedFx[0], expectedFromFrame, "expected bit block=$block ch=$ch")

            for (k in 0 until Spec.K_COEFFS) {
                // parity computed from fixture coefficients (pure QIM math)
                val nrm = cFx[k] / sExpected
                val d = Spec.DITHER_U[ch][k] * Spec.DELTA
                val r = (nrm - d) / Spec.DELTA
                val rd = Math.rint(r)
                val parity = (((rd.toLong() % 2) + 2) % 2).toInt()
                assertEquals(parityFx[k], parity, "parity block=$block ch=$ch k=$k")
            }

            // and from Kotlin's own DCT of the same plane
            val flatIdx = Spec.EMBED_FLAT[ch]
            for (k in 0 until Spec.K_COEFFS) {
                val nrm = coeffs[flatIdx[k]] / s
                val d = Spec.DITHER_U[ch][k] * Spec.DELTA
                val r = (nrm - d) / Spec.DELTA
                val parity = (((Math.rint(r).toLong() % 2) + 2) % 2).toInt()
                assertEquals(parityFx[k], parity, "live parity block=$block ch=$ch k=$k")
            }
            checked++
        }
        assertTrue(checked >= 36, "expected at least 12 blocks x 3 channels")
    }

    private fun w8Of(fx: com.google.gson.JsonObject): Int = fx.get("w8").asInt

    @Test
    fun `soft extraction sync correlation and frame reconstruction match`() {
        val ex = Engine.extractSoft(yEmbedded, width, height, 0, 0)
        assertEquals(fx.get("n_blocks").asInt, ex.nBlocks)
        assertEquals(fx.get("h8").asInt, ex.h8)
        assertEquals(fx.get("w8").asInt, ex.w8)

        val L = frm.L
        val (a, cnt) = Engine.groupSoft(ex, L)
        val scores = Engine.syncScores(a, cnt, L)
        val bestShift = scores.indices.maxBy { scores[it] }
        val syncFx = fx.getAsJsonObject("sync")
        assertEquals(syncFx.get("best_shift").asInt, bestShift, "best sync shift")

        val soft = Engine.softframeFrom(a, cnt, L, bestShift)
        val softFx = Fixtures.doubles(fx, "soft_first_64")
        assertEquals(64, softFx.size)
        for (i in softFx.indices) {
            assertEquals(softFx[i], soft[i], 1e-6, "soft[$i]")
        }

        val norm = Engine.normalizeScore(scores[bestShift], soft.copyOfRange(0, Spec.SYNC_BITS))
        assertEquals(syncFx.get("norm").asDouble, norm, 1e-9, "sync norm")

        // bit error rates must be zero on the pristine plane
        var syncErr = 0
        var payloadErr = 0
        val hard = IntArray(L) { i -> if (soft[i] > 0) 0 else 1 }
        val expected = IntArray(L) { i -> if (frm.bits[i] > 0f) 0 else 1 }
        for (i in 0 until Spec.SYNC_BITS) if (hard[i] != expected[i]) syncErr++
        for (i in Spec.PREFIX_BITS until L) if (hard[i] != expected[i]) payloadErr++
        assertEquals(0.0, syncErr.toDouble() / Spec.SYNC_BITS, 0.0, "sync ber")
        assertEquals(0.0, payloadErr.toDouble() / (L - Spec.PREFIX_BITS), 0.0, "payload ber")
    }

    @Test
    fun `full decode recovers the payload from the embedded plane`() {
        val res = Engine.decodeY(yEmbedded, width, height)
        assertTrue(res.found, "decode failed: ${res.error}")
        assertArrayEquals(payload, res.payloadBytes!!.copyOfRange(0, payload.size))
        assertEquals(fx.get("b").asInt, res.b)
        assertEquals(0 to 0, res.offset)
        assertEquals(0, res.shift)
        assertEquals(1.0, res.scale, 0.0)
        assertEquals(0.0, res.angle, 0.0)
        assertEquals(fx.get("sync").asJsonObject.get("norm").asDouble, res.confidence, 1e-6)
        val parsed = Payload.parse(res.payloadBytes!!)
        assertEquals("grid", parsed.owner)
        assertEquals("https://grid.example", parsed.website)
    }

    @Test
    fun `unmodified source plane carries no watermark`() {
        val res = Engine.decodeY(ySrc, width, height)
        // The source grid is un-watermarked: sync correlation must stay below
        // the detection threshold (no false positive on random content).
        if (res.found) {
            // If a payload is somehow recovered it must at least parse; but the
            // real expectation is failure, so report a useful message.
            throw AssertionError(
                "false positive: found=${res.found} conf=${res.confidence} err=${res.error}",
            )
        }
        assertFalse(res.found)
    }

    @Test
    fun `dct is orthonormal and its own inverse`() {
        val block = DoubleArray(64) { i -> ((i * 37) % 251).toDouble() }
        val coeffs = Engine.blockDct(block)
        val back = Engine.blockIdct(coeffs)
        for (i in block.indices) {
            assertEquals(block[i], back[i], 1e-9, "idct roundtrip [$i]")
        }
        // orthonormality: energy preserved (Parseval)
        val eIn = block.sumOf { it * it }
        val eOut = coeffs.sumOf { it * it }
        assertEquals(eIn, eOut, 1e-6)
    }

    @Test
    fun `resize and rotate keep the pipeline alive`() {
        val (rs, w2, h2) = Engine.resizeBicubic(yEmbedded, width, height, 1.25)
        assertEquals(Math.rint(width * 1.25).toInt(), w2)
        assertEquals(Math.rint(height * 1.25).toInt(), h2)
        assertEquals(w2 * h2, rs.size)
        assertTrue(rs.all { it >= -50.0 && it <= 305.0 })

        val (rot, w3, h3) = Engine.rotateBicubic(yEmbedded, width, height, 1.0)
        assertEquals(width, w3)
        assertEquals(height, h3)
        assertEquals(rot.size, width * height)
    }
}
