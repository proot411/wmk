package com.wmk.watermark

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.fail

/**
 * Reed-Solomon vectors from `rs.json`: encode must reproduce the Python
 * codeword byte-for-byte, and decode must recover data with the same
 * correction counts (including the combined errors + erasures path).
 */
class ReedSolomonTest {
    private val vectors = Fixtures.json("rs.json").getAsJsonArray("vectors")

    private fun intList(v: com.google.gson.JsonElement): List<Int> =
        if (v.isJsonArray) v.asJsonArray.map { it.asInt } else emptyList()

    @Test
    fun `encode reproduces python codewords byte-exact`() {
        for (el in vectors) {
            val c = el.asJsonObject
            val nsym = c.get("nsym").asInt
            val nchunks = c.get("nchunks").asInt
            val data = Fixtures.hex(c.get("data_hex").asString)
            val expected = Fixtures.hex(c.get("codeword_hex").asString)
            assertArrayEquals(expected, Ecc.encode(data, nsym, nchunks), "nsym=$nsym chunks=$nchunks")
        }
    }

    @Test
    fun `clean decode round-trips`() {
        for (el in vectors) {
            val c = el.asJsonObject
            if (!c.get("clean_roundtrip_ok").asBoolean) continue
            val nsym = c.get("nsym").asInt
            val nchunks = c.get("nchunks").asInt
            val data = Fixtures.hex(c.get("data_hex").asString)
            val cw = Fixtures.hex(c.get("codeword_hex").asString)
            val res = Ecc.decode(cw, nsym, nchunks, null)
            assertArrayEquals(data, res.data, "clean nsym=$nsym chunks=$nchunks")
            assertEquals(0, res.corrections)
            assertEquals(0, res.failedChunks)
        }
    }

    @Test
    fun `damaged decode recovers data with fixture correction counts`() {
        for (el in vectors) {
            val c = el.asJsonObject
            val nsym = c.get("nsym").asInt
            val nchunks = c.get("nchunks").asInt
            val data = Fixtures.hex(c.get("data_hex").asString)
            val damaged = Fixtures.hex(c.get("damaged_hex").asString)
            val erasures = intList(c.get("erasures"))
            assertTrue(c.get("recovered_ok").asBoolean, "fixture expects recovery")

            val res = Ecc.decode(damaged, nsym, nchunks, erasures)
            assertArrayEquals(data, res.data, "recovered nsym=$nsym chunks=$nchunks")
            assertEquals(
                c.get("corrections").asInt,
                res.corrections,
                "corrections nsym=$nsym chunks=$nchunks",
            )
            assertEquals(0, res.failedChunks)
        }
    }

    @Test
    fun `combined unknown errors plus declared erasures are corrected`() {
        val combined = vectors.map { it.asJsonObject }.filter { it.has("error_positions") }
        assertTrue(combined.size >= 2, "expected combined vectors in fixture")
        for (c in combined) {
            val nsym = c.get("nsym").asInt
            val nchunks = c.get("nchunks").asInt
            val data = Fixtures.hex(c.get("data_hex").asString)
            val damaged = Fixtures.hex(c.get("damaged_hex").asString)
            val erasures = intList(c.get("erasures"))
            val errors = intList(c.get("error_positions"))
            assertTrue(errors.none { it in erasures }, "errors and erasures must not overlap")

            val res = Ecc.decode(damaged, nsym, nchunks, erasures)
            assertArrayEquals(data, res.data, "combined nsym=$nsym chunks=$nchunks")
            assertEquals(c.get("corrections").asInt, res.corrections)
        }
    }

    @Test
    fun `beyond-capacity damage fails loudly instead of returning garbage`() {
        val c = vectors.first { it.asJsonObject.get("nsym").asInt == 32 &&
            it.asJsonObject.get("nchunks").asInt == 1 }.asJsonObject
        val cw = Fixtures.hex(c.get("codeword_hex").asString)
        // flip one bit in every byte of the whole codeword: 92 errors vs 16 correctable
        val destroyed = ByteArray(cw.size) { i -> (cw[i].toInt() xor 0x01).toByte() }
        assertThrows(ECCException::class.java) { Ecc.decode(destroyed, 32, 1, null) }
    }

    @Test
    fun `interleaving spreads a localized burst across chunks`() {
        val c = vectors.first { it.asJsonObject.get("nchunks").asInt == 6 }.asJsonObject
        val cw = Fixtures.hex(c.get("codeword_hex").asString)
        // corrupt a contiguous run of 6 bytes: with nchunks=6 each chunk takes 1 hit
        val burst = cw.copyOf()
        for (i in 0 until 6) burst[i] = (burst[i].toInt() xor 0xA5).toByte()
        val res = Ecc.decode(burst, c.get("nsym").asInt, 6, null)
        assertArrayEquals(Fixtures.hex(c.get("data_hex").asString), res.data)
        assertTrue(res.corrections in 1..6, "expected a handful of corrections, got ${res.corrections}")
    }

    @Test
    fun `invalid codec parameters are rejected`() {
        assertThrows(ECCException::class.java) { Ecc.encode(ByteArray(10), 33, 1) }
        assertThrows(ECCException::class.java) { Ecc.encode(ByteArray(10), 64, 0) }
        assertThrows(ECCException::class.java) {
            Ecc.decode(ByteArray(10), 64, 1, null) // block shorter than nsym*nchunks
        }
        // nsym not in the allowed set
        assertThrows(ECCException::class.java) { Ecc.decode(ByteArray(200), 40, 1, null) }
    }

    @Test
    fun `raw reed-solomon single chunk encode matches reedsolo`() {
        // spot-check: encode/decode of a known short vector
        val data = Fixtures.hex(
            Fixtures.json("rs.json").getAsJsonArray("vectors")[0].asJsonObject
                .get("data_hex").asString,
        )
        val nsym = 32
        val cw = ReedSolomon.encodeMsg(data.map { it.toInt() and 0xFF }.toIntArray(), nsym)
        assertEquals(data.size + nsym, cw.size)
        val (decoded, errata) = ReedSolomon.decodeChunk(cw, nsym, emptyList())
        assertArrayEquals(
            data.map { it.toInt() and 0xFF }.toIntArray(),
            decoded.copyOfRange(0, data.size),
        )
        assertEquals(0, errata.size)
        // damage one byte → exactly one correction
        val damaged = cw.copyOf().also { it[5] = it[5] xor 0x5A }
        val (fixed, errata2) = ReedSolomon.decodeChunk(damaged, nsym, emptyList())
        assertEquals(1, errata2.size)
        assertArrayEquals(
            data.map { it.toInt() and 0xFF }.toIntArray(),
            fixed.copyOfRange(0, data.size),
        )
    }

    @Test
    fun `erasures beyond capacity are rejected`() {
        val data = ByteArray(40) { it.toByte() }
        val cw = Ecc.encode(data, 32, 1)
        val tooMany = (0 until 33).toList() // 33 erasures > nsym/2 = 16
        try {
            Ecc.decode(cw, 32, 1, tooMany)
            fail("expected ECCException for 33 erasures with nsym=32")
        } catch (e: ECCException) {
            assertTrue(e.message!!.contains("failed"), "got: ${e.message}")
        }
    }
}
