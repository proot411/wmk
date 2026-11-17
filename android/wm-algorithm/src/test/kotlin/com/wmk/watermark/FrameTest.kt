package com.wmk.watermark

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Frame construction against `frame.json`: payload bytes -> sync + header +
 * RS codewords -> +-1 bit stream, plus the corrupted-frame rejection case.
 */
class FrameTest {
    private val cases = Fixtures.json("frame.json").getAsJsonArray("cases")

    private fun case(name: String) =
        cases.first { it.asJsonObject.get("name").asString == name }.asJsonObject

    @Test
    fun `positive frame cases match fixture bit-for-bit`() {
        for (el in cases) {
            val c = el.asJsonObject
            if (c.has("expect_decode_failure")) continue
            val payload = Fixtures.hex(c.get("payload_hex").asString)
            val frm = FrameBuilder.buildFrame(payload)

            assertEquals(c.get("b").asInt, frm.b, "${c.get("name").asString} b")
            assertEquals(c.get("nsym").asInt, frm.nsym, "${c.get("name").asString} nsym")
            assertEquals(c.get("nchunks").asInt, frm.nchunks, "${c.get("name").asString} nchunks")
            assertEquals(c.get("L").asInt, frm.L, "${c.get("name").asString} L")
            assertEquals(payload.size, frm.dataLen)

            val expected = Fixtures.ints(c, "bits") // 0/1 (1 == +1)
            assertEquals(frm.L, expected.size)
            val actual = IntArray(frm.L) { i -> if (frm.bits[i] > 0f) 1 else 0 }
            for (i in expected.indices) {
                if (expected[i] != actual[i]) {
                    failAt(c.get("name").asString, i, expected[i], actual[i])
                }
            }
        }
    }

    private fun failAt(name: String, i: Int, expected: Int, actual: Int): Nothing =
        throw AssertionError("frame $name bit[$i]: expected $expected got $actual")

    @Test
    fun `sync region carries the spec sync sequence`() {
        val c = case("small")
        val payload = Fixtures.hex(c.get("payload_hex").asString)
        val frm = FrameBuilder.buildFrame(payload)
        for (i in 0 until Spec.SYNC_BITS) {
            assertEquals(Spec.SYNC[i], frm.bits[i], "sync[$i]")
        }
    }

    @Test
    fun `header repeats each unique bit four times and parses back`() {
        val c = case("medium")
        val payload = Fixtures.hex(c.get("payload_hex").asString)
        val frm = FrameBuilder.buildFrame(payload)

        // repetition structure: positions 128 + 4t + r all equal
        for (t in 0 until Spec.HEADER_UNIQUE_BITS) {
            val base = Spec.SYNC_BITS + Spec.HEADER_REPEAT * t
            val first = frm.bits[base]
            for (r in 1 until Spec.HEADER_REPEAT) {
                assertEquals(first, frm.bits[base + r], "header bit $t rep $r")
            }
        }

        val soft = DoubleArray(Spec.PREFIX_BITS) { i ->
            if (frm.bits[i] > 0f) 1.0 else -1.0
        }
        val header = FrameBuilder.parseHeader(soft)
        assertNotNull(header, "header must vote successfully")
        assertEquals(frm.b, header!!.b)
        assertEquals(frm.nsym, header.nsym)
        assertEquals(frm.nchunks, header.nchunks)
    }

    @Test
    fun `header parse rejects noise and impossible parameters`() {
        val noise = DoubleArray(Spec.PREFIX_BITS) { (it % 7) * 0.01 - 0.03 }
        assertNull(FrameBuilder.parseHeader(noise))

        // valid-looking header with a b outside ALLOWED_B
        val c = case("small")
        val payload = Fixtures.hex(c.get("payload_hex").asString)
        val frm = FrameBuilder.buildFrame(payload)
        val soft = DoubleArray(Spec.PREFIX_BITS) { i -> if (frm.bits[i] > 0f) 1.0 else -1.0 }
        // overwrite the b field (first 16 unique bits) with 12345
        for (t in 0 until 16) {
            val bit = (12345 shr (15 - t)) and 1
            val v = 1.0 - 2.0 * bit
            for (r in 0 until Spec.HEADER_REPEAT) {
                soft[Spec.SYNC_BITS + Spec.HEADER_REPEAT * t + r] = v
            }
        }
        assertNull(FrameBuilder.parseHeader(soft))
    }

    @Test
    fun `corrupted frame is rejected by ecc and crc`() {
        val c = case("corrupted_rejected")
        assertTrue(c.get("expect_decode_failure").asBoolean)
        val bits = Fixtures.ints(c, "bits")
        val b = c.get("b").asInt
        val nsym = c.get("nsym").asInt
        val nchunks = c.get("nchunks").asInt
        assertEquals(Spec.frameLength(b), bits.size)

        // hard-decide the payload region into bytes (1 == +1 == logical 0)
        val payloadBits = bits.subList(Spec.PREFIX_BITS, bits.size)
        val packed = ByteArray(payloadBits.size / 8)
        for (i in packed.indices) {
            var byte = 0
            for (j in 0 until 8) byte = (byte shl 1) or payloadBits[i * 8 + j]
            packed[i] = byte.toByte()
        }

        // 48 damaged bytes vs nsym=64 -> at most 32 correctable: RS must fail
        assertThrows(ECCException::class.java) { Ecc.decode(packed, nsym, nchunks, null) }
    }

    @Test
    fun `ec params choose strongest parity that fits`() {
        val (nsym, nchunks, b) = FrameBuilder.chooseEcParams(30)
        assertEquals(64, nsym, "small payloads still use nsym=64")
        assertTrue(nchunks >= 1)
        val sizes = Spec.splitChunks(b - nsym * nchunks, nchunks)
        assertTrue(sizes.all { it + nsym <= Spec.RS_CODEWORD_MAX })

        // a payload that fits the max allowed region still encodes
        val big = ByteArray(380) { (it % 251).toByte() }
        val (nsym2, nchunks2, b2) = FrameBuilder.chooseEcParams(big.size)
        val frm = FrameBuilder.buildFrame(big)
        assertEquals(nsym2, frm.nsym)
        assertEquals(nchunks2, frm.nchunks)
        assertEquals(b2, frm.b)
        assertTrue(Spec.ALLOWED_B.contains(b2))

        // payload beyond the spec cap is refused loudly
        assertThrows(FrameException::class.java) { FrameBuilder.buildFrame(ByteArray(500)) }
    }

    @Test
    fun `padding bytes are deterministic and match the prng contract`() {
        val a = FrameBuilder.paddingBytes(32)
        val b = FrameBuilder.paddingBytes(32)
        assertArrayEquals(a, b)
        assertTrue(a.any { it != 0.toByte() }, "padding must not be all zeros")
        // longer run extends the same stream
        val c = FrameBuilder.paddingBytes(64)
        for (i in a.indices) assertEquals(a[i], c[i], "prefix[$i]")
    }

    @Test
    fun `frame bits round-trip payload bytes through the payload region`() {
        val c = case("small")
        val payload = Fixtures.hex(c.get("payload_hex").asString)
        val frm = FrameBuilder.buildFrame(payload)

        val bytes = ByteArray(frm.b)
        for (i in 0 until frm.b) {
            var byte = 0
            for (j in 0 until 8) {
                val v = frm.bits[Spec.PREFIX_BITS + i * 8 + j]
                byte = (byte shl 1) or if (v > 0f) 0 else 1
            }
            bytes[i] = byte.toByte()
        }
        val res = Ecc.decode(bytes, frm.nsym, frm.nchunks, null)
        assertArrayEquals(payload, res.data.copyOfRange(0, payload.size))
    }
}
