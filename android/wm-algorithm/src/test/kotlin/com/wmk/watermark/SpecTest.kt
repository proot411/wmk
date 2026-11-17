package com.wmk.watermark

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

/**
 * Wire constants and PRNG tables must match `spec.json` / `prng.json`
 * byte-for-byte — these are the values the Python encoder wrote into
 * real fixtures, so any drift breaks cross-language decoding.
 */
class SpecTest {
    private val spec = Fixtures.json("spec.json")
    private val prng = Fixtures.json("prng.json")

    @Test
    fun `core constants match spec fixture`() {
        assertEquals(spec.get("spec_version").asInt, Spec.SPEC_VERSION)
        assertEquals(spec.get("magic").asString, String(Spec.MAGIC, Charsets.US_ASCII))
        assertEquals(spec.get("sync_bits").asInt, Spec.SYNC_BITS)
        assertEquals(spec.get("header_unique_bits").asInt, Spec.HEADER_UNIQUE_BITS)
        assertEquals(spec.get("header_repeat").asInt, Spec.HEADER_REPEAT)
        assertEquals(spec.get("header_bits").asInt, Spec.HEADER_BITS)
        assertEquals(spec.get("prefix_bits").asInt, Spec.PREFIX_BITS)
        assertEquals(spec.get("q_stride").asInt, Spec.Q_STRIDE)
        assertEquals(spec.get("rs_codeword_max").asInt, Spec.RS_CODEWORD_MAX)
        assertEquals(spec.get("block").asInt, Spec.BLOCK)
        assertEquals(spec.get("bits_per_block").asInt, Spec.BITS_PER_BLOCK)
        assertEquals(spec.get("k_coeffs").asInt, Spec.K_COEFFS)
        assertEquals(spec.get("max_payload_bytes").asInt, Spec.MAX_PAYLOAD_BYTES)
        assertEquals(0x574D4B31, spec.get("prng_seed").asInt)
        assertEquals(Spec.PRNG_SEED.toLong(), spec.get("prng_seed").asLong)
    }

    @Test
    fun `allowed tables match spec fixture`() {
        assertArrayEquals(Fixtures.ints(spec, "allowed_b").toIntArray(), Spec.ALLOWED_B)
        assertArrayEquals(Fixtures.ints(spec, "allowed_nsym").toIntArray(), Spec.ALLOWED_NSYM)
    }

    @Test
    fun `qim parameters match spec fixture`() {
        assertEquals(spec.get("delta").asDouble, Spec.DELTA, 0.0)
        assertEquals(spec.get("s_min").asDouble, Spec.S_MIN, 0.0)
        assertEquals(spec.get("t_busy_enc").asDouble, Spec.T_BUSY_ENC, 0.0)
        assertEquals(spec.get("t_busy_dec").asDouble, Spec.T_BUSY_DEC, 0.0)
        assertEquals(spec.get("erasure_soft").asDouble, Spec.ERASURE_SOFT, 0.0)
        assertEquals(spec.get("sync_threshold").asDouble, Spec.SYNC_THRESHOLD, 0.0)
    }

    @Test
    fun `coefficient position tables match spec fixture`() {
        val low = spec.getAsJsonArray("low_freq_positions")
        assertEquals(low.size(), Spec.LOW_FREQ_POSITIONS.size)
        for (i in 0 until low.size()) {
            val p = low[i].asJsonArray
            assertEquals(p[0].asInt, Spec.LOW_FREQ_POSITIONS[i][0])
            assertEquals(p[1].asInt, Spec.LOW_FREQ_POSITIONS[i][1])
        }

        val busy = spec.getAsJsonArray("busy_positions")
        assertEquals(busy.size(), Spec.BUSY_POSITIONS.size)
        for (i in 0 until busy.size()) {
            val p = busy[i].asJsonArray
            assertEquals(p[0].asInt, Spec.BUSY_POSITIONS[i][0])
            assertEquals(p[1].asInt, Spec.BUSY_POSITIONS[i][1])
        }

        val embed = spec.getAsJsonArray("embed_positions")
        assertEquals(embed.size(), Spec.EMBED_POSITIONS.size)
        for (ch in 0 until embed.size()) {
            val chArr = embed[ch].asJsonArray
            assertEquals(chArr.size(), Spec.EMBED_POSITIONS[ch].size)
            for (k in 0 until chArr.size()) {
                val p = chArr[k].asJsonArray
                assertEquals(p[0].asInt, Spec.EMBED_POSITIONS[ch][k][0], "ch=$ch k=$k u")
                assertEquals(p[1].asInt, Spec.EMBED_POSITIONS[ch][k][1], "ch=$ch k=$k v")
            }
        }

        // embed_flat is nested: one row of 6 flat indices per channel
        val embedFlat = spec.getAsJsonArray("embed_flat")
            .flatMap { row -> row.asJsonArray.map { it.asInt } }
        assertArrayEquals(
            embedFlat.toIntArray(),
            Spec.EMBED_FLAT.flatMap { it.toList() }.toIntArray(),
        )
        assertArrayEquals(Fixtures.ints(spec, "low_flat").toIntArray(), Spec.LOW_FLAT)
        assertArrayEquals(Fixtures.ints(spec, "busy_flat").toIntArray(), Spec.BUSY_FLAT)
    }

    @Test
    fun `tlv type map matches spec fixture`() {
        val obj = spec.getAsJsonObject("tlv")
        assertEquals(obj.get("owner").asInt, Spec.TLV_OWNER)
        assertEquals(obj.get("website").asInt, Spec.TLV_WEBSITE)
        assertEquals(obj.get("socials").asInt, Spec.TLV_SOCIALS)
        assertEquals(obj.get("email").asInt, Spec.TLV_EMAIL)
        assertEquals(obj.get("message").asInt, Spec.TLV_MESSAGE)
        assertEquals(obj.get("identifier").asInt, Spec.TLV_IDENTIFIER)
        assertEquals(obj.get("key_id").asInt, Spec.TLV_KEY_ID)
        assertEquals(obj.get("pubkey").asInt, Spec.TLV_PUBKEY)
        assertEquals(obj.get("signature").asInt, Spec.TLV_SIGNATURE)
        assertEquals(obj.get("padding").asInt, Spec.TLV_PADDING)
    }

    // ----------------------------------------------------------------- PRNG
    @Test
    fun `splitmix64 stream matches prng fixture`() {
        val seed12345 = prng.getAsJsonObject("splitmix64_seed_12345")
        assertEquals(12345, seed12345.get("seed").asInt)
        val first8 = seed12345.getAsJsonArray("first8")
        val rng = SplitMix64(12345uL)
        for (i in 0 until 8) {
            assertEquals(Fixtures.u64(first8[i]), rng.nextU64(), "first8[$i]")
        }

        val stream = prng.getAsJsonArray("stream_from_wmk1_seed")
        val rng2 = SplitMix64(Spec.PRNG_SEED.toULong())
        for (i in 0 until stream.size()) {
            assertEquals(Fixtures.u64(stream[i]), rng2.nextU64(), "stream[$i]")
        }
    }

    @Test
    fun `sync sequence matches prng fixture`() {
        // raw (pre-balance) bit stream is reproducible in both languages
        val raw = Fixtures.ints(prng, "sync_bits_raw")
        val rng = SplitMix64((Spec.PRNG_SEED xor 0x53594E43u).toULong())
        assertArrayEquals(raw.toIntArray(), rng.nextBits(Spec.SYNC_BITS))

        // the balanced array is pinned by the fixture (numpy argsort tie-break
        // in the balance step is not reproducible outside numpy)
        val arr = Fixtures.doubles(prng, "sync_bits_arr")
        assertEquals(arr.size, Spec.SYNC.size)
        for (i in arr.indices) {
            assertEquals(arr[i], Spec.SYNC[i].toDouble(), 0.0, "SYNC[$i]")
        }
    }

    @Test
    fun `chips and dither tables match prng fixture`() {
        val chips = Fixtures.ints(prng, "chips")
        assertEquals(Spec.N_CHANNELS * Spec.K_COEFFS, chips.size)
        for (ch in 0 until Spec.N_CHANNELS) {
            for (k in 0 until Spec.K_COEFFS) {
                assertEquals(
                    chips[ch * Spec.K_COEFFS + k],
                    Spec.CHIPS[ch][k].toInt(),
                    "chip[ch=$ch,k=$k]",
                )
            }
        }

        val dither = Fixtures.doubles(prng, "dither_u")
        assertEquals(Spec.N_CHANNELS * Spec.K_COEFFS, dither.size)
        for (ch in 0 until Spec.N_CHANNELS) {
            for (k in 0 until Spec.K_COEFFS) {
                assertEquals(
                    dither[ch * Spec.K_COEFFS + k],
                    Spec.DITHER_U[ch][k],
                    0.0,
                    "dither[ch=$ch,k=$k]",
                )
            }
        }
    }

    @Test
    fun `frame length and chunk split helpers behave`() {
        assertEquals(256 + 8 * 49, Spec.frameLength(49))
        assertEquals(97, Spec.chooseB(dataLen = 10, nsym = 64, nchunks = 1))
        // remainder bytes go to the first chunks (mirrors spec.split_chunks)
        assertArrayEquals(intArrayOf(5, 5, 4), Spec.splitChunks(14, 3))
        assertArrayEquals(intArrayOf(20, 20), Spec.splitChunks(40, 2))
    }
}
