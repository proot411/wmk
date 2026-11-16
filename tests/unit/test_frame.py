import numpy as np
import pytest

from watermark_core import frame as frame_mod
from watermark_core import spec
from watermark_core.payload import Payload


def test_frame_layout_invariants():
    p = Payload(owner="cuties :3", website="https://example.com")
    frm = frame_mod.build_frame(p.serialize())
    assert frm.L % 3 == 0
    assert frm.b in spec.ALLOWED_B
    assert frm.bits.shape == (frm.L,)
    assert set(np.unique(frm.bits)) <= {-1.0, 1.0}
    assert spec.frame_length(frm.b) == frm.L
    assert frm.b - frm.nsym * frm.nchunks >= len(p.serialize())


def test_header_roundtrip():
    p = Payload(owner="x" * 50)
    frm = frame_mod.build_frame(p.serialize())
    info = frame_mod.parse_header(frm.bits[: spec.PREFIX_BITS])
    assert info is not None
    assert info.b == frm.b
    assert info.nsym == frm.nsym
    assert info.nchunks == frm.nchunks


def test_choose_ec_params():
    nsym, nchunks, b = frame_mod.choose_ec_params(150)
    assert b - nsym * nchunks >= 150
    assert b in spec.ALLOWED_B
    # signed-sized payloads use 2 chunks
    nsym2, nchunks2, b2 = frame_mod.choose_ec_params(300)
    assert nchunks2 >= 2
    assert b2 - nsym2 * nchunks2 >= 300


def test_choose_ec_params_too_large():
    with pytest.raises(frame_mod.FrameError):
        frame_mod.choose_ec_params(5000)


def test_sync_balanced():
    # roughly equal number of +1/-1 for good correlation properties
    n_pos = int(np.sum(spec.SYNC_BITS_ARR > 0))
    assert abs(n_pos - spec.SYNC_BITS / 2) <= 8


def test_embed_positions_disjoint_from_low_and_busy():
    embed = {pos for ch in spec.EMBED_POSITIONS for pos in ch}
    assert not (embed & set(spec.LOW_FREQ_POSITIONS))
    assert not (embed & set(spec.BUSY_POSITIONS))
    assert len(embed) == spec.N_CHANNELS * spec.K_COEFFS


def test_deterministic_constants():
    frm1 = frame_mod.build_frame(b"abc")
    frm2 = frame_mod.build_frame(b"abc")
    assert np.array_equal(frm1.bits, frm2.bits)
    assert np.array_equal(spec.CHIPS, spec.CHIPS)
    assert spec.DITHER_U.shape == (spec.N_CHANNELS, spec.K_COEFFS)
