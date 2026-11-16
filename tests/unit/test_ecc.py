import random

import pytest

from watermark_core import ecc, spec


def test_roundtrip():
    data = bytes(range(100))
    cw = ecc.encode(data, nsym=64, nchunks=1)
    assert len(cw) == 100 + 64
    res = ecc.decode(cw, nsym=64, nchunks=1)
    assert res.data == data


def test_corrects_random_errors():
    rng = random.Random(42)
    data = bytes(rng.randrange(256) for _ in range(150))
    cw = bytearray(ecc.encode(data, nsym=64, nchunks=1))
    # 30 byte errors (<= nsym/2 = 32)
    for i in rng.sample(range(len(cw)), 30):
        cw[i] ^= rng.randrange(1, 255)
    res = ecc.decode(bytes(cw), nsym=64, nchunks=1)
    assert res.data == data
    assert res.corrections > 0


def test_uncorrectable_raises():
    rng = random.Random(1)
    data = bytes(rng.randrange(256) for _ in range(150))
    cw = bytearray(ecc.encode(data, nsym=64, nchunks=1))
    for i in range(60):  # > nsym/2 errors
        cw[i] ^= 0xA5
    with pytest.raises(ecc.ECCError):
        ecc.decode(bytes(cw), nsym=64, nchunks=1)


def test_erasures_recover_beyond_error_capability():
    rng = random.Random(2)
    data = bytes(rng.randrange(256) for _ in range(140))
    cw = bytearray(ecc.encode(data, nsym=64, nchunks=1))
    idxs = rng.sample(range(len(cw)), 50)
    for i in idxs:
        cw[i] ^= rng.randrange(1, 255)
    res = ecc.decode(bytes(cw), nsym=64, nchunks=1, erasures=idxs)
    assert res.data == data


def test_multi_chunk_roundtrip():
    data = bytes(range(200))
    cw = ecc.encode(data, nsym=48, nchunks=2)
    res = ecc.decode(cw, nsym=48, nchunks=2)
    assert res.data == data


def test_multi_chunk_interleaved_burst():
    """A contiguous burst in codeword space hits both chunks."""
    import random as _r

    rng = _r.Random(7)
    data = bytes(rng.randrange(256) for _ in range(150))
    cw = bytearray(ecc.encode(data, nsym=64, nchunks=2))
    # damage a run of 40 consecutive codeword bytes
    for i in range(0, 40):
        cw[i] ^= 0x5A
    res = ecc.decode(bytes(cw), nsym=64, nchunks=2)
    assert res.data == data


def test_rejects_bad_params():
    with pytest.raises(ecc.ECCError):
        ecc.encode(b"x" * 10, nsym=65, nchunks=1)
    with pytest.raises(ecc.ECCError):
        ecc.encode(b"x" * 5000, nsym=64, nchunks=1)


def test_codeword_size_limit():
    # 200 data + 64 parity > 255 -> must split
    with pytest.raises(ecc.ECCError):
        ecc.encode(b"x" * 200, nsym=64, nchunks=1)
