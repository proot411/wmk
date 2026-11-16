import pytest

from watermark_core import spec
from watermark_core.payload import Payload, PayloadError


def make_payload(**kw):
    defaults = dict(
        owner="cuties :3",
        website="https://example.com",
        socials=["https://social.example/user"],
        email="contact@example.com",
        message="hello",
        identifier="id-001",
    )
    defaults.update(kw)
    return Payload(**defaults)


def test_roundtrip_basic():
    p = make_payload()
    raw = p.serialize()
    q = Payload.parse(raw)
    assert q.owner == p.owner
    assert q.website == p.website
    assert q.socials == p.socials
    assert q.email == p.email
    assert q.message == p.message
    assert q.identifier == p.identifier
    assert q.version == spec.SPEC_VERSION
    assert q.signature is None


def test_roundtrip_minimal():
    p = Payload(owner="solo")
    q = Payload.parse(p.serialize())
    assert q.owner == "solo"
    assert q.website == ""
    assert q.socials == []


def test_roundtrip_unicode():
    p = make_payload(owner="cuties :3 \u2764\ufe0f", message="\u4f60\u597d\u4e16\u754c")
    q = Payload.parse(p.serialize())
    assert q.owner == "cuties :3 \u2764\ufe0f"
    assert q.message == "\u4f60\u597d\u4e16\u754c"


def test_bad_magic():
    raw = bytearray(make_payload().serialize())
    raw[0] = 0x58
    with pytest.raises(PayloadError, match="magic"):
        Payload.parse(bytes(raw))


def test_truncated():
    raw = make_payload().serialize()
    with pytest.raises(PayloadError):
        Payload.parse(raw[:10])


def test_crc_mismatch():
    raw = bytearray(make_payload().serialize())
    raw[-1] ^= 0xFF
    with pytest.raises(PayloadError, match="crc"):
        Payload.parse(bytes(raw))


def test_unsupported_version():
    raw = bytearray(make_payload().serialize())
    raw[4] = 99
    with pytest.raises(PayloadError, match="version"):
        Payload.parse(bytes(raw))


def test_tlv_overrun_rejected():
    raw = bytearray(make_payload().serialize())
    # corrupt a TLV length to overrun the section
    raw[9] = 250
    with pytest.raises(PayloadError):
        Payload.parse(bytes(raw))


def test_unknown_tlv_skipped():
    p = make_payload()
    body = p._pack_tlvs(p._tlvs(include_signature=False) + [(0x55, b"\x01\x02")])
    import struct
    import zlib

    head = struct.pack(">4sBBH", spec.MAGIC, spec.SPEC_VERSION, 0, len(body))
    out = head + body
    out += zlib.crc32(out).to_bytes(4, "big")
    q = Payload.parse(out)
    assert q.owner == p.owner


def test_signature_must_be_last():
    p = make_payload()
    p.signature = b"\x11" * 64
    # craft: put signature TLV in the middle by hand
    body = (
        p._pack_tlvs([(spec.TLV_SIGNATURE, b"\x11" * 64)])
        + p._pack_tlvs([(spec.TLV_OWNER, b"mid")])
    )
    import struct
    import zlib

    head = struct.pack(">4sBBH", spec.MAGIC, spec.SPEC_VERSION, 0, len(body))
    out = head + body
    out += zlib.crc32(out).to_bytes(4, "big")
    with pytest.raises(PayloadError, match="last"):
        Payload.parse(out)


def test_payload_size_reasonable():
    raw = make_payload().serialize()
    assert len(raw) < 400
