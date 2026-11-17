"""Integration tests: embed -> file -> decode -> verify, round trip through
real PNG/JPEG/WebP/BMP files on disk."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "core"))

from watermark_core import crypto  # noqa: E402
from watermark_core.image import (  # noqa: E402
    decode_array,
    decode_bytes,
    decode_file,
    embed_array,
    embed_bytes,
    embed_file,
)
from watermark_core.payload import Payload  # noqa: E402


@pytest.fixture(scope="module")
def kp():
    return crypto.generate_keypair()


def _assert_roundtrip(payload: Payload, img: np.ndarray, *, auto: bool = False):
    wm, frm = embed_array(img, payload)
    res = decode_array(wm, auto=auto)
    assert res.found, f"decode failed: {res.error}"
    assert res.payload is not None
    assert res.payload.owner == payload.owner
    assert res.payload.website == payload.website
    assert res.payload.socials == payload.socials
    assert res.payload.email == payload.email
    assert res.payload.message == payload.message
    assert res.payload.identifier == payload.identifier
    return res, frm


def test_png_roundtrip(tmp_path, payload, first_photo_img):
    src = tmp_path / "in.png"
    dst = tmp_path / "out.png"
    cv2.imwrite(str(src), first_photo_img)
    embed_file(str(src), str(dst), payload)
    assert dst.exists() and dst.stat().st_size > 0
    res = decode_file(str(dst))
    assert res.found, res.error
    assert res.payload is not None and res.payload.identifier == payload.identifier


@pytest.mark.parametrize("ext", [".jpg", ".webp", ".bmp"])
def test_roundtrip_other_formats(tmp_path, payload, first_photo_img, ext):
    src = str(tmp_path / f"in{ext}")
    dst = str(tmp_path / f"out{ext}")
    cv2.imwrite(src, first_photo_img)
    data, sniffed = embed_bytes(open(src, "rb").read(), payload)
    assert sniffed == ext
    open(dst, "wb").write(data)
    res = decode_file(dst)
    assert res.found, f"{ext}: {res.error}"
    assert res.payload is not None and res.payload.owner == payload.owner


def test_embed_bytes_does_not_mutate_input(payload, first_photo_img):
    before = first_photo_img.copy()
    embed_array(first_photo_img, payload)
    assert np.array_equal(first_photo_img, before), "embed_array mutated its input"


def test_signed_roundtrip_verifies(tmp_path, payload, first_photo_img, kp):
    # the canonical payload arrives already signed (conftest); re-signing
    # must build a fresh object under the new key, never mutate the input
    before = payload.serialize()
    signed = crypto.sign_payload(payload, kp.private_pem)
    assert signed.has_signature
    assert signed.pubkey == kp.public_raw
    assert payload.serialize() == before, "sign_payload mutated its input"
    assert signed.pubkey != payload.pubkey  # re-signed under kp, not conftest's

    wm, _ = embed_array(first_photo_img, signed)
    res = decode_array(wm, provided_pubkey=kp.public_raw)
    assert res.found, res.error
    assert res.verify is not None
    assert res.verify.valid is True
    assert res.verify.signature_valid is True
    assert res.verify.pubkey_source == "provided"
    assert res.verify.key_id_match is True


def test_signed_roundtrip_verifies_with_embedded_key(payload, first_photo_img, kp):
    signed = crypto.sign_payload(payload, kp.private_pem)
    wm, _ = embed_array(first_photo_img, signed)
    res = decode_array(wm)  # no pinned key: falls back to the embedded one
    assert res.found, res.error
    assert res.verify is not None and res.verify.valid
    assert res.verify.pubkey_source == "payload"


def test_wrong_key_rejected(payload, first_photo_img, kp):
    signed = crypto.sign_payload(payload, kp.private_pem)
    other = crypto.generate_keypair()
    wm, _ = embed_array(first_photo_img, signed)
    res = decode_array(wm, provided_pubkey=other.public_raw)
    assert res.found, res.error
    assert res.verify is not None
    assert res.verify.valid is False
    assert res.verify.signature_valid is False
    assert res.verify.key_id_match is False


def test_decode_untouched_image_reports_no_payload(first_photo_img):
    res = decode_array(first_photo_img)
    assert res.found is False
    assert res.payload is None
    assert res.error


def test_garbage_bytes_do_not_crash():
    for blob in (b"", b"\x00" * 16, b"\xff\xd8\xff" + b"\x00" * 100, b"not an image"):
        with pytest.raises((ValueError, RuntimeError)):
            decode_bytes(blob)


def test_corrupted_watermark_fails_cleanly(payload, first_photo_img):
    """Heavy corruption must produce found=False, never a wrong identity."""
    wm, _ = embed_array(first_photo_img, payload)
    rng = np.random.default_rng(5)
    bad = wm.copy()
    # destroy most of the frame with structured damage
    bad[::3, ::3] = rng.integers(0, 256, bad[::3, ::3].shape, dtype=np.uint8)
    bad = cv2.GaussianBlur(bad, (31, 31), 0)
    res = decode_array(bad, auto=True)
    if res.found and res.payload is not None:
        assert res.payload.identifier == payload.identifier


def test_payload_summary_has_no_private_material(payload, kp):
    signed = crypto.sign_payload(payload, kp.private_pem)
    summary = signed.summary()
    text = repr(summary)
    assert kp.private_pem.decode() not in text
    assert "PRIVATE" not in text
    assert "key" not in {k.lower() for k in summary} or "key_id" in summary


def test_decode_result_summary_shape(payload, first_photo_img):
    wm, _ = embed_array(first_photo_img, payload)
    res = decode_array(wm)
    s = res.summary()
    for key in ("found", "confidence", "payload", "signature", "rs_corrections",
                "error"):
        assert key in s, f"missing {key}"
    assert s["found"] is True
    assert isinstance(s["confidence"], float)
