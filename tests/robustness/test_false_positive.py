"""False-positive control: unwatermarked content must never yield a payload.

A watermark system that reports identity on clean images is worse than useless
in a legal context, so this is asserted for every sample photo and for a set
of synthetic controls (flat, noise, gradients) that have no watermark at all.
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "core"))

from watermark_core.image import decode_array, embed_array  # noqa: E402


def _photo_paths() -> list[str]:
    import glob

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return sorted(glob.glob(os.path.join(repo, "examples", "photos", "*.jpg")))


def _controls() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    flat = np.full((512, 512, 3), 128, np.uint8)
    noise = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    xx = np.linspace(0, 255, 512, dtype=np.uint8)
    grad = np.tile(xx, (512, 1))
    gradient = cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)
    photo_like = cv2.GaussianBlur(noise, (0, 0), 3.0)
    return {"flat": flat, "noise": noise, "gradient": gradient, "blurred": photo_like}


@pytest.mark.slow
def test_no_false_positive_on_synthetic_controls():
    for name, img in _controls().items():
        res = decode_array(img, auto=True)
        assert not (res.found and res.payload is not None), (
            f"control '{name}' produced a payload: {res.payload}"
        )


@pytest.mark.slow
def test_no_false_positive_on_unwatermarked_photos():
    for path in _photo_paths():
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        res = decode_array(img, auto=True)
        assert not (res.found and res.payload is not None), (
            f"unwatermarked {os.path.basename(path)} produced a payload"
        )


def test_no_false_positive_on_flat_image():
    """Fast control: a constant image has no blocks with enough energy."""
    flat = np.full((256, 256, 3), 128, np.uint8)
    res = decode_array(flat)
    assert res.found is False
    assert res.payload is None


def test_signed_payload_does_not_verify_on_other_image(payload, first_photo_img):
    """A payload extracted from image B must never validate as image A.

    Guards against a verifier that only checks the signature TLV in
    isolation (ignoring which identity the signature claims).  Image A
    carries the canonical signed identity; image B carries a *different*
    identity signed under a *different* key.  B must decode cleanly - this
    is not a robustness test - but it must not be mistakable for A.

    Note: cyclically shifting A (e.g. ``np.roll``) is NOT a valid way to
    build "other" content: a whole-block translation is exactly what the
    decoder's shift search absorbs by design, so the same identity and
    signature correctly come back.
    """
    from watermark_core import crypto
    from watermark_core.payload import Payload

    other = Payload(
        owner="someone else",
        website="https://other.example",
        email="other@example.com",
        message="not yours",
        identifier="id-999",
    )
    key_b = crypto.generate_keypair()
    wm_b, _ = embed_array(first_photo_img, crypto.sign_payload(other, key_b.private_pem))

    res = decode_array(wm_b, auto=True)
    assert res.found and res.payload is not None, f"B must decode: {res.error}"
    matched = res.payload.identifier == payload.identifier
    verifies = res.verify is not None and res.verify.valid
    assert not (matched and verifies), "image B validated as image A"

    # Sanity: A itself still decodes to A with a valid signature.
    wm_a, _ = embed_array(first_photo_img, payload)
    res_a = decode_array(wm_a, auto=True)
    assert res_a.found and res_a.payload is not None
    assert res_a.payload.identifier == payload.identifier
    assert res_a.verify is not None and res_a.verify.valid
