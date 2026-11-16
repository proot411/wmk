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
    """A signature extracted from image A must not validate against image B.

    Guards against a verifier that only checks the signature TLV in isolation.
    """
    wm, _ = embed_array(first_photo_img, payload)
    other = np.roll(wm, 64, axis=0)
    res = decode_array(other, auto=True)
    if res.found and res.verify is not None and res.verify.has_signature:
        # If a payload did come back from shifted content it must not both
        # match the identity and verify - one of the two has to give.
        matched = res.payload is not None and res.payload.identifier == payload.identifier
        assert not (matched and res.verify.valid)
