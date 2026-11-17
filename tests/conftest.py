"""Shared pytest fixtures: sample photos, canonical payload, watermarked images."""
from __future__ import annotations

import glob
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))

from watermark_core import crypto  # noqa: E402
from watermark_core.payload import Payload  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PHOTO_DIR = os.path.join(REPO_ROOT, "examples", "photos")

#: Canonical identity payload used by every test (mirrors scripts/e2e.py).
#:
#: It is signed once per test run with an ephemeral key so the robustness
#: battery can assert that the signature *survives* every transform, and the
#: false-positive controls can assert that it does not verify where it must
#: not.  The private key never leaves this process and is never written down;
#: tests that need their own key (re-signing, wrong-key rejection) generate
#: one themselves.  264 bytes signed, well under payload.MAX_PAYLOAD_BYTES.
_SIGNING_KEY = crypto.generate_keypair()
PAYLOAD = crypto.sign_payload(
    Payload(
        owner="cuties :3",
        website="https://example.com",
        socials=["https://social.example/user", "https://fb.example/cuties"],
        email="contact@example.com",
        message="please dont steal my art",
        identifier="id-001",
    ),
    _SIGNING_KEY.private_pem,
)


def photo_paths(limit: int | None = None) -> list[str]:
    paths = sorted(glob.glob(os.path.join(PHOTO_DIR, "*.jpg")))
    if limit is not None:
        paths = paths[:limit]
    return paths


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: full robustness battery (deselect with -m 'not slow')"
    )
    config.addinivalue_line(
        "markers", "photo(name): run against a specific sample photo"
    )


@pytest.fixture(scope="session")
def payload() -> Payload:
    return PAYLOAD


@pytest.fixture(scope="session")
def photo_paths_fixture() -> list[str]:
    paths = photo_paths()
    if not paths:
        pytest.skip(f"no sample photos in {PHOTO_DIR}")
    return paths


@pytest.fixture(scope="session")
def first_photo(photo_paths_fixture) -> str:
    return photo_paths_fixture[0]


@pytest.fixture(scope="session")
def first_photo_img(first_photo) -> np.ndarray:
    img = cv2.imread(first_photo, cv2.IMREAD_COLOR)
    if img is None:
        pytest.skip(f"could not read {first_photo}")
    return img


@pytest.fixture(scope="session")
def watermarked(first_photo_img, payload) -> np.ndarray:
    """Watermarked version of the first sample photo (embed once per session)."""
    from watermark_core.image import embed_array

    wm, _frm = embed_array(first_photo_img, payload)
    return wm
