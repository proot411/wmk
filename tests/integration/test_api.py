"""API tests: FastAPI endpoints, input validation, and failure behaviour.

Uses httpx's ASGI transport so no server process is needed.  Every case that
should be a 4xx is asserted to be a 4xx - malformed input must never produce
a 500 or leak a stack trace.
"""
from __future__ import annotations

import base64
import io
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "core"))

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from watermark_core.api import app  # noqa: E402
from watermark_core import crypto  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)


@pytest.fixture(scope="module")
def sample_png(first_photo_img) -> bytes:
    ok, buf = cv2.imencode(".png", first_photo_img)
    assert ok
    return buf.tobytes()


def _files(data: bytes, name: str = "in.png") -> dict:
    return {"file": (name, data, "application/octet-stream")}


def test_health():
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["storage"] == "none (stateless, no database)"


def test_openapi_lists_required_routes():
    r = client.get("/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    for p in ("/api/v1/encode/image", "/api/v1/decode/image",
              "/api/v1/verify/image"):
        assert p in paths, f"missing route {p}"


def test_index_serves_html_to_browsers():
    """Accept: text/html gets the styled page that mirrors the Android app."""
    r = client.get("/", headers={"Accept": "text/html,application/xhtml+xml"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "WMK Studio" in r.text
    assert "OFFLINE" in r.text
    assert "/api/v1/health" in r.text


def test_index_has_encode_decode_forms():
    """The try-it section is a real UI: two forms posting to the API, no curl."""
    r = client.get("/", headers={"Accept": "text/html"})
    html = r.text
    assert 'id="encode-form"' in html
    assert 'id="decode-form"' in html
    # forms call the image endpoints directly from the page
    assert "/api/v1/encode/image" in html
    assert "/api/v1/decode/image" in html
    # the old copyable curl blocks are gone
    assert 'class="copy"' not in html
    assert "curl -s -X POST" not in html
    # required inputs the JS validates
    for fid in ("enc-file", "enc-owner", "dec-file", "dec-key",
                "enc-run", "dec-run", "enc-v", "dec-v", "sig-v"):
        assert f'id="{fid}"' in html, fid


def test_index_serves_json_to_api_clients():
    """Default clients (curl, SDKs) still get the machine-readable index."""
    r = client.get("/", headers={"Accept": "*/*"})
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "watermark-api"
    assert body["health"] == "/api/v1/health"
    assert "POST /api/v1/encode/image" in body["endpoints"]


def test_index_fonts_are_served():
    r = client.get("/static/fonts/plex_mono_regular.ttf")
    assert r.status_code == 200
    assert len(r.content) > 100_000  # a real TTF, not a placeholder
    # TTF magic number
    assert r.content[:4] in (b"\x00\x01\x00\x00", b"true", b"OTTO")


def test_encode_decode_verify_roundtrip(sample_png):
    r = client.post(
        "/api/v1/encode/image",
        files=_files(sample_png),
        data={
            "owner": "cuties :3",
            "website": "https://example.com",
            "socials": "https://social.example/user,https://fb.example/x",
            "email": "contact@example.com",
            "message": "hello",
            "identifier": "id-001",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["signed"] is False
    assert body["psnr"] >= 30
    wm = base64.b64decode(body["image_base64"])
    assert len(wm) > 1000

    r2 = client.post("/api/v1/decode/image", files=_files(wm, "wm.png"))
    assert r2.status_code == 200, r2.text
    d = r2.json()
    assert d["found"] is True
    assert d["payload"]["owner"] == "cuties :3"
    assert d["payload"]["identifier"] == "id-001"
    # the API must warn that extracted URLs are inert
    assert d["warning"] is not None and "does not open" in d["warning"]


def test_encode_image_file_returns_raw_bytes(sample_png):
    r = client.post(
        "/api/v1/encode/image/file",
        files=_files(sample_png),
        data={"owner": "alice", "identifier": "x1"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/")
    assert len(r.content) > 1000


def test_encode_requires_owner(sample_png):
    r = client.post("/api/v1/encode/image", files=_files(sample_png),
                    data={"website": "https://x.example"})
    assert r.status_code == 422


def test_encode_rejects_non_image():
    r = client.post("/api/v1/encode/image",
                    files=_files(b"this is definitely not an image"),
                    data={"owner": "alice"})
    assert r.status_code == 422
    assert "detail" in r.json()


def test_encode_rejects_empty_file():
    r = client.post("/api/v1/encode/image", files=_files(b""),
                    data={"owner": "alice"})
    assert r.status_code == 400


def test_encode_rejects_wrong_extension():
    r = client.post("/api/v1/encode/image",
                    files=_files(b"MZ\x90\x00", "evil.exe"),
                    data={"owner": "alice"})
    assert r.status_code == 415


def test_encode_rejects_oversized_file():
    from watermark_core.api import MAX_IMAGE_BYTES

    # one byte over the cap; the body is never parsed
    class Big:
        filename = "big.png"

    r = client.post(
        "/api/v1/encode/image",
        files={"file": ("big.png", b"\x89PNG" + b"\x00" * (MAX_IMAGE_BYTES + 1),
                        "image/png")},
        data={"owner": "alice"},
    )
    assert r.status_code == 413


def test_decode_on_non_image_is_422_not_500():
    r = client.post("/api/v1/decode/image", files=_files(b"\x00" * 64))
    assert r.status_code == 422


def test_verify_reports_absent_signature(sample_png):
    r = client.post("/api/v1/verify/image", files=_files(sample_png))
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is False
    assert body["has_signature"] is False
    assert body["signature_valid"] is None


def test_verify_distinguishes_unsigned_payload(sample_png):
    """An unsigned but valid payload: found=True, signature_valid=None."""
    from watermark_core.image import embed_array
    from watermark_core.payload import Payload

    img = cv2.imdecode(np.frombuffer(sample_png, np.uint8), cv2.IMREAD_COLOR)
    wm, _ = embed_array(img, Payload(owner="bob", identifier="b1"))
    ok, buf = cv2.imencode(".png", wm)
    r = client.post("/api/v1/verify/image", files=_files(buf.tobytes()))
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True
    assert body["has_signature"] is False
    assert body["signature_valid"] is None
    assert body["payload"]["owner"] == "bob"


def test_verify_rejects_bad_pubkey_hex(sample_png):
    r = client.post("/api/v1/verify/image", files=_files(sample_png),
                    data={"pubkey": "zzzz"})
    assert r.status_code == 422


def test_verify_rejects_wrong_length_pubkey(sample_png):
    r = client.post("/api/v1/verify/image", files=_files(sample_png),
                    data={"pubkey": "abcd"})
    assert r.status_code == 422


def test_api_never_accepts_private_key_material(sample_png):
    """No endpoint takes a private key; posting one must not sign anything."""
    kp = crypto.generate_keypair()
    r = client.post(
        "/api/v1/encode/image",
        files=_files(sample_png),
        data={"owner": "alice", "private_key": kp.private_pem.decode()},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["signed"] is False  # the field was ignored, not honoured


def test_decode_garbage_json_shape(sample_png):
    r = client.post("/api/v1/decode/image", files=_files(sample_png))
    body = r.json()
    assert "found" in body and "error" in body
