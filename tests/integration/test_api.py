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
    # multi-select input + the batch "download all" button
    i = html.index('id="enc-file"')
    enc_input = html[html.rindex("<input", 0, i):html.index(">", i)]
    assert "multiple" in enc_input, enc_input
    assert 'id="enc-dl-zip"' in html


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


# --------------------------------------------------------------- batch encode
def _batch(pairs: list[tuple[str, bytes]]) -> list:
    """Repeated ``file`` parts.  httpx wants the top-level list-of-pairs
    form; ``{"file": [tuple, tuple]}`` is not encodable (0.28)."""
    return [("file", (n, b, "application/octet-stream")) for n, b in pairs]


def test_encode_single_file_keeps_legacy_flat_shape(sample_png):
    """One file in → the original flat object, never a results[] wrapper."""
    r = client.post("/api/v1/encode/image", files=_files(sample_png),
                    data={"owner": "alice"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "results" not in body and "count" not in body
    assert "image_base64" in body and body["filename"].endswith("_watermarked.png")


def test_encode_batch_three_files_roundtrip(sample_png):
    r = client.post(
        "/api/v1/encode/image",
        files=_batch([(f"art_{i}.png", sample_png) for i in range(3)]),
        data={"owner": "batch owner", "identifier": "b-42"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 3 and body["ok"] == 3 and body["errors"] == 0
    assert len(body["results"]) == 3
    for i, entry in enumerate(body["results"]):
        assert entry["ok"] is True
        assert entry["index"] == i
        assert entry["input"] == f"art_{i}.png"
        assert entry["filename"] == f"art_{i}_watermarked.png"
        assert entry["psnr"] >= 30
        assert entry["content_type"] == "image/png"
        assert len(base64.b64decode(entry["image_base64"])) > 1000

    # every output decodes to the shared payload
    wm = base64.b64decode(body["results"][2]["image_base64"])
    d = client.post("/api/v1/decode/image", files=_files(wm, "wm.png")).json()
    assert d["found"] is True
    assert d["payload"]["owner"] == "batch owner"
    assert d["payload"]["identifier"] == "b-42"


def test_encode_batch_reports_per_file_failure(sample_png):
    """One corrupt file must not sink the batch; it fails in place."""
    r = client.post(
        "/api/v1/encode/image",
        files=_batch([("good.png", sample_png), ("broken.png", b"\x00" * 64)]),
        data={"owner": "alice"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 2 and body["ok"] == 1 and body["errors"] == 1
    good, bad = body["results"]
    assert good["ok"] is True and "image_base64" in good
    assert bad["ok"] is False
    assert bad["kind"] == "encode_failed"
    assert bad["detail"] and "could not decode" in bad["detail"]


def test_encode_batch_rejects_too_many_files():
    """65 > MAX_BATCH_FILES (64): rejected before any file is read."""
    pairs = [(f"{i}.png", b"x") for i in range(65)]
    r = client.post("/api/v1/encode/image", files=_batch(pairs),
                    data={"owner": "alice"})
    assert r.status_code == 413
    assert r.json()["kind"] == "too_many"
    assert "64" in r.json()["detail"]


def test_encode_batch_validates_payload_before_files(sample_png):
    """A missing owner is a 422 for the whole batch, files untouched."""
    r = client.post("/api/v1/encode/image",
                    files=_batch([("a.png", sample_png), ("b.png", sample_png)]),
                    data={})
    assert r.status_code == 422


def test_encode_file_batch_returns_zip(sample_png):
    import io as _io
    import zipfile

    r = client.post(
        "/api/v1/encode/image/file",
        files=_batch([("one.png", sample_png), ("two.jpg", sample_png)]),
        data={"owner": "alice"},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/zip")
    assert r.headers["x-watermark-count"] == "2"
    with zipfile.ZipFile(_io.BytesIO(r.content)) as zf:
        names = zf.namelist()
        assert names == ["one_watermarked.png", "two_watermarked.jpg"]
        assert len(zf.read(names[0])) > 1000


def test_encode_file_batch_keeps_failures_in_archive(sample_png):
    import io as _io
    import zipfile

    r = client.post(
        "/api/v1/encode/image/file",
        files=_batch([("good.png", sample_png), ("bad.png", b"junk")]),
        data={"owner": "alice"},
    )
    assert r.status_code == 200, r.text
    assert r.headers["x-watermark-failed"] == "1"
    with zipfile.ZipFile(_io.BytesIO(r.content)) as zf:
        assert "good_watermarked.png" in zf.namelist()
        assert "FAILED.txt" in zf.namelist()
        assert "bad.png" in zf.read("FAILED.txt").decode()


def test_encode_file_single_still_raw_bytes(sample_png):
    """The single-file path of /file is unchanged: raw image, not a ZIP."""
    r = client.post("/api/v1/encode/image/file", files=_files(sample_png),
                    data={"owner": "alice"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/")
    assert r.content[:2] in (b"\x89P", b"\xff\xd8")  # PNG or JPEG magic


def test_encode_too_small_image_is_422_not_500():
    """EngineError (payload does not fit) is a client error, never a 500."""
    ok, buf = cv2.imencode(".png", np.zeros((64, 64, 3), np.uint8))
    assert ok
    r = client.post("/api/v1/encode/image", files=_files(buf.tobytes()),
                    data={"owner": "alice"})
    assert r.status_code == 422
    assert r.json()["kind"] == "encode_failed"
    assert "too small" in r.json()["detail"]


def test_encode_batch_too_small_file_fails_in_place(sample_png):
    ok, buf = cv2.imencode(".png", np.zeros((64, 64, 3), np.uint8))
    r = client.post(
        "/api/v1/encode/image",
        files=_batch([("big.png", sample_png), ("tiny.png", buf.tobytes())]),
        data={"owner": "alice"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] == 1 and body["errors"] == 1
    assert body["results"][1]["ok"] is False
    assert "too small" in body["results"][1]["detail"]
