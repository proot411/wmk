"""FastAPI application: offline watermark encode / decode / verify endpoints.

Design notes
------------
* Everything runs in-process: no database, no external service, no network
  egress.  Uploaded bytes are validated before any decoding happens and a
  malformed image or payload produces a 4xx, never a 500.
* Private keys are **never** accepted by this API.  Signing happens offline
  through the CLI (``wmark encode --key ...``); the API only verifies with a
  caller-supplied public key.
* Extracted URLs / emails are returned as inert strings: the API never opens,
  fetches, or renders them.
* Long video jobs are bounded by ``MAX_VIDEO_FRAMES`` so a request cannot
  exhaust the worker.
"""
from __future__ import annotations

import io
import os
import tempfile
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, crypto
from .image import ImageError, decode_bytes, embed_array, embed_bytes
from .payload import Payload, PayloadError, validate_for_embedding
from .quality import quality_report

MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_VIDEO_BYTES = 512 * 1024 * 1024
MAX_VIDEO_FRAMES = 300
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mkv", ".webm"}

# Static web index (single HTML file + the Plex fonts the Android app ships).
_WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
_INDEX_PATH = os.path.join(_WEB_DIR, "index.html")

app = FastAPI(
    title="Watermark API",
    version=__version__,
    description=(
        "Offline invisible watermarking for images and video. "
        "Encode embeds a self-contained payload; decode extracts it; "
        "verify checks an Ed25519 signature without any network access."
    ),
)


class ErrorBody(BaseModel):
    detail: str
    kind: str = "error"


def _err(status: int, detail: str, kind: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": detail, "kind": kind})


def _ext(name: Optional[str]) -> str:
    return os.path.splitext(name or "")[1].lower()


async def _read_upload(file: UploadFile, limit: int) -> bytes:
    if file.filename:
        e = _ext(file.filename)
        if e and e not in ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS:
            raise HTTPException(status_code=415, detail=f"unsupported file type {e}")
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="file too large")
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    return data


def _payload_from_form(
    owner: str,
    website: str,
    socials: Optional[str],
    email: str,
    message: str,
    identifier: str,
) -> Payload:
    if not owner or not owner.strip():
        raise HTTPException(status_code=422, detail="owner is required")
    social_list = [s.strip() for s in (socials or "").split(",") if s.strip()]
    p = Payload(
        owner=owner.strip(),
        website=(website or "").strip(),
        socials=social_list,
        email=(email or "").strip(),
        message=message or "",
        identifier=identifier or "",
    )
    try:
        validate_for_embedding(p)
    except PayloadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return p


def _pubkey(hex_or_bytes: Optional[str]) -> Optional[bytes]:
    if not hex_or_bytes:
        return None
    text = hex_or_bytes.strip()
    try:
        raw = bytes.fromhex(text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="pubkey must be hex") from exc
    if len(raw) != 32:
        raise HTTPException(status_code=422, detail="pubkey must be 32 bytes")
    return raw


# --------------------------------------------------------------------- routes
# Fonts for the HTML index.  Mounted before "/" so /static/* never shadows it.
if os.path.isdir(os.path.join(_WEB_DIR, "static")):
    app.mount(
        "/static",
        StaticFiles(directory=os.path.join(_WEB_DIR, "static")),
        name="static",
    )


def _service_index() -> dict[str, Any]:
    """Machine-readable index (JSON) — what API clients and curl get."""
    return {
        "service": "watermark-api",
        "version": __version__,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/api/v1/health",
        "endpoints": {
            "POST /api/v1/encode/image": "embed payload (unsigned; sign offline with wmark --key)",
            "POST /api/v1/encode/image/file": "embed payload, raw image bytes out",
            "POST /api/v1/encode/video": "embed payload across video frames",
            "POST /api/v1/decode/image": "extract + verify from an image",
            "POST /api/v1/decode/video": "extract + verify from a video",
            "POST /api/v1/verify/image": "signature verdict only",
        },
        "note": "Stateless: no database, no uploads retained, no private keys accepted.",
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> Any:
    """Service index — the base URL is not a dead end.

    Browsers (``Accept: text/html``) get the styled HTML page that mirrors the
    Android app's design; every other client gets the JSON service index.
    """
    accept = (request.headers.get("accept") or "").lower()
    if "text/html" in accept and os.path.isfile(_INDEX_PATH):
        with open(_INDEX_PATH, "r", encoding="utf-8") as fh:
            return HTMLResponse(fh.read())
    return JSONResponse(content=_service_index())


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    from .video import have_ffmpeg

    return {
        "status": "ok",
        "version": __version__,
        "ffmpeg": have_ffmpeg(),
        "storage": "none (stateless, no database)",
    }


@app.post("/api/v1/encode/image")
async def encode_image(
    file: UploadFile = File(...),
    owner: str = Form(...),
    website: str = Form(""),
    socials: Optional[str] = Form(None),
    email: str = Form(""),
    message: str = Form(""),
    identifier: str = Form(""),
) -> JSONResponse:
    """Embed a payload into an image; returns base64 + quality metrics.

    Use ``/encode/image/file`` when you want the raw image bytes instead.
    """
    data = await _read_upload(file, MAX_IMAGE_BYTES)
    payload = _payload_from_form(owner, website, socials, email, message, identifier)

    # NOTE: signing requires a private key, which this API deliberately does
    # not accept.  Unsigned payloads are still fully self-describing; sign
    # offline with `wmark encode --key ...`.
    try:
        img = _decode_image(data)
        wm, frm = embed_array(img, payload)
    except (ImageError, PayloadError, ValueError) as exc:
        return _err(422, str(exc), "encode_failed")
    except MemoryError:
        return _err(507, "image too large to process", "resource")

    ok, buf = cv2.imencode(_sniff_out_ext(file.filename), wm)
    if not ok:
        return _err(500, "could not encode output image", "encode_failed")
    q = quality_report(img, wm)
    return JSONResponse(
        content=_json_response(buf.tobytes(), q, frm, payload, file.filename),
        headers={"X-Watermark-Frames": str(frm.L), "X-Watermark-Bits": str(frm.b)},
    )


def _sniff_out_ext(name: Optional[str]) -> str:
    e = _ext(name)
    if e in ALLOWED_IMAGE_EXTS:
        return e if e != ".jpeg" else ".jpg"
    return ".png"


def _out_name(name: Optional[str]) -> str:
    base = os.path.basename(name or "image")
    stem, ext = os.path.splitext(base)
    return f"{stem}_watermarked{ext or '.png'}"


def _decode_image(data: bytes) -> np.ndarray:
    if len(data) < 8:
        raise ImageError("file too small")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageError("could not decode image (unsupported or corrupt)")
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise ImageError(f"unsupported image shape {img.shape}")


def _json_response(
    out_bytes: bytes, q: dict, frm: Any, payload: Payload, filename: Optional[str]
) -> dict[str, Any]:
    # The image bytes go out as the raw body via a second endpoint style; for
    # JSON we return base64 so clients can choose.
    import base64

    return {
        "image_base64": base64.b64encode(out_bytes).decode("ascii"),
        "content_type": "image/png",
        "bytes": len(out_bytes),
        "psnr": round(q["psnr"], 2),
        "ssim": round(q["ssim"], 4),
        "frame_bits": int(frm.L),
        "payload_bytes": len(payload.serialize()),
        "signed": payload.has_signature,
        "filename": _out_name(filename),
    }


@app.post("/api/v1/encode/image/file")
async def encode_image_file(
    file: UploadFile = File(...),
    owner: str = Form(...),
    website: str = Form(""),
    socials: Optional[str] = Form(None),
    email: str = Form(""),
    message: str = Form(""),
    identifier: str = Form(""),
) -> JSONResponse:
    """Same as ``/encode/image`` but returns raw image bytes (for <img src>)."""
    data = await _read_upload(file, MAX_IMAGE_BYTES)
    payload = _payload_from_form(owner, website, socials, email, message, identifier)
    try:
        img = _decode_image(data)
        wm, frm = embed_array(img, payload)
    except (ImageError, PayloadError, ValueError) as exc:
        return _err(422, str(exc), "encode_failed")
    ext = _sniff_out_ext(file.filename)
    ok, buf = cv2.imencode(ext, wm)
    if not ok:
        return _err(500, "could not encode output image", "encode_failed")
    from fastapi.responses import Response

    return Response(
        content=buf.tobytes(),
        media_type="image/png" if ext == ".png" else f"image/{ext.lstrip('.')}",
        headers={"Content-Disposition": f'attachment; filename="{_out_name(file.filename)}"'},
    )


@app.post("/api/v1/decode/image")
async def decode_image(
    file: UploadFile = File(...),
    pubkey: Optional[str] = Form(None),
    auto: bool = Form(False),
) -> JSONResponse:
    """Extract the payload from an image (never opens extracted URLs)."""
    data = await _read_upload(file, MAX_IMAGE_BYTES)
    key = _pubkey(pubkey)
    try:
        res = decode_bytes(data, auto=auto, provided_pubkey=key)
    except (ImageError, ValueError) as exc:
        return _err(422, str(exc), "decode_failed")
    except MemoryError:
        return _err(507, "image too large to process", "resource")
    body = res.summary()
    body["warning"] = _inert_warning(res)
    return JSONResponse(content=body)


def _inert_warning(res: Any) -> Optional[str]:
    if res.payload is None:
        return None
    if res.payload.website or res.payload.email:
        return (
            "Extracted fields are inert text. This service does not open, "
            "fetch, or render URLs or email addresses."
        )
    return None


@app.post("/api/v1/verify/image")
async def verify_image(
    file: UploadFile = File(...),
    pubkey: Optional[str] = Form(None),
    auto: bool = Form(False),
) -> JSONResponse:
    """Extraction + signature verification in one call.

    Distinguishes three outcomes in the response:
      ``found``           - a payload was extracted at all,
      ``has_signature``   - it carries a signature,
      ``signature_valid`` - the signature verifies against the given key.
    """
    data = await _read_upload(file, MAX_IMAGE_BYTES)
    key = _pubkey(pubkey)
    try:
        res = decode_bytes(data, auto=auto, provided_pubkey=key)
    except (ImageError, ValueError) as exc:
        return _err(422, str(exc), "decode_failed")

    if not res.found:
        return JSONResponse(
            content={
                "found": False,
                "has_signature": False,
                "signature_valid": None,
                "error": res.error or "no watermark detected",
                "confidence": round(res.confidence, 4),
            }
        )
    v = res.verify
    return JSONResponse(
        content={
            "found": True,
            "confidence": round(res.confidence, 4),
            "payload": res.payload.summary() if res.payload else None,
            "has_signature": bool(v and v.has_signature),
            "signature_valid": None if v is None else v.signature_valid,
            "pubkey_source": None if v is None else v.pubkey_source,
            "key_id_match": None if v is None else v.key_id_match,
            "error": None if (v is None or v.valid) else v.error,
            "warning": _inert_warning(res),
        }
    )


@app.post("/api/v1/encode/video")
async def encode_video(
    file: UploadFile = File(...),
    owner: str = Form(...),
    website: str = Form(""),
    socials: Optional[str] = Form(None),
    email: str = Form(""),
    message: str = Form(""),
    identifier: str = Form(""),
) -> JSONResponse:
    from .video import VideoError, embed_video, have_ffmpeg, probe

    if not have_ffmpeg():
        return _err(501, "ffmpeg not available on this host", "unsupported")
    data = await _read_upload(file, MAX_VIDEO_BYTES)
    payload = _payload_from_form(owner, website, socials, email, message, identifier)

    with tempfile.TemporaryDirectory(prefix="wmark-api-") as td:
        src = os.path.join(td, "in" + (_ext(file.filename) or ".mp4"))
        dst = os.path.join(td, "out.mp4")
        with open(src, "wb") as f:
            f.write(data)
        try:
            info = probe(src)
        except VideoError as exc:
            return _err(422, str(exc), "probe_failed")
        if info.frames > MAX_VIDEO_FRAMES:
            return _err(
                413,
                f"video has {info.frames} frames; limit is {MAX_VIDEO_FRAMES}",
                "too_large",
            )
        try:
            out = embed_video(src, dst, payload, max_frames=MAX_VIDEO_FRAMES)
        except VideoError as exc:
            return _err(422, str(exc), "encode_failed")
        with open(dst, "rb") as f:
            out_bytes = f.read()

    from fastapi.responses import Response

    return Response(
        content=out_bytes,
        media_type="video/mp4",
        headers={
            "Content-Disposition": 'attachment; filename="watermarked.mp4"',
            "X-Watermark-Frames": str(out["frames"]),
            "X-Watermark-Audio-Copied": str(out["audio_copied"]).lower(),
        },
    )


@app.post("/api/v1/decode/video")
async def decode_video_route(
    file: UploadFile = File(...),
    pubkey: Optional[str] = Form(None),
    max_frames: int = Form(12),
    auto: bool = Form(False),
) -> JSONResponse:
    from .video import VideoError, decode_video, have_ffmpeg

    if not have_ffmpeg():
        return _err(501, "ffmpeg not available on this host", "unsupported")
    data = await _read_upload(file, MAX_VIDEO_BYTES)
    key = _pubkey(pubkey)
    max_frames = max(1, min(max_frames, MAX_VIDEO_FRAMES))

    with tempfile.TemporaryDirectory(prefix="wmark-api-") as td:
        src = os.path.join(td, "in" + (_ext(file.filename) or ".mp4"))
        with open(src, "wb") as f:
            f.write(data)
        try:
            res = decode_video(src, max_frames=max_frames, auto=auto,
                               provided_pubkey=key)
        except VideoError as exc:
            return _err(422, str(exc), "decode_failed")
    return JSONResponse(content=res.summary())


@app.exception_handler(Exception)
async def unhandled(request, exc):  # type: ignore[no-untyped-def]
    """Never leak a stack trace; malformed input must not crash the service."""
    return _err(500, "internal error", "internal")
