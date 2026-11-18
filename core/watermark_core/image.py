"""Image watermarking API: embed/decode payloads in PNG/JPEG/WebP/BMP."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import crypto, engine, frame as frame_mod, spec
from .payload import Payload, PayloadError


class ImageError(RuntimeError):
    pass


# --------------------------------------------------------------------- decode
@dataclass
class DecodeResult:
    found: bool
    confidence: float = 0.0
    payload: Payload | None = None
    payload_bytes: bytes | None = None
    verify: crypto.VerifyResult | None = None
    rs_corrections: int = 0
    mean_soft: float = 0.0
    scale: float = 1.0
    angle: float = 0.0
    offset: tuple[int, int] = (0, 0)
    error: str | None = None
    engine: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "confidence": round(self.confidence, 4),
            "payload": self.payload.summary() if self.payload else None,
            "signature": None
            if self.verify is None
            else {
                "present": self.verify.has_signature,
                "valid": self.verify.signature_valid,
                "key_id_match": self.verify.key_id_match,
                "pubkey_source": self.verify.pubkey_source,
                "error": self.verify.error,
            },
            "rs_corrections": self.rs_corrections,
            "mean_soft": round(self.mean_soft, 4),
            "scale": self.scale,
            "angle": self.angle,
            "offset": list(self.offset),
            "error": self.error,
        }


def _to_y(img: np.ndarray) -> tuple[np.ndarray, tuple[int, ...] | None]:
    """Return (Y float64 0..255, color conversion kind or None)."""
    if img.ndim == 2:
        return img.astype(np.float64), None
    if img.ndim == 3 and img.shape[2] == 3:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        return ycrcb[:, :, 0].astype(np.float64), "bgr"
    if img.ndim == 3 and img.shape[2] == 4:
        # Alpha never affects luma. OpenCV 5.0 removed COLOR_BGRA2YCrCb, so
        # convert the BGR plane directly and keep alpha in `kind` for write-back.
        ycrcb = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2YCrCb)
        return ycrcb[:, :, 0].astype(np.float64), "bgra"
    raise ImageError(f"unsupported image shape {img.shape}")


def _from_y(Y: np.ndarray, kind: tuple[int, ...] | None, original: np.ndarray) -> np.ndarray:
    Y8 = np.clip(np.rint(Y), 0, 255).astype(np.uint8)
    if kind is None:
        return Y8
    if original.ndim == 3 and original.shape[2] == 3:
        ycrcb = cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = Y8
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    # 4-channel: swap Y on the BGR plane, then reattach untouched alpha.
    ycrcb = cv2.cvtColor(original[:, :, :3], cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = Y8
    bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return np.dstack([bgr, original[:, :, 3]])


# ---------------------------------------------------------------------- embed
def embed_array(
    img: np.ndarray,
    payload: Payload,
    *,
    delta_scale: float = 1.0,
    s_min: float = spec.S_MIN,
    t_busy: float = spec.T_BUSY_ENC,
) -> tuple[np.ndarray, frame_mod.Frame]:
    """Embed ``payload`` into an image array. Returns (new image, frame)."""
    data = payload.serialize()
    frm = frame_mod.build_frame(data)
    Y, kind = _to_y(img)
    Y2 = engine.embed_y(Y, frm, delta=spec.DELTA * delta_scale, s_min=s_min, t_busy=t_busy)
    return _from_y(Y2, kind, img), frm


def embed_bytes(
    img_bytes: bytes,
    payload: Payload,
    *,
    delta_scale: float = 1.0,
) -> tuple[bytes, str]:
    """Embed into encoded image bytes; returns (encoded bytes, extension)."""
    img = decode_file_bytes(img_bytes)
    out, _ = embed_array(img, payload, delta_scale=delta_scale)
    ext = _sniff_ext(img_bytes)
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, 95]
    ok, buf = cv2.imencode(ext if ext != ".jpeg" else ".jpg", out, params)
    if not ok:
        raise ImageError("failed to encode output image")
    return buf.tobytes(), ext


def embed_file(
    src: str,
    dst: str,
    payload: Payload,
    *,
    delta_scale: float = 1.0,
) -> dict[str, Any]:
    with open(src, "rb") as f:
        data, ext = embed_bytes(f.read(), payload, delta_scale=delta_scale)
    with open(dst, "wb") as f:
        f.write(data)
    return {"output": dst, "bytes": len(data), "ext": ext}


# ---------------------------------------------------------------------- decode
def decode_bytes(
    img_bytes: bytes,
    *,
    scales: tuple[float, ...] = (1.0,),
    angles: tuple[float, ...] = (0.0,),
    provided_pubkey: bytes | None = None,
    auto: bool = False,
) -> DecodeResult:
    img = decode_file_bytes(img_bytes)
    return decode_array(
        img,
        scales=scales,
        angles=angles,
        provided_pubkey=provided_pubkey,
        auto=auto,
    )


def decode_array(
    img: np.ndarray,
    *,
    scales: tuple[float, ...] = (1.0,),
    angles: tuple[float, ...] = (0.0,),
    provided_pubkey: bytes | None = None,
    auto: bool = False,
) -> DecodeResult:
    Y, _ = _to_y(img)
    res = engine.decode_y(Y, scales=scales, angles=angles)
    if not res.found and auto:
        # broader search: scale + slight rotation hypotheses
        res = engine.decode_y(
            Y,
            scales=(1.0, 4 / 3, 1.5, 2.0),
            angles=(0.0, 1.0, -1.0, 2.0, -2.0),
        )
    out = DecodeResult(
        found=res.found,
        confidence=res.confidence,
        rs_corrections=res.rs_corrections,
        mean_soft=res.mean_soft,
        scale=res.scale,
        angle=res.angle,
        offset=res.offset,
        error=res.error,
        engine={
            "b": res.b,
            "shift": res.shift,
            "attempts": res.attempts,
        },
    )
    if res.found and res.payload_bytes is not None:
        out.payload_bytes = res.payload_bytes
        try:
            out.payload = Payload.parse(res.payload_bytes)
        except PayloadError as exc:
            out.error = f"payload parse failed: {exc}"
            out.found = False
            return out
        out.verify = crypto.verify_payload_bytes(res.payload_bytes, provided_pubkey)
    return out


def decode_file(path: str, **kwargs: Any) -> DecodeResult:
    with open(path, "rb") as f:
        return decode_bytes(f.read(), **kwargs)


# ----------------------------------------------------------------------- misc
def decode_file_bytes(data: bytes) -> np.ndarray:
    if len(data) < 8:
        raise ImageError("file too small")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageError("could not decode image (unsupported or corrupt)")
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def _sniff_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] == b"BM":
        return ".bmp"
    return ".png"
