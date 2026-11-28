"""Alteration battery for the watermark robustness benchmark.

Every transform is a pure function

    fn(img, rng, **params) -> (result, meta)

where ``img`` is the BGR uint8 array of the watermarked image (or ``None`` for
byte-level transforms such as format conversion, which receive ``wm_bytes``
instead via the ``byte_level`` flag).  ``result`` is either a uint8 array
(saved losslessly as PNG so the tested effect is isolated) or raw file bytes
(the exact bytes handed to the decoder, for JPEG / WebP / screenshot-capture
tests).  ``meta`` records everything the report needs:

    out_ext      extension of the evidence file ("png" / "jpg" / "webp")
    same_geometry  True when the pixel grid is unchanged (BER is meaningful)
    params       exact numerical parameters (also merged into the record)

All randomness goes through ``rng`` (numpy Generator) so every stochastic
test is reproducible from its recorded seed.
"""
from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

CaseFn = Callable[..., tuple[Any, dict[str, Any]]]

# --------------------------------------------------------------------- helpers


def _jpg(img: np.ndarray, q: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


def _webp(img: np.ndarray, q: int) -> bytes:
    ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, int(q)])
    if not ok:
        raise RuntimeError("webp encode failed")
    return buf.tobytes()


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


_INTERP = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
    "area": cv2.INTER_AREA,
}


def _m(geo: bool, ext: str, **params: Any) -> dict[str, Any]:
    return {"same_geometry": geo, "out_ext": ext, "params": params}


# ----------------------------------------------------------------- A. jpeg
def jpeg(img: np.ndarray, rng: np.random.Generator, *, q: int) -> tuple[Any, dict]:
    return _jpg(img, q), _m(True, "jpg", encoder="opencv", quality=int(q),
                            note="cv2.imencode default 4:2:0 subsampling")


# ------------------------------------------------------------ baseline (no-op)
def identity(img: np.ndarray, rng: np.random.Generator) -> tuple[Any, dict]:
    """Pristine watermarked image, re-saved losslessly (control case)."""
    return _png(img), _m(True, "png", op="identity")


# --------------------------------------------------------------- B. resizing
def resize(img: np.ndarray, rng: np.random.Generator, *, factor: float,
           method: str = "lanczos", mode: str = "down") -> tuple[Any, dict]:
    h, w = img.shape[:2]
    interp = _INTERP[method]
    nw, nh = max(1, int(round(w * factor))), max(1, int(round(h * factor)))
    small = cv2.resize(img, (nw, nh), interpolation=interp)
    if mode == "up_after_down":
        out = cv2.resize(small, (w, h), interpolation=interp)
        return out, _m(False, "png", factor=factor, method=method, mode=mode,
                       intermediate=f"{nw}x{nh}")
    return small, _m(False, "png", factor=factor, method=method, mode=mode,
                     out_size=f"{nw}x{nh}")


# ---------------------------------------------------------------- C. cropping
CROP_POSITIONS = ("center", "tl", "tr", "bl", "br")


def crop(img: np.ndarray, rng: np.random.Generator, *, keep: float,
         position: str = "center") -> tuple[Any, dict]:
    """Keep ``keep`` of each dimension (area kept = keep^2), anchored at
    ``position`` (corner crops keep that corner; random uses ``rng``)."""
    h, w = img.shape[:2]
    ch, cw = max(1, int(round(h * keep))), max(1, int(round(w * keep)))
    if position == "center":
        y0, x0 = (h - ch) // 2, (w - cw) // 2
    elif position == "random":
        y0 = int(rng.integers(0, h - ch + 1)) if h > ch else 0
        x0 = int(rng.integers(0, w - cw + 1)) if w > cw else 0
    else:
        y0 = 0 if position in ("tl", "tr") else h - ch
        x0 = 0 if position in ("tl", "bl") else w - cw
    out = img[y0:y0 + ch, x0:x0 + cw]
    return out, _m(False, "png", keep=keep, position=position,
                   rect=f"x={x0},y={y0},w={cw},h={ch}",
                   out_size=f"{cw}x{ch}")


def square(img: np.ndarray, rng: np.random.Generator, *, size: int | None = None,
           position: str = "center") -> tuple[Any, dict]:
    """Profile-picture pipeline step 1: centre square crop, optional resize
    to ``size`` x ``size`` (bilinear-free: INTER_AREA downscale)."""
    h, w = img.shape[:2]
    s = min(h, w)
    if position == "center":
        y0, x0 = (h - s) // 2, (w - s) // 2
    elif position == "top":
        y0, x0 = 0, (w - s) // 2
    else:
        y0, x0 = h - s, (w - s) // 2
    out = img[y0:y0 + s, x0:x0 + s]
    if size:
        out = cv2.resize(out, (int(size), int(size)), interpolation=cv2.INTER_AREA)
    return out, _m(False, "png", square_of=f"{w}x{h}", position=position,
                   size=int(size) if size else s,
                   out_size=f"{out.shape[1]}x{out.shape[0]}")


# ---------------------------------------------------------------- D. rotation
def rotate(img: np.ndarray, rng: np.random.Generator, *, degrees: float,
           expand: bool = False) -> tuple[Any, dict]:
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), float(degrees), 1.0)
    if expand:
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw = int(h * sin + w * cos)
        nh = int(h * cos + w * sin)
        M[0, 2] += nw / 2.0 - cx
        M[1, 2] += nh / 2.0 - cy
        dsize = (nw, nh)
    else:
        dsize = (w, h)
    out = cv2.warpAffine(img, M, dsize, flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return out, _m(False, "png", degrees=float(degrees), expand=bool(expand),
                   interpolation="cubic", border="constant black",
                   out_size=f"{dsize[0]}x{dsize[1]}")


# -------------------------------------------------- E. brightness / contrast
def brightness(img: np.ndarray, rng: np.random.Generator, *,
               pct: float) -> tuple[Any, dict]:
    beta = float(pct) / 100.0 * 255.0
    out = np.clip(img.astype(np.float32) + beta, 0, 255).astype(np.uint8)
    return out, _m(True, "png", pct=float(pct), formula="clip(x + pct/100*255)",
                   beta=round(beta, 2))


def contrast(img: np.ndarray, rng: np.random.Generator, *,
             alpha: float) -> tuple[Any, dict]:
    out = np.clip((img.astype(np.float32) - 128.0) * float(alpha) + 128.0,
                  0, 255).astype(np.uint8)
    return out, _m(True, "png", alpha=float(alpha),
                   formula="clip((x-128)*alpha+128)")


# ------------------------------------------------------------ F. colour ops
def saturation(img: np.ndarray, rng: np.random.Generator, *,
               scale: float) -> tuple[Any, dict]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * float(scale), 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), _m(True, "png", scale=float(scale))


def grayscale(img: np.ndarray, rng: np.random.Generator) -> tuple[Any, dict]:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), _m(True, "png", op="grayscale")


def hue_shift(img: np.ndarray, rng: np.random.Generator, *,
              degrees: float) -> tuple[Any, dict]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + int(round(float(degrees) / 2.0))) % 180
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), _m(True, "png", degrees=float(degrees),
                                                    note="OpenCV H in [0,180)")


def gamma(img: np.ndarray, rng: np.random.Generator, *,
          g: float) -> tuple[Any, dict]:
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** float(g), 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut), _m(True, "png", gamma=float(g),
                                 formula="255*(x/255)^gamma")


def channel_gain(img: np.ndarray, rng: np.random.Generator, *,
                 channel: str, gain: float) -> tuple[Any, dict]:
    idx = {"b": 0, "g": 1, "r": 2}[channel]
    out = img.astype(np.float32)
    out[..., idx] *= float(gain)
    return np.clip(out, 0, 255).astype(np.uint8), _m(True, "png", channel=channel,
                                                     gain=float(gain))


def temperature(img: np.ndarray, rng: np.random.Generator, *,
                mode: str) -> tuple[Any, dict]:
    rg, bg = (1.12, 0.88) if mode == "warm" else (0.88, 1.12)
    out = img.astype(np.float32)
    out[..., 2] *= rg  # R
    out[..., 0] *= bg  # B
    return np.clip(out, 0, 255).astype(np.uint8), _m(True, "png", mode=mode,
                                                     gains={"R": rg, "B": bg})


def ycbcr_roundtrip(img: np.ndarray, rng: np.random.Generator) -> tuple[Any, dict]:
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), _m(True, "png",
                                                      op="BGR->YCrCb->BGR uint8")


# -------------------------------------------------------------- G. filtering
def gaussian_blur(img: np.ndarray, rng: np.random.Generator, *,
                  sigma: float) -> tuple[Any, dict]:
    out = cv2.GaussianBlur(img, (0, 0), float(sigma))
    return out, _m(True, "png", sigma=float(sigma), kernel="auto (0,0)")


def median_blur(img: np.ndarray, rng: np.random.Generator, *,
                k: int) -> tuple[Any, dict]:
    k = int(k) | 1
    return cv2.medianBlur(img, k), _m(True, "png", ksize=k)


def motion_blur(img: np.ndarray, rng: np.random.Generator, *,
                k: int) -> tuple[Any, dict]:
    k = int(k)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    out = cv2.filter2D(img, -1, kernel)
    return out, _m(True, "png", ksize=k, kernel="horizontal box")


def sharpen(img: np.ndarray, rng: np.random.Generator) -> tuple[Any, dict]:
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    return cv2.filter2D(img, -1, kernel), _m(True, "png", kernel="sharpen 3x3")


def unsharp(img: np.ndarray, rng: np.random.Generator, *,
            alpha: float) -> tuple[Any, dict]:
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    out = cv2.addWeighted(img, 1.0 + float(alpha), blur, -float(alpha), 0)
    return out, _m(True, "png", alpha=float(alpha), sigma=2.0)


def gauss_noise(img: np.ndarray, rng: np.random.Generator, *,
                sigma: float) -> tuple[Any, dict]:
    noise = rng.normal(0, float(sigma), size=img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8), \
        _m(True, "png", sigma=float(sigma), dist="gaussian, seeded")


def salt_pepper(img: np.ndarray, rng: np.random.Generator, *,
                density: float) -> tuple[Any, dict]:
    d = float(density)
    mask = rng.random(img.shape[:2])
    out = img.copy()
    out[mask < d / 2] = 0
    out[mask >= 1.0 - d / 2] = 255
    return out, _m(True, "png", density=d, dist="uniform, seeded")


def denoise(img: np.ndarray, rng: np.random.Generator, *,
            h: float) -> tuple[Any, dict]:
    out = cv2.fastNlMeansDenoisingColored(img, None, float(h), float(h), 7, 21)
    return out, _m(True, "png", h=float(h), method="fastNlMeansDenoisingColored")


def smooth(img: np.ndarray, rng: np.random.Generator, *,
           k: int) -> tuple[Any, dict]:
    k = int(k)
    return cv2.blur(img, (k, k)), _m(True, "png", kernel=f"box {k}x{k}")


# ------------------------------------------------------- H. format conversion
def _decode_bytes(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("format conversion decode failed")
    return img


def fmt_jpeg(img: np.ndarray, rng: np.random.Generator, *, q: int,
             wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    """PNG -> JPEG(q).  Input array is the canonical watermarked PNG decode."""
    return _jpg(img, q), _m(True, "jpg", chain="png->jpeg", quality=int(q),
                             encoder="opencv")


def fmt_jpeg_to_png(img: np.ndarray, rng: np.random.Generator, *, q: int = 85,
                    wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    """PNG -> JPEG(q) -> PNG (decode then re-save): the JPEG stage is the
    attack, the PNG stage is lossless storage."""
    j = _jpg(img, q)
    return _decode_bytes(j), _m(True, "png", chain=f"png->jpeg({q})->png",
                                quality=int(q))


def fmt_webp(img: np.ndarray, rng: np.random.Generator, *, q: int,
             wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    return _webp(img, q), _m(True, "webp", chain="png->webp", quality=int(q))


def fmt_jpeg_webp(img: np.ndarray, rng: np.random.Generator, *, q1: int = 85,
                  q2: int = 95, wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    j = _jpg(img, q1)
    return _webp(_decode_bytes(j), q2), _m(True, "webp",
                                           chain=f"png->jpeg({q1})->webp({q2})")


def fmt_webp_jpeg(img: np.ndarray, rng: np.random.Generator, *, q1: int = 95,
                  q2: int = 85, wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    w = _webp(img, q1)
    return _jpg(_decode_bytes(w), q2), _m(True, "jpg",
                                          chain=f"png->webp({q1})->jpeg({q2})")


def fmt_webp_png(img: np.ndarray, rng: np.random.Generator, *, q1: int = 95,
                 wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    w = _webp(img, q1)
    return _decode_bytes(w), _m(True, "png", chain=f"png->webp({q1})->png")


def fmt_png_bmp_png(img: np.ndarray, rng: np.random.Generator,
                    wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    ok, buf = cv2.imencode(".bmp", img)
    if not ok:
        raise RuntimeError("bmp encode failed")
    return _decode_bytes(buf.tobytes()), _m(True, "png", chain="png->bmp->png")


def fmt_to_png(img: np.ndarray, rng: np.random.Generator,
               wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    """Lossless final storage step (chain endpoint)."""
    return _png(img), _m(True, "png", chain="->png (lossless storage)")


# ------------------------------------------------------- I. integrity / tamper
def tamper_region(img: np.ndarray, rng: np.random.Generator, *,
                  frac: float = 0.25) -> tuple[Any, dict]:
    """Zero out the centre region (content theft / sticker overlay)."""
    h, w = img.shape[:2]
    ch, cw = int(h * float(frac)), int(w * float(frac))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    out = img.copy()
    out[y0:y0 + ch, x0:x0 + cw] = 0
    return out, _m(True, "png", op="tamper_region", frac=float(frac),
                   rect=f"x={x0},y={y0},w={cw},h={ch}")


def tamper_pixels(img: np.ndarray, rng: np.random.Generator, *,
                  frac: float = 0.1) -> tuple[Any, dict]:
    """Overwrite ``frac`` of all pixels with seeded uniform noise."""
    mask = rng.random(img.shape[:2]) < float(frac)
    out = img.copy()
    out[mask] = rng.integers(0, 256, size=out[mask].shape, dtype=np.uint8)
    return out, _m(True, "png", op="tamper_pixels", frac=float(frac),
                   dist="uniform noise on masked pixels, seeded")


def truncate(img: np.ndarray, rng: np.random.Generator, *, frac: float = 0.6,
             wm_bytes: bytes | None = None) -> tuple[Any, dict]:
    """Cut the encoded file to ``frac`` of its bytes (partial upload)."""
    if not wm_bytes:
        raise RuntimeError("truncate needs the encoded file bytes")
    cut = max(1, int(len(wm_bytes) * float(frac)))
    return wm_bytes[:cut], _m(False, "bin", op="truncate", frac=float(frac),
                              cut_bytes=cut, original_bytes=len(wm_bytes))


# -------------------------------------------------- I. screenshot simulation
def shot_native(img: np.ndarray, rng: np.random.Generator) -> tuple[Any, dict]:
    """Full-resolution display capture (PNG): lossless control case."""
    return _png(img), _m(True, "png", display_scale=1.0, capture="png",
                         note="native-resolution capture (control)")


def shot_scaled(img: np.ndarray, rng: np.random.Generator, *, scale: float,
                method: str = "area") -> tuple[Any, dict]:
    """Image displayed at ``scale`` of native size, captured at display size
    (browser resampling emulated by ``method``)."""
    h, w = img.shape[:2]
    nw, nh = max(1, int(round(w * float(scale)))), max(1, int(round(h * float(scale))))
    out = cv2.resize(img, (nw, nh), interpolation=_INTERP[method])
    return _png(out), _m(False, "png", display_scale=float(scale),
                         method=method, capture="png",
                         note="capture at display resolution (smaller frame)")


def shot_dpr(img: np.ndarray, rng: np.random.Generator, *, dpr: float) -> tuple[Any, dict]:
    """Capture on a display with devicePixelRatio ``dpr`` (browser upscales
    with cubic-like filtering when dpr > 1)."""
    h, w = img.shape[:2]
    nw, nh = int(round(w * float(dpr))), int(round(h * float(dpr)))
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
    return _png(out), _m(False, "png", device_pixel_ratio=float(dpr),
                         method="cubic", capture="png")


def shot_display_adjust(img: np.ndarray, rng: np.random.Generator, *,
                        brightness: float = 1.0, saturation: float = 1.0) -> tuple[Any, dict]:
    """Mild display brightness/saturation (CSS filter emulation)."""
    out = img.astype(np.float32) * float(brightness)
    if float(saturation) != 1.0:
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * float(saturation), 0, 255)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), \
        _m(True, "png", display_brightness=float(brightness),
           display_saturation=float(saturation))


def shot_format(img: np.ndarray, rng: np.random.Generator, *, fmt: str,
                q: int = 90) -> tuple[Any, dict]:
    """Native capture saved in a non-PNG format (OS screenshot choice)."""
    if fmt == "jpg":
        return _jpg(img, q), _m(True, "jpg", capture=fmt, quality=int(q))
    if fmt == "webp":
        return _webp(img, q), _m(True, "webp", capture=fmt, quality=int(q))
    return _png(img), _m(True, "png", capture="png")


def shot_crop(img: np.ndarray, rng: np.random.Generator, *,
              keep: float = 0.9) -> tuple[Any, dict]:
    """Screenshot cropped to the content area (removes margins / chrome)."""
    h, w = img.shape[:2]
    ch, cw = int(round(h * float(keep))), int(round(w * float(keep)))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    out = img[y0:y0 + ch, x0:x0 + cw]
    return _png(out), _m(False, "png", capture="png", crop_keep=float(keep),
                         rect=f"x={x0},y={y0},w={cw},h={ch}")


# ---------------------------------------------------------- registry (by suite)
REGISTRY: dict[str, dict[str, CaseFn]] = {
    "baseline": {"identity": identity},
    "fp": {"identity": identity},
    "jpeg": {"jpeg": jpeg},
    "resizing": {"resize": resize},
    "cropping": {"crop": crop, "square": square},
    "rotation": {"rotate": rotate},
    "color": {
        "brightness": brightness, "contrast": contrast, "saturation": saturation,
        "grayscale": grayscale, "hue": hue_shift, "gamma": gamma,
        "channel": channel_gain, "temperature": temperature,
        "ycbcr": ycbcr_roundtrip,
    },
    "filtering": {
        "gaussian_blur": gaussian_blur, "median_blur": median_blur,
        "motion_blur": motion_blur, "sharpen": sharpen, "unsharp": unsharp,
        "gauss_noise": gauss_noise, "salt_pepper": salt_pepper,
        "denoise": denoise, "smooth": smooth,
    },
    "format_conversion": {
        "fmt_jpeg": fmt_jpeg, "fmt_jpeg_png": fmt_jpeg_to_png,
        "fmt_webp": fmt_webp, "fmt_jpeg_webp": fmt_jpeg_webp,
        "fmt_webp_jpeg": fmt_webp_jpeg, "fmt_webp_png": fmt_webp_png,
        "fmt_png_bmp_png": fmt_png_bmp_png, "to_png": fmt_to_png,
    },
    "screenshots": {
        "shot_native": shot_native, "shot_scaled": shot_scaled,
        "shot_dpr": shot_dpr, "shot_display_adjust": shot_display_adjust,
        "shot_format": shot_format, "shot_crop": shot_crop,
    },
    "integrity": {
        "tamper_region": tamper_region, "tamper_pixels": tamper_pixels,
        "truncate": truncate,
    },
    # combined chains are built in run.py from the primitives above
}


def apply(suite: str, name: str, img: np.ndarray | None,
          rng: np.random.Generator, wm_bytes: bytes | None = None,
          **params: Any) -> tuple[Any, dict[str, Any]]:
    fn = REGISTRY[suite][name]
    import inspect
    kw = dict(params)
    if "wm_bytes" in inspect.signature(fn).parameters:
        kw["wm_bytes"] = wm_bytes
    return fn(img, rng, **kw)
