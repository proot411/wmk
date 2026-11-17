"""Distortion battery shared by robustness tests and the report generator.

Keep the semantics identical to ``scripts/e2e.py`` so numbers quoted in
docs/ROBUSTNESS.md are the numbers the test suite measures.

Crop semantics: ``cropP`` removes ``P`` **total** percent of each dimension
(``P/2`` from every side), matching how the suite has always reported it.
"""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

#: A distortion applied to any image (same parameters regardless of input).
CaseFn = Callable[[np.ndarray], np.ndarray]

#: JPEG qualities exercised by the suite.
JPEG_QUALITIES = (95, 85, 70, 50)
#: Down-scale factors exercised by the suite.
RESIZE_FACTORS = (0.75, 0.5, 0.25)
#: Total fraction of each dimension removed (P/2 per side).
CROP_FRACTIONS = (0.10, 0.20, 0.30, 0.50)
BRIGHTNESS_BETA = 30
CONTRAST_ALPHAS = (1.3, 0.7)
NOISE_SIGMA = 8
ROTATION_DEG = 2.0


def jpeg(wm: np.ndarray, quality: int) -> np.ndarray:
    _ok, buf = cv2.imencode(".jpg", wm, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def png(wm: np.ndarray) -> np.ndarray:
    _ok, buf = cv2.imencode(".png", wm)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def webp(wm: np.ndarray, quality: int = 95) -> np.ndarray:
    _ok, buf = cv2.imencode(".webp", wm, [cv2.IMWRITE_WEBP_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def resize(wm: np.ndarray, factor: float) -> np.ndarray:
    h, w = wm.shape[:2]
    return cv2.resize(wm, (int(w * factor) // 2 * 2, int(h * factor) // 2 * 2))


def crop(wm: np.ndarray, fraction: float) -> np.ndarray:
    """Remove ``fraction`` of each dimension in total (P/2 per side)."""
    h, w = wm.shape[:2]
    mh, mw = int(h * fraction / 2), int(w * fraction / 2)
    return wm[mh:-mh, mw:-mw]


def brightness(wm: np.ndarray, beta: int = BRIGHTNESS_BETA) -> np.ndarray:
    return cv2.convertScaleAbs(wm, alpha=1.0, beta=beta)


def contrast(wm: np.ndarray, alpha: float) -> np.ndarray:
    beta = 0 if alpha >= 1.0 else 10
    return cv2.convertScaleAbs(wm, alpha=alpha, beta=beta)


def noise(wm: np.ndarray, sigma: int = NOISE_SIGMA, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = wm.astype(np.int16) + rng.normal(0, sigma, wm.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def rotation(wm: np.ndarray, deg: float = ROTATION_DEG) -> np.ndarray:
    h, w = wm.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(wm, M, (w, h))


def chain(wm: np.ndarray) -> np.ndarray:
    """jpeg70 -> resize50 -> crop10 (percent-of-dimension crop)."""
    im = jpeg(wm, 70)
    im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2))
    mh, mw = int(im.shape[0] * 0.05), int(im.shape[1] * 0.05)
    return im[mh:-mh, mw:-mw]


def case_functions() -> dict[str, CaseFn]:
    """The distortion battery as callables, keyed by report name.

    Tests that need a *reference* image (the pristine source mapped to the
    received image's geometry) run the same callable over both images, so
    crops/resizes compare content-aligned pairs instead of mismatched
    arrays.  ``transforms()`` is the image-dict view of this table.
    """
    out: dict[str, CaseFn] = {
        "pristine": lambda im: im,
        "png": png,
        "webp95": lambda im: webp(im, 95),
        "chain": chain,
        f"bright+{BRIGHTNESS_BETA}": brightness,
        f"noise{NOISE_SIGMA}": noise,
        f"rot{int(ROTATION_DEG)}": rotation,
    }
    for q in JPEG_QUALITIES:
        out[f"jpeg{q}"] = (lambda im, q=q: jpeg(im, q))
    for f in RESIZE_FACTORS:
        out[f"resize{int(f * 100)}"] = (lambda im, f=f: resize(im, f))
    for pct in CROP_FRACTIONS:
        out[f"crop{int(pct * 100)}"] = (lambda im, p=pct: crop(im, p))
    for a in CONTRAST_ALPHAS:
        out[f"contrast{a}"] = (lambda im, a=a: contrast(im, a))
    return out


def transforms(wm: np.ndarray) -> dict[str, np.ndarray]:
    """The full distortion battery, keyed by report name."""
    return {k: fn(wm) for k, fn in case_functions().items() if k != "pristine"}


def core_transforms(wm: np.ndarray) -> dict[str, np.ndarray]:
    """Smaller subset used by the fast (non-slow) test run."""
    names = {
        "jpeg95", "jpeg70", "png", "crop10", "crop20",
        "bright+30", "contrast1.3", "noise8", "rot2",
    }
    return {k: v for k, v in transforms(wm).items() if k in names}
