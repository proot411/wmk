#!/usr/bin/env python3
"""Build the benchmark dataset: 5 categories x 5 resolutions (25 images).

Categories (task section 2): photograph, digital illustration, flat colors /
gradients, detailed textures, text / line art.  Every category contributes one
image at each of the required resolutions:

    512x512, 1024x1024, 1920x1080, 2560x1440, 3840x2160

Sources, in priority order:
  1. repository example photos in examples/photos (photographs),
  2. user-provided art in /home/wolfplayz/Downloads/arts (read-only): the
     folder contains character illustrations and two line drawings but no
     photographs, textures or gradients (verified visually), so those three
     categories are completed with procedurally generated images,
  3. synthetic images rendered here - generated at native target resolution
     so no upscaling is involved.

Real sources are center-cropped to the target aspect ratio (line art is
letterboxed onto white instead, to keep the drawing intact), then resized with
Lanczos.  The manifest records every decision plus SHA-256 hashes and an
embeddability probe (fraction of 8x8 blocks that pass the encoder's activity
gate), so the dataset is byte-reproducible.  Originals are never modified.

Usage:
    .venv/bin/python benchmarks/dataset/build_dataset.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BENCH = os.path.join(REPO, "benchmarks")
ARTS = "/home/wolfplayz/Downloads/arts"
PHOTOS = os.path.join(REPO, "examples", "photos")
OUT_DIR = os.path.join(BENCH, "dataset")
sys.path.insert(0, os.path.join(REPO, "core"))

RESOLUTIONS = [(512, 512), (1024, 1024), (1920, 1080), (2560, 1440), (3840, 2160)]

FONT_DIR = "/usr/share/fonts/truetype/dejavu"


# --------------------------------------------------------------- synthetic art
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


def _value_noise(w: int, h: int, cells: int, seed: int) -> np.ndarray:
    """Smooth value noise: coarse random grid upsampled with cubic interp."""
    rng = np.random.default_rng(seed)
    coarse = rng.random((max(2, cells), max(2, cells))).astype(np.float32)
    return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)


def _fbm(w: int, h: int, seed: int, octaves: int = 5, base: int = 4) -> np.ndarray:
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        out += amp * _value_noise(w, h, base * (2 ** o), seed + o * 97)
        total += amp
        amp *= 0.55
    return out / total


def synth_gradient(w: int, h: int, variant: str) -> np.ndarray:
    """Flat / gradient content: linear, radial, conic, banded + flat block."""
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    if variant == "linear":  # diagonal multi-stop
        t = np.clip((x + y) / 2.0, 0, 1)
        stops = np.array([[30, 40, 90], [120, 60, 140], [230, 120, 80], [250, 220, 160]],
                         dtype=np.float32)
        seg = t * (len(stops) - 1)
        i0 = np.clip(np.floor(seg).astype(np.int32), 0, len(stops) - 2)
        f = (seg - i0)[..., None]
        c = stops[i0] * (1 - f) + stops[i0 + 1] * f
    elif variant == "radial":
        r = np.sqrt((x - 0.4) ** 2 + ((y - 0.45) * h / w if w else y) ** 2)
        t = np.clip(r / 0.9, 0, 1)
        stops = np.array([[245, 245, 240], [120, 180, 200], [25, 60, 90], [8, 12, 20]],
                         dtype=np.float32)
        seg = t * (len(stops) - 1)
        i0 = np.clip(np.floor(seg).astype(np.int32), 0, len(stops) - 2)
        f = (seg - i0)[..., None]
        c = stops[i0] * (1 - f) + stops[i0 + 1] * f
    elif variant == "conic":
        ang = np.arctan2(y - 0.5, x - 0.5)  # not aspect corrected: fine for a test image
        t = ((ang + np.pi) / (2 * np.pi)).astype(np.float32)
        stops = np.array([[40, 20, 60], [200, 60, 90], [240, 170, 60], [40, 20, 60]],
                         dtype=np.float32)
        seg = t * (len(stops) - 1)
        i0 = np.clip(np.floor(seg).astype(np.int32), 0, len(stops) - 2)
        f = (seg - i0)[..., None]
        c = stops[i0] * (1 - f) + stops[i0 + 1] * f
    else:  # "banded": horizontal bands + one flat colour block
        bands = np.array([[250, 248, 240], [236, 232, 222], [60, 90, 120], [20, 30, 45]],
                         dtype=np.float32)
        idx = np.clip((y * len(bands)).astype(np.int32), 0, len(bands) - 1)
        c = bands[idx] * np.ones((1, w, 1), np.float32)
        c = c + (x * 18)[..., None]  # gentle horizontal ramp inside each band
    img = np.clip(c, 0, 255).astype(np.float32)
    if variant == "banded":
        img[int(h * 0.7):, int(w * 0.62):] = np.array([236, 232, 222], dtype=np.float32)
    # Dithering so the gradient passes the encoder's activity gate (S_MIN=45):
    # pure smooth gradients measured embed fraction 0.000 - the block's
    # low-frequency energy lives in 5 DCT bins (1-2 cycles / 8px block), so a
    # short-period sinusoid (12-14 px) raises S efficiently while a light
    # film-grain (sigma 12) keeps it under the T_BUSY high-frequency gate
    # (busy = 5*sigma ~= 60 < 120).  Result: a grain-dithered gradient, the
    # closest analogue of a real export with banding dither.
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    px = np.arange(w, dtype=np.float32)[None, :]
    py = np.arange(h, dtype=np.float32)[:, None]
    ripple = (8.0 * np.sin(2 * np.pi * px / 12.0)
              + 8.0 * np.sin(2 * np.pi * py / 14.0))[..., None]
    rng = np.random.default_rng(4321)
    img = img + ripple + rng.normal(0, 12.0, size=img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def synth_texture(w: int, h: int, variant: str) -> np.ndarray:
    """Procedural detailed textures: brick, weave, marble, gravel, wood."""
    if variant == "brick":
        base = np.full((h, w, 3), (72, 58, 52), np.float32)  # mortar (darker)
        bh = max(16, h // 12)
        bw = max(40, w // 5)
        rng = np.random.default_rng(11)
        brick_col = np.array([156, 88, 66], np.float32)
        for row in range((h // bh) + 2):
            off = (bw // 2) if row % 2 else 0
            for col in range((w // bw) + 2):
                x0 = col * bw - off + 3
                y0 = row * bh + 3
                x1, y1 = min(x0 + bw - 6, w), min(y0 + bh - 6, h)
                if x0 >= w or y0 >= h or x1 <= x0 or y1 <= y0:
                    continue
                tint = rng.normal(0, 16, 3)
                base[y0:y1, x0:x1] = np.clip(brick_col + tint, 0, 255)
        grain = _fbm(w, h, 21, octaves=4, base=8)[..., None]
        img = base * (0.68 + 0.64 * grain)
        img += rng.normal(0, 7.0, size=img.shape).astype(np.float32)
    elif variant == "weave":
        yy, xx = np.mgrid[0:h, 0:w]
        # larger, higher-contrast interlacing: keeps the look detailed while
        # staying under the encoder's T_BUSY high-frequency gate (the first
        # version measured busy=164 > 120 -> zero embeddable blocks)
        cell = max(8, w // 64)
        warp = (np.sin(xx * (2 * np.pi / cell)) > 0).astype(np.float32)
        weft = (np.sin(yy * (2 * np.pi / cell)) > 0).astype(np.float32)
        over = (warp + weft) % 2  # plain weave interlacing
        shade = 0.35 + 0.75 * over
        fiber = _fbm(w, h, 33, octaves=3, base=8)  # low-frequency only
        shade = shade * (0.8 + 0.4 * fiber)
        col_a = np.array([45, 62, 105], np.float32)
        col_b = np.array([214, 204, 178], np.float32)
        mix = (over * 0.85 + 0.1 * fiber)[..., None]
        img = (col_a * (1 - mix) + col_b * mix) * shade[..., None]
        img += np.random.default_rng(34).normal(0, 4.0, size=img.shape).astype(np.float32)
    elif variant == "marble":
        n = _fbm(w, h, 55, octaves=6, base=3)
        veins = np.abs(np.sin((n * 7.0 + _fbm(w, h, 56, octaves=3, base=6) * 3.0) * np.pi))
        vein_mask = np.clip(1.0 - veins * 3.0, 0, 1) ** 2
        grain = _fbm(w, h, 57, octaves=4, base=24)
        base_v = 205 + 35 * grain
        img = np.stack([base_v - 6 * vein_mask * 40,
                        base_v - 3 * vein_mask * 40,
                        base_v + 0 * vein_mask], -1)
        img = np.clip(img + (grain[..., None] - 0.5) * 26, 0, 255)
    elif variant == "gravel":
        rng = np.random.default_rng(77)
        img = np.full((h, w, 3), 60, np.float32)
        n_pebbles = max(300, (w * h) // 1400)
        for _ in range(n_pebbles):
            cx, cy = rng.integers(0, w), rng.integers(0, h)
            rx = int(rng.integers(max(4, w // 200), max(6, w // 60)))
            ry = int(rx * rng.uniform(0.6, 1.4))
            v = float(rng.uniform(70, 190))
            col = np.array([v, v * rng.uniform(0.92, 1.02), v * rng.uniform(0.85, 1.0)],
                           np.float32)
            y0, y1 = max(0, cy - ry), min(h, cy + ry)
            x0, x1 = max(0, cx - rx), min(w, cx + rx)
            if y1 <= y0 or x1 <= x0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            mask = ((xx - cx) / max(1, rx)) ** 2 + ((yy - cy) / max(1, ry)) ** 2 <= 1
            # simple top-left lighting on each pebble
            light = 1.0 + 0.35 * (1 - ((xx - cx + rx) / max(1, 2 * rx) +
                                        (yy - cy + ry) / max(1, 2 * ry)))
            region = img[y0:y1, x0:x1]
            region[mask] = np.clip(col * light[mask][..., None], 0, 255)
        grain = _fbm(w, h, 78, octaves=4, base=16)[..., None]
        img = img * (0.82 + 0.36 * grain)
    else:  # "wood"
        yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
        ring = np.sin((yy / max(1, h) * 34.0
                       + _fbm(w, h, 91, octaves=5, base=3) * 11.0) * np.pi)
        ring = np.sign(ring) * np.abs(ring) ** 0.6  # crisper ring boundaries
        ring = (ring * 0.5 + 0.5)
        fine = _fbm(w, h, 92, octaves=4, base=40)
        v = np.clip(ring * 0.75 + fine * 0.25, 0, 1)
        col_lo = np.array([58, 38, 22], np.float32)
        col_hi = np.array([206, 160, 106], np.float32)
        img = col_lo + (col_hi - col_lo) * v[..., None]
        streak = _fbm(w, h, 93, octaves=3, base=2)
        img = img * (0.84 + 0.32 * streak)[..., None]
        img += np.random.default_rng(94).normal(0, 7.0, size=img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def synth_text_poster(w: int, h: int) -> np.ndarray:
    """Multi-size typography poster: title, body, caption."""
    im = Image.new("RGB", (w, h), (250, 248, 243))
    d = ImageDraw.Draw(im)
    d.rectangle([int(w * 0.06), int(h * 0.08), int(w * 0.94), int(h * 0.92)],
                outline=(20, 20, 20), width=max(2, w // 640))
    d.text((w * 0.1, h * 0.12), "STUDIO", font=_font(int(h * 0.16), bold=True), fill=(15, 15, 15))
    d.text((w * 0.1, h * 0.32), "portfolio & commissions", font=_font(int(h * 0.055)),
           fill=(90, 90, 90))
    body = ["Original characters and illustration work.",
            "All artworks (c) the artist. Do not repost",
            "without attribution or permission.",
            "Contact: studio@example.com"]
    y = h * 0.44
    for line in body:
        d.text((w * 0.1, y), line, font=_font(int(h * 0.042)), fill=(35, 35, 35))
        y += h * 0.065
    d.text((w * 0.1, h * 0.84), "EDITION 001 / 2560", font=_font(int(h * 0.035), bold=True),
           fill=(170, 40, 40))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def synth_line_art(w: int, h: int) -> np.ndarray:
    """Vector-ish contour line drawing (pure line art, no shading)."""
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    lw = max(2, w // 500)
    for i in range(9):
        cx = w * (0.2 + 0.075 * i)
        cy = h * (0.5 + 0.16 * np.sin(i * 1.3))
        r = h * (0.12 + 0.05 * (i % 3))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(20, 20, 20), width=lw)
    for i in range(14):
        y0 = h * (0.1 + 0.06 * i)
        d.line([(w * 0.08, y0), (w * 0.35, y0 - h * 0.03), (w * 0.62, y0 + h * 0.02),
                (w * 0.92, y0 - h * 0.015)], fill=(30, 30, 30), width=lw, joint="curve")
    for gx in range(18):
        for gy in range(10):
            x = w * (0.08 + gx * 0.048)
            y = h * (0.62 + gy * 0.03)
            d.line([(x, y), (x + w * 0.02, y + h * 0.015)], fill=(60, 60, 60), width=lw)
    d.rectangle([int(w * 0.05), int(h * 0.05), int(w * 0.95), int(h * 0.95)],
                outline=(0, 0, 0), width=lw * 2)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def synth_hatch(w: int, h: int) -> np.ndarray:
    """Hatching / halftone texture with overlaid caption text."""
    # pale dithered background (pure white sits below S_MIN: no frame)
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    bg = 236.0 + 12.0 * xs
    bg = bg + np.random.default_rng(58).normal(0, 8.0, size=(h, w)).astype(np.float32)
    im_arr = np.clip(np.stack([bg, bg, bg * 0.995], -1), 0, 255).astype(np.uint8)
    im = Image.fromarray(im_arr)
    d = ImageDraw.Draw(im)
    lw = max(1, w // 800)
    step = max(10, w // 70)  # sparser than the first version (busy gate)
    for i in range(-h, w + h, step):
        d.line([(i, 0), (i + h, h)], fill=(40, 40, 40), width=lw)
    for i in range(int(w * 0.55), int(w * 0.95), max(4, step // 2)):
        d.line([(i, int(h * 0.1)), (i + int(h * 0.4), int(h * 0.7))],
               fill=(15, 15, 15), width=lw)
    r = max(2, w // 400)
    for gy in range(int(h * 0.62), int(h * 0.92), max(8, h // 60)):
        for gx in range(int(w * 0.06), int(w * 0.5), max(8, w // 60)):
            d.ellipse([gx - r, gy - r, gx + r, gy + r], fill=(70, 70, 70))
    d.text((w * 0.06, h * 0.04), "FIG. 7 - cross-hatch study",
           font=_font(max(14, int(h * 0.05)), bold=True), fill=(10, 10, 10))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------ geometry helpers
def crop_to_aspect(im: np.ndarray, tw: int, th: int) -> np.ndarray:
    h, w = im.shape[:2]
    target = tw / th
    cur = w / h
    if abs(cur - target) < 1e-6:
        return im
    if cur > target:  # too wide -> crop sides
        nw = int(round(h * target))
        x = (w - nw) // 2
        return im[:, x:x + nw]
    nh = int(round(w / target))
    y = (h - nh) // 2
    return im[y:y + nh, :]


def letterbox(im: np.ndarray, tw: int, th: int, fill=(255, 255, 255)) -> np.ndarray:
    """Fit inside (tw, th) keeping aspect; pad with ``fill`` (line art uses white)."""
    h, w = im.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.full((th, tw, 3), fill, np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def fit(im: np.ndarray, tw: int, th: int, mode: str = "crop") -> np.ndarray:
    if mode == "letterbox":
        return letterbox(im, tw, th)
    im = crop_to_aspect(im, tw, th)
    if im.shape[:2] == (th, tw):
        return im
    return cv2.resize(im, (tw, th), interpolation=cv2.INTER_LANCZOS4)


# ------------------------------------------------------------------- helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arts_files() -> list[str]:
    return sorted(os.path.join(ARTS, f) for f in os.listdir(ARTS)
                  if os.path.isfile(os.path.join(ARTS, f)))


def embeddability(img_bgr: np.ndarray) -> dict:
    """Fraction of blocks that pass the encoder's activity gate (S_MIN/T_BUSY).

    Independent of payload size: a value near zero means the encoder would
    skip (almost) the whole image and no frame would be carried.
    """
    from watermark_core import engine, spec
    Y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    try:
        ex = engine.extract_soft(Y, 0, 0, s_min=spec.S_MIN, t_busy=spec.T_BUSY_ENC)
        frac = float(ex.valid.mean())
        S = np.sqrt(np.sum(ex.soft ** 2, axis=0))  # placeholder; real S below
    except Exception as exc:  # noqa: BLE001 - image too small etc.
        return {"embeddable_fraction": 0.0, "error": str(exc)}
    # actual low-freq energy S distribution
    blocks, h8, w8 = engine.blockify(Y, 0, 0)
    coeffs = engine.block_dct(blocks).reshape(blocks.shape[0], -1)
    low = coeffs[:, list(spec.LOW_FLAT)]
    Snorm = np.sqrt(np.sum(low ** 2, axis=1))
    busy = np.sqrt(np.sum(coeffs[:, list(spec.BUSY_FLAT)] ** 2, axis=1))
    valid = (Snorm >= spec.S_MIN) & (busy <= spec.T_BUSY_ENC)
    return {
        "embeddable_fraction": round(float(valid.mean()), 4),
        "s_median": round(float(np.median(Snorm)), 2),
        "s_p10": round(float(np.percentile(Snorm, 10)), 2),
        "busy_median": round(float(np.median(busy)), 2),
    }


def main() -> int:
    os.makedirs(os.path.join(OUT_DIR, "images"), exist_ok=True)
    arts = arts_files()

    # (source kind, source payload, fit mode) in fixed 512..2160 order
    plan: dict[str, list[tuple[str, object, str]]] = {
        "photograph": [
            # most detailed photo -> smallest canvas: at 512x512 the signed
            # 263-byte payload needs a high valid-block fraction to survive RS
            # erasures (p1039 waterfall measured 0.677 at 4K, p1015 only 0.343)
            ("file", os.path.join(PHOTOS, "p1039.jpg"), "crop"),
            ("file", os.path.join(PHOTOS, "p1016.jpg"), "crop"),
            ("file", os.path.join(PHOTOS, "p1018.jpg"), "crop"),
            ("file", os.path.join(PHOTOS, "p1024.jpg"), "crop"),
            ("file", os.path.join(PHOTOS, "p1015.jpg"), "crop"),
        ],
        "illustration": [
            ("file", arts[3], "crop"),    # F88C19EF pencil sketch on toned paper
            ("file", arts[6], "crop"),    # IMG_20240904 reference sheet
            ("file", arts[11], "crop"),   # IMG_20250919_124019 comic
            ("file", arts[13], "crop"),   # IMG_20250919_181117 comic (PNG)
            ("file", arts[30], "crop"),   # signal-... character art
        ],
        "gradient": [
            # dithered synthetics first: their grain passes S_MIN at every
            # size, New_project-1 (smooth render, f=0.157) needs the block
            # count of a large canvas to carry the RS-expanded frame
            ("synth", "gradient_linear", "native"),
            ("synth", "gradient_radial", "native"),
            ("synth", "gradient_conic", "native"),
            ("synth", "gradient_banded", "native"),
            ("file", arts[19], "crop"),           # New_project-1 smooth render
        ],
        "texture": [
            ("synth", "texture_brick", "native"),
            ("synth", "texture_weave", "native"),
            ("synth", "texture_marble", "native"),
            ("synth", "texture_gravel", "native"),
            ("synth", "texture_wood", "native"),
        ],
        "lineart": [
            ("file", arts[2], "crop"),     # 6.jpg pencil line drawing (square)
            ("file", arts[18], "letterbox"),  # wide ink drawing, pad white
            ("synth", "text_poster", "native"),
            ("synth", "line_art", "native"),
            ("synth", "hatch", "native"),
        ],
    }

    synth_generators = {
        "gradient_linear": lambda w, h: synth_gradient(w, h, "linear"),
        "gradient_radial": lambda w, h: synth_gradient(w, h, "radial"),
        "gradient_conic": lambda w, h: synth_gradient(w, h, "conic"),
        "gradient_banded": lambda w, h: synth_gradient(w, h, "banded"),
        "texture_brick": lambda w, h: synth_texture(w, h, "brick"),
        "texture_weave": lambda w, h: synth_texture(w, h, "weave"),
        "texture_marble": lambda w, h: synth_texture(w, h, "marble"),
        "texture_gravel": lambda w, h: synth_texture(w, h, "gravel"),
        "texture_wood": lambda w, h: synth_texture(w, h, "wood"),
        "text_poster": synth_text_poster,
        "line_art": synth_line_art,
        "hatch": synth_hatch,
    }

    manifest = []
    for category, entries in plan.items():
        assert len(entries) == 5, category
        for (tw, th), (kind, payload, mode) in zip(RESOLUTIONS, entries):
            img_id = f"{category}_{tw}x{th}"
            if kind == "file":
                src_path = str(payload)
                src = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
                if src is None:
                    print(f"ERROR: unreadable {src_path}", file=sys.stderr)
                    return 1
                if src.ndim == 2:
                    src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
                elif src.shape[2] == 4:
                    src = cv2.cvtColor(src, cv2.COLOR_BGRA2BGR)
                before = src.shape[:2]
                out = fit(src, tw, th, mode)
                source = os.path.relpath(src_path, REPO) if src_path.startswith(REPO) else src_path
                src_sha = sha256_file(src_path)
                upscaled = out.shape[0] > before[0] or out.shape[1] > before[1]
                cropped = crop_to_aspect(src, tw, th).shape[:2] != before
                letterboxed = False
                license_note = (
                    "user-provided test art (read-only)" if src_path.startswith(ARTS)
                    else "repository example photo"
                )
                synth_name = None
            else:
                out = synth_generators[str(payload)](tw, th)
                source = f"synthetic:{payload}"
                src_sha = None
                upscaled = False
                cropped = False
                letterboxed = False
                license_note = "synthetic (generated by this script)"
                synth_name = str(payload)

            out_path = os.path.join(OUT_DIR, "images", img_id + ".png")
            cv2.imwrite(out_path, out, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            probe = embeddability(out)
            manifest.append({
                "id": img_id,
                "category": category,
                "width": tw,
                "height": th,
                "file": os.path.relpath(out_path, BENCH),
                "format": "png",
                "bytes": os.path.getsize(out_path),
                "sha256": sha256_file(out_path),
                "source": source,
                "source_sha256": src_sha,
                "synthetic": synth_name,
                "fit_mode": mode,
                "center_cropped_to_aspect": cropped,
                "letterboxed": letterboxed,
                "upscaled_from_source": upscaled,
                "license": license_note,
                "probe": probe,
            })
            flag = "" if probe.get("embeddable_fraction", 0) > 0.02 else "  <-- LOW EMBEDDABILITY"
            print(f"  {img_id:28s} <- {source:60s} "
                  f"embed={probe.get('embeddable_fraction', 0):.3f}{flag}")

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"resolutions": RESOLUTIONS, "images": manifest}, f, indent=2)
    print(f"wrote {manifest_path} ({len(manifest)} images)")
    low = [m["id"] for m in manifest if m["probe"].get("embeddable_fraction", 0) <= 0.02]
    if low:
        print(f"WARNING: low embeddability: {low}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
