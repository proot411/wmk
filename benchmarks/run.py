#!/usr/bin/env python3
"""Suite builders + CLI for the watermark robustness benchmark.

Each suite is a deterministic list of test specs (unique id, seeded RNG,
evidence path) executed by :func:`benchlib.run_one` through a process pool
and appended to ``results/results.jsonl``.  Re-running a suite resumes:
ids already present are skipped.

Usage:
    .venv/bin/python benchmarks/run.py --list
    .venv/bin/python benchmarks/run.py baseline
    .venv/bin/python benchmarks/run.py jpeg cropping --limit 4
    .venv/bin/python benchmarks/run.py all --workers 4

Suites (execution order for ``all``):
    baseline jpeg resizing cropping rotation color filtering
    format_conversion screenshots combined thresholds stochastic
    fp integrity spot
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import benchlib as B  # noqa: E402

MANIFEST = B.load_manifest()
IMAGES = {e["id"]: e for e in MANIFEST}
SWEEP = [e for e in MANIFEST if e["width"] == 1024]      # 5/5 baseline pass
FAST = [e for e in MANIFEST if e["width"] == 512]        # 3/5 baseline pass
ALL = MANIFEST

BASELINE_OK: dict[str, bool] = {}

ORDER = [
    "baseline", "jpeg", "resizing", "cropping", "rotation", "color",
    "filtering", "format_conversion", "screenshots", "combined",
    "thresholds", "stochastic", "fp", "integrity", "spot", "auto_calib",
]

# ---------------------------------------------------------------------
# Decode-mode policy (measured; see reports/ROBUSTNESS_REPORT.md)
#
# The shipped `auto` decoder searches scale in (1, 4/3, 1.5, 2) x angle in
# (0, +-1, +-2) (watermark_core.image.decode_array); `default` is exactly
# its (1, 0) hypothesis, so auto is a STRICT SUPERSET of default: wherever
# auto fails, default fails too.  auto costs ~21 hypotheses (~14 s per
# megapixel each), i.e. ~300 s for a failing 1024^2 capture.
#
# Therefore severities NO grid hypothesis can represent (capture scale
# outside {1, 4/3, 1.5, 2}^-1, rotation angle outside {0, +-1, +-2}) run
# in `default` mode -- identical verdicts at ~1/21 the cost -- and each
# such severity is proved equivalent ONCE by an `auto_calib` record
# (auto run on one image).  Severities a grid hypothesis CAN represent
# run in `auto` mode.  Measured anchors: rot0.5deg auto FAIL (225 s),
# rot1deg auto PASS (262 s), rot30deg auto FAIL (369 s), dpr1.5 auto
# FAIL (486 s), shot_scale0.75 auto PASS (128 s), resize0.1 auto FAIL
# (3 s).
# ---------------------------------------------------------------------
IN_GRID_DOWN = {0.75, 0.5, round(2 / 3, 10)}   # capture factors 1/f in grid
IN_GRID_ANGLES = {0.0, 1.0, 2.0}               # |theta| exact grid match


def step_needs_auto(suite: str, op: str, params: dict) -> bool:
    """True when an `auto` hypothesis could represent this single step."""
    if op == "resize":
        if params.get("mode") == "up_after_down":
            return False                    # restored to native scale
        return round(float(params.get("factor", 1.0)), 10) in IN_GRID_DOWN
    if op == "rotate":
        return round(abs(float(params.get("degrees", 0.0))), 10) in IN_GRID_ANGLES
    if op == "shot_scaled":
        return round(float(params.get("scale", 1.0)), 10) in IN_GRID_DOWN
    if op == "shot_dpr":
        return False                        # capture only gets bigger; the
        # grid cannot downscale (measured: dpr1.5 auto FAIL, 486 s)
    if op == "square" and params.get("size"):
        return False                        # arbitrary output scale
    return False                            # crop/jpeg/color/...: default


def chain_needs_auto(chain: list[tuple[str, str, dict]]) -> bool:
    """Cumulative geometry of a chain vs. the auto hypothesis grid.

    Scale multiplies and angles add along the chain; the decoder only
    gets ONE search on the final image, so the net transform is what
    must be grid-representable.  Identity geometry (scale 1, angle 0)
    runs `default`: the (1,0) hypothesis IS the default search, so auto
    could only waste ~21 hypotheses on failure or mask a spurious hit.
    """
    scale, ang, unknown = 1.0, 0.0, False
    for _suite, op, p in chain:
        if op == "resize":
            if p.get("mode") == "up_after_down":
                continue                  # returns to native scale
            scale *= float(p.get("factor", 1.0))
        elif op == "shot_scaled":
            scale *= float(p.get("scale", 1.0))
        elif op == "shot_dpr":
            scale *= float(p.get("dpr", 1.0))
        elif op == "rotate":
            ang += float(p.get("degrees", 0.0))
        elif op == "square":
            if p.get("size"):
                unknown = True            # arbitrary output scale
    if unknown:
        return False
    eff = ((ang + 180.0) % 360.0) - 180.0    # wrap to (-180, 180]
    if abs(scale - 1.0) < 1e-9 and abs(eff) < 1e-9:
        return False                      # identity: default is exact
    return (round(scale, 10) in IN_GRID_DOWN
            and round(abs(eff), 10) in IN_GRID_ANGLES)


# --------------------------------------------------------------------- helpers
def tier_of(e: dict) -> str:
    if e["width"] == 512:
        return "fast"
    if e["width"] == 1024:
        return "sweep"
    return f"{e['width']}x{e['height']}"


def seed_for(tid: str) -> int:
    return int(hashlib.sha256(tid.encode()).hexdigest()[:8], 16)


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def slug(params: dict) -> str:
    if not params:
        return "none"
    parts = [f"{k}{_fmt(v)}" for k, v in sorted(params.items())]
    out = "-".join(parts)
    return "".join(c if c.isalnum() or c in "._-" else "" for c in out)


def mk_id(suite: str, image_id: str, op: str, params: dict,
          trial: int = 0) -> str:
    tid = f"{suite}__{image_id}__{op}__{slug(params)}"
    if trial:
        tid += f"_t{trial}"
    return tid


def mk(suite: str, entry: dict, op: str, severity: str, params: dict | None = None,
       *, decode_mode: str = "default", tier: str = "", clean: bool = False,
       chain: list | None = None, reg_suite: str | None = None, trial: int = 0,
       wrong_key: bool = False, reproduces: str | None = None,
       baseline_ok: bool | None = None, tid: str | None = None,
       seed: int | None = None) -> dict:
    params = dict(params or {})
    if isinstance(decode_mode, bool):        # step_needs_auto returns bool
        decode_mode = "auto" if decode_mode else "default"
    tid = tid or mk_id(suite, entry["id"], op, params, trial)
    if baseline_ok is None:
        baseline_ok = BASELINE_OK.get(entry["id"], True) if not clean else True
    if suite == "baseline":
        baseline_ok = True
    spec = {
        "id": tid,
        "suite": suite,
        "entry": entry,
        "op": op,
        "severity": severity,
        "params": params,
        "trial": trial,
        "seed": seed if seed is not None else seed_for(tid),
        "decode_mode": decode_mode,
        "tier": tier or tier_of(entry),
        "clean": clean,
        "baseline_ok": baseline_ok,
        "evidence": f"{suite}/{tid}",
    }
    if chain is not None:
        spec["chain"] = chain
    if reg_suite:
        spec["reg_suite"] = reg_suite
    if wrong_key:
        spec["wrong_key"] = True
    if reproduces:
        spec["reproduces"] = reproduces
    return spec


def load_baseline_ok() -> dict[str, bool]:
    ok: dict[str, bool] = {}
    for r in B.read_records():
        if r.get("suite") == "baseline":
            ok[r["image_id"]] = r.get("status") == "PASS"
    return ok


# ------------------------------------------------------------------- builders
def build_baseline() -> list[dict]:
    return [mk("baseline", e, "identity", "pristine round-trip (control)",
               baseline_ok=True) for e in ALL]


# JPEG quality sweep + cross-resolution check at two operating points.
JPEG_QS = [100, 95, 90, 85, 80, 75, 70, 60, 50, 40, 30, 20, 10, 5]


def build_jpeg() -> list[dict]:
    specs = [mk("jpeg", e, "jpeg", f"JPEG quality {q}", {"q": q})
             for e in SWEEP for q in JPEG_QS]
    # resolution dependence of one moderate and one harsh operating point
    for e in ALL:
        if e["width"] == 1024:
            continue
        for q in (70, 50):
            specs.append(mk("jpeg", e, "jpeg", f"JPEG quality {q}",
                            {"q": q}, tier=tier_of(e)))
    return specs


# Resize sweep: downscale factors, interpolation comparison, round-trip up.
RESIZE_FACTORS = [0.9, 0.75, 0.5, 0.33, 0.25, 0.1]
RESIZE_METHODS = ["nearest", "linear", "cubic", "lanczos", "area"]
RESIZE_UP = [0.75, 0.5, 0.25]


def build_resizing() -> list[dict]:
    specs = []
    for e in SWEEP:
        for f in RESIZE_FACTORS:
            specs.append(mk("resizing", e, "resize",
                            f"downscale to {f:.0%} of native (lanczos)",
                            {"factor": f, "method": "lanczos"},
                            decode_mode=step_needs_auto(
                                "resizing", "resize",
                                {"factor": f, "method": "lanczos"})))
        for m in RESIZE_METHODS:
            specs.append(mk("resizing", e, "resize",
                            f"downscale 50%, {m} interpolation",
                            {"factor": 0.5, "method": m},
                            decode_mode=step_needs_auto(
                                "resizing", "resize",
                                {"factor": 0.5, "method": m})))
        for f in RESIZE_UP:
            specs.append(mk("resizing", e, "resize",
                            f"downscale {f:.0%} then back to native ({f:g})",
                            {"factor": f, "method": "lanczos",
                             "mode": "up_after_down"}, decode_mode="default"))
    return specs


# Crop sweep: centre crop at every severity, corner/random at the middle band.
CROP_KEEPS = [0.9, 0.7, 0.5, 0.3, 0.2, 0.1]
CROP_MID_KEEP = [0.7, 0.5, 0.3]
CROP_MID_POS = ["tl", "tr", "bl", "br", "random"]


def build_cropping() -> list[dict]:
    specs = []
    for e in SWEEP:
        for k in CROP_KEEPS:
            specs.append(mk("cropping", e, "crop",
                            f"centre crop, keep {k:.0%} of each side",
                            {"keep": k, "position": "center"}))
        for k in CROP_MID_KEEP:
            for pos in CROP_MID_POS:
                specs.append(mk("cropping", e, "crop",
                                f"crop keep {k:.0%}, {pos} corner"
                                if pos != "random" else
                                f"crop keep {k:.0%}, random position",
                                {"keep": k, "position": pos}))
    return specs


# Rotation sweep: every angle without expansion + expansion at key angles.
ROT_ANGLES = [0.5, 1, 2, 5, 10, 15, 30, 45, 90, 180]
ROT_EXPAND_ANGLES = [0.5, 2, 5, 10, 30, 90, 180]


def build_rotation() -> list[dict]:
    specs = []
    for e in SWEEP:
        for a in ROT_ANGLES:
            specs.append(mk("rotation", e, "rotate", f"rotate {a}deg",
                            {"degrees": a, "expand": False},
                            decode_mode=step_needs_auto(
                                "rotation", "rotate",
                                {"degrees": a, "expand": False})))
        for a in ROT_EXPAND_ANGLES:
            specs.append(mk("rotation", e, "rotate",
                            f"rotate {a}deg, canvas expanded",
                            {"degrees": a, "expand": True},
                            decode_mode=step_needs_auto(
                                "rotation", "rotate",
                                {"degrees": a, "expand": True})))
    return specs


def build_color() -> list[dict]:
    specs = []
    for e in SWEEP:
        for p in (-40, -25, -10, 10, 25, 40):
            specs.append(mk("color", e, "brightness",
                            f"brightness {p:+d}%", {"pct": p}))
        for a in (0.5, 0.7, 0.85, 1.15, 1.3, 1.5):
            specs.append(mk("color", e, "contrast",
                            f"contrast alpha {a}", {"alpha": a}))
        for s in (0.0, 0.25, 0.5, 0.75, 1.5, 2.0):
            specs.append(mk("color", e, "saturation",
                            f"saturation scale {s:g}", {"scale": s}))
        specs.append(mk("color", e, "grayscale", "converted to grayscale"))
        for h in (-45, -20, 20, 45):
            specs.append(mk("color", e, "hue", f"hue shift {h}deg",
                            {"degrees": h}))
        for g in (0.4, 0.6, 0.8, 1.25, 1.6, 2.2):
            specs.append(mk("color", e, "gamma", f"gamma {g}", {"g": g}))
        for ch in ("b", "r"):
            for gain in (0.5, 1.5):
                specs.append(mk("color", e, "channel",
                                f"{ch.upper()} channel gain {gain}",
                                {"channel": ch, "gain": gain}))
        for mode in ("warm", "cool"):
            specs.append(mk("color", e, "temperature",
                            f"{mode} white balance", {"mode": mode}))
        specs.append(mk("color", e, "ycbcr",
                        "BGR->YCrCb->BGR round trip"))
    return specs


def build_filtering() -> list[dict]:
    specs = []
    for e in SWEEP:
        for s in (0.5, 1, 2, 3, 5, 8):
            specs.append(mk("filtering", e, "gaussian_blur",
                            f"gaussian blur sigma {s}", {"sigma": s}))
        for k in (3, 5, 7, 9):
            specs.append(mk("filtering", e, "median_blur",
                            f"median blur k={k}", {"k": k}))
        for k in (3, 5, 9, 15):
            specs.append(mk("filtering", e, "motion_blur",
                            f"motion blur k={k}", {"k": k}))
        specs.append(mk("filtering", e, "sharpen", "3x3 sharpen kernel"))
        for a in (0.5, 1, 2):
            specs.append(mk("filtering", e, "unsharp",
                            f"unsharp mask alpha {a}", {"alpha": a}))
        for s in (2, 5, 10, 20, 40):
            specs.append(mk("filtering", e, "gauss_noise",
                            f"gaussian noise sigma {s}", {"sigma": s}))
        for d in (0.001, 0.01, 0.05):
            specs.append(mk("filtering", e, "salt_pepper",
                            f"salt & pepper density {d:g}", {"density": d}))
        for h in (3, 7, 12):
            specs.append(mk("filtering", e, "denoise",
                            f"non-local means denoise h={h}", {"h": h}))
        for k in (3, 5, 9):
            specs.append(mk("filtering", e, "smooth",
                            f"box blur {k}x{k}", {"k": k}))
    return specs


def build_format_conversion() -> list[dict]:
    cases = [
        ("fmt_jpeg", "PNG -> JPEG q85", {"q": 85}),
        ("fmt_jpeg_png", "PNG -> JPEG q85 -> PNG", {"q": 85}),
        ("fmt_webp", "PNG -> WebP q85", {"q": 85}),
        ("fmt_jpeg_webp", "PNG -> JPEG q85 -> WebP q95", {"q1": 85, "q2": 95}),
        ("fmt_webp_jpeg", "PNG -> WebP q95 -> JPEG q85", {"q1": 95, "q2": 85}),
        ("fmt_webp_png", "PNG -> WebP q95 -> PNG", {"q1": 95}),
        ("fmt_png_bmp_png", "PNG -> BMP -> PNG", {}),
        ("to_png", "lossless re-save as PNG (control)", {}),
    ]
    return [mk("format_conversion", e, op, label, params)
            for e in SWEEP for (op, label, params) in cases]


def build_screenshots() -> list[dict]:
    specs = []
    for e in SWEEP:
        specs.append(mk("screenshots", e, "shot_native",
                        "native-resolution capture (control)"))
        for s in (0.75, 0.5, 0.33, 0.25):
            specs.append(mk("screenshots", e, "shot_scaled",
                            f"captured at {s:g} display scale",
                            {"scale": s},
                            decode_mode=step_needs_auto(
                                "screenshots", "shot_scaled", {"scale": s})))
        for d in (1.5, 2.0):
            specs.append(mk("screenshots", e, "shot_dpr",
                            f"captured on dPR {d} display",
                            {"dpr": d},
                            decode_mode=step_needs_auto(
                                "screenshots", "shot_dpr", {"dpr": d})))
        specs.append(mk("screenshots", e, "shot_display_adjust",
                        "display brightness 1.1",
                        {"brightness": 1.1, "saturation": 1.0}))
        specs.append(mk("screenshots", e, "shot_display_adjust",
                        "display brightness 0.9, saturation 1.2",
                        {"brightness": 0.9, "saturation": 1.2}))
        for fmt, q in (("jpg", 90), ("webp", 90)):
            specs.append(mk("screenshots", e, "shot_format",
                            f"capture saved as {fmt} q{q}",
                            {"fmt": fmt, "q": q}))
        specs.append(mk("screenshots", e, "shot_crop",
                        "capture cropped to 90% content area",
                        {"keep": 0.9}))
    return specs


# ------------------------------------------------------- combined scenarios
SCENARIOS: dict[str, list[tuple[str, str, dict]]] = {
    "social_recompress": [
        ("resizing", "resize", {"factor": 0.75, "method": "lanczos"}),
        ("jpeg", "jpeg", {"q": 80}),
        ("jpeg", "jpeg", {"q": 85}),
    ],
    "profile_pic": [
        ("cropping", "square", {"position": "center", "size": 400}),
        ("jpeg", "jpeg", {"q": 85}),
    ],
    "screenshot_thief": [
        ("screenshots", "shot_scaled", {"scale": 0.5}),
        ("screenshots", "shot_format", {"fmt": "jpg", "q": 90}),
        ("cropping", "crop", {"keep": 0.9, "position": "center"}),
    ],
    "aggressive_edit": [
        ("rotation", "rotate", {"degrees": 7.0, "expand": False}),
        ("color", "brightness", {"pct": 8.0}),
        ("color", "contrast", {"alpha": 1.1}),
        ("filtering", "gaussian_blur", {"sigma": 1.0}),
        ("jpeg", "jpeg", {"q": 60}),
    ],
    "multi_reencode": [
        ("jpeg", "jpeg", {"q": 90}),
        ("jpeg", "jpeg", {"q": 85}),
        ("jpeg", "jpeg", {"q": 80}),
        ("jpeg", "jpeg", {"q": 75}),
    ],
}

CHAIN_MENU: list[tuple[str, str, dict[str, list]]] = [
    ("jpeg", "jpeg", {"q": [60, 70, 80, 90]}),
    ("resizing", "resize", {"factor": [0.5, 0.75, 0.9],
                            "method": ["lanczos"]}),
    ("cropping", "crop", {"keep": [0.6, 0.8, 0.9], "position": ["center"]}),
    ("rotation", "rotate", {"degrees": [-3.0, -1.0, 1.0, 3.0],
                            "expand": [False]}),
    ("color", "brightness", {"pct": [-12.0, -8.0, 8.0, 12.0]}),
    ("color", "contrast", {"alpha": [0.85, 0.9, 1.1, 1.15]}),
    ("filtering", "gaussian_blur", {"sigma": [0.5, 1.0, 1.5]}),
    ("color", "saturation", {"scale": [0.8, 1.2]}),
    ("format_conversion", "fmt_webp", {"q": [80, 90]}),
    ("screenshots", "shot_display_adjust",
     {"brightness": [0.95, 1.05], "saturation": [1.0]}),
]


def _chain_decode_mode(chain: list[tuple[str, str, dict]]) -> str:
    return "auto" if chain_needs_auto(chain) else "default"


def build_combined() -> list[dict]:
    specs = []
    for e in SWEEP:
        for name, chain in SCENARIOS.items():
            specs.append(mk("combined", e, "chain", f"scenario: {name}",
                            {"scenario": name},
                            chain=[{"suite": s, "op": o, "params": p}
                                   for s, o, p in chain],
                            decode_mode=_chain_decode_mode(chain)))
        for i in range(6):
            tid = mk_id("combined", e["id"], "chain",
                        {"random": i})
            rng = __import__("numpy").random.default_rng(seed_for(tid))
            n = int(rng.integers(3, 6))
            chain = []
            last = None
            while len(chain) < n:
                idx = int(rng.integers(len(CHAIN_MENU)))
                if idx == last and len(CHAIN_MENU) > 1:
                    continue
                last = idx
                suite, op, choices = CHAIN_MENU[idx]
                params = {k: v[int(rng.integers(len(v)))]
                          for k, v in choices.items()}
                chain.append((suite, op, params))
            specs.append(mk("combined", e, "chain",
                            "random chain: " + " -> ".join(
                                f"{o}{slug(p)}" for _, o, p in chain),
                            {"random": i},
                            chain=[{"suite": s, "op": o, "params": p}
                                   for s, o, p in chain],
                            decode_mode=_chain_decode_mode(chain), tid=tid))
    return specs


# ------------------------------------------------------------- thresholds
# (name, reg_suite, op, base_params, lo, hi, tol, passes_at, decode_mode, fmt)
def build_auto_calib() -> list[dict]:
    """Re-run severities that run `default` in the main suites, but with
    decode_mode="auto", to prove the claimed verdict equivalence.

    `auto` is a strict superset of `default` (it searches (1,0) first), so
    every case must classify identically or better; each record carries
    `reproduces` = the id of the default-mode original it validates.
    Cases: grid-impossible geometry (resize 0.9, rotate 5deg, dpr 1.5) and
    identity-geometry controls (jpeg, crop, up_after_down, a non-geo chain).
    """
    cases: list[tuple[str, str, dict]] = [
        ("resizing", "resize", {"factor": 0.9, "method": "lanczos"}),
        ("rotation", "rotate", {"degrees": 5.0, "expand": False}),
        ("screenshots", "shot_dpr", {"dpr": 1.5}),
        ("jpeg", "jpeg", {"q": 85}),
        ("cropping", "crop", {"keep": 0.5, "position": "center"}),
        ("resizing", "resize", {"factor": 0.5, "method": "lanczos",
                                "mode": "up_after_down"}),
    ]
    specs = []
    for e in SWEEP:
        for suite, op, params in cases:
            orig = mk_id(suite, e["id"], op, params)
            specs.append(mk("auto_calib", e, op,
                            f"auto re-run of {suite} {slug(params)}",
                            dict(params), decode_mode="auto",
                            tid=f"{orig}__auto", reproduces=orig,
                            reg_suite=suite))
        chain = SCENARIOS["multi_reencode"]
        orig = mk_id("combined", e["id"], "chain",
                     {"scenario": "multi_reencode"})
        specs.append(mk("auto_calib", e, "chain",
                        "auto re-run of combined multi_reencode",
                        {"scenario": "multi_reencode"},
                        chain=[{"suite": s, "op": o, "params": p}
                               for s, o, p in chain],
                        decode_mode="auto", tid=f"{orig}__auto",
                        reproduces=orig, reg_suite="combined"))
    return specs


def _fmt2(v: float) -> float:
    return round(v, 2)


def _fmt1(v: float) -> float:
    return round(v, 1)


# plain (picklable) formatters: bisect_pair is sent to a process pool
THRESH_PARAMS = [
    ("jpeg_q", "jpeg", "jpeg", {}, 5, 100, 5, "hi", "default", int),
    ("crop_keep", "cropping", "crop", {"position": "center"},
     0.1, 1.0, 0.05, "hi", "default", _fmt2),
    ("resize_factor", "resizing", "resize", {"method": "lanczos"},
     0.1, 1.0, 0.05, "hi", "auto", _fmt2),
    # rot range starts at 1.0: the shipped auto grid has no 0.5deg
    # hypothesis, so 0.5deg fails while 1-2deg pass (non-monotonic start;
    # the 0.5deg failure is preserved in the rotation suite and in the
    # leftover thr__rot_deg__*__v0.5 probe records).
    ("rot_deg", "rotation", "rotate", {"expand": False},
     1.0, 180.0, 1.0, "lo", "auto", _fmt1),
    ("blur_sigma", "filtering", "gaussian_blur", {},
     0.1, 8.0, 0.25, "lo", "default", _fmt2),
]

THRESH_IMAGES = ["photograph_1024x1024", "texture_1024x1024",
                 "illustration_1024x1024"]


def _passed(rec: dict) -> bool:
    return rec.get("status") == "PASS"


def bisect_pair(task: tuple) -> tuple[list[dict], dict]:
    """Run one (param, image) bisection to completion inside a worker.

    Returns (new probe records, summary record).  Probes already present in
    results.jsonl are replayed from disk instead of re-executed.
    """
    cfg, entry = task
    (name, reg_suite, op, base, lo0, hi0, tol, passes_at,
     decode_mode, fmt) = cfg
    prefix = f"thr__{name}__{entry['id']}__"
    done = {r["id"]: r for r in B.read_records()
            if r.get("id", "").startswith(prefix)}
    fresh: list[dict] = []

    def probe(v):
        params = dict(base)
        param_key = {"jpeg_q": "q", "crop_keep": "keep",
                     "resize_factor": "factor", "rot_deg": "degrees",
                     "blur_sigma": "sigma"}[name]
        params[param_key] = v
        pid = f"thr__{name}__{entry['id']}__{slug({'v': fmt(v)})}"
        if pid in done:
            return done[pid]
        spec = mk("thresholds", entry, op, f"{name}={fmt(v)}", params,
                  reg_suite=reg_suite, decode_mode=decode_mode,
                  baseline_ok=BASELINE_OK.get(entry["id"], True), tid=pid)
        rec = B.run_one(spec)
        done[pid] = rec
        fresh.append(rec)
        return rec

    lo, hi = fmt(lo0), fmt(hi0)
    r_lo, r_hi = probe(lo), probe(hi)
    p_lo, p_hi = _passed(r_lo), _passed(r_hi)
    note = None
    fail_v = pass_v = None
    if p_lo == p_hi:
        note = ("both endpoints pass (threshold below range)" if p_lo
                else "both endpoints fail (threshold above range)")
    elif passes_at == "hi":
        if p_lo:  # inverted vs expectation -> monotonicity violated
            note = "monotonicity violated: lo passes but hi fails"
        else:
            fail_v, pass_v = lo, hi
    else:  # passes at lo (max-pass parameter)
        if p_hi:
            note = "monotonicity violated: hi passes but lo fails"
        else:
            fail_v, pass_v = hi, lo

    n_probes = 2
    if fail_v is not None:
        while abs(pass_v - fail_v) > tol:
            mid = fmt((pass_v + fail_v) / 2.0)
            if mid in (pass_v, fail_v):
                break
            r = probe(mid)
            n_probes += 1
            if _passed(r):
                pass_v = mid
            else:
                fail_v = mid
            if n_probes > 20:
                note = "probe budget exhausted"
                break

    summary = {
        "id": f"thr__{name}__{entry['id']}__summary",
        "suite": "thresholds",
        "kind": "threshold_summary",
        "param": name,
        "image_id": entry["id"],
        "category": entry["category"],
        "res": f"{entry['width']}x{entry['height']}",
        "tolerance": tol,
        "passes_at": passes_at,
        "bracket_fail": fail_v,
        "bracket_pass": pass_v,
        "note": note,
        "n_probes": n_probes,
        "status": "THRESHOLD",
        "baseline_ok": BASELINE_OK.get(entry["id"], True),
        "decode_mode": decode_mode,
    }
    if not summary["baseline_ok"]:
        summary["status"] = "BASELINE_FAIL"
    return fresh, summary


def run_thresholds(workers: int) -> dict[str, int]:
    tasks = [(cfg, IMAGES[i]) for cfg in THRESH_PARAMS
             for i in THRESH_IMAGES]
    done = B.completed_ids()
    tasks = [t for t in tasks
             if f"thr__{t[0][0]}__{t[1]['id']}__summary" not in done]
    counts = {"total": len(tasks) * 2, "skipped": 0, "ok": 0, "error": 0}
    if not tasks:
        print("[thresholds] all bisections already done")
        return counts
    print(f"[thresholds] {len(tasks)} bisections, workers={workers}",
          flush=True)
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    t0 = time.time()
    with ctx.Pool(processes=workers) as pool:
        for fresh, summary in pool.imap_unordered(bisect_pair, tasks):
            for rec in fresh:
                if rec["id"] not in done:
                    B.store(rec)
                    counts["ok"] += int(rec.get("status") != "ERROR")
                    counts["error"] += int(rec.get("status") == "ERROR")
            if summary["id"] not in done:
                B.store(summary)
    print(f"[thresholds] done in {time.time() - t0:.0f}s", flush=True)
    return counts


# --------------------------------------------------------------- stochastic
STOCH_IMAGES = ["photograph_1024x1024", "texture_1024x1024"]
STOCH_TRIALS = 20


def build_stochastic() -> list[dict]:
    specs = []
    for iid in STOCH_IMAGES:
        e = IMAGES[iid]
        for s in (5, 15, 30):
            for t in range(STOCH_TRIALS):
                specs.append(mk("stochastic", e, "gauss_noise",
                                f"gaussian noise sigma {s}",
                                {"sigma": s}, reg_suite="filtering",
                                trial=t))
        for d in (0.01, 0.05):
            for t in range(STOCH_TRIALS):
                specs.append(mk("stochastic", e, "salt_pepper",
                                f"salt & pepper density {d:g}",
                                {"density": d}, reg_suite="filtering",
                                trial=t))
        for t in range(STOCH_TRIALS):
            specs.append(mk("stochastic", e, "crop",
                            "centre-independent random crop keep 50%",
                            {"keep": 0.5, "position": "random"},
                            reg_suite="cropping", trial=t))
    return specs


# ------------------------------------------------------------- false positives
FOREIGN_DIR = "/home/wolfplayz/Downloads/arts"


def foreign_entries(n: int = 10) -> list[dict]:
    import hashlib as _h
    from PIL import Image
    used = {e.get("source") for e in MANIFEST if e.get("source")}
    out = []
    for fname in sorted(os.listdir(FOREIGN_DIR)):
        path = os.path.join(FOREIGN_DIR, fname)
        if not os.path.isfile(path) or path in used:
            continue
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:  # noqa: BLE001
            continue
        digest = _h.sha256(fname.encode()).hexdigest()[:8]
        out.append({
            "id": f"foreign_{digest}",
            "category": "foreign",
            "width": w, "height": h,
            "file": path,
            "source": path,
        })
        if len(out) >= n:
            break
    return out


def build_fp() -> list[dict]:
    specs = [mk("fp", e, "identity",
                "pristine source, never watermarked", clean=True)
             for e in ALL]
    specs += [mk("fp", e, "identity",
                 "foreign image, never watermarked", clean=True,
                 tier="foreign")
              for e in foreign_entries()]
    return specs


# ---------------------------------------------------------------- integrity
def build_integrity() -> list[dict]:
    specs = []
    for e in SWEEP:
        for f in (0.25, 0.5):
            specs.append(mk("integrity", e, "tamper_region",
                            f"centre region {f:.0%} zeroed",
                            {"frac": f}))
        for f in (0.05, 0.2):
            specs.append(mk("integrity", e, "tamper_pixels",
                            f"{f:.0%} pixels replaced by noise",
                            {"frac": f}))
        for f in (0.5, 0.8):
            specs.append(mk("integrity", e, "truncate",
                            f"file truncated to {f:.0%} of bytes",
                            {"frac": f}))
        specs.append(mk("integrity", e, "identity",
                        "decoded with an untrusted public key",
                        {}, reg_suite="baseline", wrong_key=True,
                        baseline_ok=BASELINE_OK.get(e["id"], True)))
    return specs


# ---------------------------------------------------------------- spot checks
# Re-runs of fixed tests to prove determinism (same seed -> same result).
SPOT_TARGETS = [
    ("jpeg", "photograph_1024x1024", "jpeg", {"q": 75}, "default", 0),
    ("jpeg", "texture_1024x1024", "jpeg", {"q": 50}, "default", 0),
    ("cropping", "photograph_1024x1024", "crop",
     {"keep": 0.5, "position": "center"}, "default", 0),
    ("resizing", "photograph_1024x1024", "resize",
     {"factor": 0.5, "method": "lanczos"}, "auto", 0),
    ("rotation", "photograph_1024x1024", "rotate",
     {"degrees": 2.0, "expand": False}, "auto", 0),
    ("stochastic", "texture_1024x1024", "gauss_noise", {"sigma": 15.0},
     "default", 0),
    ("color", "illustration_1024x1024", "gamma", {"g": 0.6}, "default", 0),
    ("combined", "gradient_1024x1024", "chain",
     {"scenario": "social_recompress"}, "auto", 0),
]


def build_spot() -> list[dict]:
    specs = []
    for suite, iid, op, params, mode, trial in SPOT_TARGETS:
        entry = IMAGES[iid]
        orig_id = mk_id(suite, iid, op, params, trial)
        chain = None
        if op == "chain":
            chain = [{"suite": s, "op": o, "params": p}
                     for s, o, p in SCENARIOS[params["scenario"]]]
        reg = None
        if op != "chain":
            # registry lookup must use the ORIGINAL suite, not "spot"
            reg = "filtering" if suite == "stochastic" else suite
        specs.append(mk("spot", entry, op, f"re-run of {orig_id}", params,
                        decode_mode=mode, chain=chain, reg_suite=reg,
                        trial=trial, reproduces=orig_id,
                        tid=f"spot__{orig_id}", seed=seed_for(orig_id),
                        baseline_ok=BASELINE_OK.get(iid, True)))
    return specs


# --------------------------------------------------------------------- main
BUILDERS = {
    "baseline": build_baseline,
    "jpeg": build_jpeg,
    "resizing": build_resizing,
    "cropping": build_cropping,
    "rotation": build_rotation,
    "color": build_color,
    "filtering": build_filtering,
    "format_conversion": build_format_conversion,
    "screenshots": build_screenshots,
    "combined": build_combined,
    "stochastic": build_stochastic,
    "fp": build_fp,
    "integrity": build_integrity,
    "spot": build_spot,
    "auto_calib": build_auto_calib,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suites", nargs="*", help="suites to run, or 'all'")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap specs per suite (smoke tests)")
    ap.add_argument("--list", action="store_true", help="list suites")
    args = ap.parse_args(argv)

    if args.list or not args.suites:
        for name in ORDER:
            n = len(BUILDERS[name]()) if name != "thresholds" else \
                len(THRESH_PARAMS) * len(THRESH_IMAGES)
            print(f"  {name:20s} {n:5d} tests")
        return 0

    suites = list(ORDER) if args.suites == ["all"] else args.suites
    unknown = [s for s in suites if s not in BUILDERS and s != "thresholds"]
    if unknown:
        print(f"unknown suites: {unknown}", file=sys.stderr)
        return 2

    B.capture_environment()
    global BASELINE_OK
    t_all = time.time()
    for name in suites:
        BASELINE_OK = load_baseline_ok()
        if name != "baseline" and not BASELINE_OK and name not in ("fp",):
            print(f"WARNING: no baseline records yet - run 'baseline' first "
                  f"for correct gating of {name}")
        if name == "thresholds":
            run_thresholds(args.workers)
            continue
        specs = BUILDERS[name]()
        if args.limit:
            specs = specs[:args.limit]
        B.execute(name, specs, workers=args.workers,
                  label=f"{len(specs)} tests")
    print(f"all requested suites finished in {time.time() - t_all:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
