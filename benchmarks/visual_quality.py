#!/usr/bin/env python3
"""Visual-quality pass: PSNR / SSIM / LPIPS / MAE + amplified diff maps.

Reads ``results/results.jsonl`` and, for every record that carries an
evidence file, compares

  * **watermark cost**   : watermarked PNG vs. the pristine source image
                           (what the invisible mark itself costs), and
  * **alteration cost**  : altered evidence vs. the reference image
                           (the same distortion applied to the source).

LPIPS (AlexNet, perceptual) is computed on images downscaled to <=1024 on
the long edge (lpips requirement, documented in the report).  Amplified
(|diff| x K) maps are written to ``visual_comparisons/``.

Output: ``results/visual_quality.csv`` (+ ``visual_quality.json``).

Usage:
    .venv/bin/python benchmarks/visual_quality.py            # all records
    .venv/bin/python benchmarks/visual_quality.py --limit 50
    .venv/bin/python benchmarks/visual_quality.py --no-lpips
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import benchlib as B  # noqa: E402

RESULTS = os.path.join(HERE, "results", "results.jsonl")
VQ_CSV = os.path.join(HERE, "results", "visual_quality.csv")
VQ_JSON = os.path.join(HERE, "results", "visual_quality.json")
DIFF_DIR = os.path.join(HERE, "visual_comparisons")
AMP = 10  # diff-map amplification factor


# ------------------------------------------------------------------ metrics
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(d * d))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    if a.ndim == 3:
        return float(structural_similarity(a, b, channel_axis=2,
                                           data_range=255))
    return float(structural_similarity(a, b, data_range=255))


_LPIPS = None


def lpips(a: np.ndarray, b: np.ndarray) -> float:
    """LPIPS on RGB, long edge <=1024 (lpips requirement)."""
    global _LPIPS
    if _LPIPS is None:
        import lpips as _l
        import torch
        _LPIPS = (_l.LPIPS(net="alex"), torch)
    net, torch = _LPIPS

    def prep(img: np.ndarray) -> "torch.Tensor":
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(h, w) > 1024:
            s = 1024.0 / max(h, w)
            rgb = cv2.resize(rgb, (int(w * s), int(h * s)),
                             interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
        return t.unsqueeze(0)

    with torch.no_grad():
        v = net(prep(a), prep(b))
    return float(v.item())


def diff_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Amplified absolute-difference map (uint8 BGR, hot-ish grayscale)."""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    d = np.clip(d * AMP, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(d, cv2.COLORMAP_INFERNO)


# ------------------------------------------------------------------- driver
_MANIFEST = None
_SPEC_INDEX: dict[str, dict] | None = None


def manifest_index() -> dict[str, dict]:
    global _MANIFEST
    if _MANIFEST is None:
        _MANIFEST = {e["id"]: e for e in B.load_manifest()}
    return _MANIFEST


def spec_index() -> dict[str, dict]:
    """id -> spec for every suite builder (rebuilds chains for references)."""
    global _SPEC_INDEX
    if _SPEC_INDEX is None:
        import run as R
        idx: dict[str, dict] = {}
        for name, builder in R.BUILDERS.items():
            try:
                for s in builder():
                    idx[s["id"]] = s
            except Exception:  # noqa: BLE001 - builders needing baseline records
                continue
        _SPEC_INDEX = idx
    return _SPEC_INDEX


def load_records() -> list[dict]:
    return B.read_records()


def ref_bytes_for(rec: dict) -> bytes | None:
    """Reference = same distortion applied to the pristine source."""
    entry = manifest_index().get(rec["image_id"])
    if entry is None or rec.get("clean"):
        return None
    spec = spec_index().get(rec["id"])
    if spec is None:  # thresholds probes / spot re-runs rebuilt on the fly
        spec = {
            "suite": rec.get("suite"), "op": rec.get("op"),
            "params": rec.get("params", {}), "seed": rec.get("seed", 0),
            "reg_suite": _THRESH_SUITE.get(rec.get("param", ""),
                                           rec.get("suite")),
        }
        if rec.get("suite") == "thresholds":
            spec["params"] = {k: v for k, v in rec.get("params", {}).items()
                              if k != "op"}
    try:
        rb, _ = B._reference(entry, spec)
        return rb
    except Exception:  # noqa: BLE001 - reference is best effort
        return None


_THRESH_SUITE = {
    "jpeg_q": "jpeg", "crop_keep": "cropping", "resize_factor": "resizing",
    "rot_deg": "rotation", "blur_sigma": "filtering",
}


# ------------------------------------------------------- parallel worker
_WM_CACHE: dict[str, dict | None] = {}


def _worker_init() -> None:
    """1 thread per worker: avoid oversubscription on a 4-core box."""
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass


def _wm_cost(image_id: str) -> dict | None:
    """Watermark cost (source vs watermarked) - identical for every record
    of an image; computed once per process instead of 1370x."""
    if image_id in _WM_CACHE:
        return _WM_CACHE[image_id]
    wm_path = os.path.join(HERE, "baseline",
                           f"baseline__{image_id}__identity__none.png")
    entry = manifest_index().get(image_id)
    src_path = os.path.join(HERE, entry["file"]) if entry else None
    out: dict | None = None
    if src_path and os.path.exists(src_path) and os.path.exists(wm_path):
        src = cv2.imread(src_path, cv2.IMREAD_COLOR)
        wm = cv2.imread(wm_path, cv2.IMREAD_COLOR)
        if src is not None and wm is not None and src.shape == wm.shape:
            out = {"wm_psnr": round(psnr(src, wm), 3),
                   "wm_ssim": round(ssim(src, wm), 4),
                   "wm_mae": round(mae(src, wm), 4),
                   "_src": src, "_wm": wm}
    _WM_CACHE[image_id] = out
    return out


def process_record(rec: dict, no_lpips: bool = False,
                   no_diff_maps: bool = False,
                   only_baseline: bool = False) -> dict | None:
    """Compute one quality row (watermark cost + alteration cost).
    Runs in worker processes; all helpers use module-level caches."""
    ev_rel = rec.get("evidence")
    if not ev_rel:
        return None
    ev_path = os.path.join(HERE, ev_rel)
    if not os.path.exists(ev_path):
        return None
    altered = cv2.imread(ev_path, cv2.IMREAD_COLOR)
    if altered is None:
        return None
    row = {"id": rec["id"], "suite": rec["suite"],
           "image_id": rec["image_id"], "status": rec.get("status"),
           "op": rec.get("op"), "severity": rec.get("severity")}

    # --- watermark cost: source vs watermarked (cached per image) -----
    wc = _wm_cost(rec["image_id"])
    if wc is not None:
        row["wm_psnr"], row["wm_ssim"], row["wm_mae"] = (
            wc["wm_psnr"], wc["wm_ssim"], wc["wm_mae"])
        if not no_lpips:
            row["wm_lpips"] = round(lpips(wc["_src"], wc["_wm"]), 5)
        if not no_diff_maps:
            dm = diff_map(wc["_src"], wc["_wm"])
            cv2.imwrite(os.path.join(
                DIFF_DIR, f"wm__{rec['image_id']}__diff.png"), dm)

    # --- alteration cost: altered vs reference ------------------------
    if (not only_baseline) and not rec.get("clean"):
        ref_b = ref_bytes_for(rec)
        if ref_b is not None:
            ref = cv2.imdecode(np.frombuffer(ref_b, np.uint8),
                               cv2.IMREAD_COLOR)
            if ref is not None and ref.shape == altered.shape:
                row["alt_psnr"] = round(psnr(ref, altered), 3)
                row["alt_ssim"] = round(ssim(ref, altered), 4)
                row["alt_mae"] = round(mae(ref, altered), 4)
                if not no_lpips:
                    row["alt_lpips"] = round(lpips(ref, altered), 5)
                if not no_diff_maps:
                    dm = diff_map(ref, altered)
                    safe = rec["id"][:120]
                    cv2.imwrite(os.path.join(
                        DIFF_DIR, f"alt__{safe}__diff.png"), dm)

    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-diff-maps", action="store_true")
    ap.add_argument("--only-baseline", action="store_true",
                    help="only watermark-cost rows (source vs watermarked)")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel worker processes (default 4)")
    args = ap.parse_args(argv)

    os.makedirs(DIFF_DIR, exist_ok=True)
    recs = load_records()
    # one row per distinct (record) - keep first occurrence per id
    seen: set[str] = set()
    uniq = []
    for r in recs:
        if r.get("kind") == "threshold_summary" or r["id"] in seen:
            continue
        seen.add(r["id"])
        uniq.append(r)
    if args.only_baseline:
        uniq = [r for r in uniq if r.get("suite") == "baseline"]
    if args.limit:
        uniq = uniq[:args.limit]

    rows = []
    t0 = time.time()
    fn = functools.partial(process_record, no_lpips=args.no_lpips,
                           no_diff_maps=args.no_diff_maps,
                           only_baseline=args.only_baseline)
    workers = max(1, min(args.workers, os.cpu_count() or 1))
    print(f"  {len(uniq)} unique records, {workers} workers", flush=True)
    with Pool(workers, initializer=_worker_init) as pool:
        for i, row in enumerate(pool.imap(fn, uniq, chunksize=4)):
            if row is not None:
                rows.append(row)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(uniq)} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    with open(VQ_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    with open(VQ_JSON, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {len(rows)} rows -> {VQ_CSV} "
          f"in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
