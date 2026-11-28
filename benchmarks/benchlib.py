"""Shared infrastructure for the watermark robustness benchmark.

Responsibilities:
  * canonical signed payload + persistent benchmark key (stable key_id),
  * watermarked-image encode cache under ``baseline/``,
  * one test executor (``run_one``) used by the multiprocessing pool,
  * result classification (PASS / PARTIAL / DETECTED / FAIL / INVALID /
    FALSE_POSITIVE / BASELINE_FAIL - never counting partial as full success),
  * resumable JSONL output with unique test ids,
  * environment capture for the report.

The benchmark only *uses* the shipped ``watermark_core`` encoder/decoder
(``embed_array`` / ``decode_bytes``, the same functions behind the CLI and
API); it never modifies the algorithm.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
CORE = os.path.join(REPO, "core")
for _p in (CORE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from watermark_core import crypto, frame as frame_mod, spec  # noqa: E402
from watermark_core.image import decode_bytes, embed_array  # noqa: E402
from watermark_core.metrics import measure_ber  # noqa: E402
from watermark_core.payload import Payload  # noqa: E402

MANIFEST = os.path.join(HERE, "dataset", "manifest.json")
KEY_DIR = os.path.join(HERE, "keys")
RESULTS = os.path.join(HERE, "results", "results.jsonl")
ENV_JSON = os.path.join(HERE, "results", "environment.json")
BASELINE = os.path.join(HERE, "baseline")

SYNC_THRESHOLD = spec.SYNC_THRESHOLD  # detector threshold (0.10)
BER_PASS = 0.15   # BER <= this while not found => PARTIAL (substantial info)

# ------------------------------------------------------------------ payload
OWNER = "A. Watermark"
WEBSITE = "https://example.com"
SOCIALS = ["https://social.example/awatermark"]
EMAIL = "contact@example.com"
MESSAGE = "please don't repost without credit"
IDENTIFIER = "bench-2026-001"


def keypair() -> crypto.KeyPair:
    """Persistent benchmark key (generated once, reused by every run)."""
    os.makedirs(KEY_DIR, exist_ok=True)
    pem = os.path.join(KEY_DIR, "ed25519_private.pem")
    if not os.path.exists(pem):
        kp = crypto.generate_keypair()
        crypto.save_keypair(kp, KEY_DIR)
    kp = crypto.load_keypair(KEY_DIR)
    return kp


def canonical_payload() -> Payload:
    """The single signed payload used by every comparable experiment."""
    unsigned = Payload(
        owner=OWNER, website=WEBSITE, socials=list(SOCIALS), email=EMAIL,
        message=MESSAGE, identifier=IDENTIFIER,
    )
    return crypto.sign_payload(unsigned, keypair().private_pem)


def fields_of(p: Payload) -> dict[str, Any]:
    return {
        "owner": p.owner, "website": p.website, "socials": list(p.socials),
        "email": p.email, "message": p.message, "identifier": p.identifier,
    }


# ------------------------------------------------------------------ dataset
def load_manifest() -> list[dict]:
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)["images"]


def image_path(entry: dict) -> str:
    return os.path.join(HERE, entry["file"])


def tiers(images: list[dict]) -> dict[str, list[dict]]:
    by_res: dict[str, list[dict]] = {}
    for e in images:
        by_res.setdefault(f"{e['width']}x{e['height']}", []).append(e)
    return {
        "sweep": by_res["1024x1024"],     # 5/5 baseline round-trip tier
        "fast": by_res["512x512"],        # 3/5 baseline round-trip tier
        "all": images,
    }


# ------------------------------------------------------------ encode cache
def wm_bytes(entry: dict) -> tuple[bytes, dict]:
    """Canonical lossless watermarked PNG (cached in ``baseline/``)."""
    os.makedirs(BASELINE, exist_ok=True)
    wm_path = os.path.join(BASELINE, entry["id"] + ".wm.png")
    meta_path = os.path.join(BASELINE, entry["id"] + ".meta.json")
    if os.path.exists(wm_path) and os.path.exists(meta_path):
        with open(wm_path, "rb") as f:
            data = f.read()
        with open(meta_path, encoding="utf-8") as f:
            return data, json.load(f)
    src = cv2.imread(image_path(entry), cv2.IMREAD_COLOR)
    if src is None:
        raise RuntimeError(f"unreadable dataset image {entry['id']}")
    t0 = time.perf_counter()
    wm, frm = embed_array(src, canonical_payload())
    enc_s = time.perf_counter() - t0
    ok, buf = cv2.imencode(".png", wm, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError("wm png encode failed")
    data = buf.tobytes()
    with open(wm_path, "wb") as f:
        f.write(data)
    meta = {
        "encode_seconds": round(enc_s, 3),
        "frame_L": frm.L,
        "wm_png_bytes": len(data),
        "psnr_source_vs_wm": round(cv2.PSNR(src, wm), 2),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return data, meta


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    if a.ndim == 3:
        return float(structural_similarity(a, b, channel_axis=2, data_range=255))
    return float(structural_similarity(a, b, data_range=255))


def quality(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """PSNR / SSIM / MAE between two images of identical geometry."""
    if a.shape != b.shape:
        return {"psnr": None, "ssim": None, "mae": None}
    psnr = float(cv2.PSNR(a, b)) if a.size else None
    return {
        "psnr": round(psnr, 2) if psnr is not None else None,
        "ssim": round(_ssim(a, b), 4),
        "mae": round(float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))), 3),
    }


# ------------------------------------------------------------ classification
def classify(found: bool, confidence: float, match: bool | None,
             sig_valid: bool | None, ber: float | None,
             is_clean: bool = False) -> str:
    if is_clean:
        return "FALSE_POSITIVE" if found else "TRUE_NEGATIVE"
    if found:
        if match is None:
            return "INVALID"
        if match and (sig_valid in (True, None)):
            return "PASS"
        return "INVALID"          # content mismatch, or broken signature
    # not found: separate "signal seen" from "partial information"
    if confidence >= SYNC_THRESHOLD:
        if ber is not None and ber <= BER_PASS:
            return "PARTIAL"
        return "DETECTED"          # sync OK, payload not reconstructable
    if ber is not None and ber <= BER_PASS:
        return "PARTIAL"
    return "FAIL"


# ------------------------------------------------------------------ records
def store(record: dict) -> None:
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def completed_ids() -> set[str]:
    if not os.path.exists(RESULTS):
        return set()
    ids: set[str] = set()
    with open(RESULTS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["id"])
            except Exception:  # noqa: BLE001 - tolerate a torn final line
                continue
    return ids


def read_records() -> list[dict]:
    if not os.path.exists(RESULTS):
        return []
    out = []
    with open(RESULTS, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue
    return out


def evidence_path(rel: str) -> str:
    p = os.path.join(HERE, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ------------------------------------------------------------------ executor
def run_one(spec: dict) -> dict:
    """Execute a single test spec; never raises (failures become records)."""
    t_start = time.perf_counter()
    entry = spec["entry"]
    seed = int(spec.get("seed", 0))
    rng = np.random.default_rng(seed)
    suite = spec["suite"]
    rec: dict[str, Any] = {
        "id": spec["id"], "suite": suite, "image_id": entry["id"],
        "category": entry["category"], "res": f"{entry['width']}x{entry['height']}",
        "tier": spec.get("tier", ""), "op": spec.get("op", ""),
        "severity": spec.get("severity", ""), "params": spec.get("params", {}),
        "trial": spec.get("trial", 0), "seed": seed,
        "decode_mode": spec.get("decode_mode", "default"),
        "is_clean": bool(spec.get("clean", False)),
        "baseline_ok": bool(spec.get("baseline_ok", True)),
        "reg_suite": spec.get("reg_suite", spec.get("suite")),
    }
    if spec.get("reproduces"):
        rec["reproduces"] = spec["reproduces"]
    try:
        if spec.get("clean"):
            src = cv2.imread(image_path(entry), cv2.IMREAD_COLOR)
            wbytes, img = None, src
            rec["encode_seconds"] = None
            rec["frame_L"] = None
        else:
            wbytes, meta_enc = wm_bytes(entry)
            rec["encode_seconds"] = meta_enc.get("encode_seconds")
            rec["frame_L"] = meta_enc.get("frame_L")
            img = cv2.imdecode(np.frombuffer(wbytes, np.uint8), cv2.IMREAD_COLOR)

        # 1. distort (chain-aware)
        if spec.get("chain"):
            result_bytes, meta = _run_chain(spec["chain"], img, rng, wbytes)
        else:
            out, meta = transforms_apply(spec, img, rng, wbytes)
            if isinstance(out, (bytes, bytearray)):
                result_bytes = bytes(out)
            else:  # transform returned pixels -> encode to real PNG bytes
                arr = np.ascontiguousarray(out)
                ok, buf = cv2.imencode(".png", arr)
                if not ok:
                    raise RuntimeError("cv2.imencode failed for transform output")
                result_bytes = buf.tobytes()
        same_geometry = bool(meta.get("same_geometry", False))

        # evidence: real extension of the bytes actually produced
        ev_rel = f"{spec['evidence']}.{meta.get('out_ext', 'png')}"
        ev_path = evidence_path(ev_rel)
        with open(ev_path, "wb") as f:
            f.write(result_bytes)
        rec["evidence"] = ev_rel
        rec["same_geometry"] = same_geometry
        rec["transform_meta"] = {k: v for k, v in meta.items() if k != "params"}
        rec["params"] = {**rec["params"], **meta.get("params", {})}

        # 2. quality vs reference (same distortion applied to the source)
        if not spec.get("clean"):
            ref_bytes, _ = _reference(entry, spec)
            altered = cv2.imdecode(np.frombuffer(result_bytes, np.uint8), cv2.IMREAD_COLOR)
            ref = (cv2.imdecode(np.frombuffer(ref_bytes, np.uint8), cv2.IMREAD_COLOR)
                   if ref_bytes is not None else None)
            if altered is not None and ref is not None:
                q = quality(altered, ref)
                rec["psnr_vs_ref"], rec["ssim_vs_ref"] = q["psnr"], q["ssim"]
                src_img = cv2.imread(image_path(entry), cv2.IMREAD_COLOR)
                if src_img is not None and src_img.shape == altered.shape:
                    qs = quality(altered, src_img)
                    rec["psnr"], rec["ssim"] = qs["psnr"], qs["ssim"]

        # 3. decode with the shipped decoder
        kp = keypair()
        auto = rec["decode_mode"] == "auto"
        pubkey = kp.public_raw
        if spec.get("wrong_key"):
            other = crypto.generate_keypair()
            pubkey = other.public_raw
            rec["wrong_key"] = True
        t0 = time.perf_counter()
        try:
            res = decode_bytes(result_bytes, auto=auto, provided_pubkey=pubkey)
        except Exception as exc:  # noqa: BLE001
            # unreadable/corrupt file -> INVALID; engine-level failure -> FAIL
            msg = str(exc)
            corrupt = any(s in msg for s in ("could not decode image",
                                             "file too small", "corrupt"))
            rec.update(status="INVALID" if corrupt else "FAIL", found=False,
                       error=f"decode exception: {exc}",
                       decode_seconds=round(time.perf_counter() - t0, 2))
            rec["total_seconds"] = round(time.perf_counter() - t_start, 2)
            return rec
        rec["decode_seconds"] = round(time.perf_counter() - t0, 2)
        rec.update({
            "found": res.found,
            "confidence": round(res.confidence, 4),
            "rs_corrections": res.rs_corrections,
            "mean_soft": round(res.mean_soft, 4),
            "engine_error": res.error,
            "engine": res.engine,
        })

        # 4. payload comparison + signature
        match: bool | None = None
        sig_valid: bool | None = None
        if res.found and res.payload is not None:
            got, want = fields_of(res.payload), fields_of(canonical_payload())
            match = got == want
            rec["payload_match"] = match
            rec["fields"] = got
            rec["fields_ok"] = [k for k in want if got.get(k) == want[k]] if match else \
                [k for k in want if got.get(k) == want[k]]
            rec["fields_bad"] = [k for k in want if got.get(k) != want[k]]
            if res.verify is not None:
                sig_valid = res.verify.signature_valid
            rec["signature"] = {
                "present": bool(res.verify.has_signature) if res.verify else False,
                "valid": sig_valid,
                "key_id_match": res.verify.key_id_match if res.verify else None,
            }

        # 5. BER against the ground-truth frame (same geometry only)
        ber = None
        if same_geometry and not spec.get("clean"):
            try:
                altered = cv2.imdecode(np.frombuffer(result_bytes, np.uint8),
                                       cv2.IMREAD_COLOR)
                frm = frame_mod.build_frame(canonical_payload().serialize())
                Y = cv2.cvtColor(altered, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
                ber = round(measure_ber(Y, frm).ber, 5)
            except Exception:  # noqa: BLE001 - BER is best-effort evidence
                ber = None
        rec["ber"] = ber

        # 6. baseline gating + classification
        if not spec.get("clean") and not rec["baseline_ok"]:
            rec["status"] = "BASELINE_FAIL"
            rec["status_note"] = "image does not carry a decodable watermark even pristine"
        else:
            rec["status"] = classify(res.found, res.confidence, match, sig_valid,
                                     ber, is_clean=bool(spec.get("clean", False)))
        rec["payload_bytes_len"] = len(res.payload_bytes) if res.payload_bytes else None
    except Exception as exc:  # noqa: BLE001 - a crashed test is evidence too
        rec.setdefault("status", "ERROR")
        rec["error"] = f"{type(exc).__name__}: {exc}"
    rec["total_seconds"] = round(time.perf_counter() - t_start, 2)
    return rec


def transforms_apply(spec: dict, img: np.ndarray | None, rng, wm_bytes: bytes | None):
    import transforms as T
    return T.apply(spec.get("reg_suite", spec["suite"]), spec["op"], img, rng,
                   wm_bytes=wm_bytes, **spec.get("params", {}))


def _run_chain(chain: list[dict], img, rng, wm_bytes):
    """Apply a sequence of ops (combined-attack scenarios).  Each step
    re-decodes intermediate file bytes so later stages see real file content.
    """
    import transforms as T
    cur_img, cur_bytes = img, wm_bytes
    steps = []
    same_geometry = True
    geo_changing = {"resize", "crop", "square", "rotate", "shot_scaled",
                    "shot_dpr", "shot_crop"}
    for step in chain:
        suite, op = step["suite"], step["op"]
        params = step.get("params", {})
        out, meta = T.apply(suite, op, cur_img, rng, wm_bytes=cur_bytes, **params)
        steps.append({"suite": suite, "op": op, "params": meta.get("params", {}),
                      "out_ext": meta.get("out_ext")})
        if op in geo_changing or not meta.get("same_geometry", True):
            same_geometry = False
        if isinstance(out, (bytes, bytearray)):
            cur_bytes = bytes(out)
            cur_img = cv2.imdecode(np.frombuffer(cur_bytes, np.uint8), cv2.IMREAD_COLOR)
        else:
            cur_img = np.ascontiguousarray(out)
            ok, buf = cv2.imencode(".png", cur_img)
            cur_bytes = buf.tobytes()
    chain_meta = {
        "same_geometry": same_geometry,
        "out_ext": steps[-1]["out_ext"] if steps else "png",
        "params": {"chain": [f"{s['suite']}.{s['op']}({s['params']})"
                             for s in steps]},
    }
    return cur_bytes, chain_meta


def _chain_same_geometry(chain: list[dict]) -> bool:
    geo_changing = {"resize", "crop", "square", "rotate", "shot_scaled",
                    "shot_dpr", "shot_crop"}
    return not any(s["op"] in geo_changing for s in chain)


def _reference(entry: dict, spec: dict):
    """Reference for quality metrics: same distortion applied to the source.

    Uses a fresh RNG seeded with the test's seed so stochastic transforms
    (noise, random crop) produce identical realizations in the reference.
    """
    src = cv2.imread(image_path(entry), cv2.IMREAD_COLOR)
    if src is None:
        return None, None
    rng = np.random.default_rng(int(spec.get("seed", 0)))
    if spec.get("chain"):
        out, _ = _run_chain(spec["chain"], src, rng, None)
        return out, {}
    import transforms as T
    try:
        out, meta = T.apply(spec.get("reg_suite", spec["suite"]), spec["op"],
                            src, rng, wm_bytes=None, **spec.get("params", {}))
    except Exception:  # noqa: BLE001
        return None, {}
    if isinstance(out, (bytes, bytearray)):
        return bytes(out), meta
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(out))
    return buf.tobytes(), meta


# ---------------------------------------------------------------- execution
def execute(suite: str, specs: list[dict], workers: int = 4,
            label: str = "") -> dict[str, int]:
    """Run specs through a process pool, appending to results.jsonl.

    Resumable: ids already present in the results file are skipped.
    """
    done = completed_ids()
    remaining = [s for s in specs if s["id"] not in done]
    counts = {"total": len(specs), "skipped": len(specs) - len(remaining), "ok": 0,
              "error": 0}
    if not remaining:
        print(f"[{suite}] all {len(specs)} tests already done")
        return counts
    print(f"[{suite}] {len(remaining)} tests ({counts['skipped']} resumed), "
          f"workers={workers}", flush=True)
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    t0 = time.time()
    n = 0
    with ctx.Pool(processes=workers) as pool:
        for rec in pool.imap_unordered(run_one, remaining, chunksize=1):
            store(rec)
            n += 1
            counts["ok"] += int(rec.get("status") != "ERROR")
            counts["error"] += int(rec.get("status") == "ERROR")
            if n % 10 == 0 or n == len(remaining):
                el = time.time() - t0
                rate = n / el if el else 0
                eta = (len(remaining) - n) / rate if rate else 0
                print(f"[{suite}] {n}/{len(remaining)} done, {el:.0f}s elapsed, "
                      f"eta {eta:.0f}s  {label}", flush=True)
    return counts


# ---------------------------------------------------------------- environment
def capture_environment() -> dict:
    def ver(mod: str) -> str:
        try:
            v = getattr(__import__(mod), "__version__", None)
            if v:
                return str(v)
            from importlib.metadata import version as _mv
            pkg = {"PIL": "pillow", "skimage": "scikit-image",
                   "cv2": "opencv-python"}.get(mod, mod)
            return _mv(pkg)
        except Exception:  # noqa: BLE001
            return "?"
    env = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "opencv": cv2.__version__,
        "numpy": ver("numpy"),
        "pillow": ver("PIL"),
        "reedsolo": ver("reedsolo"),
        "scikit-image": ver("skimage"),
        "torch": ver("torch"),
        "lpips": ver("lpips"),
        "mem_total_gb": round(parse_meminfo() / 1e9, 1),
    }
    try:
        env["git_commit"] = subprocess.run(
            ["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        env["git_commit"] = "unknown"
    os.makedirs(os.path.dirname(ENV_JSON), exist_ok=True)
    with open(ENV_JSON, "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2)
    return env


def parse_meminfo() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) * 1024
    except Exception:  # noqa: BLE001
        pass
    return 0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()