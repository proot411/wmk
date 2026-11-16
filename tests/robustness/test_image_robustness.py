"""Image robustness battery (pytest).

Measures, for every distortion in :mod:`tests.transforms`:

* payload recovery (owner + identifier must match),
* signature verification outcome,
* bit error rate against the ground-truth frame,
* PSNR / SSIM against the pristine watermarked image,
* wall time and peak memory of the decode.

Results are appended to ``tests/robustness/report.json`` so
``scripts/report.py`` can render docs/ROBUSTNESS.md from measured numbers.

Run the fast subset with ``pytest tests/robustness`` and the full battery
(including resize / heavy crop / chained transforms) with
``pytest tests/robustness -m slow``.
"""
from __future__ import annotations

import json
import os
import sys
import time

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "core"))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from watermark_core import metrics as m  # noqa: E402
from watermark_core.image import decode_array, embed_array  # noqa: E402
from watermark_core.quality import quality_report  # noqa: E402

from transforms import core_transforms, transforms  # noqa: E402

REPORT_PATH = os.path.join(os.path.dirname(__file__), "report.json")

# Transform names that the measured engine is expected to survive.  Anything
# outside this set is still executed and recorded, but asserted only on
# "no crash + honest failure" (found=False with an error message).
EXPECTED_OK = {
    "pristine", "png", "webp95",
    "jpeg95", "jpeg85", "jpeg70",
    "crop10", "crop20", "crop30",
    "bright+30", "contrast1.3", "contrast0.7",
    "noise8", "rot2",
}
# Documented failures: asserted to fail *gracefully* (never raise, never
# report a wrong owner).  See docs/ROBUSTNESS.md.
EXPECTED_FAIL = {"jpeg50", "resize75", "resize50", "resize25", "crop50", "chain"}


def _record(entry: dict) -> None:
    data: list[dict] = []
    if os.path.exists(REPORT_PATH):
        try:
            with open(REPORT_PATH, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            data = []
    data = [d for d in data if d.get("case") != entry.get("case")]
    data.append(entry)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


@pytest.fixture(scope="module")
def battery(payload, first_photo, first_photo_img):
    """Embed once for the module, then hand out distorted variants."""
    t0 = time.perf_counter()
    wm, frm = embed_array(first_photo_img, payload)
    embed_s = time.perf_counter() - t0
    return {
        "photo": os.path.basename(first_photo),
        "orig": first_photo_img,
        "wm": wm,
        "frm": frm,
        "embed_seconds": embed_s,
        "quality": quality_report(first_photo_img, wm),
    }


def _all_cases(battery) -> dict[str, np.ndarray]:
    cases = {"pristine": battery["wm"]}
    cases.update(transforms(battery["wm"]))
    return cases


def _fast_cases(battery) -> dict[str, np.ndarray]:
    cases = {"pristine": battery["wm"]}
    cases.update(core_transforms(battery["wm"]))
    return cases


def _run_case(battery, payload, name: str, img: np.ndarray) -> None:
    orig = battery["orig"]
    q = quality_report(orig, img)
    ber = None
    try:
        Y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
        ber = m.measure_ber(Y, battery["frm"])
    except Exception:  # noqa: BLE001 - BER is diagnostic only
        ber = None

    t0 = time.perf_counter()
    res = decode_array(img, auto=True)
    dt = time.perf_counter() - t0

    matched = bool(
        res.found and res.payload is not None
        and res.payload.owner == payload.owner
        and res.payload.identifier == payload.identifier
    )
    signed = bool(matched and res.verify is not None and res.verify.valid)

    entry = {
        "case": name,
        "photo": battery["photo"],
        "matched": matched,
        "found": bool(res.found),
        "signature_valid": None if res.verify is None else bool(res.verify.valid),
        "confidence": round(res.confidence, 4),
        "error": res.error,
        "psnr": round(q["psnr"], 2),
        "ssim": round(q["ssim"], 4),
        "ber": None if ber is None else round(ber.ber, 5),
        "valid_fraction": None if ber is None else round(ber.valid_fraction, 4),
        "decode_seconds": round(dt, 2),
        "embed_seconds": round(battery["embed_seconds"], 3),
        "size": list(img.shape[:2]),
    }
    _record(entry)

    if name in EXPECTED_OK:
        assert matched, (
            f"{name}: expected payload recovery, got found={res.found} "
            f"conf={res.confidence:.3f} err={res.error}"
        )
        assert signed, f"{name}: payload recovered but signature did not verify"
    elif name in EXPECTED_FAIL:
        # Must fail cleanly: no exception (already true), and never report a
        # *wrong* identity.
        assert not (res.found and res.payload is not None and not matched), (
            f"{name}: watermark found but identity mismatched"
        )
    else:
        pytest.fail(f"{name}: unknown case - add it to EXPECTED_OK/EXPECTED_FAIL")


def _make_test(name: str):
    def test(battery, payload):
        cases = _all_cases(battery)
        assert name in cases, f"unknown transform {name}"
        _run_case(battery, payload, name, cases[name])

    test.__name__ = f"test_{name.replace('+', 'p').replace('.', '_')}"
    return test


# Fast subset runs by default; the rest are marked slow.
_FAST = {"pristine", "jpeg95", "jpeg70", "crop10", "bright+30", "noise8"}

_ALL_NAMES = [
    "pristine", "jpeg95", "jpeg85", "jpeg70", "jpeg50", "png", "webp95",
    "resize75", "resize50", "resize25",
    "crop10", "crop20", "crop30", "crop50",
    "bright+30", "contrast1.3", "contrast0.7",
    "noise8", "rot2", "chain",
]

for _n in _ALL_NAMES:
    _t = _make_test(_n)
    if _n not in _FAST:
        _t = pytest.mark.slow(_t)
    globals()[_t.__name__] = _t
del _n, _t


def test_embed_quality_is_imperceptible(battery):
    q = battery["quality"]
    assert q["psnr"] >= 34.0, f"PSNR too low: {q['psnr']:.1f} dB"
    assert q["ssim"] >= 0.96, f"SSIM too low: {q['ssim']:.3f}"


def test_pristine_ber_is_low(battery, payload):
    cases = _fast_cases(battery)
    Y = cv2.cvtColor(cases["pristine"], cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float64)
    ber = m.measure_ber(Y, battery["frm"])
    assert ber.ber < 0.02, f"pristine BER too high: {ber.ber:.4f}"
    assert ber.sync_index == 0, f"sync peak not at shift 0: {ber.sync_index}"
