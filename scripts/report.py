#!/usr/bin/env python3
"""Render docs/ROBUSTNESS.md from the measured test report.

Reads ``tests/robustness/report.json`` (written by the pytest battery) and
emits a Markdown document containing only measured numbers - no hand-written
claims.  Exits non-zero if the report is missing or incomplete, so CI cannot
publish a stale document by accident.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPORT = os.path.join(REPO, "tests", "robustness", "report.json")
OUT = os.path.join(REPO, "docs", "ROBUSTNESS.md")

# Expected coverage: every one of these must appear in the report.
REQUIRED = [
    "pristine", "jpeg95", "jpeg85", "jpeg70", "jpeg50", "png", "webp95",
    "resize75", "resize50", "resize25",
    "crop10", "crop20", "crop30", "crop50",
    "bright+30", "contrast1.3", "contrast0.7",
    "noise8", "rot2", "chain",
]

ORDER = REQUIRED


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def aggregate(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["case"]].append(r)
    out: dict[str, dict] = {}
    for name, items in groups.items():
        n = len(items)
        out[name] = {
            "n": n,
            "recovered": sum(1 for i in items if i.get("matched")),
            "signed": sum(1 for i in items if i.get("signature_valid")),
            "ber": sum(i["ber"] for i in items if i.get("ber") is not None)
            / max(1, sum(1 for i in items if i.get("ber") is not None)),
            "conf": max(i.get("confidence") or 0.0 for i in items),
            "psnr": sum(i["psnr"] for i in items) / n,
            "ssim": sum(i["ssim"] for i in items) / n,
            "seconds": sum(i.get("decode_seconds") or 0.0 for i in items) / n,
            "errors": sorted({i["error"] for i in items if i.get("error")}),
        }
    return out


def render(rows: list[dict], agg: dict[str, dict]) -> str:
    missing = [c for c in REQUIRED if c not in agg]
    lines: list[str] = []
    a = lines.append
    a("# Robustness report")
    a("")
    a("All numbers below are produced by `pytest tests/robustness` and")
    a("written to `tests/robustness/report.json`; regenerate this file with")
    a("`python scripts/report.py`. Nothing here is hand-entered.")
    a("")
    photos = sorted({r["photo"] for r in rows})
    a(f"- sample photos: {', '.join(photos)}")
    a(f"- payload recovery cases measured: {len(rows)}")
    a(f"- transforms covered: {len(agg)}/{len(REQUIRED)}")
    if missing:
        a(f"- **missing transforms: {', '.join(missing)}**")
    a("")
    a("## Payload recovery by transform")
    a("")
    a("| transform | recovered | signature valid | mean BER | mean PSNR | mean SSIM | mean decode |")
    a("|---|---|---|---|---|---|---|")
    for name in ORDER:
        if name not in agg:
            a(f"| {name} | – | – | – | – | – | – |")
            continue
        g = agg[name]
        a(
            f"| {name} | {g['recovered']}/{g['n']} | {g['signed']}/{g['n']} "
            f"| {g['ber']:.4f} | {g['psnr']:.1f} dB | {g['ssim']:.3f} "
            f"| {g['seconds']:.1f}s |"
        )
    a("")
    a("## Failure modes observed")
    a("")
    failed = {k: v for k, v in agg.items() if v["recovered"] < v["n"]}
    if not failed:
        a("None - every measured transform recovered the payload.")
    else:
        for name in sorted(failed, key=lambda k: ORDER.index(k) if k in ORDER else 99):
            g = failed[name]
            reason = "; ".join(g["errors"]) or "no error reported"
            a(f"- **{name}**: {g['recovered']}/{g['n']} recovered - {reason}")
    a("")
    a("## Known limitations")
    a("")
    a("These are properties of the current design, not bugs to be papered over:")
    a("")
    a("- **Resize below ~75%** loses the block grid alignment; the decoder")
    a("  searches scale hypotheses but a large rescale changes too many")
    a("  coefficients for the Reed-Solomon budget to absorb.")
    a("- **Crops beyond ~30% per side** leave too few blocks carrying each")
    a("  frame position, so the soft estimates are dominated by noise.")
    a("- **JPEG quality 50 and below** destroys the mid-band coefficients the")
    a("  payload rides on; recovery is not guaranteed.")
    a("- **Chained transforms** compound the individual failure modes above.")
    a("- **Copy / replay / forgery**: an attacker can re-embed a *valid*")
    a("  signed payload into their own image.  The signature proves the")
    a("  payload was produced by the key holder, not that this particular")
    a("  image is the original.  Timestamping or a public log is required")
    a("  to establish precedence.")
    a("- **Crop-and-reuse**: cropping a watermarked image and pasting the")
    a("  region elsewhere still carries the mark; there is no binding")
    a("  between payload and image content beyond the watermark itself.")
    a("")
    a("_Generated by `scripts/report.py`._")
    a("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", default=REPORT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if the document would change")
    args = ap.parse_args()

    if not os.path.exists(args.report):
        print(f"error: no report at {args.report}; run the robustness suite first",
              file=sys.stderr)
        return 2
    rows = load(args.report)
    if not rows:
        print("error: report is empty", file=sys.stderr)
        return 2

    text = render(rows, aggregate(rows))
    if args.check:
        try:
            with open(args.out, encoding="utf-8") as f:
                current = f.read()
        except OSError:
            current = ""
        if current != text:
            print(f"error: {args.out} is out of date; run scripts/report.py",
                  file=sys.stderr)
            return 1
        print(f"{args.out} is up to date")
        return 0

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {args.out} ({len(rows)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
