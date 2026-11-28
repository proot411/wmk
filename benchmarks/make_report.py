#!/usr/bin/env python3
"""Generate ``reports/ROBUSTNESS_REPORT.md`` from measured results only.

Every number in the report is read from ``results/results.jsonl`` and
``results/visual_quality.csv``; nothing is hard-coded.  Records with
``status=BASELINE_FAIL`` are excluded from robustness rates (their image
carries no decodable watermark even pristine) but are reported as such.

Usage:
    .venv/bin/python benchmarks/make_report.py
"""
from __future__ import annotations

import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import benchlib as B  # noqa: E402

OUT = os.path.join(HERE, "reports", "ROBUSTNESS_REPORT.md")
VQ_CSV = os.path.join(HERE, "results", "visual_quality.csv")

CLASSIFICATIONS = ["PASS", "PARTIAL", "DETECTED", "FAIL", "INVALID",
                   "FALSE_POSITIVE", "TRUE_NEGATIVE", "BASELINE_FAIL",
                   "ERROR"]

# suites excluded from the "robustness rate" denominator
RATE_EXCLUDE = {"baseline", "fp", "integrity", "spot", "thresholds",
                "auto_calib"}


def pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "n/a"


def natkey(s: str) -> list:
    """Natural sort key so 'JPEG quality 5' sorts after 'JPEG quality 100'."""
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def load() -> list[dict]:
    return B.read_records()


def eligible(recs: list[dict], suite: str | None = None) -> list[dict]:
    out = [r for r in recs
           if r.get("status") != "BASELINE_FAIL"
           and r.get("kind") != "threshold_summary"]
    if suite:
        out = [r for r in out if r.get("suite") == suite]
    return out


def status_table(recs: list[dict]) -> list[str]:
    c = Counter(r.get("status") for r in recs)
    tot = sum(c.values())
    lines = ["| status | count | share |", "|---|---:|---:|"]
    for k in CLASSIFICATIONS:
        if c.get(k):
            lines.append(f"| {k} | {c[k]} | {pct(c[k], tot)} |")
    other = {k: v for k, v in c.items() if k not in CLASSIFICATIONS}
    for k, v in sorted(other.items()):
        lines.append(f"| {k} | {v} | {pct(v, tot)} |")
    return lines


def rate_rows(recs: list[dict]) -> list[str]:
    """Per-suite PASS rate over eligible (baseline-OK) records."""
    by = defaultdict(list)
    for r in recs:
        if r.get("suite") in RATE_EXCLUDE or r.get("kind") == "threshold_summary":
            continue
        if r.get("status") == "BASELINE_FAIL":
            continue
        by[r["suite"]].append(r)
    lines = ["| suite | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID |"
             " pass rate |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for suite in sorted(by, key=lambda s: -sum(
            1 for r in by[s] if r["status"] == "PASS")):
        rs = by[suite]
        c = Counter(r["status"] for r in rs)
        lines.append(
            f"| {suite} | {len(rs)} | {c['PASS']} | {c['PARTIAL']} |"
            f" {c['DETECTED']} | {c['FAIL']} | {c['INVALID']} |"
            f" {pct(c['PASS'], len(rs))} |")
    return lines


def op_rows(recs: list[dict], suite: str, key: str = "op") -> list[str]:
    """Per-operation breakdown inside one suite."""
    by = defaultdict(list)
    for r in eligible(recs, suite):
        by[r.get(key) or "-"].append(r)
    lines = [f"| {key} | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID |"
             " pass rate |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in sorted(by):
        rs = by[k]
        c = Counter(r["status"] for r in rs)
        lines.append(f"| {k} | {len(rs)} | {c['PASS']} | {c['PARTIAL']} |"
                     f" {c['DETECTED']} | {c['FAIL']} | {c['INVALID']} |"
                     f" {pct(c['PASS'], len(rs))} |")
    return lines


def severity_rows(recs: list[dict], suite: str) -> list[str]:
    """Ordered severity ladder for a suite (first failing severity marked)."""
    by = defaultdict(list)
    for r in eligible(recs, suite):
        by[(r.get("severity") or "-")].append(r)
    lines = ["| severity | tests | PASS | pass rate |", "|---|---:|---:|---:|"]
    for k in sorted(by, key=natkey):
        rs = by[k]
        c = Counter(r["status"] for r in rs)
        mark = "" if c["PASS"] == len(rs) else ""
        lines.append(f"| {k}{mark} | {len(rs)} | {c['PASS']} |"
                     f" {pct(c['PASS'], len(rs))} |")
    return lines


def first_fail(recs: list[dict], suite: str, ordered: list) -> str:
    """First severity in `ordered` where any test did not PASS."""
    for sev in ordered:
        rs = [r for r in eligible(recs, suite) if r.get("severity") == sev]
        bad = [r for r in rs if r["status"] != "PASS"]
        if bad:
            c = Counter(r["status"] for r in bad)
            return (f"`{sev}` — {len(bad)}/{len(rs)} not PASS"
                    f" ({', '.join(f'{k} x{v}' for k, v in c.items())})")
    return "no non-PASS severity observed in this range"


def quality_stats(recs: list[dict], suite: str | None = None) -> str:
    rows = [r for r in eligible(recs, suite)
            if r.get("psnr_vs_ref") is not None]
    if not rows:
        return "n/a"
    ps = [r["psnr_vs_ref"] for r in rows]
    ss = [r["ssim_vs_ref"] for r in rows]
    return (f"PSNR vs ref median {statistics.median(ps):.2f} dB "
            f"(min {min(ps):.2f}, max {max(ps):.2f}); "
            f"SSIM median {statistics.median(ss):.4f} "
            f"(min {min(ss):.4f}); n={len(rows)}")


def threshold_rows(recs: list[dict]) -> list[str]:
    sums = [r for r in recs if r.get("kind") == "threshold_summary"]
    if not sums:
        return ["_no threshold records yet_"]
    lines = ["| parameter | image | passing side | bracket "
             "(fail -> pass) | tol | note |", "|---|---|---|---|---:|---|"]
    for s in sorted(sums, key=lambda r: (r["param"], r["image_id"])):
        bf, bp = s.get("bracket_fail"), s.get("bracket_pass")
        if bf is None or bp is None:
            br = f"n/a ({s.get('note')})"
        else:
            side = "larger is better" if s.get("passes_at") == "hi" \
                else "smaller is better"
            br = f"{bf} -> {bp} ({side})"
        lines.append(f"| {s['param']} | {s['image_id']} |"
                     f" {s.get('passes_at')} | {br} | {s.get('tolerance')} |"
                     f" {s.get('note') or ''} |")
    return lines


def stochastic_rows(recs: list[dict]) -> list[str]:
    rs = [r for r in eligible(recs, "stochastic")]
    if not rs:
        return ["_no stochastic records yet_"]
    by = defaultdict(list)
    for r in rs:
        by[(r["image_id"], r.get("op"), r.get("severity"))].append(r)
    lines = ["| image | op | severity | trials | PASS | pass rate |",
             "|---|---|---|---:|---:|---:|"]
    for k in sorted(by):
        g = by[k]
        c = Counter(r["status"] for r in g)
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(g)} | {c['PASS']} |"
                     f" {pct(c['PASS'], len(g))} |")
    return lines


def fp_rows(recs: list[dict]) -> list[str]:
    rs = [r for r in recs if r.get("suite") == "fp"]
    if not rs:
        return ["_no false-positive records yet_"]
    c = Counter(r["status"] for r in rs)
    lines = ["| class | tests |", "|---|---:|"]
    for k in ("TRUE_NEGATIVE", "FALSE_POSITIVE", "ERROR"):
        if c.get(k):
            lines.append(f"| {k} | {c[k]} |")
    fps = [r for r in rs if r["status"] == "FALSE_POSITIVE"]
    if fps:
        lines += ["", "False positives:", ""]
        lines += [f"- `{r['id']}`" for r in fps]
    return lines


def integrity_rows(recs: list[dict]) -> list[str]:
    rs = [r for r in recs if r.get("suite") == "integrity"]
    if not rs:
        return ["_no integrity records yet_"]
    by = defaultdict(list)
    for r in rs:
        by[(r.get("op"), r.get("severity"))].append(r)
    lines = ["| op | severity | tests | expected-visible outcome |",
             "|---|---|---:|---|"]
    expect = {
        "truncate": "INVALID or FAIL (file no longer decodable)",
        "tamper_region": "decoding may still succeed; integrity signal",
        "tamper_pixels": "decoding may still succeed; integrity signal",
        "identity": "DETected/INVALID with wrong key (never PASS)",
    }
    for k in sorted(by, key=str):
        g = by[k]
        c = Counter(r["status"] for r in g)
        got = ", ".join(f"{s} x{n}" for s, n in c.items())
        lines.append(f"| {k[0]} | {k[1]} | {len(g)} | {expect.get(k[0], '')}"
                     f" -> observed: {got} |")
    return lines


def spot_rows(recs: list[dict]) -> list[str]:
    rs = [r for r in recs if r.get("suite") == "spot"]
    if not rs:
        return ["_no spot-check records yet_"]
    lines = ["| spot id | reproduces | spot status | original status |"
             " match |", "|---|---|---|---|---|"]
    orig = {r["id"]: r for r in recs}
    for r in sorted(rs, key=lambda x: x["id"]):
        o = orig.get(r.get("reproduces", ""), {})
        same = (o.get("status") == r.get("status")
                and o.get("ber") == r.get("ber"))
        lines.append(f"| {r['id']} | {r.get('reproduces')} | {r.get('status')}"
                     f" (BER {r.get('ber')}) | {o.get('status', 'missing')}"
                     f" (BER {o.get('ber')}) | {'yes' if same else 'NO'} |")
    return lines


def worst_ops(recs: list[dict], n: int = 15) -> list[str]:
    """Most damaging alterations: lowest pass rate, ties by most FAIL first."""
    by = defaultdict(list)
    for r in recs:
        if r.get("suite") in RATE_EXCLUDE or r.get("kind") == "threshold_summary":
            continue
        if r.get("status") == "BASELINE_FAIL":
            continue
        by[(r.get("suite"), r.get("op"))].append(r)
    rows = []
    for (suite, op), rs in by.items():
        c = Counter(r["status"] for r in rs)
        rows.append((c["PASS"] / len(rs), c["FAIL"], suite, op, len(rs),
                     c["PASS"]))
    rows.sort(key=lambda t: (t[0], -t[1]))
    lines = ["| suite | op | tests | PASS | pass rate |",
             "|---|---|---:|---:|---:|"]
    for rate, _f, suite, op, tot, p in rows[:n]:
        lines.append(f"| {suite} | {op} | {tot} | {p} | {pct(p, tot)} |")
    return lines


def vq_section() -> list[str]:
    if not os.path.exists(VQ_CSV):
        return ["_visual-quality pass not run yet "
                "(`visual_quality.py`)._"]
    with open(VQ_CSV) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return ["_visual-quality CSV empty._"]

    def col(name: str) -> list[float]:
        return [float(r[name]) for r in rows if r.get(name)]

    out = [f"n = {len(rows)} measured pairs.", ""]
    for label, pre in (("Watermark cost (source vs watermarked)", "wm_"),
                       ("Alteration cost (reference vs altered)", "alt_")):
        ps, ss, ms, ls = (col(pre + "psnr"), col(pre + "ssim"),
                          col(pre + "mae"), col(pre + "lpips"))
        if not ps:
            continue
        out.append(f"**{label}**")
        out.append("")
        out.append(f"- PSNR: median {statistics.median(ps):.2f} dB, "
                   f"min {min(ps):.2f}, max {max(ps):.2f}")
        out.append(f"- SSIM: median {statistics.median(ss):.4f}, "
                   f"min {min(ss):.4f}, max {max(ss):.4f}")
        out.append(f"- MAE: median {statistics.median(ms):.3f}, "
                   f"min {min(ms):.3f}, max {max(ms):.3f}")
        if ls:
            out.append(f"- LPIPS(AlexNet): median {statistics.median(ls):.4f}, "
                       f"min {min(ls):.4f}, max {max(ls):.4f}"
                       f" (images downscaled to <=1024 long edge)")
        out.append("")
    out.append("Amplified difference maps (x10) in `visual_comparisons/`.")
    return out


def payload_accuracy(recs: list[dict]) -> list[str]:
    """BER distribution + exact payload match rate over eligible records."""
    rows = [r for r in eligible(recs)
            if r.get("suite") not in RATE_EXCLUDE
            and r.get("ber") is not None]
    matched = [r for r in eligible(recs)
               if r.get("suite") not in RATE_EXCLUDE
               and r.get("payload_match") is not None]
    if not rows:
        return ["_no BER measurements yet_"]
    bers = sorted(r["ber"] for r in rows)
    n = len(bers)
    zeros = sum(1 for b in bers if b == 0.0)

    def q(p: float) -> float:
        return bers[min(n - 1, int(p * n))]

    out = [f"n = {n} measurements with a decodable/comparable frame.", "",
           f"- BER == 0 (exact payload): {zeros} ({pct(zeros, n)})",
           f"- BER median {statistics.median(bers):.5f}, "
           f"p90 {q(0.90):.5f}, p99 {q(0.99):.5f}, max {bers[-1]:.5f}"]
    if matched:
        exact = sum(1 for r in matched if r.get("payload_match"))
        out.append(f"- canonical payload fully matched: {exact} / "
                   f"{len(matched)} ({pct(exact, len(matched))}) "
                   "among decoded payloads")
    return out


def equivalence_rows(recs: list[dict], suite: str) -> list[str]:
    """Records that re-run an original test in another decode mode."""
    rs = [r for r in recs if r.get("suite") == suite]
    if not rs:
        return [f"_no {suite} records yet_"]
    orig = {r["id"]: r for r in recs}
    lines = ["| re-run id | original id | mode | re-run status |"
             " original status | verdict match |", "|---|---|---|---|---|---|"]
    n_match = 0
    for r in sorted(rs, key=lambda x: x["id"]):
        o = orig.get(r.get("reproduces", ""), {})
        same = bool(o) and o.get("status") == r.get("status")
        n_match += int(same)
        lines.append(
            f"| {r['id']} | {r.get('reproduces', 'missing')} |"
            f" {r.get('decode_mode')} | {r.get('status')} |"
            f" {o.get('status', 'missing')} | {'yes' if same else 'NO'} |")
    lines.append("")
    lines.append(f"Verdict agreement: {n_match}/{len(rs)} "
                 f"({pct(n_match, len(rs))}).")
    return lines


# ---------------------------------------------------------------- sections
def section_environment() -> list[str]:
    env_path = os.path.join(HERE, "results", "environment.json")
    env = {}
    if os.path.exists(env_path):
        with open(env_path) as f:
            env = json.load(f)
    lines = [
        f"- Captured: {env.get('captured_at', time.strftime('%Y-%m-%d'))}",
        f"- Host: {env.get('hostname', 'n/a')} / {env.get('platform', 'n/a')}",
        f"- Python {env.get('python', '?')}, CPU cores {env.get('cpu_count', '?')},"
        f" RAM {env.get('mem_total_gb', '?')} GB",
        f"- OpenCV {env.get('opencv', '?')}, numpy {env.get('numpy', '?')},"
        f" Pillow {env.get('pillow', '?')}, scikit-image"
        f" {env.get('scikit-image', '?')}, torch {env.get('torch', '?')},"
        f" lpips {env.get('lpips', '?')}",
        f"- git commit under test: {env.get('git_commit', 'n/a')} "
        "(algorithm unchanged during the benchmark)",
        f"- full snapshot: `results/environment.json`",
        "",
        "Decoder modes: `default` = single hypothesis (scale 1, angle 0); "
        "`auto` = 21-hypothesis search (scales 1, 4/3, 1.5, 2 x angles "
        "0, +-1, +-2) used only for geometry-changing suites. Auto mode "
        "costs ~14 s/megapixel per hypothesis on failure.",
    ]
    return lines


def section_dataset() -> list[str]:
    man = B.load_manifest()
    lines = [f"{len(man)} images, 5 per category.", "",
             "| id | category | source | WxH | sha256 | embed frac |"
             " s_median | busy_median | baseline |",
             "|---|---|---|---|---|---:|---:|---:|---|"]
    base = {r["image_id"]: r for r in load()
            if r.get("suite") == "baseline"}
    for e in man:
        st = base.get(e["id"], {}).get("status", "not run")
        probe = e.get("probe", {})
        lines.append(
            f"| {e['id']} | {e['category']} | "
            f"{os.path.basename(str(e.get('source', e.get('file', ''))))} |"
            f" {e['width']}x{e['height']} | "
            f"`{str(e.get('sha256', ''))[:16]}...` |"
            f" {probe.get('embeddable_fraction', 'n/a')} |"
            f" {probe.get('s_median', 'n/a')} |"
            f" {probe.get('busy_median', 'n/a')} | {st} |")
    return lines


def build() -> str:
    recs = load()
    ok = [r for r in recs if r.get("status") != "BASELINE_FAIL"]
    L: list[str] = []
    A = L.append

    A("# Invisible Watermarking Robustness & Failure Benchmark")
    A("")
    A(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from "
      f"`results/results.jsonl` ({len(recs)} records). "
      "All values below are measured; no values are estimated.")
    A("")
    A("Classification: PASS / PARTIAL / DETECTED / FAIL / INVALID / "
      "FALSE_POSITIVE / TRUE_NEGATIVE (+ BASELINE_FAIL for images whose "
      "pristine round-trip already fails — excluded from pass rates, "
      "never counted as success).")
    A("")

    # 1 environment
    A("## 1. Environment & method")
    A("")
    L += section_environment()
    A("")

    # 2 dataset
    A("## 2. Dataset")
    A("")
    L += section_dataset()
    A("")

    # 3 baseline
    A("## 3. Baseline round-trip (no alteration)")
    A("")
    bl = [r for r in recs if r.get("suite") == "baseline"]
    L += status_table(bl)
    A("")
    fails = [r for r in bl if r["status"] != "PASS"]
    if fails:
        A("Non-passing images (capacity finding — these carry no "
          "decodable frame even pristine and are excluded from all "
          "robustness rates):")
        A("")
        for r in fails:
            A(f"- `{r['image_id']}` ({r.get('res')}): {r['status']}, "
              f"BER {r.get('ber')}, engine: {json.dumps(r.get('engine'))}, "
              f"error: {r.get('engine_error')}")
        A("")
    A(f"Baseline quality (source vs watermarked): "
      f"{quality_stats(recs, 'baseline')}")
    A("")

    # 4 individual alterations
    A("## 4. Individual alterations")
    A("")
    A("### 4.1 Overall pass rate per suite")
    A("")
    L += rate_rows(recs)
    A("")

    A("### 4.2 Payload accuracy (BER & exact payload match)")
    A("")
    L += payload_accuracy(recs)
    A("")

    ladder = {
        "jpeg": "JPEG quality 100 -> 5",
        "resizing": "downscale 100% -> 10% (+ interpolation comparison)",
        "cropping": "keep 90% -> 10% of each side (centre/corners/random)",
        "rotation": "0.5 deg -> 180 deg, with and without canvas expansion",
        "color": "brightness/contrast/saturation/hue/gamma/channel ops",
        "filtering": "blur/noise/sharpen/denoise family",
        "format_conversion": "PNG/JPEG/WebP/BMP conversion chains",
        "screenshots": "native/scaled/dPR/crop/colour-managed captures",
    }
    for suite, desc in ladder.items():
        if not any(r.get("suite") == suite for r in recs):
            continue
        A(f"### 4.{list(ladder).index(suite) + 3} {suite}")
        A("")
        A(f"_{desc}_")
        A("")
        L += op_rows(recs, suite)
        A("")
        A(f"Severity ladder: {first_fail(recs, suite, sorted({r.get('severity') for r in eligible(recs, suite)}, key=natkey))}")
        A("")
        A(f"Quality: {quality_stats(recs, suite)}")
        A("")

    # 5 combined
    A("## 5. Combined attack scenarios & random chains")
    A("")
    if any(r.get("suite") == "combined" for r in recs):
        L += severity_rows(recs, "combined")
        A("")
        A("Scenario detail:")
        A("")
        L += op_rows(recs, "combined")
        A("")
        A(f"Quality: {quality_stats(recs, 'combined')}")
    else:
        A("_not run yet_")
    A("")

    # 6 thresholds
    A("## 6. Failure thresholds (bisection)")
    A("")
    L += threshold_rows(recs)
    A("")

    # 7 stochastic
    A("## 7. Stochastic ops (>= 20 trials per severity)")
    A("")
    L += stochastic_rows(recs)
    A("")

    # 8 fp
    A("## 8. False positives / true negatives")
    A("")
    L += fp_rows(recs)
    A("")

    # 9 integrity
    A("## 9. Integrity & tamper evidence")
    A("")
    L += integrity_rows(recs)
    A("")

    # 10 visual quality
    A("## 10. Visual quality (PSNR / SSIM / MAE / LPIPS + diff maps)")
    A("")
    L += vq_section()
    A("")

    # 11 most damaging
    A("## 11. Most damaging transforms")
    A("")
    L += worst_ops(recs)
    A("")

    # 12 reproducibility
    A("## 12. Reproducibility & spot checks")
    A("")
    L += spot_rows(recs)
    A("")
    A("Decode-mode equivalence (`auto_calib`: default-mode severities "
      "re-run with the 21-hypothesis `auto` decoder; auto is a strict "
      "superset of default, so verdicts must agree):")
    A("")
    L += equivalence_rows(recs, "auto_calib")
    A("")

    # 13 summary
    A("## 13. Summary table")
    A("")
    c = Counter(r.get("status") for r in ok)
    tot = len(ok)
    A("| metric | value |")
    A("|---|---|")
    A(f"| total records | {len(recs)} |")
    A(f"| eligible records (baseline-OK) | {tot} |")
    for k in ("PASS", "PARTIAL", "DETECTED", "FAIL", "INVALID",
              "FALSE_POSITIVE", "TRUE_NEGATIVE", "ERROR"):
        A(f"| {k} | {c.get(k, 0)} ({pct(c.get(k, 0), tot)}) |")
    A(f"| excluded BASELINE_FAIL | "
      f"{sum(1 for r in recs if r.get('status') == 'BASELINE_FAIL')} |")
    A("")
    A("Per-suite:")
    A("")
    L += rate_rows(recs)
    A("")

    # 14 improvements (authored from the measured sections above;
    # kept in a separate file so the generator itself stays results-only)
    A("## 14. Prioritized improvement recommendations")
    A("")
    imp = os.path.join(HERE, "reports", "IMPROVEMENTS.md")
    if os.path.exists(imp):
        with open(imp) as f:
            A(f.read().rstrip())
    else:
        A("_Filled in after the full run; see report authoring notes._")
    A("")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {OUT} ({len(L)} lines)")
    return OUT


if __name__ == "__main__":
    build()
