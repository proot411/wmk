# Invisible-watermark robustness benchmark

Reproducible robustness / failure benchmark for the shipped watermark
implementation in `core/watermark_core`. **The algorithm is never modified
by this directory** — only measured.

## Layout

```
benchmarks/
  dataset/build_dataset.py   # builds the 25-image test set + manifest.json
  dataset/images/            # 25 PNGs at 512/1024/1920x1080/2560x1440/3840x2160
  dataset/manifest.json      # id, category, source, sha256, embeddability probe
  transforms.py              # every alteration (registry: suite -> op -> fn)
  benchlib.py                # run_one / classify / quality / evidence / keys
  run.py                     # suite builders + CLI
  visual_quality.py          # PSNR/SSIM/MAE/LPIPS + amplified diff maps
  make_report.py             # reports/ROBUSTNESS_REPORT.md from results only
  real_screenshots.py        # real desktop captures via CDP (if a browser runs)
  keys/                      # persistent Ed25519 benchmark key (gitignored)
  baseline/                  # encoded (watermarked) PNGs per image
  <suite>/                   # altered evidence files, one per test id
  results/results.jsonl      # one JSON record per test (append-only, resumable)
  results/visual_quality.csv # per-test visual metrics
  results/environment.json   # host / library versions / git commit
  visual_comparisons/        # amplified (x10) difference maps
  reports/ROBUSTNESS_REPORT.md
  logs/                      # stdout of long runs
```

## Running

```bash
.venv/bin/python benchmarks/run.py --list              # suite sizes
.venv/bin/python benchmarks/run.py baseline            # step 1 (required first)
.venv/bin/python benchmarks/run.py jpeg cropping       # any subset, resumable
.venv/bin/python benchmarks/run.py all --workers 4     # everything
.venv/bin/python benchmarks/visual_quality.py          # PSNR/SSIM/LPIPS + diffs
.venv/bin/python benchmarks/make_report.py             # render the report
```

Re-running skips test ids already present in `results/results.jsonl`
(resume after interruption). Delete the file (and suite dirs) for a clean
re-run.

## Test id / seed scheme

`<suite>__<image_id>__<op>__<params>[_t<trial>]`, e.g.
`jpeg__photograph_1024x1024__jpeg__q70`.
Each id derives its RNG seed as the first 4 bytes of
`sha256(id)` — so every stochastic realization is reproducible from the id
alone. Spot checks (`suite=spot`) re-run fixed ids with the original seed
and assert identical status/BER.

## Classification

| status | meaning |
|---|---|
| PASS | watermark found, payload fields match, signature valid |
| PARTIAL | found but some payload fields damaged (never counted as success) |
| DETECTED | watermark found but payload/signature damaged |
| FAIL | watermark not found / decode failed on a readable file |
| INVALID | file not decodable, or payload unparseable |
| FALSE_POSITIVE | un-watermarked image decoded as watermarked |
| TRUE_NEGATIVE | un-watermarked image correctly rejected |
| BASELINE_FAIL | image carries no decodable watermark even pristine → excluded from robustness rates |
| ERROR | harness error (recorded, never hidden) |

## Cost model (measured on this host)

* default decode ≈ 12–14 s for 1024²  ·  ~14 s/megapixel
* `auto` decode retries 21 hypotheses on failure: 1024² worst case
  measured 369 s (rot 30°), 262 s (rot 1°), 67 s (resize 0.5)
* encode ≈ 0.1 s for 1024² · process-pool speedup ≈ 3.9×

Geometry suites (`resizing`, `rotation`, `screenshots`, `combined`)
decode with `auto` **only where a grid hypothesis can represent the
transform** (net scale ∈ {1, 4/3, 1.5, 2}, net angle ∈ {0, ±1, ±2}°,
computed cumulatively for chains — see `step_needs_auto` /
`chain_needs_auto` in `run.py`). Every other severity runs `default`
(identical verdicts at ~1/21 the cost), and the equivalence claim is
proved per severity class by the `auto_calib` suite: those records
re-run a `default`-mode test with `auto` and record `reproduces` =
the original test id.

## Baseline gating

Every non-baseline test records `baseline_ok`: if the image's pristine
round-trip already fails, its tests are marked `BASELINE_FAIL` and excluded
from pass rates (a watermark that was never there cannot "survive").
