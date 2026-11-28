

> **Status: recommendations only — nothing here has been implemented.**
> The benchmark ran against the committed algorithm (commit `16164bb`) and the
> algorithm was not modified at any point. Every number below is measured from
> `benchmarks/results/results.jsonl` (1393 records at time of writing).
> Implementation must be gated by re-running the full suite (§13) and proving
> improvement without regressing PSNR/SSIM/LPIPS (§11) or the 0-false-positive
> result (§7).

All recommendations are **CPU-only**. No GPU, no training, no model weights.
(GPU would only be required to train a SynthID-class neural encoder/decoder,
which is explicitly out of scope — see §13 SynthID comparison.)

---

### P1 — Replace brute-force geometry search with FFT-based estimation

**Measured basis:** rotation suite 9.4% pass, resizing 12.9%, screenshots 53.3%,
combined chains 12.7% (worst four suites). Auto-decode searches only 21 discrete
hypotheses (scales {1, 4/3, 1.5, 2} × angles {0, ±1, ±2}), ~14 s/MP each, worst
measured decode **1158 s**. Resize 0.9 fails while 0.75 passes — a grid artifact
(threshold bracket resize_factor 0.97 fail → 1.0 pass), not physics. Rotation
threshold: 1.0° passes → 1.7° fails. dPR 1.5/2.0 captures: 0/5 PASS.

**Proposal:**
- Fourier–Mellin / log-polar phase correlation on the watermark residual to
  estimate scale + rotation in **one FFT pass**, then a single decode with local
  refinement — replaces the 21-hypothesis sweep.
- Coarse-to-fine: search at 256² first, refine at full resolution only for the
  final verification.
- Cascade: cheap synchronisation score first; full payload decode only when
  ambiguous (also matches the cascade idea discussed in the SynthID paper, but
  implementable classically).

**Expected lift:** rotation, resizing, screenshots, chains (the four worst
suites) **and** the latency ceiling simultaneously. **Cost:** decoder-only,
numpy/scipy; encode untouched.

### P2 — Spatial redundancy for crop survival

**Measured basis:** cropping 35.2% pass; bisection brackets keep-side
0.33→0.36 (photo), 0.52→0.55 (texture), 0.76→0.78 (illustration); 62 DETECTED
(sync seen, payload lost). All-pass only at keep=0.9.

**Proposal:**
- Tile the frame: repeat the payload across independent spatial regions so any
  surviving ~50% decodes (trades payload capacity — Reed–Solomon already
  provides the ECC backbone).
- Crop-offset recovery: correlate the repeated preamble to recover the crop
  window, then decode only the surviving region.

**Expected lift:** crop brackets toward ≤0.5 keep-side on all categories.

### P3 — Multi-band embedding + decode-side restoration

**Measured basis:** filtering 26.2%; blur bracket σ 0.83 fail → 0.59 pass
(σ≥1 = 0/5); JPEG brackets q 64→67 (photo/illustration) and 28→31 (texture);
all-pass only at q≥80; 65 DETECTED + 27 FAIL in filtering alone.

**Proposal:**
- Embed carriers in several frequency bands; fuse at decode (max/SNR combining)
  so JPEG killing the high band leaves the mid band.
- Classical decode-side preprocessing before detection: deblock, Wiener deblur,
  median denoise, JPEG re-quantisation normalisation.

**Expected lift:** blur bracket past σ≈1, JPEG bracket below q=64, large chunk
of the 65 filtering DETECTEDs.

### P4 — Adaptive capacity & strength for low-texture images

**Measured basis:** 2/25 images (`illustration_512x512`, `lineart_512x512`)
fail the pristine round-trip (PARTIAL, excluded as BASELINE_FAIL) — capacity is
content-dependent. Texture images survive JPEG to q=31 while illustration dies
at q=64. Probe thresholds already exist (`S_MIN=45/5 bins`, `T_BUSY=120/25`).

**Proposal:**
- Use the probe to adapt payload field set, RS rate, and per-region embedding
  strength (classical JND/contrast masking: stronger where invisible, weaker
  where it would show).
- Low-capacity images: shorter field set + stronger ECC instead of a failed
  round-trip.

**Expected lift:** baseline 23/25 → 25/25; JPEG bracket on illustration.

### P5 — Soft-decision decoding

**Measured basis:** 124 PARTIAL records across all suites; median BER on passes
0.00187 (n=722); payload_match 530/530 exact when it decodes.

**Proposal:** weight bits by decoder confidence before Reed–Solomon instead of
hard-deciding each bit. Decoder-only change, zero embedding change.

**Expected lift:** converts a share of the 124 PARTIALs to PASS at no visual cost.

### P6 — Progressive chain-undo at decode

**Measured basis:** combined chains 12.7% (41 DETECTED); seeded random chains
and combined scenarios sweep up to 30+ operations.

**Proposal:** identify chain stages from artifacts (JPEG blocking → rotation
via FFT → scale via correlation) and undo stepwise instead of one monolithic
search. Composes directly with P1.

### P7 — Secondary metadata channel (complementary)

**Measured basis:** pixel payload is the only channel today; screenshots at
dPR ≥1.5 and display scale ≤0.5 kill it (0/5).

**Proposal:** also write the signed payload hash into EXIF/XMP (C2PA-style
manifest). Survives high-quality re-encoding; lost on screenshots — insurance,
not replacement. Keeps the offline Ed25519 attribution story intact.

---

### Explicitly out of scope without GPU

| Idea | Why excluded |
|---|---|
| Train a SynthID-O-class neural encoder/decoder | needs GPU + billions of training images; SynthID architecture/weights are not published (§13) |
| Learned perceptual / JND models | classical contrast-masking models suffice for P4 |
| Integrating open neural watermarks (WAM, TrustMark) as a backend | encode/decode would require GPU at inference; license review needed — revisit only if GPU deployment becomes acceptable |

### Validation protocol (applies to every item above)

1. Implement one item at a time; never modify the algorithm mid-benchmark.
2. `benchmarks/run.py` full suite (16 suites, ≥1348 records) with the same seeds.
3. Gate: target suite improves **and** no other suite regresses by >2 pp;
   PSNR/SSIM/LPIPS (§11) not worse than baseline; false-positive count stays
   **0/35**; decode latency reported.
4. Update this file with post-implementation numbers; regenerate the report.

### Priority order rationale

P1 attacks the four worst suites *and* the 1158 s latency in one change.
P2+P3 attack the next two weakest families (crop, blur/JPEG). P4 removes the
only baseline failures. P5 is the cheapest PASS conversion (decoder-only).
P6 compounds with P1. P7 is optional insurance. Together they close most of the
measured CPU-side gap to SynthID-O (spatial 21% → target; SynthID-O 99.97%)
without touching the GPU question.
