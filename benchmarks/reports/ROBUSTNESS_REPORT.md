# Invisible Watermarking Robustness & Failure Benchmark

Generated 2026-11-28 10:44:03 from `results/results.jsonl` (1393 records). All values below are measured; no values are estimated.

Classification: PASS / PARTIAL / DETECTED / FAIL / INVALID / FALSE_POSITIVE / TRUE_NEGATIVE (+ BASELINE_FAIL for images whose pristine round-trip already fails — excluded from pass rates, never counted as success).

## 1. Environment & method

- Captured: 2026-11-28T09:52:19+0800
- Host: wolfplayz-HP-ProBook-450-G1 / Linux-6.8.0-147-generic-x86_64-with-glibc2.39
- Python 3.12.3, CPU cores 4, RAM 16.2 GB
- OpenCV 5.0.0, numpy 1.26.4, Pillow 12.3.0, scikit-image 0.26.0, torch 2.15.0+cpu, lpips 0.1.4
- git commit under test: 16164bb (algorithm unchanged during the benchmark)
- full snapshot: `results/environment.json`

Decoder modes: `default` = single hypothesis (scale 1, angle 0); `auto` = 21-hypothesis search (scales 1, 4/3, 1.5, 2 x angles 0, +-1, +-2) used only for geometry-changing suites. Auto mode costs ~14 s/megapixel per hypothesis on failure.

## 2. Dataset

25 images, 5 per category.

| id | category | source | WxH | sha256 | embed frac | s_median | busy_median | baseline |
|---|---|---|---|---|---:|---:|---:|---|
| photograph_512x512 | photograph | p1039.jpg | 512x512 | `d74af512cd5069fa...` | 0.7227 | 72.79 | 51.06 | PASS |
| photograph_1024x1024 | photograph | p1016.jpg | 1024x1024 | `30c1c719fec67305...` | 0.6508 | 64.36 | 7.28 | PASS |
| photograph_1920x1080 | photograph | p1018.jpg | 1920x1080 | `d78d5660f1a3aff1...` | 0.3991 | 32.59 | 1.8 | PASS |
| photograph_2560x1440 | photograph | p1024.jpg | 2560x1440 | `73c356ecc0475b6e...` | 0.2149 | 5.41 | 1.17 | PASS |
| photograph_3840x2160 | photograph | p1015.jpg | 3840x2160 | `239e4c3767d3c798...` | 0.4114 | 26.45 | 1.55 | PASS |
| illustration_512x512 | illustration | F88C19EF508F3E090EA3774EA94BB279_1737873557259.jpeg | 512x512 | `76cf00b596500126...` | 0.3501 | 5.71 | 3.43 | PARTIAL |
| illustration_1024x1024 | illustration | IMG_20240904_161744_525.jpg | 1024x1024 | `2b7b7aeba25628b2...` | 0.2267 | 0.0 | 0.0 | PASS |
| illustration_1920x1080 | illustration | IMG_20250919_124019_354.jpg | 1920x1080 | `8fdd003295c28657...` | 0.1411 | 3.54 | 0.93 | PASS |
| illustration_2560x1440 | illustration | IMG_20250919_181117_233.png | 2560x1440 | `5965a5c9e6a949f1...` | 0.1627 | 0.0 | 0.0 | PASS |
| illustration_3840x2160 | illustration | signal-2025-04-22-23-01-47-687.png | 3840x2160 | `33e4fb0cdda042dd...` | 0.0452 | 0.0 | 0.0 | PASS |
| gradient_512x512 | gradient | synthetic:gradient_linear | 512x512 | `0c4713ade557cb6b...` | 0.8374 | 57.14 | 39.39 | PASS |
| gradient_1024x1024 | gradient | synthetic:gradient_radial | 1024x1024 | `bdb7378b97b48da6...` | 0.8591 | 57.33 | 39.48 | PASS |
| gradient_1920x1080 | gradient | synthetic:gradient_conic | 1920x1080 | `00a10e9eed8dcedc...` | 0.859 | 57.14 | 39.36 | PASS |
| gradient_2560x1440 | gradient | synthetic:gradient_banded | 2560x1440 | `075baf22d9e26b2f...` | 0.6013 | 49.17 | 35.15 | PASS |
| gradient_3840x2160 | gradient | New_project-1.png | 3840x2160 | `4440398601c85d8c...` | 0.0367 | 0.0 | 0.0 | PASS |
| texture_512x512 | texture | synthetic:texture_brick | 512x512 | `35bc04bf54a18618...` | 0.3809 | 18.29 | 23.16 | PASS |
| texture_1024x1024 | texture | synthetic:texture_weave | 1024x1024 | `64a0cb40b00d81ea...` | 0.5281 | 348.48 | 116.09 | PASS |
| texture_1920x1080 | texture | synthetic:texture_marble | 1920x1080 | `bb77b6bff9cb40d4...` | 0.2236 | 13.1 | 1.51 | PASS |
| texture_2560x1440 | texture | synthetic:texture_gravel | 2560x1440 | `9edc73acdcb9f2f0...` | 0.3108 | 22.23 | 1.85 | PASS |
| texture_3840x2160 | texture | synthetic:texture_wood | 3840x2160 | `c8d3965da77dc7e4...` | 0.1766 | 20.94 | 23.17 | PASS |
| lineart_512x512 | lineart | 6.jpg | 512x512 | `9b1d84026a67a5d3...` | 0.1636 | 0.0 | 0.0 | PARTIAL |
| lineart_1024x1024 | lineart | Messenger_creation_CB1FB5B8-2D0A-460D-9D06-BCC24E301C87.png | 1024x1024 | `fffba66f8a61f36b...` | 0.1582 | 0.0 | 0.0 | PASS |
| lineart_1920x1080 | lineart | synthetic:text_poster | 1920x1080 | `203a3f1ed468d31e...` | 0.0994 | 0.0 | 0.0 | PASS |
| lineart_2560x1440 | lineart | synthetic:line_art | 2560x1440 | `d76bcd7b9bf8d3a1...` | 0.0818 | 0.0 | 0.0 | PASS |
| lineart_3840x2160 | lineart | synthetic:hatch | 3840x2160 | `8b71f54e34d49985...` | 0.0242 | 23.0 | 44.55 | PASS |

## 3. Baseline round-trip (no alteration)

| status | count | share |
|---|---:|---:|
| PASS | 23 | 92.0% |
| PARTIAL | 2 | 8.0% |

Non-passing images (capacity finding — these carry no decodable frame even pristine and are excluded from all robustness rates):

- `illustration_512x512` (512x512): PARTIAL, BER 0.0, engine: {"attempts": 704, "b": 0, "shift": 0}, error: rs decode failed: 6 of 6 codewords failed to decode
- `lineart_512x512` (512x512): PARTIAL, BER 0.0, engine: {"attempts": 704, "b": 0, "shift": 0}, error: rs decode failed: 6 of 6 codewords failed to decode

Baseline quality (source vs watermarked): PSNR vs ref median 34.43 dB (min 26.58, max 42.98); SSIM median 0.9633 (min 0.9067); n=25

## 4. Individual alterations

### 4.1 Overall pass rate per suite

| suite | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| color | 180 | 153 | 19 | 8 | 0 | 0 | 85.0% |
| stochastic | 240 | 152 | 40 | 48 | 0 | 0 | 63.3% |
| jpeg | 106 | 50 | 22 | 33 | 1 | 0 | 47.2% |
| filtering | 160 | 42 | 26 | 65 | 27 | 0 | 26.2% |
| screenshots | 75 | 41 | 1 | 25 | 8 | 0 | 54.7% |
| format_conversion | 40 | 40 | 0 | 0 | 0 | 0 | 100.0% |
| cropping | 105 | 37 | 0 | 62 | 6 | 0 | 35.2% |
| resizing | 70 | 9 | 0 | 53 | 8 | 0 | 12.9% |
| rotation | 85 | 8 | 0 | 77 | 0 | 0 | 9.4% |
| combined | 55 | 7 | 3 | 41 | 4 | 0 | 12.7% |

### 4.2 Payload accuracy (BER & exact payload match)

n = 722 measurements with a decodable/comparable frame.

- BER == 0 (exact payload): 253 (35.0%)
- BER median 0.00187, p90 0.47902, p99 0.53328, max 1.00000
- canonical payload fully matched: 539 / 539 (100.0%) among decoded payloads

### 4.3 jpeg

_JPEG quality 100 -> 5_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| jpeg | 106 | 50 | 22 | 33 | 1 | 0 | 47.2% |

Severity ladder: `JPEG quality 5` — 5/5 not PASS (DETECTED x5)

Quality: PSNR vs ref median 32.22 dB (min 24.73, max 45.30); SSIM median 0.9567 (min 0.9092); n=106

### 4.4 resizing

_downscale 100% -> 10% (+ interpolation comparison)_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| resize | 70 | 9 | 0 | 53 | 8 | 0 | 12.9% |

Severity ladder: `downscale 25% then back to native (0.25)` — 5/5 not PASS (FAIL x2, DETECTED x3)

Quality: PSNR vs ref median 33.47 dB (min 24.97, max 42.96); SSIM median 0.9791 (min 0.9534); n=70

### 4.5 cropping

_keep 90% -> 10% of each side (centre/corners/random)_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| crop | 105 | 37 | 0 | 62 | 6 | 0 | 35.2% |

Severity ladder: `centre crop, keep 10% of each side` — 5/5 not PASS (FAIL x5)

Quality: PSNR vs ref median 32.20 dB (min 25.69, max 361.20); SSIM median 0.9595 (min 0.9133); n=105

### 4.6 rotation

_0.5 deg -> 180 deg, with and without canvas expansion_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| rotate | 85 | 8 | 0 | 77 | 0 | 0 | 9.4% |

Severity ladder: `rotate 0.5deg` — 5/5 not PASS (DETECTED x5)

Quality: PSNR vs ref median 32.46 dB (min 26.59, max 41.69); SSIM median 0.9653 (min 0.9541); n=85

### 4.7 color

_brightness/contrast/saturation/hue/gamma/channel ops_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| brightness | 30 | 21 | 8 | 1 | 0 | 0 | 70.0% |
| channel | 20 | 20 | 0 | 0 | 0 | 0 | 100.0% |
| contrast | 30 | 25 | 4 | 1 | 0 | 0 | 83.3% |
| gamma | 30 | 24 | 5 | 1 | 0 | 0 | 80.0% |
| grayscale | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| hue | 20 | 17 | 1 | 2 | 0 | 0 | 85.0% |
| saturation | 30 | 26 | 1 | 3 | 0 | 0 | 86.7% |
| temperature | 10 | 10 | 0 | 0 | 0 | 0 | 100.0% |
| ycbcr | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |

Severity ladder: `brightness +10%` — 1/5 not PASS (PARTIAL x1)

Quality: PSNR vs ref median 31.93 dB (min 22.98, max 44.38); SSIM median 0.9617 (min 0.9356); n=180

### 4.8 filtering

_blur/noise/sharpen/denoise family_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| denoise | 15 | 7 | 7 | 1 | 0 | 0 | 46.7% |
| gauss_noise | 25 | 15 | 4 | 6 | 0 | 0 | 60.0% |
| gaussian_blur | 30 | 4 | 1 | 12 | 13 | 0 | 13.3% |
| median_blur | 20 | 0 | 2 | 14 | 4 | 0 | 0.0% |
| motion_blur | 20 | 1 | 3 | 14 | 2 | 0 | 5.0% |
| salt_pepper | 15 | 8 | 3 | 4 | 0 | 0 | 53.3% |
| sharpen | 5 | 0 | 0 | 5 | 0 | 0 | 0.0% |
| smooth | 15 | 0 | 0 | 7 | 8 | 0 | 0.0% |
| unsharp | 15 | 7 | 6 | 2 | 0 | 0 | 46.7% |

Severity ladder: `3x3 sharpen kernel` — 5/5 not PASS (DETECTED x5)

Quality: PSNR vs ref median 37.12 dB (min 19.56, max 62.65); SSIM median 0.9844 (min 0.8367); n=160

### 4.9 format_conversion

_PNG/JPEG/WebP/BMP conversion chains_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| fmt_jpeg | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| fmt_jpeg_png | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| fmt_jpeg_webp | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| fmt_png_bmp_png | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| fmt_webp | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| fmt_webp_jpeg | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| fmt_webp_png | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| to_png | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |

Severity ladder: no non-PASS severity observed in this range

Quality: PSNR vs ref median 31.69 dB (min 25.87, max 38.58); SSIM median 0.9542 (min 0.8934); n=40

### 4.10 screenshots

_native/scaled/dPR/crop/colour-managed captures_

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| real_cdp_dpr2 | 3 | 0 | 0 | 0 | 3 | 0 | 0.0% |
| real_cdp_jpg90 | 3 | 3 | 0 | 0 | 0 | 0 | 100.0% |
| real_cdp_native | 3 | 3 | 0 | 0 | 0 | 0 | 100.0% |
| real_cdp_scaled050 | 3 | 1 | 0 | 2 | 0 | 0 | 33.3% |
| real_x11_desktop | 3 | 2 | 0 | 1 | 0 | 0 | 66.7% |
| shot_crop | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| shot_display_adjust | 10 | 9 | 1 | 0 | 0 | 0 | 90.0% |
| shot_dpr | 10 | 0 | 0 | 7 | 3 | 0 | 0.0% |
| shot_format | 10 | 10 | 0 | 0 | 0 | 0 | 100.0% |
| shot_native | 5 | 5 | 0 | 0 | 0 | 0 | 100.0% |
| shot_scaled | 20 | 3 | 0 | 15 | 2 | 0 | 15.0% |

Severity ladder: `capture at 50% display scale` — 2/3 not PASS (DETECTED x2)

Quality: PSNR vs ref median 34.50 dB (min 26.02, max 361.20); SSIM median 0.9673 (min 0.8927); n=66

## 5. Combined attack scenarios & random chains

| severity | tests | PASS | pass rate |
|---|---:|---:|---:|
| random chain: brightnesspct8 -> gaussian_blursigma1.5 -> resizefactor0.9-methodlanczos | 1 | 0 | 0.0% |
| random chain: brightnesspct-8 -> resizefactor0.5-methodlanczos -> saturationscale0.8 -> fmt_webpq90 | 1 | 0 | 0.0% |
| random chain: contrastalpha1.1 -> fmt_webpq90 -> cropkeep0.8-positioncenter | 1 | 0 | 0.0% |
| random chain: contrastalpha1.1 -> saturationscale0.8 -> brightnesspct-8 -> fmt_webpq90 -> cropkeep0.8-positioncenter | 1 | 1 | 100.0% |
| random chain: contrastalpha1.15 -> shot_display_adjustbrightness1.05-saturation1 -> gaussian_blursigma1.5 -> contrastalpha1.15 | 1 | 0 | 0.0% |
| random chain: cropkeep0.6-positioncenter -> gaussian_blursigma0.5 -> rotatedegrees1-expandno -> brightnesspct12 -> fmt_webpq90 | 1 | 0 | 0.0% |
| random chain: cropkeep0.6-positioncenter -> saturationscale1.2 -> contrastalpha1.15 -> gaussian_blursigma1 -> rotatedegrees1-expandno | 1 | 0 | 0.0% |
| random chain: cropkeep0.8-positioncenter -> brightnesspct-12 -> resizefactor0.5-methodlanczos -> contrastalpha0.9 | 1 | 0 | 0.0% |
| random chain: cropkeep0.9-positioncenter -> gaussian_blursigma1 -> saturationscale0.8 -> brightnesspct-8 -> contrastalpha1.1 | 1 | 0 | 0.0% |
| random chain: cropkeep0.9-positioncenter -> resizefactor0.5-methodlanczos -> brightnesspct-12 | 1 | 0 | 0.0% |
| random chain: fmt_webpq80 -> gaussian_blursigma1.5 -> saturationscale0.8 | 1 | 0 | 0.0% |
| random chain: fmt_webpq80 -> resizefactor0.9-methodlanczos -> fmt_webpq80 -> cropkeep0.9-positioncenter -> rotatedegrees-1-expandno | 1 | 0 | 0.0% |
| random chain: fmt_webpq90 -> brightnesspct-12 -> cropkeep0.9-positioncenter -> gaussian_blursigma1.5 | 1 | 0 | 0.0% |
| random chain: fmt_webpq90 -> cropkeep0.9-positioncenter -> saturationscale0.8 | 1 | 1 | 100.0% |
| random chain: gaussian_blursigma0.5 -> shot_display_adjustbrightness1.05-saturation1 -> resizefactor0.75-methodlanczos | 1 | 1 | 100.0% |
| random chain: gaussian_blursigma1 -> saturationscale0.8 -> rotatedegrees-3-expandno -> saturationscale1.2 -> shot_display_adjustbrightness0.95-saturation1 | 1 | 0 | 0.0% |
| random chain: gaussian_blursigma1.5 -> contrastalpha1.15 -> brightnesspct12 -> shot_display_adjustbrightness1.05-saturation1 | 1 | 0 | 0.0% |
| random chain: jpegq60 -> brightnesspct12 -> shot_display_adjustbrightness0.95-saturation1 -> rotatedegrees-3-expandno | 1 | 0 | 0.0% |
| random chain: jpegq60 -> resizefactor0.9-methodlanczos -> jpegq80 -> contrastalpha1.1 -> cropkeep0.9-positioncenter | 1 | 0 | 0.0% |
| random chain: jpegq70 -> contrastalpha0.9 -> gaussian_blursigma1 | 1 | 0 | 0.0% |
| random chain: jpegq70 -> fmt_webpq80 -> shot_display_adjustbrightness1.05-saturation1 -> jpegq60 -> resizefactor0.9-methodlanczos | 1 | 0 | 0.0% |
| random chain: resizefactor0.5-methodlanczos -> rotatedegrees-1-expandno -> jpegq80 -> brightnesspct12 -> saturationscale1.2 | 1 | 0 | 0.0% |
| random chain: resizefactor0.9-methodlanczos -> shot_display_adjustbrightness0.95-saturation1 -> brightnesspct8 | 1 | 0 | 0.0% |
| random chain: resizefactor0.75-methodlanczos -> brightnesspct-12 -> gaussian_blursigma0.5 -> brightnesspct-8 -> gaussian_blursigma1 | 1 | 0 | 0.0% |
| random chain: resizefactor0.75-methodlanczos -> fmt_webpq90 -> saturationscale0.8 -> brightnesspct12 -> resizefactor0.9-methodlanczos | 1 | 0 | 0.0% |
| random chain: rotatedegrees1-expandno -> cropkeep0.8-positioncenter -> contrastalpha1.1 -> rotatedegrees-3-expandno | 1 | 0 | 0.0% |
| random chain: rotatedegrees1-expandno -> cropkeep0.8-positioncenter -> fmt_webpq90 | 1 | 0 | 0.0% |
| random chain: saturationscale0.8 -> brightnesspct-8 -> saturationscale1.2 | 1 | 1 | 100.0% |
| random chain: shot_display_adjustbrightness1.05-saturation1 -> fmt_webpq90 -> gaussian_blursigma1.5 | 1 | 0 | 0.0% |
| random chain: shot_display_adjustbrightness1.05-saturation1 -> jpegq90 -> brightnesspct-12 -> cropkeep0.8-positioncenter -> brightnesspct-12 | 1 | 1 | 100.0% |
| scenario: aggressive_edit | 5 | 0 | 0.0% |
| scenario: multi_reencode | 5 | 2 | 40.0% |
| scenario: profile_pic | 5 | 0 | 0.0% |
| scenario: screenshot_thief | 5 | 0 | 0.0% |
| scenario: social_recompress | 5 | 0 | 0.0% |

Scenario detail:

| op | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| chain | 55 | 7 | 3 | 41 | 4 | 0 | 12.7% |

Quality: PSNR vs ref median 35.00 dB (min 24.55, max 47.06); SSIM median 0.9795 (min 0.8939); n=55

## 6. Failure thresholds (bisection)

| parameter | image | passing side | bracket (fail -> pass) | tol | note |
|---|---|---|---|---:|---|
| blur_sigma | illustration_1024x1024 | lo | 0.83 -> 0.59 (smaller is better) | 0.25 |  |
| blur_sigma | photograph_1024x1024 | lo | 0.83 -> 0.59 (smaller is better) | 0.25 |  |
| blur_sigma | texture_1024x1024 | lo | 0.83 -> 0.59 (smaller is better) | 0.25 |  |
| crop_keep | illustration_1024x1024 | hi | 0.76 -> 0.78 (larger is better) | 0.05 |  |
| crop_keep | photograph_1024x1024 | hi | 0.33 -> 0.36 (larger is better) | 0.05 |  |
| crop_keep | texture_1024x1024 | hi | 0.52 -> 0.55 (larger is better) | 0.05 |  |
| jpeg_q | illustration_1024x1024 | hi | 64 -> 67 (larger is better) | 5 |  |
| jpeg_q | photograph_1024x1024 | hi | 64 -> 67 (larger is better) | 5 |  |
| jpeg_q | texture_1024x1024 | hi | 28 -> 31 (larger is better) | 5 |  |
| resize_factor | illustration_1024x1024 | hi | 0.97 -> 1.0 (larger is better) | 0.05 |  |
| resize_factor | photograph_1024x1024 | hi | 0.97 -> 1.0 (larger is better) | 0.05 |  |
| resize_factor | texture_1024x1024 | hi | 0.97 -> 1.0 (larger is better) | 0.05 |  |
| rot_deg | illustration_1024x1024 | lo | n/a (both endpoints fail (threshold above range)) | 1.0 | both endpoints fail (threshold above range) |
| rot_deg | illustration_1024x1024 | lo | 1.7 -> 1.0 (smaller is better) | 1.0 |  |
| rot_deg | photograph_1024x1024 | lo | n/a (both endpoints fail (threshold above range)) | 1.0 | both endpoints fail (threshold above range) |
| rot_deg | photograph_1024x1024 | lo | 1.7 -> 1.0 (smaller is better) | 1.0 |  |
| rot_deg | texture_1024x1024 | lo | n/a (both endpoints fail (threshold above range)) | 1.0 | both endpoints fail (threshold above range) |
| rot_deg | texture_1024x1024 | lo | 1.7 -> 1.0 (smaller is better) | 1.0 |  |

## 7. Stochastic ops (>= 20 trials per severity)

| image | op | severity | trials | PASS | pass rate |
|---|---|---|---:|---:|---:|
| photograph_1024x1024 | crop | centre-independent random crop keep 50% | 20 | 20 | 100.0% |
| photograph_1024x1024 | gauss_noise | gaussian noise sigma 15 | 20 | 0 | 0.0% |
| photograph_1024x1024 | gauss_noise | gaussian noise sigma 30 | 20 | 0 | 0.0% |
| photograph_1024x1024 | gauss_noise | gaussian noise sigma 5 | 20 | 20 | 100.0% |
| photograph_1024x1024 | salt_pepper | salt & pepper density 0.01 | 20 | 20 | 100.0% |
| photograph_1024x1024 | salt_pepper | salt & pepper density 0.05 | 20 | 0 | 0.0% |
| texture_1024x1024 | crop | centre-independent random crop keep 50% | 20 | 12 | 60.0% |
| texture_1024x1024 | gauss_noise | gaussian noise sigma 15 | 20 | 20 | 100.0% |
| texture_1024x1024 | gauss_noise | gaussian noise sigma 30 | 20 | 20 | 100.0% |
| texture_1024x1024 | gauss_noise | gaussian noise sigma 5 | 20 | 20 | 100.0% |
| texture_1024x1024 | salt_pepper | salt & pepper density 0.01 | 20 | 20 | 100.0% |
| texture_1024x1024 | salt_pepper | salt & pepper density 0.05 | 20 | 0 | 0.0% |

## 8. False positives / true negatives

| class | tests |
|---|---:|
| TRUE_NEGATIVE | 35 |

## 9. Integrity & tamper evidence

| op | severity | tests | expected-visible outcome |
|---|---|---:|---|
| identity | decoded with an untrusted public key | 5 | DETected/INVALID with wrong key (never PASS) -> observed: INVALID x5 |
| tamper_pixels | 20% pixels replaced by noise | 5 | decoding may still succeed; integrity signal -> observed: DETECTED x5 |
| tamper_pixels | 5% pixels replaced by noise | 5 | decoding may still succeed; integrity signal -> observed: PARTIAL x1, DETECTED x3, PASS x1 |
| tamper_region | centre region 25% zeroed | 5 | decoding may still succeed; integrity signal -> observed: PASS x5 |
| tamper_region | centre region 50% zeroed | 5 | decoding may still succeed; integrity signal -> observed: PASS x4, PARTIAL x1 |
| truncate | file truncated to 50% of bytes | 5 | INVALID or FAIL (file no longer decodable) -> observed: INVALID x5 |
| truncate | file truncated to 80% of bytes | 5 | INVALID or FAIL (file no longer decodable) -> observed: INVALID x5 |

## 10. Visual quality (PSNR / SSIM / MAE / LPIPS + diff maps)

_visual-quality pass not run yet (`visual_quality.py`)._

## 11. Most damaging transforms

| suite | op | tests | PASS | pass rate |
|---|---|---:|---:|---:|
| filtering | smooth | 15 | 0 | 0.0% |
| filtering | median_blur | 20 | 0 | 0.0% |
| screenshots | shot_dpr | 10 | 0 | 0.0% |
| screenshots | real_cdp_dpr2 | 3 | 0 | 0.0% |
| filtering | sharpen | 5 | 0 | 0.0% |
| filtering | motion_blur | 20 | 1 | 5.0% |
| rotation | rotate | 85 | 8 | 9.4% |
| combined | chain | 55 | 7 | 12.7% |
| resizing | resize | 70 | 9 | 12.9% |
| filtering | gaussian_blur | 30 | 4 | 13.3% |
| screenshots | shot_scaled | 20 | 3 | 15.0% |
| screenshots | real_cdp_scaled050 | 3 | 1 | 33.3% |
| cropping | crop | 105 | 37 | 35.2% |
| filtering | unsharp | 15 | 7 | 46.7% |
| filtering | denoise | 15 | 7 | 46.7% |

## 12. Reproducibility & spot checks

| spot id | reproduces | spot status | original status | match |
|---|---|---|---|---|
| spot__color__illustration_1024x1024__gamma__g0.6 | None | PASS (BER 0.01382) | missing (BER None) | NO |
| spot__combined__gradient_1024x1024__chain__scenariosocial_recompress | None | DETECTED (BER None) | missing (BER None) | NO |
| spot__cropping__photograph_1024x1024__crop__keep0.5-positioncenter | None | PASS (BER None) | missing (BER None) | NO |
| spot__jpeg__photograph_1024x1024__jpeg__q75 | None | PASS (BER 0.0) | missing (BER None) | NO |
| spot__jpeg__texture_1024x1024__jpeg__q50 | None | PASS (BER 0.00708) | missing (BER None) | NO |
| spot__resizing__photograph_1024x1024__resize__factor0.5-methodlanczos | None | DETECTED (BER None) | missing (BER None) | NO |
| spot__rotation__photograph_1024x1024__rotate__degrees2-expandno | None | PASS (BER None) | missing (BER None) | NO |
| spot__stochastic__texture_1024x1024__gauss_noise__sigma15 | stochastic__texture_1024x1024__gauss_noise__sigma15 | PASS (BER 0.0) | PASS (BER 0.0) | yes |

Decode-mode equivalence (`auto_calib`: default-mode severities re-run with the 21-hypothesis `auto` decoder; auto is a strict superset of default, so verdicts must agree):

| re-run id | original id | mode | re-run status | original status | verdict match |
|---|---|---|---|---|---|
| combined__gradient_1024x1024__chain__scenariomulti_reencode__auto | combined__gradient_1024x1024__chain__scenariomulti_reencode | auto | PARTIAL | PARTIAL | yes |
| combined__illustration_1024x1024__chain__scenariomulti_reencode__auto | combined__illustration_1024x1024__chain__scenariomulti_reencode | auto | PARTIAL | PARTIAL | yes |
| combined__lineart_1024x1024__chain__scenariomulti_reencode__auto | combined__lineart_1024x1024__chain__scenariomulti_reencode | auto | PARTIAL | PARTIAL | yes |
| combined__photograph_1024x1024__chain__scenariomulti_reencode__auto | combined__photograph_1024x1024__chain__scenariomulti_reencode | auto | PASS | PASS | yes |
| combined__texture_1024x1024__chain__scenariomulti_reencode__auto | combined__texture_1024x1024__chain__scenariomulti_reencode | auto | PASS | PASS | yes |
| cropping__gradient_1024x1024__crop__keep0.5-positioncenter__auto | cropping__gradient_1024x1024__crop__keep0.5-positioncenter | auto | PASS | PASS | yes |
| cropping__illustration_1024x1024__crop__keep0.5-positioncenter__auto | cropping__illustration_1024x1024__crop__keep0.5-positioncenter | auto | DETECTED | DETECTED | yes |
| cropping__lineart_1024x1024__crop__keep0.5-positioncenter__auto | cropping__lineart_1024x1024__crop__keep0.5-positioncenter | auto | DETECTED | DETECTED | yes |
| cropping__photograph_1024x1024__crop__keep0.5-positioncenter__auto | cropping__photograph_1024x1024__crop__keep0.5-positioncenter | auto | PASS | PASS | yes |
| cropping__texture_1024x1024__crop__keep0.5-positioncenter__auto | cropping__texture_1024x1024__crop__keep0.5-positioncenter | auto | DETECTED | DETECTED | yes |
| jpeg__gradient_1024x1024__jpeg__q85__auto | jpeg__gradient_1024x1024__jpeg__q85 | auto | PASS | PASS | yes |
| jpeg__illustration_1024x1024__jpeg__q85__auto | jpeg__illustration_1024x1024__jpeg__q85 | auto | PASS | PASS | yes |
| jpeg__lineart_1024x1024__jpeg__q85__auto | jpeg__lineart_1024x1024__jpeg__q85 | auto | PASS | PASS | yes |
| jpeg__photograph_1024x1024__jpeg__q85__auto | jpeg__photograph_1024x1024__jpeg__q85 | auto | PASS | PASS | yes |
| jpeg__texture_1024x1024__jpeg__q85__auto | jpeg__texture_1024x1024__jpeg__q85 | auto | PASS | PASS | yes |
| resizing__gradient_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down__auto | resizing__gradient_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down | auto | DETECTED | DETECTED | yes |
| resizing__gradient_1024x1024__resize__factor0.9-methodlanczos__auto | resizing__gradient_1024x1024__resize__factor0.9-methodlanczos | auto | DETECTED | DETECTED | yes |
| resizing__illustration_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down__auto | resizing__illustration_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down | auto | DETECTED | DETECTED | yes |
| resizing__illustration_1024x1024__resize__factor0.9-methodlanczos__auto | resizing__illustration_1024x1024__resize__factor0.9-methodlanczos | auto | DETECTED | DETECTED | yes |
| resizing__lineart_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down__auto | resizing__lineart_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down | auto | DETECTED | DETECTED | yes |
| resizing__lineart_1024x1024__resize__factor0.9-methodlanczos__auto | resizing__lineart_1024x1024__resize__factor0.9-methodlanczos | auto | DETECTED | DETECTED | yes |
| resizing__photograph_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down__auto | resizing__photograph_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down | auto | DETECTED | DETECTED | yes |
| resizing__photograph_1024x1024__resize__factor0.9-methodlanczos__auto | resizing__photograph_1024x1024__resize__factor0.9-methodlanczos | auto | DETECTED | DETECTED | yes |
| resizing__texture_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down__auto | resizing__texture_1024x1024__resize__factor0.5-methodlanczos-modeup_after_down | auto | DETECTED | DETECTED | yes |
| resizing__texture_1024x1024__resize__factor0.9-methodlanczos__auto | resizing__texture_1024x1024__resize__factor0.9-methodlanczos | auto | DETECTED | DETECTED | yes |
| rotation__gradient_1024x1024__rotate__degrees5-expandno__auto | rotation__gradient_1024x1024__rotate__degrees5-expandno | auto | DETECTED | DETECTED | yes |
| rotation__illustration_1024x1024__rotate__degrees5-expandno__auto | rotation__illustration_1024x1024__rotate__degrees5-expandno | auto | DETECTED | DETECTED | yes |
| rotation__lineart_1024x1024__rotate__degrees5-expandno__auto | rotation__lineart_1024x1024__rotate__degrees5-expandno | auto | DETECTED | DETECTED | yes |
| rotation__photograph_1024x1024__rotate__degrees5-expandno__auto | rotation__photograph_1024x1024__rotate__degrees5-expandno | auto | DETECTED | DETECTED | yes |
| rotation__texture_1024x1024__rotate__degrees5-expandno__auto | rotation__texture_1024x1024__rotate__degrees5-expandno | auto | DETECTED | DETECTED | yes |
| screenshots__gradient_1024x1024__shot_dpr__dpr1.5__auto | screenshots__gradient_1024x1024__shot_dpr__dpr1.5 | auto | DETECTED | DETECTED | yes |
| screenshots__illustration_1024x1024__shot_dpr__dpr1.5__auto | screenshots__illustration_1024x1024__shot_dpr__dpr1.5 | auto | DETECTED | DETECTED | yes |
| screenshots__lineart_1024x1024__shot_dpr__dpr1.5__auto | screenshots__lineart_1024x1024__shot_dpr__dpr1.5 | auto | DETECTED | DETECTED | yes |
| screenshots__photograph_1024x1024__shot_dpr__dpr1.5__auto | screenshots__photograph_1024x1024__shot_dpr__dpr1.5 | auto | DETECTED | DETECTED | yes |
| screenshots__texture_1024x1024__shot_dpr__dpr1.5__auto | screenshots__texture_1024x1024__shot_dpr__dpr1.5 | auto | DETECTED | DETECTED | yes |

Verdict agreement: 35/35 (100.0%).

## 13. Summary table

| metric | value |
|---|---|
| total records | 1393 |
| eligible records (baseline-OK) | 1389 |
| PASS | 621 (44.7%) |
| PARTIAL | 124 (8.9%) |
| DETECTED | 510 (36.7%) |
| FAIL | 66 (4.8%) |
| INVALID | 15 (1.1%) |
| FALSE_POSITIVE | 0 (0.0%) |
| TRUE_NEGATIVE | 35 (2.5%) |
| ERROR | 0 (0.0%) |
| excluded BASELINE_FAIL | 4 |

Per-suite:

| suite | tests | PASS | PARTIAL | DETECTED | FAIL | INVALID | pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| color | 180 | 153 | 19 | 8 | 0 | 0 | 85.0% |
| stochastic | 240 | 152 | 40 | 48 | 0 | 0 | 63.3% |
| jpeg | 106 | 50 | 22 | 33 | 1 | 0 | 47.2% |
| filtering | 160 | 42 | 26 | 65 | 27 | 0 | 26.2% |
| screenshots | 75 | 41 | 1 | 25 | 8 | 0 | 54.7% |
| format_conversion | 40 | 40 | 0 | 0 | 0 | 0 | 100.0% |
| cropping | 105 | 37 | 0 | 62 | 6 | 0 | 35.2% |
| resizing | 70 | 9 | 0 | 53 | 8 | 0 | 12.9% |
| rotation | 85 | 8 | 0 | 77 | 0 | 0 | 9.4% |
| combined | 55 | 7 | 3 | 41 | 4 | 0 | 12.7% |

## 14. Prioritized improvement recommendations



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

