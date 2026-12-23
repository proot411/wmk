# WMK — decentralized invisible watermarking

Embed and extract an identity payload in images and video, offline, with no
database and no server-side lookup. The payload is self-contained binary data
(owner, website, socials, email, message, optional id), protected by
Reed–Solomon error correction and an optional Ed25519 signature. Verification
happens anywhere the public key travels — there is nothing to call home about.

SynthID-inspired, but the algorithm here is our own: **dithered QIM on
mid-frequency DCT coefficients of luma**, normalized by low-frequency block
energy, three channels × six coefficients per 8×8 block. Not LSB steganography.

## Layout

| Path | What |
| --- | --- |
| `core/watermark_core/` | Python engine: image/video codec, payload codec, ECC, Ed25519 crypto |
| `core/watermark_core/api.py` | FastAPI service (`/api/v1/encode`, `/decode/image`, `/decode/video`, `/verify`) |
| `core/watermark_core/cli.py` | `wmark` command line |
| `android/wm-algorithm/` | Kotlin port of the same spec (shared wire format, pure RFC 8032 Ed25519) |
| `android/app/` | WMK Studio: offline Compose app — STAMP / SCAN / KEYS |
| `docker/` | Dockerfile + compose for the API service |
| `docs/ROBUSTNESS.md` | Measured robustness report (real transforms, real numbers) |
| `tests/` | Unit, integration, robustness and cross-language interop suites |

## Quickstart

```bash
python -m venv .venv && .venv/bin/pip install -e ".[api,dev]"

# keypair (PKCS#8 PEM + raw public key; never leaves your machine)
.venv/bin/wmark keygen --out mykey

# embed and read back
.venv/bin/wmark encode image in.png -o out.png --key mykey --owner "Wolf Playz" \
    --website https://example.org --message "stamped offline"
.venv/bin/wmark decode image out.png --pubkey mykey/ed25519_public.raw
```

API service (or `docker compose -f docker/docker-compose.yml up --build`):

```bash
uvicorn watermark_core.api:app --port 8000
curl -F file=@out.png http://127.0.0.1:8000/api/v1/decode/image
```

Encoding takes one image or many (up to 16) in a single request — repeat the
`file` field; one file keeps the original flat response, a batch returns
`{count, ok, errors, results[]}` with per-file status:

```bash
curl -F file=@a.png -F file=@b.jpg -F file=@c.webp -F owner="Ada" \
  http://127.0.0.1:8000/api/v1/encode/image          # JSON (base64 per file)
curl -F file=@a.png -F file=@b.jpg -F owner="Ada" \
  http://127.0.0.1:8000/api/v1/encode/image/file -o out.zip   # ZIP download
```

Open `http://localhost:8000/` in a browser for the service index — the same
paper/darkroom design as the Android app, with live health status, the endpoint
directory, and interactive encode/decode forms that run against the API
directly from the page. API clients that don't send
`Accept: text/html` still get the JSON index.

Android: `cd android && gradle :app:assembleDebug` — the app generates its own
Ed25519 key on first use, stamps from gallery or camera, and reads stamps back
with three separate verdicts: **extraction**, **signature verification**, and
**pinned-key match**. A valid signature under a key you don't pin says
`signed · foreign key`, not "forged".

## Verification is not proof of anything else

A recovered payload proves bytes were carried by the pixels. A valid signature
proves those bytes were signed by the matching private key. Neither proves who
physically made the image: anyone who can read a stamp can replay it onto other
content, and a foreign key is only authentic *as that key's stamp*. The app
never auto-opens links found in a payload.

## Measured robustness (summary)

Full numbers and the test matrix live in [`docs/ROBUSTNESS.md`](docs/ROBUSTNESS.md).
Honest headline: reliable through JPEG 70, crops up to 30 %, brightness,
contrast, mild noise and ±2° rotation; **not** reliable through JPEG 50,
resizes to 50 %/25 %, 50 % crops, or chained transforms. Flat images that
cannot host a frame are rejected rather than silently corrupted.

## Tests

```bash
.venv/bin/python -m pytest tests -q          # includes robustness + interop
cd android && gradle :wm-algorithm:test      # Kotlin port, incl. RFC 8032 vectors
scripts/interop.sh                           # cross-language sign/verify proof
```

## Security notes

- Private keys are never embedded in a payload and never accepted by the API.
- Payload parsing is defensive: malformed or hostile input fails with an error
  result, never a crash.
- Ed25519 verification rejects signature malleability (`S ≥ L`), identity keys
  and non-canonical points.
- Known limits are documented, not hidden: replay, copy, and forgery-by-re-sign
  are out of scope for a watermark — treat the key id as a strong offline
  signal, not a notary.
