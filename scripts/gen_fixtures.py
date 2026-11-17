"""Generate cross-language interop fixtures for the Kotlin/Android port.

Exports (JSON + binary files under tests/fixtures/interop/):

* spec.json      - every wire-format constant the Kotlin side must mirror
* prng.json      - SplitMix64 stream, sync sequence, chips, dither table
* payloads.json  - serialize/parse/signed-region vectors
* rs.json        - Reed-Solomon encode/decode vectors (mirror reedsolo)
* frame.json     - payload bytes -> frame bits vectors
* engine.json    - DCT/QIM chip vectors for a fixed synthetic block grid
* watermark.png  - a Python-encoded image the JVM decoder must read

Run:  python scripts/gen_fixtures.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))

from watermark_core import ecc, frame as frame_mod, spec  # noqa: E402
from watermark_core.crypto import generate_keypair, sign_payload  # noqa: E402
from watermark_core.image import embed_array  # noqa: E402
from watermark_core.payload import Payload  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "interop")


def spec_json() -> dict:
    return {
        "spec_version": spec.SPEC_VERSION,
        "magic": spec.MAGIC.decode(),
        "sync_bits": spec.SYNC_BITS,
        "header_unique_bits": spec.HEADER_UNIQUE_BITS,
        "header_repeat": spec.HEADER_REPEAT,
        "header_bits": spec.HEADER_BITS,
        "prefix_bits": spec.PREFIX_BITS,
        "allowed_b": list(spec.ALLOWED_B),
        "allowed_nsym": list(spec.ALLOWED_NSYM),
        "q_stride": spec.Q_STRIDE,
        "rs_codeword_max": spec.RS_CODEWORD_MAX,
        "block": spec.BLOCK,
        "bits_per_block": spec.BITS_PER_BLOCK,
        "k_coeffs": spec.K_COEFFS,
        "low_freq_positions": [list(p) for p in spec.LOW_FREQ_POSITIONS],
        "busy_positions": [list(p) for p in spec.BUSY_POSITIONS],
        "embed_positions": [
            [list(p) for p in ch] for ch in spec.EMBED_POSITIONS
        ],
        "delta": spec.DELTA,
        "s_min": spec.S_MIN,
        "t_busy_enc": spec.T_BUSY_ENC,
        "t_busy_dec": spec.T_BUSY_DEC,
        "erasure_soft": spec.ERASURE_SOFT,
        "sync_threshold": spec.SYNC_THRESHOLD,
        "max_payload_bytes": spec.MAX_PAYLOAD_BYTES,
        "prng_seed": 0x574D4B31,
        "tlv": {
            "owner": spec.TLV_OWNER,
            "website": spec.TLV_WEBSITE,
            "socials": spec.TLV_SOCIALS,
            "email": spec.TLV_EMAIL,
            "message": spec.TLV_MESSAGE,
            "identifier": spec.TLV_IDENTIFIER,
            "key_id": spec.TLV_KEY_ID,
            "pubkey": spec.TLV_PUBKEY,
            "signature": spec.TLV_SIGNATURE,
            "padding": spec.TLV_PADDING,
        },
        "allowed_tlv_types": sorted(
            {spec.TLV_OWNER, spec.TLV_WEBSITE, spec.TLV_SOCIALS, spec.TLV_EMAIL,
             spec.TLV_MESSAGE, spec.TLV_IDENTIFIER, spec.TLV_KEY_ID,
             spec.TLV_PUBKEY, spec.TLV_SIGNATURE, spec.TLV_PADDING}
        ),
        "embed_flat": [list(ch) for ch in spec.EMBED_FLAT],
        "low_flat": list(spec.LOW_FLAT),
        "busy_flat": list(spec.BUSY_FLAT),
    }


def prng_json() -> dict:
    rng = spec.SplitMix64(0x574D4B31)
    stream = [rng.next_u64() for _ in range(16)]
    rng2 = spec.SplitMix64(0x574D4B31 ^ 0x53594E43)
    sync_bits = rng2.next_bits(spec.SYNC_BITS)
    rng3 = spec.SplitMix64(0x574D4B31 ^ 0x43484950)
    chips = rng3.next_bits(spec.N_CHANNELS * spec.K_COEFFS)
    rng4 = spec.SplitMix64(0x574D4B31 ^ 0x44495448)
    dither = [rng4.next_float() for _ in range(spec.N_CHANNELS * spec.K_COEFFS)]
    return {
        "splitmix64_seed_12345": {
            "seed": 12345,
            "first8": [
                (lambda r: [r.next_u64() for _ in range(8)])(spec.SplitMix64(12345))
            ][0],
        },
        "stream_from_wmk1_seed": stream,
        "sync_bits_raw": sync_bits,  # before balance step
        "sync_bits_arr": [float(x) for x in spec.SYNC_BITS_ARR],
        "chips": [int(x) for x in spec.CHIPS.reshape(-1)],
        "dither_u": [float(x) for x in spec.DITHER_U.reshape(-1)],
    }


def payloads_json() -> dict:
    cases = []

    def add(name: str, p: Payload) -> None:
        raw = p.serialize()
        parsed = Payload.parse(raw)
        cases.append({
            "name": name,
            "fields": p.summary(),
            "hex": raw.hex(),
            "roundtrip_ok": parsed.serialize() == raw,
            "signed_region_hex": p.signed_region().hex() if hasattr(p, "signed_region") else None,
        })

    add("minimal", Payload(owner="o"))
    add("full", Payload(
        owner="Owner Name",
        website="https://example.com",
        socials=["https://social.example/user", "@handle"],
        email="contact@example.com",
        message="hello world",
        identifier="unique-content-id",
    ))
    add("unicode", Payload(owner="Ünïcødé Øwner", message="日本語テスト🎉"))
    add("long", Payload(owner="x" * 150, message="m" * 200))

    # signed payload: never embeds the private key
    kp = generate_keypair()
    p = Payload(owner="signer", website="https://signed.example")
    signed = sign_payload(p, kp.private_pem)
    raw = signed.serialize()
    parsed = Payload.parse(raw)
    cases.append({
        "name": "signed",
        "fields": signed.summary(),
        "hex": raw.hex(),
        "roundtrip_ok": parsed.serialize() == raw,
        "signed_region_hex": signed.signed_region().hex(),
        "pubkey_hex": kp.public_raw.hex(),
        "key_id": kp.key_id,
        "has_signature_tlv": True,
        "signature_is_last_tlv": True,
    })

    # padding tolerance: parser must trim trailing frame padding
    padded = raw + b"\x00" * 17
    cases.append({
        "name": "signed_with_trailing_padding",
        "hex": padded.hex(),
        "parse_ok": True,
        "trimmed_equals": Payload.parse(padded).serialize().hex(),
    })
    return {"cases": cases}


def rs_json() -> dict:
    vectors = []
    rng = np.random.default_rng(42)
    for nsym in spec.ALLOWED_NSYM:
        for nchunks in (1, 2, 3, 6):
            data_len = 60
            data = bytes(rng.integers(0, 256, data_len, dtype=np.uint8).tolist())
            try:
                cw = ecc.encode(data, nsym, nchunks)
            except ecc.ECCError:
                continue
            # clean decode
            clean = ecc.decode(cw, nsym, nchunks, None)
            # burst damage: corrupt 5 bytes at known interleaved positions
            damaged = bytearray(cw)
            positions = [3, 17, 40, 77, 121]
            positions = [p for p in positions if p < len(damaged)]
            for p in positions:
                damaged[p] ^= 0xA5
            # erasure list (indices valid)
            erasures = positions
            try:
                rec = ecc.decode(bytes(damaged), nsym, nchunks, erasures)
                ok = rec.data == data
                corrections = rec.corrections
            except ecc.ECCError:
                ok = False
                corrections = None
            vectors.append({
                "nsym": nsym,
                "nchunks": nchunks,
                "data_hex": data.hex(),
                "codeword_hex": cw.hex(),
                "clean_roundtrip_ok": clean.data == data,
                "damaged_hex": bytes(damaged).hex(),
                "erasures": erasures,
                "recovered_ok": ok,
                "corrections": corrections,
            })

    # combined: unknown errors at non-erasure positions + declared erasures
    # (exercises the Forney-syndrome / Berlekamp-Massey path in rs_correct_msg)
    for nsym, nchunks in ((32, 1), (64, 2)):
        data = bytes(rng.integers(0, 256, 60, dtype=np.uint8).tolist())
        cw = bytearray(ecc.encode(data, nsym, nchunks))
        errors = [p for p in (5, 30, 70) if p < len(cw)]
        erasures = [p for p in (10, 50) if p < len(cw) and p not in errors]
        for p in errors:
            cw[p] ^= 0x5A
        clean = ecc.decode(ecc.encode(data, nsym, nchunks), nsym, nchunks, None)
        try:
            rec = ecc.decode(bytes(cw), nsym, nchunks, erasures)
            ok = rec.data == data
            corrections = rec.corrections
        except ecc.ECCError:
            ok = False
            corrections = None
        vectors.append({
            "nsym": nsym,
            "nchunks": nchunks,
            "data_hex": data.hex(),
            "codeword_hex": ecc.encode(data, nsym, nchunks).hex(),
            "clean_roundtrip_ok": clean.data == data,
            "damaged_hex": bytes(cw).hex(),
            "erasures": erasures,
            "error_positions": errors,
            "recovered_ok": ok,
            "corrections": corrections,
        })
    return {"vectors": vectors}


def frame_json() -> dict:
    cases = []
    kp = generate_keypair()
    for name, p in (
        ("small", Payload(owner="o", website="https://e.com")),
        ("medium", Payload(
            owner="Owner Name", website="https://example.com",
            socials=["https://social.example/user"],
            email="contact@example.com", message="hello world",
            identifier="unique-content-id")),
        ("signed", sign_payload(Payload(owner="s", website="https://s.example"),
                                kp.private_key)),
    ):
        frm = frame_mod.build_frame(p.serialize())
        cases.append({
            "name": name,
            "payload_hex": p.serialize().hex(),
            "b": frm.b,
            "nsym": frm.nsym,
            "nchunks": frm.nchunks,
            "L": frm.L,
            "bits": [1 if x > 0 else 0 for x in frm.bits],
        })
    # negative: corrupt the payload region, decoder must reject via ECC/CRC.
    # Flip one bit in each of 48 distinct payload bytes: nsym=64 corrects at
    # most 32 byte errors, so RS must fail outright (verified: flipping only
    # 40 consecutive bits touches 5 bytes and is silently corrected).
    frm = frame_mod.build_frame(Payload(owner="guard").serialize())
    bits = [1 if x > 0 else 0 for x in frm.bits]
    n_payload_bytes = frm.b
    for byte_i in range(48):
        bits[spec.PREFIX_BITS + byte_i * 8] ^= 1
    cases.append({
        "name": "corrupted_rejected",
        "b": frm.b, "nsym": frm.nsym, "nchunks": frm.nchunks, "L": frm.L,
        "bits": bits,
        "expect_decode_failure": True,
    })
    return {"cases": cases}


def engine_json() -> dict:
    """Fixed synthetic block grid -> embed/extract chip vectors."""
    from watermark_core.engine import block_dct, embed_y, extract_soft, group_soft

    rng = np.random.default_rng(7)
    # 320x320 image = 40x40 blocks; sized so every frame bit gets samples
    H = W = 320
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    Y = (
        128
        + 40 * np.sin(xx / 6.0) * np.cos(yy / 9.0)
        + 30 * np.sin((xx + yy) / 5.0)
        + 15 * np.cos(xx / 13.0)
        + rng.normal(0, 6, (H, W))
    )
    Y = np.clip(Y, 0, 255)

    p = Payload(owner="grid", website="https://grid.example", message="chip vector")
    frm = frame_mod.build_frame(p.serialize())
    wm = embed_y(Y, frm)

    blocks_c, h8, w8 = None, H // 8, W // 8
    from watermark_core.engine import blockify
    blocks, _, _ = blockify(wm, 0, 0)
    coeffs = block_dct(blocks)
    flat = coeffs.reshape(-1, 64)
    S = np.sqrt(np.sum(flat[:, list(spec.LOW_FLAT)] ** 2, axis=1))
    busy = np.sqrt(np.sum(flat[:, list(spec.BUSY_FLAT)] ** 2, axis=1))
    valid = (S >= spec.S_MIN) & (busy <= spec.T_BUSY_ENC)

    # per-block chip parities for channel 0 on the first 12 valid blocks
    chips = []
    count = 0
    for bi in range(len(S)):
        if not valid[bi]:
            continue
        for ch in range(spec.N_CHANNELS):
            idx = np.array(spec.EMBED_FLAT[ch])
            u, v = idx // 8, idx % 8
            c = coeffs[bi, u, v]
            nrm = c / S[bi]
            d = spec.DITHER_U[ch] * spec.DELTA
            r = (nrm - d) / spec.DELTA
            rd = np.round(r)
            parity = np.mod(rd, 2).astype(int)
            q = (bi // w8) * spec.Q_STRIDE + (bi % w8)
            bitpos = (spec.BITS_PER_BLOCK * q + ch) % frm.L
            expected = 1 if frm.bits[bitpos] < 0 else 0
            chips.append({
                "block": bi, "row": bi // w8, "col": bi % w8, "ch": ch,
                "coeffs": [float(x) for x in c],
                "S": float(S[bi]),
                "parity": [int(x) for x in parity],
                "expected_bits": [int(expected)] * len(parity),
                "bitpos": int(bitpos),
            })
        count += 1
        if count >= 12:
            break

    # sync scores for the aligned extraction (shift must be 0)
    ex = extract_soft(wm, 0, 0)
    A, cnt = group_soft(ex, frm.L)
    from watermark_core.engine import sync_scores, softframe_from, _normalize_score
    scores = sync_scores(A, cnt, frm.L)
    s_best = int(np.argmax(scores))
    soft = softframe_from(A, cnt, frm.L, s_best)
    norm = _normalize_score(float(scores[s_best]), soft[: spec.SYNC_BITS])
    hard = np.where(soft > 0, 0, 1)
    exp = np.where(np.array(frm.bits) > 0, 0, 1)

    # exact float arrays so the Kotlin side can re-run embed/extract bit-exact
    import base64

    def f64_b64(a: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(a, dtype="<f8").tobytes()).decode()

    return {
        "image": {"height": H, "width": W},
        "y_src_f64_le_b64": f64_b64(Y),
        "y_embedded_f64_le_b64": f64_b64(wm),
        "payload_hex": p.serialize().hex(),
        "b": frm.b, "nsym": frm.nsym, "nchunks": frm.nchunks, "L": frm.L,
        "n_blocks": int(len(S)),
        "h8": h8, "w8": w8,
        "valid_mask": [bool(x) for x in valid],
        "S": [float(x) for x in S],
        "busy": [float(x) for x in busy],
        "chips": chips,
        "sync": {
            "best_shift": s_best,
            "norm": float(norm),
            "sync_ber": float(np.mean(hard[: spec.SYNC_BITS] != exp[: spec.SYNC_BITS])),
            "payload_ber": float(np.mean(
                hard[spec.PREFIX_BITS:] != exp[spec.PREFIX_BITS:]
            )),
        },
        "soft_first_64": [float(x) for x in soft[:64]],
    }


def image_fixture() -> dict:
    """Encode a deterministic PNG the JVM decoder must recover."""
    rng = np.random.default_rng(11)
    H = W = 384
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    Y = (
        128
        + 45 * np.sin(xx / 7.0) * np.cos(yy / 11.0)
        + 35 * np.sin((xx + yy) / 6.0)
        + 20 * np.cos(xx / 15.0)
        + rng.normal(0, 5, (H, W))
    )
    Y = np.clip(Y, 0, 255)
    img = np.stack([Y, Y * 0.96 + 5, Y * 1.02 - 3], axis=-1)
    img = np.clip(img, 0, 255).astype(np.uint8)

    p = Payload(
        owner="Interop Fixture",
        website="https://example.com",
        email="fixture@example.com",
        message="generated by scripts/gen_fixtures.py",
        identifier="fixture-0001",
    )
    wm, frm = embed_array(img, p)

    import cv2
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "watermark.png")
    cv2.imwrite(path, wm)

    # sha256 of the uint8 luma plane the JVM decoder must reproduce exactly
    import hashlib

    back = cv2.imread(path, cv2.IMREAD_COLOR)
    y8 = cv2.cvtColor(back, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    return {
        "file": "watermark.png",
        "payload_hex": p.serialize().hex(),
        "b": frm.b, "nsym": frm.nsym, "nchunks": frm.nchunks, "L": frm.L,
        "source_fields": p.summary(),
        "y_sha256": hashlib.sha256(y8.tobytes()).hexdigest(),
    }


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    fixtures = {
        "spec.json": spec_json(),
        "prng.json": prng_json(),
        "payloads.json": payloads_json(),
        "rs.json": rs_json(),
        "frame.json": frame_json(),
        "engine.json": engine_json(),
        "image.json": image_fixture(),
    }
    for name, data in fixtures.items():
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        print(f"wrote {name}")
    print(f"fixtures in {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
