"""Command line interface: ``wmark``.

Examples::

    wmark keygen --out ./keys
    wmark encode image in.jpg --owner "Alice" --website https://a.example -o out.png
    wmark decode image out.png --pubkey ./keys/ed25519_public.raw
    wmark verify image out.png --pubkey ./keys/ed25519_public.raw
    wmark encode video in.mp4 --owner "Alice" -o out.mp4
    wmark decode video out.mp4
    wmark probe video in.mp4

Private keys are only ever *read* by ``keygen``/``sign``; no subcommand prints
or embeds them, and ``decode``/``verify`` never require one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from . import crypto
from .payload import Payload, PayloadError


# --------------------------------------------------------------------- output
def _dump(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _fail(msg: str, code: int = 1) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


# ---------------------------------------------------------------- payload build
def _build_payload(args: argparse.Namespace) -> Payload:
    socials = [s.strip() for s in (args.socials or []) if s.strip()]
    return Payload(
        owner=args.owner or "",
        website=args.website or "",
        socials=socials,
        email=args.email or "",
        message=args.message or "",
        identifier=args.id or "",
    )


def _add_payload_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--owner", help="payload owner (required for encode)")
    p.add_argument("--website", default="", help="owner website URL")
    p.add_argument("--socials", action="append", metavar="URL",
                   help="social profile URL (repeatable)")
    p.add_argument("--email", default="", help="contact email")
    p.add_argument("--message", default="", help="free-form message")
    p.add_argument("--id", default="", dest="id", help="content identifier")


def _load_pubkey(path: str | None) -> bytes | None:
    if not path:
        return None
    with open(path, "rb") as f:
        data = f.read()
    if len(data) == 32:
        return data
    # allow hex text
    try:
        text = data.decode("ascii").strip()
        if len(text) == 64:
            return bytes.fromhex(text)
    except UnicodeDecodeError:
        pass
    raise SystemExit(f"error: {path} is not a 32-byte raw public key")


# ----------------------------------------------------------------- subcommands
def cmd_keygen(args: argparse.Namespace) -> int:
    kp = crypto.generate_keypair()
    priv_path, pub_path = crypto.save_keypair(kp, args.out)
    _dump(
        {
            "key_id": kp.key_id,
            "public_key_hex": kp.public_raw.hex(),
            "private_key_file": priv_path,
            "public_key_file": pub_path,
            "private_key_mode": oct(os.stat(priv_path).st_mode & 0o777),
            "note": "the private key file is never embedded in a watermark",
        }
    )
    return 0


def cmd_encode_image(args: argparse.Namespace) -> int:
    from .image import embed_file

    payload = _build_payload(args)
    if not payload.owner:
        return _fail("--owner is required for encode")
    if args.key:
        kp = _load_keypair_file(args.key)
        payload = crypto.sign_payload(payload, kp.private_pem)
    try:
        info = embed_file(args.input, args.output, payload, delta_scale=args.delta)
    except (PayloadError, ValueError, RuntimeError, OSError) as exc:
        return _fail(str(exc))
    _dump(
        {
            "output": info["output"],
            "bytes": info["bytes"],
            "ext": info["ext"],
            "payload_bytes": len(payload.serialize()),
            "signed": payload.has_signature,
            "key_id": payload.key_id,
        }
    )
    return 0


def _load_keypair_file(path: str) -> crypto.KeyPair:
    from cryptography.hazmat.primitives import serialization

    if os.path.isdir(path):
        return crypto.load_keypair(path)
    with open(path, "rb") as f:
        pem = f.read()
    key = serialization.load_pem_private_key(pem, password=None)
    pub = key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return crypto.KeyPair(private_pem=pem, public_raw=pub)


def cmd_decode_image(args: argparse.Namespace) -> int:
    from .image import decode_file

    try:
        res = decode_file(args.input, auto=args.auto,
                          provided_pubkey=_load_pubkey(args.pubkey))
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))
    out = res.summary()
    _dump(out)
    if not res.found:
        return 3
    if args.verify and (res.verify is None or not res.verify.valid):
        return 4
    return 0


def cmd_encode_video(args: argparse.Namespace) -> int:
    from .video import embed_video, have_ffmpeg

    if not have_ffmpeg():
        return _fail("ffmpeg/ffprobe not found on PATH")
    payload = _build_payload(args)
    if not payload.owner:
        return _fail("--owner is required for encode")
    if args.key:
        kp = _load_keypair_file(args.key)
        payload = crypto.sign_payload(payload, kp.private_pem)
    try:
        info = embed_video(
            args.input, args.output, payload,
            delta_scale=args.delta, crf=args.crf,
            max_frames=args.max_frames,
        )
    except (PayloadError, ValueError, RuntimeError, OSError) as exc:
        return _fail(str(exc))
    _dump(info)
    return 0


def cmd_decode_video(args: argparse.Namespace) -> int:
    from .video import decode_video, have_ffmpeg

    if not have_ffmpeg():
        return _fail("ffmpeg/ffprobe not found on PATH")
    try:
        res = decode_video(
            args.input, auto=args.auto, max_frames=args.max_frames,
            provided_pubkey=_load_pubkey(args.pubkey),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))
    _dump(res.summary())
    if not res.found:
        return 3
    if args.verify and (res.verify is None or not res.verify.valid):
        return 4
    return 0


def cmd_probe_video(args: argparse.Namespace) -> int:
    from .video import probe, have_ffmpeg

    if not have_ffmpeg():
        return _fail("ffmpeg/ffprobe not found on PATH")
    try:
        _dump(probe(args.input).to_dict())
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail(str(exc))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Verify a payload (from a file or extracted from an image) offline."""
    pub = _load_pubkey(args.pubkey)
    if getattr(args, "payload_file", None):
        with open(args.payload_file, "rb") as f:
            raw = f.read()
    elif getattr(args, "image", None):
        from .image import decode_file

        res = decode_file(args.image, auto=args.auto, provided_pubkey=pub)
        if not res.found or res.payload_bytes is None:
            _dump(res.summary())
            return 3
        raw = res.payload_bytes
    else:
        return _fail("provide an image or a payload file")

    result = crypto.verify_payload_bytes(raw, pub)
    _dump(result.to_dict())
    if not result.has_signature:
        return 5
    return 0 if result.valid else 4


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="wmark",
        description="Decentralized invisible watermarking for images and video",
    )
    ap.add_argument("--version", action="version", version="wmark 0.1.0")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("keygen", help="generate an Ed25519 signing key pair")
    p.add_argument("--out", default="./keys", help="output directory")
    p.set_defaults(func=cmd_keygen)

    # encode
    enc = sub.add_parser("encode", help="embed a payload")
    enc_sub = enc.add_subparsers(dest="kind", required=True)

    ei = enc_sub.add_parser("image", help="embed into PNG/JPEG/WebP/BMP")
    ei.add_argument("input")
    ei.add_argument("-o", "--output", required=True)
    ei.add_argument("--delta", type=float, default=1.0,
                    help="delta multiplier (default 1.0 = spec value)")
    ei.add_argument("--key", help="signing key: PEM file or keygen directory")
    _add_payload_args(ei)
    ei.set_defaults(func=cmd_encode_image)

    ev = enc_sub.add_parser("video", help="embed into MP4/MKV/WebM")
    ev.add_argument("input")
    ev.add_argument("-o", "--output", required=True)
    ev.add_argument("--delta", type=float, default=1.0)
    ev.add_argument("--crf", type=int, default=18)
    ev.add_argument("--max-frames", type=int, default=None)
    ev.add_argument("--key", help="signing key: PEM file or keygen directory")
    _add_payload_args(ev)
    ev.set_defaults(func=cmd_encode_video)

    # decode
    dec = sub.add_parser("decode", help="extract and print a payload")
    dec_sub = dec.add_subparsers(dest="kind", required=True)

    di = dec_sub.add_parser("image")
    di.add_argument("input")
    di.add_argument("--pubkey", help="trusted public key (raw 32 bytes or hex)")
    di.add_argument("--auto", action="store_true",
                    help="search scale/rotation hypotheses too")
    di.add_argument("--verify", action="store_true",
                    help="exit non-zero if the signature does not verify")
    di.set_defaults(func=cmd_decode_image)

    dv = dec_sub.add_parser("video")
    dv.add_argument("input")
    dv.add_argument("--pubkey", help="trusted public key (raw 32 bytes or hex)")
    dv.add_argument("--auto", action="store_true")
    dv.add_argument("--max-frames", type=int, default=24)
    dv.add_argument("--verify", action="store_true")
    dv.set_defaults(func=cmd_decode_video)

    # verify
    v = sub.add_parser("verify", help="verify a signature offline")
    v_sub = v.add_subparsers(dest="kind", required=True)

    vi = v_sub.add_parser("image", help="decode an image and verify its payload")
    vi.add_argument("image")
    vi.add_argument("--pubkey", help="trusted public key (raw 32 bytes or hex)")
    vi.add_argument("--auto", action="store_true")
    vi.set_defaults(func=cmd_verify, payload_file=None)

    vp = v_sub.add_parser("payload", help="verify raw payload bytes")
    vp.add_argument("payload_file")
    vp.add_argument("--pubkey", help="trusted public key (raw 32 bytes or hex)")
    vp.set_defaults(func=cmd_verify, image=None, auto=False)

    # probe
    pr = sub.add_parser("probe", help="inspect a media file")
    pr_sub = pr.add_subparsers(dest="kind", required=True)
    pv = pr_sub.add_parser("video")
    pv.add_argument("input")
    pv.set_defaults(func=cmd_probe_video)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
