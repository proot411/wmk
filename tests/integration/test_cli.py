"""CLI tests: every subcommand, exit codes, and private-key hygiene."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys

import cv2
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CORE = os.path.join(REPO, "core")


def run(*args: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=CORE, PYTHONUNBUFFERED="1")
    return subprocess.run(
        [sys.executable, "-m", "watermark_core.cli", *args],
        capture_output=True, text=True, env=env,
        cwd=cwd or REPO, timeout=600,
    )


@pytest.fixture(scope="module")
def photo() -> str:
    paths = sorted(
        os.path.join(REPO, "examples", "photos", f)
        for f in os.listdir(os.path.join(REPO, "examples", "photos"))
        if f.endswith(".jpg")
    )
    if not paths:
        pytest.skip("no sample photos")
    return paths[0]


def test_keygen_creates_0600_private_key(tmp_path):
    r = run("keygen", "--out", str(tmp_path / "keys"))
    assert r.returncode == 0, r.stderr
    body = json.loads(r.stdout)
    assert len(body["public_key_hex"]) == 64
    priv = tmp_path / "keys" / "ed25519_private.pem"
    pub = tmp_path / "keys" / "ed25519_public.raw"
    assert priv.exists() and pub.exists()
    assert stat.S_IMODE(priv.stat().st_mode) == 0o600
    assert pub.read_bytes().hex() == body["public_key_hex"]
    # the private key must never be echoed to stdout
    assert "PRIVATE" not in r.stdout
    assert body["private_key_mode"] == "0o600"


def test_encode_requires_owner(photo, tmp_path):
    r = run("encode", "image", photo, "-o", str(tmp_path / "o.png"))
    assert r.returncode != 0
    assert "--owner" in r.stderr


def test_encode_decode_image_roundtrip(photo, tmp_path):
    out = tmp_path / "wm.png"
    r = run(
        "encode", "image", photo, "-o", str(out),
        "--owner", "cuties :3", "--website", "https://example.com",
        "--socials", "https://social.example/u", "--email", "a@b.c",
        "--message", "hi", "--id", "id-001",
    )
    assert r.returncode == 0, r.stderr
    body = json.loads(r.stdout)
    assert body["signed"] is False
    assert out.exists()

    r2 = run("decode", "image", str(out))
    assert r2.returncode == 0, r2.stderr
    d = json.loads(r2.stdout)
    assert d["found"] is True
    assert d["payload"]["owner"] == "cuties :3"
    assert d["payload"]["identifier"] == "id-001"
    assert d["payload"]["socials"] == ["https://social.example/u"]


def test_decode_exit_code_when_absent(photo):
    r = run("decode", "image", photo)
    assert r.returncode == 3, r.stdout + r.stderr


def test_signed_encode_and_verify(photo, tmp_path):
    keys = tmp_path / "keys"
    assert run("keygen", "--out", str(keys)).returncode == 0
    out = tmp_path / "signed.png"
    r = run(
        "encode", "image", photo, "-o", str(out),
        "--owner", "alice", "--id", "a1", "--key", str(keys),
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["signed"] is True

    pub = (keys / "ed25519_public.raw").read_bytes()
    r2 = run("decode", "image", str(out), "--pubkey", str(keys / "ed25519_public.raw"),
             "--verify")
    assert r2.returncode == 0, r2.stdout + r2.stderr
    d = json.loads(r2.stdout)
    assert d["signature"]["valid"] is True
    assert d["signature"]["pubkey_source"] == "provided"

    # standalone verify subcommand
    r3 = run("verify", "image", str(out),
             "--pubkey", str(keys / "ed25519_public.raw"))
    assert r3.returncode == 0, r3.stdout + r3.stderr
    assert json.loads(r3.stdout)["valid"] is True


def test_verify_fails_with_wrong_key(photo, tmp_path):
    keys = tmp_path / "keys"
    run("keygen", "--out", str(keys))
    other = tmp_path / "other"
    run("keygen", "--out", str(other))
    out = tmp_path / "signed.png"
    run("encode", "image", photo, "-o", str(out), "--owner", "alice",
        "--key", str(keys))
    r = run("decode", "image", str(out),
            "--pubkey", str(other / "ed25519_public.raw"), "--verify")
    assert r.returncode == 4, r.stdout + r.stderr


def test_decode_verify_flag_fails_on_unsigned(photo, tmp_path):
    out = tmp_path / "plain.png"
    run("encode", "image", photo, "-o", str(out), "--owner", "alice")
    r = run("decode", "image", str(out), "--verify")
    assert r.returncode == 4, r.stdout + r.stderr


def test_encode_rejects_bad_input(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image at all")
    r = run("encode", "image", str(bad), "-o", str(tmp_path / "o.png"),
            "--owner", "alice")
    assert r.returncode != 0
    assert "error:" in r.stderr


def test_probe_video_rejects_missing_file():
    r = run("probe", "video", "/nonexistent/clip.mp4")
    assert r.returncode != 0
    assert "error:" in r.stderr


def test_verify_payload_subcommand(tmp_path):
    """`wmark verify payload` on garbage must fail cleanly, not crash."""
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"not a payload")
    r = run("verify", "payload", str(bad))
    assert r.returncode != 0
    body = json.loads(r.stdout)
    assert body["valid"] is False
    assert body["has_signature"] is False


def test_decode_missing_file():
    r = run("decode", "image", "/nonexistent/nowhere.png")
    assert r.returncode != 0
    assert "error:" in r.stderr


def test_version_flag():
    r = run("--version")
    assert r.returncode == 0
    assert "0.1.0" in r.stdout
