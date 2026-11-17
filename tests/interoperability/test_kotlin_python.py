"""Cross-language interop: JVM encoder/signer -> Python decoder/verifier.

The artifact under test is produced by `CrossLanguageExportTest` (Gradle),
which embeds a signed payload with the Kotlin engine and writes it to
`tests/fixtures/interop/out/`.  Python must then:

  1. extract the exact payload bytes the JVM embedded,
  2. verify the Ed25519 signature offline (both against the pinned key
     carried in the sidecar and against the key embedded in the payload),
  3. find no private-key material anywhere in the file.

Together with `ImageInteropTest` (Python PNG -> JVM decode) this closes the
matrix in both directions.  Run `scripts/interop.sh` to regenerate the
artifact and execute both suites.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from watermark_core import crypto
from watermark_core.image import decode_bytes
from watermark_core.payload import Payload

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "tests", "fixtures", "interop", "out")
PNG_PATH = os.path.join(OUT_DIR, "kotlin_embedded.png")
JSON_PATH = os.path.join(OUT_DIR, "kotlin_embedded.json")


@pytest.fixture(scope="module")
def artifact():
    if not (os.path.isfile(PNG_PATH) and os.path.isfile(JSON_PATH)):
        pytest.skip(
            "kotlin export missing - run scripts/interop.sh "
            "(gradle :wm-algorithm:test writes tests/fixtures/interop/out/)"
        )
    with open(JSON_PATH, encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(PNG_PATH, "rb") as fh:
        png = fh.read()
    return meta, png


def test_sidecar_and_png_agree(artifact):
    meta, png = artifact
    assert hashlib.sha256(png).hexdigest() == meta["png_sha256"]
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_python_extracts_the_exact_jvm_payload(artifact):
    meta, png = artifact
    res = decode_bytes(png)
    assert res.found, f"python decode failed: {res.error} (conf={res.confidence})"
    assert res.payload_bytes == bytes.fromhex(meta["payload_hex"])

    p = res.payload
    assert p is not None
    assert p.owner == meta["owner"]
    assert p.website == meta["website"]
    assert p.email == meta["email"]
    assert p.message == meta["message"]
    assert p.identifier == meta["identifier"]
    assert p.socials == meta["socials"]


def test_python_verifies_the_jvm_signature_offline(artifact):
    meta, png = artifact
    res = decode_bytes(png)
    raw = res.payload_bytes
    assert raw is not None

    pubkey = bytes.fromhex(meta["pubkey_hex"])
    assert len(pubkey) == 32

    # pinned key: the sidecar acts as the owner's published key
    pinned = crypto.verify_payload_bytes(raw, provided_pubkey=pubkey)
    assert pinned.valid, pinned.error
    assert pinned.has_signature and pinned.signature_valid is True
    assert pinned.pubkey_source == "provided"
    assert pinned.key_id_match is True
    assert crypto.key_id_for(pubkey) == meta["key_id"]

    # embedded key: fully offline, no sidecar needed beyond the payload
    embedded = crypto.verify_payload_bytes(raw)
    assert embedded.valid, embedded.error
    assert embedded.pubkey_source == "payload"

    # tampering must be reported as "signed but invalid", not a crash.
    # Flip a bit inside the owner TLV *value* (offset 8 = first TLV header:
    # type@8, len@9..10, value@11+), keeping the structure parseable so the
    # failure surfaces as a signature failure rather than a parse failure.
    broken = bytearray(raw)
    tlv_len = (raw[6] << 8) | raw[7]
    pos = 8
    owner_off = None
    while pos < 8 + tlv_len:
        t = raw[pos]
        ln = (raw[pos + 1] << 8) | raw[pos + 2]
        if t == 0x01:  # TLV_OWNER
            owner_off = pos + 3
            break
        pos += 3 + ln
    assert owner_off is not None, "owner TLV not found"
    broken[owner_off] ^= 0x01
    bad = crypto.verify_payload_bytes(bytes(broken), provided_pubkey=pubkey)
    assert not bad.valid
    assert bad.has_signature and bad.signature_valid is False


def test_no_private_key_material_in_the_artifact(artifact):
    meta, png = artifact
    assert b"PRIVATE KEY" not in png
    assert b"PRIVATE KEY" not in json.dumps(meta).encode()
    # the payload itself only ever carries the 32-byte public key
    raw = bytes.fromhex(meta["payload_hex"])
    parsed = Payload.parse(raw)
    assert parsed.pubkey == bytes.fromhex(meta["pubkey_hex"])
    assert len(parsed.signature) == 64
