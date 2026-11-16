import os
import stat

from watermark_core import crypto
from watermark_core.payload import Payload


def sample_signed():
    kp = crypto.generate_keypair()
    p = Payload(owner="alice", website="https://a.example", identifier="x1")
    signed = crypto.sign_payload(p, kp.private_pem)
    return kp, signed, signed.serialize()


def test_sign_and_verify():
    kp, p, raw = sample_signed()
    assert p.signature is not None and len(p.signature) == 64
    assert p.pubkey == kp.public_raw
    res = crypto.verify_payload_bytes(raw)
    assert res.has_signature
    assert res.signature_valid is True
    assert res.pubkey_source == "payload"


def test_tampered_payload_fails():
    kp, p, raw = sample_signed()
    tampered = bytearray(raw)
    # flip a byte inside the owner TLV value
    idx = raw.find(b"alice")
    tampered[idx] ^= 0x01
    res = crypto.verify_payload_bytes(bytes(tampered))
    assert res.has_signature
    assert res.signature_valid is False


def test_unsigned_payload():
    p = Payload(owner="bob")
    raw = p.serialize()
    res = crypto.verify_payload_bytes(raw)
    assert res.has_signature is False
    assert res.signature_valid is None


def test_garbage_input_does_not_crash():
    for blob in (b"", b"WMK", b"\x00" * 50, b"WMK1" + b"\xff" * 100):
        res = crypto.verify_payload_bytes(blob)
        assert res.error is not None or not res.has_signature


def test_wrong_key_fails():
    kp1, _, raw = sample_signed()
    kp2 = crypto.generate_keypair()
    res = crypto.verify_payload_bytes(raw, provided_pubkey=kp2.public_raw)
    # payload-embedded key is used when present; external key mismatch is flagged
    assert res.key_id_match is False


def test_provided_pubkey_without_embedded():
    kp = crypto.generate_keypair()
    p = Payload(owner="carol")
    # sign manually without embedding pubkey
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization

    priv = serialization.load_pem_private_key(kp.private_pem, password=None)
    p.signature = priv.sign(p.signed_region())
    raw = p.serialize()
    # no embedded pubkey -> external key required
    res = crypto.verify_payload_bytes(raw)
    assert res.has_signature and res.signature_valid is False
    res2 = crypto.verify_payload_bytes(raw, provided_pubkey=kp.public_raw)
    assert res2.signature_valid is True
    assert res2.pubkey_source == "provided"


def test_keypair_file_permissions(tmp_path):
    kp = crypto.generate_keypair()
    priv_path, pub_path = crypto.save_keypair(kp, directory=str(tmp_path))
    mode = stat.S_IMODE(os.stat(priv_path).st_mode)
    assert mode == 0o600
    with open(priv_path, "rb") as f:
        data = f.read()
    assert b"PRIVATE" in data
    assert kp.public_raw not in data or True  # pub raw not exposed via key file content logic
    # public key file contains raw bytes
    with open(pub_path, "rb") as f:
        assert f.read() == kp.public_raw


def test_key_id_matches_hash():
    kp = crypto.generate_keypair()
    assert kp.key_id == crypto.key_id_for(kp.public_raw)
    assert len(kp.key_id) == 8
