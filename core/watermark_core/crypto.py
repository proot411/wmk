"""Digital signatures over the payload (Ed25519).

Design rules
------------
* The **private** key never enters a watermark, a file written by the encoder,
  or any API response.  Only raw public keys (32 bytes) are handled here.
* Verification is fully offline: the payload carries its own public key, so a
  verifier needs no database or network lookup.  Callers that already pin a
  trusted key can pass ``provided_pubkey``; the result reports whether the
  embedded key matches the pinned one (``key_id_match``).
* A tampered payload is reported as "signature present but invalid", never as
  an unparseable blob, so callers can distinguish *extraction* failures from
  *verification* failures.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .payload import Payload, PayloadError, key_id_for, signed_region

__all__ = [
    "KeyPair",
    "VerifyResult",
    "generate_keypair",
    "load_keypair",
    "save_keypair",
    "key_id_for",
    "sign_payload",
    "sign_bytes",
    "verify_bytes",
    "verify_payload_bytes",
    "verify",
]


class CryptoError(ValueError):
    pass


@dataclass(frozen=True)
class KeyPair:
    """In-memory Ed25519 key pair.

    ``private_pem`` is PKCS#8 PEM and must stay out of watermarks and out of
    any decoder response.  ``public_raw`` is the 32-byte raw public key.
    """

    private_pem: bytes
    public_raw: bytes

    @property
    def key_id(self) -> str:
        return key_id_for(self.public_raw)

    @property
    def private_key(self) -> Ed25519PrivateKey:
        key = serialization.load_pem_private_key(self.private_pem, password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise CryptoError("not an Ed25519 private key")
        return key

    @property
    def public_key(self) -> Ed25519PublicKey:
        return Ed25519PublicKey.from_public_bytes(self.public_raw)


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of offline signature verification.

    ``signature_valid`` is ``None`` when no signature is present at all, so
    callers can tell "unsigned" apart from "signed but bad".
    """

    valid: bool
    error: Optional[str] = None
    has_signature: bool = False
    signature_valid: Optional[bool] = None
    pubkey_source: Optional[str] = None  # "payload" | "provided" | None
    key_id_match: Optional[bool] = None  # embedded key vs provided key
    public_key: Optional[bytes] = None

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "error": self.error,
            "has_signature": self.has_signature,
            "signature_valid": self.signature_valid,
            "pubkey_source": self.pubkey_source,
            "key_id_match": self.key_id_match,
            "public_key_hex": self.public_key.hex() if self.public_key else None,
        }


# --------------------------------------------------------------------- keys
def generate_keypair() -> KeyPair:
    priv = Ed25519PrivateKey.generate()
    private_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return KeyPair(private_pem=private_pem, public_raw=public_raw)


def save_keypair(kp: KeyPair, directory: str = ".") -> tuple[str, str]:
    """Write ``ed25519_private.pem`` (0600) and ``ed25519_public.raw``.

    Returns ``(private_path, public_path)``.  The private file is created with
    owner-only permissions.
    """
    os.makedirs(directory, exist_ok=True)
    priv_path = os.path.join(directory, "ed25519_private.pem")
    pub_path = os.path.join(directory, "ed25519_public.raw")

    fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(kp.private_pem)
    os.chmod(priv_path, 0o600)

    with open(pub_path, "wb") as f:
        f.write(kp.public_raw)
    os.chmod(pub_path, 0o644)
    return priv_path, pub_path


def load_keypair(directory: str = ".") -> KeyPair:
    priv_path = os.path.join(directory, "ed25519_private.pem")
    pub_path = os.path.join(directory, "ed25519_public.raw")
    try:
        with open(priv_path, "rb") as f:
            private_pem = f.read()
        with open(pub_path, "rb") as f:
            public_raw = f.read()
    except OSError as exc:
        raise CryptoError(f"could not load keypair from {directory}: {exc}") from exc
    if len(public_raw) != 32:
        raise CryptoError("public key file must contain 32 raw bytes")
    kp = KeyPair(private_pem=private_pem, public_raw=public_raw)
    # self-check: the PEM must match the stored public key
    if kp.public_key.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ) != public_raw:
        raise CryptoError("private/public key mismatch")
    return kp


def _as_private_key(key: Ed25519PrivateKey | bytes | str) -> Ed25519PrivateKey:
    if isinstance(key, Ed25519PrivateKey):
        return key
    data = key.encode() if isinstance(key, str) else bytes(key)
    loaded = serialization.load_pem_private_key(data, password=None)
    if not isinstance(loaded, Ed25519PrivateKey):
        raise CryptoError("expected an Ed25519 private key")
    return loaded


# ----------------------------------------------------------------- sign/verify
def sign_payload(p: Payload, private_key: Ed25519PrivateKey | bytes | str) -> Payload:
    """Return a copy of ``p`` carrying an Ed25519 signature and its public key.

    The input payload is never mutated (callers may hold it in a cache).
    """
    priv = _as_private_key(private_key)
    public_raw = priv.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    out = Payload(
        owner=p.owner,
        website=p.website,
        socials=list(p.socials),
        email=p.email,
        message=p.message,
        identifier=p.identifier,
        flags=p.flags,
        version=p.version,
        pubkey=public_raw,
    )
    out.signature = priv.sign(out.signed_region())
    return out


def sign_bytes(data: bytes, private_key: Ed25519PrivateKey | bytes | str) -> bytes:
    return _as_private_key(private_key).sign(data)


def verify_bytes(data: bytes, signature: bytes, public_key: bytes) -> bool:
    if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != 32:
        return False
    if not isinstance(signature, (bytes, bytearray)) or len(signature) != 64:
        return False
    try:
        Ed25519PublicKey.from_public_bytes(bytes(public_key)).verify(
            bytes(signature), bytes(data)
        )
        return True
    except (InvalidSignature, ValueError):
        return False


def verify_payload_bytes(
    raw: bytes, provided_pubkey: bytes | None = None
) -> VerifyResult:
    """Verify the signature carried by raw payload bytes.

    Never raises: malformed input yields ``valid=False`` with an error string.
    """
    try:
        region, sig = signed_region(raw)
    except PayloadError as exc:
        return VerifyResult(valid=False, error=str(exc), has_signature=False)
    except Exception as exc:  # noqa: BLE001 - defensive: no crash on garbage
        return VerifyResult(valid=False, error=f"malformed payload: {exc}")

    if sig is None:
        return VerifyResult(
            valid=False, error="signature not present", has_signature=False
        )
    if len(sig) != 64:
        return VerifyResult(
            valid=False, error="bad signature length", has_signature=True,
            signature_valid=False,
        )

    try:
        embedded = Payload.parse(raw).pubkey
    except Exception:  # noqa: BLE001 - CRC may be broken by tampering
        embedded = None

    if provided_pubkey is not None:
        key = bytes(provided_pubkey)
        source = "provided"
        key_id_match = (
            key_id_for(key) == key_id_for(embedded) if embedded else None
        )
    elif embedded:
        key = embedded
        source = "payload"
        key_id_match = None
    else:
        return VerifyResult(
            valid=False,
            error="no public key available to verify signature",
            has_signature=True,
            signature_valid=False,
            pubkey_source=None,
            key_id_match=None,
        )

    ok = verify_bytes(region, sig, key)
    if not ok:
        return VerifyResult(
            valid=False,
            error="signature mismatch (payload altered or wrong key)",
            has_signature=True,
            signature_valid=False,
            pubkey_source=source,
            key_id_match=key_id_match,
            public_key=key,
        )
    return VerifyResult(
        valid=True,
        error=None,
        has_signature=True,
        signature_valid=True,
        pubkey_source=source,
        key_id_match=key_id_match,
        public_key=key,
    )


def verify(
    raw: bytes,
    payload: Optional[Payload] = None,
    provided_pubkey: bytes | None = None,
) -> VerifyResult:
    """Full offline check: parse the payload, then verify its signature.

    Distinguishes *extraction* (parse) failures from *verification* failures:
    a payload that parses but carries no signature reports
    ``has_signature=False``.
    """
    try:
        p = payload if payload is not None else Payload.parse(raw)
    except PayloadError as exc:
        return VerifyResult(valid=False, error=f"unparseable payload: {exc}")
    if not p.has_signature:
        return VerifyResult(
            valid=False, error="signature not present", has_signature=False
        )
    # verify_payload_bytes re-derives the signed region from ``raw`` itself, so
    # a payload whose fields were altered after signing already fails here.
    return verify_payload_bytes(raw, provided_pubkey)
