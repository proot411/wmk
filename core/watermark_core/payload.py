"""Self-contained binary payload format (spec v1).

Wire layout (big-endian)::

    magic   "WMK1"            4 bytes
    version uint8             1 byte
    flags   uint8             1 byte
    tlv_len uint16            2 bytes   (byte length of the TLV section,
                                         including the trailing signature TLV)
    tlv...  {type:u8, len:u16, value}...
    crc32   uint32            4 bytes   (over every byte before it)

Rules
-----
* The signature TLV (``0x10``, 64 raw Ed25519 bytes) MUST be the final TLV.
* The Ed25519 signed region is ``version || flags || <TLVs without signature>``.
  A verifier rebuilds it from the raw bytes alone, so no out-of-band state is
  needed to check authenticity offline.
* A payload may be followed by frame padding (the RS payload region is larger
  than the payload).  The parser validates the declared region and ignores
  trailing padding bytes.
* No private key material is ever serialised here.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import Iterable, Optional

from . import spec

MAGIC: bytes = spec.MAGIC
VERSION: int = spec.SPEC_VERSION

TLV_OWNER: int = spec.TLV_OWNER
TLV_WEBSITE: int = spec.TLV_WEBSITE
TLV_SOCIALS: int = spec.TLV_SOCIALS
TLV_EMAIL: int = spec.TLV_EMAIL
TLV_MESSAGE: int = spec.TLV_MESSAGE
TLV_IDENTIFIER: int = spec.TLV_IDENTIFIER
TLV_KEY_ID: int = spec.TLV_KEY_ID
TLV_PUBKEY: int = spec.TLV_PUBKEY
TLV_SIGNATURE: int = spec.TLV_SIGNATURE
TLV_PADDING: int = spec.TLV_PADDING

# Largest payload that can ever be framed (spec.ALLOWED_B max minus parity).
MAX_PAYLOAD_BYTES = 400
MIN_PAYLOAD_BYTES = 16

_HEAD = struct.Struct(">4sBBH")
_CRC = struct.Struct(">I")
_TLV_HDR = struct.Struct(">BH")


class PayloadError(ValueError):
    """Malformed, truncated, over-long or inconsistent payload."""


def _pack_tlvs(tlvs: Iterable[tuple[int, bytes]]) -> bytes:
    out = bytearray()
    for t, v in tlvs:
        if len(v) > 0xFFFF:
            raise PayloadError("TLV value too long")
        out += _TLV_HDR.pack(t, len(v))
        out += v
    return bytes(out)


def _walk_tlvs(body: bytes) -> list[tuple[int, bytes]]:
    """Parse a TLV section.  The signature TLV, if present, must be last."""
    tlvs: list[tuple[int, bytes]] = []
    pos = 0
    n = len(body)
    while pos < n:
        if pos + 3 > n:
            raise PayloadError("truncated TLV header")
        t, ln = _TLV_HDR.unpack_from(body, pos)
        pos += 3
        if pos + ln > n:
            raise PayloadError("truncated TLV value")
        val = body[pos : pos + ln]
        pos += ln
        if t == TLV_SIGNATURE:
            if pos != n:
                raise PayloadError("signature TLV must be last")
        tlvs.append((t, val))
    return tlvs


def _decode_str(val: bytes, what: str) -> str:
    try:
        return val.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PayloadError(f"invalid utf-8 in {what} TLV") from exc


@dataclass
class Payload:
    """Decoded identity payload.  Holds no private material."""

    owner: str = ""
    website: str = ""
    socials: list[str] = field(default_factory=list)
    email: str = ""
    message: str = ""
    identifier: str = ""
    flags: int = 0
    version: int = VERSION
    signature: Optional[bytes] = None
    pubkey: Optional[bytes] = None
    raw: bytes = field(default=b"", repr=False)

    # ------------------------------------------------------------------ meta
    @property
    def has_signature(self) -> bool:
        return self.signature is not None and len(self.signature) == 64

    @property
    def key_id(self) -> Optional[str]:
        """8-hex-char identifier of the embedded public key (if any)."""
        if not self.pubkey:
            return None
        return key_id_for(self.pubkey)

    def fields(self) -> dict[str, object]:
        out: dict[str, object] = {}
        for key in ("owner", "website", "socials", "email", "message", "identifier"):
            val = getattr(self, key)
            if val:
                out[key] = val
        return out

    def summary(self) -> dict[str, object]:
        out: dict[str, object] = dict(self.fields())
        out["version"] = self.version
        out["has_signature"] = self.has_signature
        out["key_id"] = self.key_id
        return out

    # ------------------------------------------------------------- encoding
    def _tlvs(self, include_signature: bool = True) -> list[tuple[int, bytes]]:
        out: list[tuple[int, bytes]] = []
        for t, val in (
            (TLV_OWNER, self.owner),
            (TLV_WEBSITE, self.website),
            (TLV_EMAIL, self.email),
            (TLV_MESSAGE, self.message),
            (TLV_IDENTIFIER, self.identifier),
        ):
            if val:
                out.append((t, val.encode("utf-8")))
        for s in self.socials:
            out.append((TLV_SOCIALS, s.encode("utf-8")))
        if self.pubkey:
            if len(self.pubkey) != 32:
                raise PayloadError("public key must be 32 bytes")
            out.append((TLV_PUBKEY, self.pubkey))
        if include_signature and self.has_signature:
            out.append((TLV_SIGNATURE, self.signature))  # type: ignore[arg-type]
        return out

    @staticmethod
    def _pack_tlvs(tlvs: Iterable[tuple[int, bytes]]) -> bytes:
        return _pack_tlvs(tlvs)

    def signed_region(self) -> bytes:
        """Bytes covered by the Ed25519 signature (signature TLV excluded)."""
        return bytes([self.version & 0xFF, self.flags & 0xFF]) + _pack_tlvs(
            self._tlvs(include_signature=False)
        )

    def serialize(self) -> bytes:
        body = _pack_tlvs(self._tlvs(include_signature=True))
        if len(body) + _HEAD.size + _CRC.size > MAX_PAYLOAD_BYTES:
            raise PayloadError(
                f"payload too large: {len(body) + 12} > {MAX_PAYLOAD_BYTES} bytes"
            )
        head = _HEAD.pack(MAGIC, self.version & 0xFF, self.flags & 0xFF, len(body))
        out = head + body
        out += _CRC.pack(zlib.crc32(out) & 0xFFFFFFFF)
        self.raw = out
        return out

    # ------------------------------------------------------------- decoding
    @staticmethod
    def parse(raw: bytes) -> "Payload":
        if raw is None or len(raw) < _HEAD.size + _CRC.size:
            raise PayloadError("payload too short")
        raw = bytes(raw)
        magic, version, flags, tlv_len = _HEAD.unpack_from(raw, 0)
        if magic != MAGIC:
            raise PayloadError("bad magic")
        if version != VERSION:
            raise PayloadError(f"unsupported version {version}")
        if tlv_len > MAX_PAYLOAD_BYTES:
            raise PayloadError("tlv section exceeds limit")
        total = _HEAD.size + tlv_len + _CRC.size
        if len(raw) < total:
            raise PayloadError("length mismatch")
        body = raw[_HEAD.size : _HEAD.size + tlv_len]
        crc_stored = _CRC.unpack_from(raw, _HEAD.size + tlv_len)[0]
        crc_calc = zlib.crc32(raw[: _HEAD.size + tlv_len]) & 0xFFFFFFFF
        if crc_stored != crc_calc:
            raise PayloadError("crc mismatch")

        tlvs = _walk_tlvs(body)

        owner = website = email = message = identifier = ""
        socials: list[str] = []
        signature: Optional[bytes] = None
        pubkey: Optional[bytes] = None
        seen: set[int] = set()
        for t, val in tlvs:
            if t == TLV_SOCIALS:
                socials.append(_decode_str(val, "socials"))
                continue
            if t == TLV_SIGNATURE:
                if len(val) != 64:
                    raise PayloadError("bad signature length")
                signature = val
                continue
            if t == TLV_PUBKEY:
                if len(val) != 32:
                    raise PayloadError("bad public key length")
                pubkey = val
                continue
            if t in seen:
                continue  # first occurrence wins for scalar fields
            seen.add(t)
            if t == TLV_OWNER:
                owner = _decode_str(val, "owner")
            elif t == TLV_WEBSITE:
                website = _decode_str(val, "website")
            elif t == TLV_EMAIL:
                email = _decode_str(val, "email")
            elif t == TLV_MESSAGE:
                message = _decode_str(val, "message")
            elif t == TLV_IDENTIFIER:
                identifier = _decode_str(val, "identifier")
            # unknown TLV types are skipped on purpose (forward compatibility)

        return Payload(
            owner=owner,
            website=website,
            socials=socials,
            email=email,
            message=message,
            identifier=identifier,
            flags=flags,
            version=version,
            signature=signature,
            pubkey=pubkey,
            raw=raw[:total],  # canonical: padding trimmed
        )


def key_id_for(public_raw: bytes) -> str:
    """Stable 8-hex-char short id for a raw Ed25519 public key."""
    import hashlib

    return hashlib.sha256(bytes(public_raw)).hexdigest()[:8]


def signed_region(raw: bytes) -> tuple[bytes, Optional[bytes]]:
    """Rebuild ``(signed_region, signature)`` from raw payload bytes.

    Deliberately does **not** check the CRC: a tampered payload must still be
    reported as "signature present but invalid" rather than as an unparseable
    blob.
    """
    if raw is None or len(raw) < _HEAD.size + _CRC.size:
        raise PayloadError("payload too short")
    raw = bytes(raw)
    magic, version, flags, tlv_len = _HEAD.unpack_from(raw, 0)
    if magic != MAGIC:
        raise PayloadError("bad magic")
    if tlv_len > MAX_PAYLOAD_BYTES:
        raise PayloadError("tlv section exceeds limit")
    if len(raw) < _HEAD.size + tlv_len + _CRC.size:
        raise PayloadError("length mismatch")
    tlvs = _walk_tlvs(raw[_HEAD.size : _HEAD.size + tlv_len])
    sig = next((v for t, v in tlvs if t == TLV_SIGNATURE), None)
    region = bytes([version, flags]) + _pack_tlvs(
        (t, v) for t, v in tlvs if t != TLV_SIGNATURE
    )
    return region, sig


def serialize(p: Payload) -> bytes:
    return p.serialize()


def validate_for_embedding(p: Payload) -> int:
    """Validate ``p`` and return its encoded length in bytes."""
    if not p.owner:
        raise PayloadError("owner is required")
    raw = p.serialize()
    if len(raw) < MIN_PAYLOAD_BYTES:
        raise PayloadError("payload too small")
    if len(raw) > MAX_PAYLOAD_BYTES:
        raise PayloadError("payload too large")
    Payload.parse(raw)  # round-trip check
    return len(raw)
