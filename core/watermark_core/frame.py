"""Frame construction: sync + header + RS-protected payload -> bit frame."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import ecc, spec


class FrameError(ValueError):
    pass


def _bits_from_u16(v: int) -> list[int]:
    return [(v >> i) & 1 for i in range(15, -1, -1)]


def _bits_from_u8(v: int) -> list[int]:
    return [(v >> i) & 1 for i in range(7, -1, -1)]


def _u16_from_bits(bits: list[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | b
    return v


def _u8_from_bits(bits: list[int]) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | b
    return v


def choose_ec_params(data_len: int) -> tuple[int, int, int]:
    """Pick (nsym, nchunks, b) for a payload of ``data_len`` bytes.

    Prefers the strongest parity (nsym=64) that still fits, then the smallest
    allowed payload region (which maximises the repetition factor M).
    """
    for nsym in sorted(spec.ALLOWED_NSYM, reverse=True):
        max_data_per_cw = spec.RS_CODEWORD_MAX - nsym
        min_chunks = max(1, math.ceil(data_len / max_data_per_cw))
        for nchunks in range(min_chunks, min_chunks + 3):
            b = spec.choose_b(data_len, nsym, nchunks)
            if b is not None:
                # verify codeword sizes fit
                total = data_len + nsym * nchunks
                sizes = spec.split_chunks(total - nsym * nchunks, nchunks)
                if all(s + nsym <= spec.RS_CODEWORD_MAX for s in sizes):
                    return nsym, nchunks, b
    raise FrameError(f"payload of {data_len} bytes too large to encode")


@dataclass
class Frame:
    bits: np.ndarray  # float32, +-1, length L
    b: int
    nsym: int
    nchunks: int
    L: int
    data_len: int

    @property
    def payload_region_bytes(self) -> int:
        return self.b


def build_frame(payload: bytes) -> Frame:
    nsym, nchunks, b = choose_ec_params(len(payload))
    data_total = b - nsym * nchunks
    if data_total < len(payload):
        raise FrameError("payload region too small")
    # pad the *data* (not the codewords) so encoder/decoder chunk splits match
    if data_total > len(payload):
        pad = bytes(SplitMixPad(data_total - len(payload)))
        payload_data = payload + pad
    else:
        payload_data = payload
    codewords = ecc.encode(payload_data, nsym, nchunks)
    if len(codewords) != b:
        raise FrameError(f"codeword length {len(codewords)} != payload region {b}")

    L = spec.frame_length(b)
    if L % spec.BITS_PER_BLOCK != 0:
        raise FrameError("frame length not divisible by bits-per-block")

    # Convention: frame value +1 <-> logical bit 0, -1 <-> logical bit 1
    bits = np.empty(L, dtype=np.float32)
    # sync
    bits[: spec.SYNC_BITS] = spec.SYNC_BITS_ARR
    # header: 32 unique bits x HEADER_REPEAT, repetition code
    unique = _bits_from_u16(b) + _bits_from_u8(nsym) + _bits_from_u8(nchunks)
    header = np.repeat(1.0 - 2.0 * np.array(unique, dtype=np.float32), spec.HEADER_REPEAT)
    bits[spec.SYNC_BITS : spec.PREFIX_BITS] = header
    # payload region: bytes -> MSB-first bits -> +-1
    pay = np.frombuffer(codewords, dtype=np.uint8)
    pb = np.unpackbits(pay)  # MSB first
    bits[spec.PREFIX_BITS :] = 1.0 - 2.0 * pb.astype(np.float32)
    return Frame(bits=bits, b=b, nsym=nsym, nchunks=nchunks, L=L, data_len=len(payload))


class SplitMixPad:
    """Deterministic padding bytes from the spec PRNG."""

    def __init__(self, n: int) -> None:
        self.rng = spec.SplitMix64(spec._SEED ^ 0x504144)
        self.n = n

    def __iter__(self):
        produced = 0
        while produced < self.n:
            v = self.rng.next_u64()
            for i in range(7, -1, -1):
                yield (v >> (8 * i)) & 0xFF
                produced += 1
                if produced == self.n:
                    return


@dataclass
class HeaderInfo:
    b: int
    nsym: int
    nchunks: int


def parse_header(soft_prefix: np.ndarray) -> HeaderInfo | None:
    """Decode the repeated header from soft frame values.

    ``soft_prefix`` holds soft values for frame positions 0..PREFIX_BITS-1
    (sync + header).  Returns None if repetition voting is inconsistent.
    """
    start = spec.SYNC_BITS
    rep = spec.HEADER_REPEAT
    unique_bits: list[int] = []
    votes: list[float] = []
    for t in range(spec.HEADER_UNIQUE_BITS):
        seg = soft_prefix[start + rep * t : start + rep * t + rep]
        if seg.size != rep:
            return None
        s = float(seg.sum())
        unique_bits.append(0 if s > 0 else 1)
        votes.append(abs(s) / rep)
    b = _u16_from_bits(unique_bits[0:16])
    nsym = _u8_from_bits(unique_bits[16:24])
    nchunks = _u8_from_bits(unique_bits[24:32])
    if b not in spec.ALLOWED_B:
        return None
    if nsym not in spec.ALLOWED_NSYM:
        return None
    if not (1 <= nchunks <= 8):
        return None
    # sanity: payload region must hold the codewords
    if b < nsym * nchunks:
        return None
    if np.mean(votes) < 0.15:
        return None
    return HeaderInfo(b=b, nsym=nsym, nchunks=nchunks)
