"""Shared watermark specification constants (spec v1).

This module is the single source of truth for the wire format and embedding
parameters.  The Android (Kotlin) implementation mirrors these constants
exactly; see docs/SPEC.md.

Frame layout (bit stream tiled across image blocks)::

    [ sync: 128 bits ][ header: 128 bits ][ payload region: 8*B bits ]
    L = 256 + 8*B   (B chosen from ALLOWED_B, always B % 3 == 1 so L % 3 == 0)

    header (32 unique bits, each repeated 4x):
        B        u16  payload region size in bytes
        nsym     u8   Reed-Solomon parity symbols per codeword
        nchunks  u8   number of RS codewords

Bit -> block mapping: blocks of the luma channel are indexed by their grid
coordinate (row r, column c) as q = r * Q_STRIDE + c.  Block (r, c)
contributes 3 bits at frame positions (3*q) % L, (3*q+1) % L, (3*q+2) % L,
one per embedding channel.  Because q is independent of the image width, a
rectangular crop shifts q by a constant and the decoder can recover the
stream with a single circular shift search.
"""

from __future__ import annotations

import numpy as np

SPEC_VERSION = 1
MAGIC = b"WMK1"

# ---------------------------------------------------------------- frame sizes
SYNC_BITS = 128
HEADER_UNIQUE_BITS = 32
HEADER_REPEAT = 4  # repetition code for each header bit
HEADER_BITS = HEADER_UNIQUE_BITS * HEADER_REPEAT  # 128
PREFIX_BITS = SYNC_BITS + HEADER_BITS  # 256

# Allowed payload-region sizes (bytes).  All satisfy B % 3 == 1, which makes
# L = 256 + 8*B divisible by 3 (required by the 3-bits-per-block mapping).
ALLOWED_B = (49, 97, 145, 193, 220, 250, 289, 337, 385, 445, 496)

# Width-independent block index stride: frame position of block (r, c) is
# derived from q = r * Q_STRIDE + c, so a crop (which shifts r and c by
# constants and changes the row stride) still produces a uniform shift of
# the embedded bit stream.  Must exceed any practical image dimension.
Q_STRIDE = 8192

# Reed-Solomon parity symbol counts the encoder may choose; recorded in the
# header so the decoder needs no out-of-band knowledge.
ALLOWED_NSYM = (32, 48, 64)

RS_CODEWORD_MAX = 255  # bytes, GF(2^8)

# ------------------------------------------------------------- block geometry
BLOCK = 8
BITS_PER_BLOCK = 3  # embedding channels
N_CHANNELS = BITS_PER_BLOCK
K_COEFFS = 6  # DCT coefficients modulated per channel
TOTAL_EMBED_COEFFS = N_CHANNELS * K_COEFFS  # 18

# Normalization set: low-frequency AC coefficients, never embedded.
# S = sqrt(sum c^2) over these positions; n = c / S is gain invariant.
LOW_FREQ_POSITIONS = ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2))

# Busy-block estimator: high-frequency band, never embedded.  Blocks whose
# energy here exceeds the threshold are too "busy" (strong texture/edges)
# for a reliable watermark.  See T_BUSY_ENC / T_BUSY_DEC below.
def _busy_positions() -> list[tuple[int, int]]:
    return [(u, v) for s in range(8, 13) for u in range(1, 8) for v in (s - u,) if 1 <= v <= 7]


BUSY_POSITIONS: tuple[tuple[int, int], ...] = tuple(_busy_positions())

# Candidate embedding positions: mid band 3 <= u+v <= 7 (u,v >= 1).
def _mid_positions() -> list[tuple[int, int]]:
    pos = []
    for s in range(3, 8):
        for u in range(1, 7):
            v = s - u
            if 1 <= v <= 7:
                pos.append((u, v))
    return pos


# Deal positions round-robin over channels after sorting by frequency so each
# channel receives a spectrally spread set.
_ALL_MID = _mid_positions()
_ALL_MID.sort(key=lambda p: (p[0] + p[1], p[0]))
EMBED_POSITIONS: tuple[tuple[tuple[int, int], ...], ...] = tuple(
    tuple(_ALL_MID[c::N_CHANNELS][:K_COEFFS]) for c in range(N_CHANNELS)
)

# ------------------------------------------------------------- QIM parameters
# Quantization step in normalized (S-normalised) coefficient units.
# Spec constant: the decoder has no way to learn a different value.
DELTA = 0.17
# Blocks with S below this are not embedded (and rejected at decode).
# Measured trade-off (signed 264-byte payload => frame L3=1272 groups):
# the decoder needs ~40%+ of blocks valid or whole frame groups get zero
# votes and read as garbage.  60 left 11% of groups dead (JPEG/crop
# failures); 30-35 admitted near-flat blocks whose votes flip under JPEG
# 70 (genuine bit errors 137 vs 50 at 45).  45/120 was the measured
# configuration where every fast battery case recovers with a valid
# signature (pristine, jpeg95/85/70, crop10, bright+30, noise8).
S_MIN = 45.0
# Busy-block thresholds: the encoder embeds only when busy <= T_BUSY_ENC;
# the decoder reads blocks with busy <= T_BUSY_DEC.  Both are 120: the
# old 80/80 left too few valid blocks for the larger signed frame (dead
# frame groups after JPEG 70 / crop).  Higher than 120 starts embedding
# high-texture blocks whose mid-band votes flip under JPEG 70, and costs
# ~3 dB PSNR without improving recovery.
T_BUSY_ENC = 120.0
T_BUSY_DEC = 120.0  # keep identical: an asymmetric value trades garbage for lost samples
# Soft values below this mark bytes as erasures for the RS decoder.
ERASURE_SOFT = 0.08

# ------------------------------------------------------------ detection knobs
SYNC_THRESHOLD = 0.10  # normalised sync correlation below this => no watermark

# ------------------------------------------------------------ payload TLV types
TLV_OWNER = 0x01
TLV_WEBSITE = 0x02
TLV_SOCIALS = 0x03
TLV_EMAIL = 0x04
TLV_MESSAGE = 0x05
TLV_IDENTIFIER = 0x06
TLV_KEY_ID = 0x07
TLV_PUBKEY = 0x08
TLV_SIGNATURE = 0x10
TLV_PADDING = 0x7F

MAX_PAYLOAD_BYTES = 4096  # hard cap enforced by the parser

# ------------------------------------------------------- deterministic PRNG
_SEED = 0x574D4B31  # "WMK1"


class SplitMix64:
    """SplitMix64 - identical algorithm in Python and Kotlin."""

    MASK = (1 << 64) - 1

    def __init__(self, seed: int = _SEED) -> None:
        self.state = seed & self.MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return z ^ (z >> 31)

    def next_bits(self, n: int) -> list[int]:
        out: list[int] = []
        while len(out) < n:
            v = self.next_u64()
            for i in range(63, -1, -1):
                out.append((v >> i) & 1)
                if len(out) == n:
                    break
        return out

    def next_float(self) -> float:
        return (self.next_u64() >> 11) / float(1 << 53)


def _make_sync() -> np.ndarray:
    rng = SplitMix64(_SEED ^ 0x53594E43)
    bits = np.array(rng.next_bits(SYNC_BITS), dtype=np.float32)
    # balance the sequence (equal-ish number of +-1) for good correlation
    # properties against unwatermarked content
    if bits.sum() > SYNC_BITS / 2:
        flip = np.argsort(-bits)[: int(bits.sum() - SYNC_BITS / 2)]
        bits[flip] = 0
    elif bits.sum() < SYNC_BITS / 2:
        flip = np.argsort(bits)[: int(SYNC_BITS / 2 - bits.sum())]
        bits[flip] = 1
    return bits * 2.0 - 1.0


SYNC_BITS_ARR = _make_sync()  # +-1, length 128

# chip signs per (channel, coeff) - +-1
def _make_chips() -> np.ndarray:
    rng = SplitMix64(_SEED ^ 0x43484950)
    return np.array(
        rng.next_bits(N_CHANNELS * K_COEFFS), dtype=np.float32
    ).reshape(N_CHANNELS, K_COEFFS) * 2.0 - 1.0


CHIPS = _make_chips()  # shape (3, 6), +-1

# dither fractions per (channel, coeff) in [0, 1); actual dither = u * DELTA
def _make_dither() -> np.ndarray:
    rng = SplitMix64(_SEED ^ 0x44495448)
    return np.array(
        [rng.next_float() for _ in range(N_CHANNELS * K_COEFFS)],
        dtype=np.float64,
    ).reshape(N_CHANNELS, K_COEFFS)


DITHER_U = _make_dither()

# flat index of each embed coefficient inside the 8x8 block (row-major)
EMBED_FLAT: tuple[tuple[int, ...], ...] = tuple(
    tuple(u * BLOCK + v for (u, v) in ch) for ch in EMBED_POSITIONS
)
LOW_FLAT: tuple[int, ...] = tuple(u * BLOCK + v for (u, v) in LOW_FREQ_POSITIONS)
BUSY_FLAT: tuple[int, ...] = tuple(u * BLOCK + v for (u, v) in BUSY_POSITIONS)


# ------------------------------------------------------------ frame utilities
def frame_length(b: int) -> int:
    """Total frame length in bits for payload-region size ``b``."""
    return PREFIX_BITS + 8 * b


def choose_b(data_len: int, nsym: int, nchunks: int) -> int | None:
    """Smallest allowed payload-region size that fits the codewords."""
    need = data_len + nsym * nchunks
    for b in ALLOWED_B:
        if b >= need and (b - nsym * nchunks) >= data_len:
            return b
    return None


def split_chunks(total: int, nchunks: int) -> list[int]:
    """Deterministic split of ``total`` data bytes into ``nchunks`` sizes."""
    if nchunks <= 0:
        raise ValueError("nchunks must be positive")
    base, rem = divmod(total, nchunks)
    return [base + (1 if i < rem else 0) for i in range(nchunks)]
