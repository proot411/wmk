"""Core watermark engine operating on single-channel (luma) float arrays.

Embedding uses dithered QIM on mid-frequency DCT coefficients normalised by
low-frequency block energy (gain invariance for brightness/contrast), with
flat blocks skipped for imperceptibility.  Decoding performs a joint search
over (scale, rotation, grid offset, block shift) using an FFT-based
correlation against the sync sequence, then reconstructs the soft frame and
decodes the Reed-Solomon protected payload.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np
from scipy.fft import dctn, idctn

from . import ecc, frame as frame_mod, spec


class EngineError(RuntimeError):
    pass


# --------------------------------------------------------------------- blocks
def blockify(Y: np.ndarray, dx: int, dy: int) -> tuple[np.ndarray, int, int]:
    """Extract 8x8 blocks starting at offset (dx, dy). Row-major order."""
    H, W = Y.shape
    h8 = (H - dy) // spec.BLOCK
    w8 = (W - dx) // spec.BLOCK
    if h8 < 1 or w8 < 1:
        raise EngineError("image too small for watermark blocks")
    sub = np.ascontiguousarray(Y[dy : dy + 8 * h8, dx : dx + 8 * w8])
    blocks = sub.reshape(h8, spec.BLOCK, w8, spec.BLOCK).transpose(0, 2, 1, 3)
    return blocks.reshape(-1, spec.BLOCK, spec.BLOCK), h8, w8


def block_dct(blocks: np.ndarray) -> np.ndarray:
    return dctn(blocks, type=2, norm="ortho", axes=(-2, -1))


def block_idct(coeffs: np.ndarray) -> np.ndarray:
    return idctn(coeffs, type=2, norm="ortho", axes=(-2, -1))


def rebuild(blocks: np.ndarray, h8: int, w8: int, dx: int, dy: int, shape: tuple[int, int]) -> np.ndarray:
    grid = blocks.reshape(h8, w8, spec.BLOCK, spec.BLOCK).transpose(0, 2, 1, 3)
    Y = np.zeros(shape, dtype=np.float64)
    Y[dy : dy + 8 * h8, dx : dx + 8 * w8] = grid.reshape(8 * h8, 8 * w8)
    return Y


# ------------------------------------------------------------------ embedding
def embed_y(
    Y: np.ndarray,
    frm: frame_mod.Frame,
    *,
    delta: float = spec.DELTA,
    s_min: float = spec.S_MIN,
    t_busy: float = spec.T_BUSY_ENC,
) -> np.ndarray:
    """Embed ``frm`` into luma array ``Y`` (float, 0..255). Returns new array."""
    H, W = Y.shape
    h8, w8 = H // spec.BLOCK, W // spec.BLOCK
    n_blocks = h8 * w8
    L = frm.L
    if n_blocks * spec.BITS_PER_BLOCK < L:
        raise EngineError(
            f"image too small: {n_blocks} blocks give {n_blocks * 3} bit slots "
            f"but frame needs {L}"
        )

    blocks, _, _ = blockify(Y, 0, 0)
    coeffs = block_dct(blocks)
    flat = coeffs.reshape(n_blocks, -1)
    low = flat[:, list(spec.LOW_FLAT)]
    S = np.sqrt(np.sum(low * low, axis=1))
    busy = np.sqrt(np.sum(flat[:, list(spec.BUSY_FLAT)] ** 2, axis=1))
    valid = (S >= s_min) & (busy <= t_busy)
    S_safe = np.where(valid, S, 1.0)

    frame_bits = frm.bits  # +-1
    for ch in range(spec.N_CHANNELS):
        pos = spec.EMBED_POSITIONS[ch]
        idx = np.array(spec.EMBED_FLAT[ch])
        u = idx // spec.BLOCK
        v = idx % spec.BLOCK
        c = coeffs[:, u, v]  # (N, K)
        n = c / S_safe[:, None]
        d = spec.DITHER_U[ch] * delta
        r = (n - d[None, :]) / delta
        rd = np.round(r)
        # frame bit for block (r, c), channel ch: q = r * Q_STRIDE + c
        i_idx = np.arange(n_blocks)
        r_i = i_idx // w8
        c_i = i_idx % w8
        q = r_i * spec.Q_STRIDE + c_i
        p = (spec.BITS_PER_BLOCK * q + ch) % L
        bit = (1.0 - frame_bits[p]) / 2.0  # +1 -> bit0 -> 0.0 ; -1 -> bit1 -> 1.0
        parity = np.rint(rd) % 2.0
        target = bit[:, None]
        # move rd to the parity class closest to r: if parity mismatches, step
        # by +-1 in the direction of r (nearest point of the required class)
        mismatch = parity != target
        direction = np.where(r >= rd, 1.0, -1.0)
        rd2 = rd + np.where(mismatch, direction, 0.0)
        n_new = rd2 * delta + d[None, :]
        c_new = n_new * S_safe[:, None]
        coeffs[:, u, v] = np.where(valid[:, None], c_new, c)

    new_blocks = block_idct(coeffs)  # (N, 8, 8)
    grid = new_blocks.reshape(h8, w8, spec.BLOCK, spec.BLOCK).transpose(0, 2, 1, 3)
    out = Y.copy()
    out[: 8 * h8, : 8 * w8] = grid.reshape(8 * h8, 8 * w8)
    return np.clip(out, 0.0, 255.0)


# ----------------------------------------------------------------- extraction
@dataclass
class SoftExtract:
    """Per-offset soft bits for one image/scale/angle configuration."""

    soft: np.ndarray  # (3, N) float, +1 => bit 0, -1 => bit 1
    valid: np.ndarray  # (N,) bool
    n_blocks: int
    h8: int = 0
    w8: int = 0


def extract_soft(
    Y: np.ndarray, dx: int, dy: int, *, s_min: float = spec.S_MIN, t_busy: float = spec.T_BUSY_DEC
) -> SoftExtract:
    blocks, h8, w8 = blockify(Y, dx, dy)
    n = blocks.shape[0]
    coeffs = block_dct(blocks)
    flat = coeffs.reshape(n, -1)
    low = flat[:, list(spec.LOW_FLAT)]
    S = np.sqrt(np.sum(low * low, axis=1))
    busy = np.sqrt(np.sum(flat[:, list(spec.BUSY_FLAT)] ** 2, axis=1))
    valid = (S >= s_min) & (busy <= t_busy)
    S_safe = np.where(valid, S, 1.0)

    soft = np.zeros((spec.N_CHANNELS, n), dtype=np.float64)
    for ch in range(spec.N_CHANNELS):
        idx = np.array(spec.EMBED_FLAT[ch])
        u = idx // spec.BLOCK
        v = idx % spec.BLOCK
        c = coeffs[:, u, v]
        nrm = c / S_safe[:, None]
        d = spec.DITHER_U[ch] * spec.DELTA
        r = (nrm - d[None, :]) / spec.DELTA
        rd = np.round(r)
        f = r - rd
        conf = np.clip(1.0 - 2.0 * np.abs(f), 0.0, 1.0)
        parity = np.mod(rd, 2.0)
        sign = 1.0 - 2.0 * parity  # parity 0 -> +1 (bit 0), parity 1 -> -1
        soft[ch] = np.mean(conf * sign, axis=1)
    soft[:, ~valid] = 0.0
    return SoftExtract(soft=soft, valid=valid, n_blocks=n, h8=h8, w8=w8)


def group_soft(ex: SoftExtract, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate soft values by (channel, block index mod L/3)."""
    if L % spec.BITS_PER_BLOCK != 0:
        raise EngineError("L not divisible by bits-per-block")
    L3 = L // spec.BITS_PER_BLOCK
    j = np.arange(ex.n_blocks)
    r = ((j // ex.w8) * spec.Q_STRIDE + (j % ex.w8)) % L3
    m = ex.valid
    A = np.zeros((spec.N_CHANNELS, L3), dtype=np.float64)
    for ch in range(spec.N_CHANNELS):
        A[ch] = np.bincount(r[m], weights=ex.soft[ch][m], minlength=L3)
    cnt = np.bincount(r[m], minlength=L3).astype(np.float64)
    return A, cnt


def sync_scores(A: np.ndarray, cnt: np.ndarray, L: int) -> np.ndarray:
    """Circular cross-correlation of the averaged soft stream with the sync.

    Returns scores indexed by block shift s in [0, L/3).
    """
    L3 = L // spec.BITS_PER_BLOCK
    a = A / np.maximum(cnt, 1.0)[None, :]
    scores = np.zeros(L3, dtype=np.float64)
    for ch in range(spec.N_CHANNELS):
        w = np.zeros(L3, dtype=np.float64)
        for u in range((spec.SYNC_BITS - ch + spec.BITS_PER_BLOCK - 1) // spec.BITS_PER_BLOCK):
            p = spec.BITS_PER_BLOCK * u + ch
            if p < spec.SYNC_BITS:
                w[u] = spec.SYNC_BITS_ARR[p]
        if not np.any(w):
            continue
        scores += np.fft.irfft(np.fft.rfft(a[ch]) * np.conj(np.fft.rfft(w)), n=L3)
    # numpy's ifft(x*conj(y))[s] == sum_u a[u] * w[(u+s) % n]; our convention
    # needs sum_u w[u] * a[(u-s) % n] == sum_u a[u] * w[(u+s) % n] with the
    # index negated: index s in this array corresponds to shift (n - s).
    # Flip so scores[s] matches softframe_from(..., s).
    return np.concatenate(([scores[0]], scores[:0:-1]))


def softframe_from(A: np.ndarray, cnt: np.ndarray, L: int, s: int) -> np.ndarray:
    """Reconstruct the full soft frame for shift ``s``."""
    L3 = L // spec.BITS_PER_BLOCK
    a = A / np.maximum(cnt, 1.0)[None, :]
    p = np.arange(L)
    ch = p % spec.BITS_PER_BLOCK
    u = (p - ch) // spec.BITS_PER_BLOCK
    r = (u - s) % L3
    return a[ch, r]


# ------------------------------------------------------------------- decoding
@dataclass
class EngineResult:
    found: bool
    confidence: float = 0.0  # normalised sync correlation
    payload_bytes: bytes | None = None
    rs_corrections: int = 0
    mean_soft: float = 0.0
    b: int = 0
    nsym: int = 0
    nchunks: int = 0
    scale: float = 1.0
    angle: float = 0.0
    offset: tuple[int, int] = (0, 0)
    shift: int = 0
    error: str | None = None
    attempts: int = 0


def _normalize_score(score: float, soft_prefix: np.ndarray) -> float:
    norm_w = math.sqrt(spec.SYNC_BITS)
    norm_s = float(np.linalg.norm(soft_prefix))
    if norm_s <= 1e-12:
        return 0.0
    return float(score / (norm_w * norm_s))


def _try_parse(soft_full: np.ndarray, b: int) -> tuple[bytes, int, float, str | None]:
    """Decode payload region from a reconstructed soft frame.

    The header gives a fast-path (nsym, nchunks) hint, but because the frame
    is protected end-to-end (RS + payload magic + CRC32), the decoder may
    safely try every plausible RS layout and accept whichever one yields a
    valid payload.  This keeps decoding alive when the header itself is
    damaged (few samples after heavy cropping).
    """
    from .payload import Payload, PayloadError  # local import: avoid cycles

    pay_soft = soft_full[spec.PREFIX_BITS :]
    if pay_soft.size != 8 * b:
        return b"", 0, 0.0, "payload region size mismatch"
    # per-BIT hard decisions, MSB first
    bit_hard = np.where(pay_soft > 0, 0, 1).astype(np.uint8)
    packed = np.packbits(bit_hard)  # b bytes
    # per-byte confidence: mean |soft| over its 8 bits
    byte_conf = np.abs(pay_soft.reshape(b, 8)).mean(axis=1)

    # candidate (nsym, nchunks) layouts, header first
    layouts: list[tuple[int, int]] = []
    header = frame_mod.parse_header(soft_full[: spec.PREFIX_BITS])
    if header is not None and header.b == b:
        layouts.append((header.nsym, header.nchunks))
    for nsym in sorted(spec.ALLOWED_NSYM, reverse=True):
        for nchunks in range(1, 7):
            if (nsym, nchunks) not in layouts and b - nsym * nchunks >= 16:
                layouts.append((nsym, nchunks))

    last_err = "header decode failed"
    for nsym, nchunks in layouts:
        for thr in (spec.ERASURE_SOFT, 0.25, 0.45, 0.7):
            erasures = [int(i) for i in np.where(byte_conf < thr)[0]]
            try:
                res = ecc.decode(packed, nsym, nchunks, erasures)
            except ecc.ECCError as exc:
                last_err = f"rs decode failed: {exc}"
                try:
                    res = ecc.decode(packed, nsym, nchunks, None)
                except ecc.ECCError as exc2:
                    last_err = f"rs decode failed: {exc2}"
                    continue
            # authoritative validation: payload structure + CRC
            data = res.data[: spec.MAX_PAYLOAD_BYTES]
            try:
                parsed = Payload.parse(data)
            except PayloadError as exc:
                last_err = f"payload invalid: {exc}"
                continue
            # return the canonical (padding-trimmed) bytes
            return parsed.raw, res.corrections, float(byte_conf.mean()), None
    return b"", 0, float(byte_conf.mean()), last_err


def _search_config(
    Y: np.ndarray,
    b_candidates: Sequence[int],
    s_min: float,
    top_k: int,
    t_busy: float = spec.T_BUSY_DEC,
) -> list[tuple[float, int, int, int, SoftExtract]]:
    """Search (offset, b, shift). Returns candidate configs sorted by score."""
    results: list[tuple[float, int, int, int, SoftExtract]] = []
    for dy in range(spec.BLOCK):
        for dx in range(spec.BLOCK):
            try:
                ex = extract_soft(Y, dx, dy, s_min=s_min, t_busy=t_busy)
            except EngineError:
                continue
            for b in b_candidates:
                L = spec.frame_length(b)
                if ex.n_blocks * spec.BITS_PER_BLOCK < L:
                    continue
                A, cnt = group_soft(ex, L)
                scores = sync_scores(A, cnt, L)
                s_best = int(np.argmax(scores))
                results.append((float(scores[s_best]), b, dx, dy, ex))
    results.sort(key=lambda t: -t[0])
    return results[:top_k]


def decode_y(
    Y: np.ndarray,
    *,
    scales: Sequence[float] = (1.0,),
    angles: Sequence[float] = (0.0,),
    s_min: float = spec.S_MIN,
    t_busy: float = spec.T_BUSY_DEC,
    sync_threshold: float = spec.SYNC_THRESHOLD,
    top_k: int = 3,
    b_candidates: Sequence[int] | None = None,
) -> EngineResult:
    """Search for and decode a watermark in luma array ``Y``."""
    if b_candidates is None:
        b_candidates = spec.ALLOWED_B
    attempts = 0
    best: tuple[float, int, int, int, SoftExtract, float, float] | None = None

    coarse_b = tuple(b for b in (220, 337) if b in b_candidates) or tuple(b_candidates[:1])
    for scale in scales:
        if abs(scale - 1.0) > 1e-6:
            Ys = cv2.resize(Y, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            Ys = Y
        for ang in angles:
            if abs(ang) > 1e-9:
                M = cv2.getRotationMatrix2D((Ys.shape[1] / 2, Ys.shape[0] / 2), ang, 1.0)
                Ys2 = cv2.warpAffine(Ys, M, (Ys.shape[1], Ys.shape[0]), flags=cv2.INTER_CUBIC)
            else:
                Ys2 = Ys
            # coarse: full offsets but a single common b candidate to keep the
            # auto (scale/angle) search affordable; the refine pass below re-runs
            # with all b candidates at the winning (scale, angle).
            if abs(scale - 1.0) < 1e-6 and abs(ang) < 1e-9:
                cands = _search_config(Ys2, b_candidates, s_min, top_k, t_busy)
            else:
                cands = _search_config(Ys2, coarse_b, s_min, top_k, t_busy)
            attempts += 64 * len(b_candidates)
            if best is None or (cands and cands[0][0] > best[0]):
                if cands:
                    score, b, dx, dy, ex = cands[0]
                    best = (score, b, dx, dy, ex, float(scale), float(ang))

    if best is None:
        return EngineResult(found=False, error="image too small for search", attempts=attempts)

    score0, b0, dx0, dy0, ex0, scale0, ang0 = best

    # attempt decode on the top candidates (score order)
    ordered: list[tuple[float, int, int, int, SoftExtract, float, float]] = []
    # re-run collection cheaply for top candidates across configs already computed:
    # we only kept the best per (scale, angle); recompute top_k for the winner.
    for scale, ang in [(scale0, ang0)]:
        if abs(scale - 1.0) > 1e-6:
            Ys = cv2.resize(Y, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            Ys = Y
        if abs(ang) > 1e-9:
            M = cv2.getRotationMatrix2D((Ys.shape[1] / 2, Ys.shape[0] / 2), ang, 1.0)
            Ys2 = cv2.warpAffine(Ys, M, (Ys.shape[1], Ys.shape[0]), flags=cv2.INTER_CUBIC)
        else:
            Ys2 = Ys
        cands = _search_config(Ys2, b_candidates, s_min, top_k, t_busy)
        for score, b, dx, dy, ex in cands:
            ordered.append((score, b, dx, dy, ex, float(scale), float(ang)))

    last_error = "no watermark detected"
    best_norm = 0.0
    first_error: str | None = None
    for score, b, dx, dy, ex, scale, ang in ordered:
        L = spec.frame_length(b)
        A, cnt = group_soft(ex, L)
        scores = sync_scores(A, cnt, L)
        s_best = int(np.argmax(scores))
        soft_full = softframe_from(A, cnt, L, s_best)
        norm = _normalize_score(float(scores[s_best]), soft_full[: spec.SYNC_BITS])
        best_norm = max(best_norm, norm)
        if norm < sync_threshold:
            last_error = "sync correlation below threshold"
            continue
        data, corrections, mean_soft, err = _try_parse(soft_full, b)
        if err is None:
            return EngineResult(
                found=True,
                confidence=norm,
                payload_bytes=data,
                rs_corrections=corrections,
                mean_soft=mean_soft,
                b=b,
                scale=scale,
                angle=ang,
                offset=(dx, dy),
                shift=s_best,
                attempts=attempts,
            )
        if first_error is None:
            first_error = err  # keep the failure reason of the best candidate

    if first_error is not None:
        last_error = first_error
    return EngineResult(
        found=False,
        confidence=best_norm,
        error=last_error,
        attempts=attempts,
    )
