"""Robustness metrics: bit-error rate, payload recovery, FPR, timing, memory.

BER is measured against the ground-truth frame the encoder produced, so it is
a true bit error rate rather than a proxy.  Recovery rate and false-positive
rate are computed by the report generator over the whole battery.
"""
from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import engine, frame as frame_mod, spec


@dataclass
class BerReport:
    ber: float  # fraction of frame bits read incorrectly
    valid_fraction: float  # fraction of blocks usable (not flat/busy)
    agreement: float  # mean |soft| agreement on valid blocks
    n_bits: int
    sync_index: int  # argmax of the sync correlation (0 == no shift)
    sync_score: float
    sync_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ber": round(self.ber, 6),
            "valid_fraction": round(self.valid_fraction, 4),
            "agreement": round(self.agreement, 4),
            "n_bits": self.n_bits,
            "sync_index": self.sync_index,
            "sync_score": round(self.sync_score, 4),
            "sync_norm": round(self.sync_norm, 4),
        }


def measure_ber(Y: np.ndarray, frm: frame_mod.Frame, *, s_min: float = spec.S_MIN,
                t_busy: float = spec.T_BUSY_DEC) -> BerReport:
    """Bit-error rate of the soft extraction against the embedded frame."""
    ex = engine.extract_soft(Y, 0, 0, s_min=s_min, t_busy=t_busy)
    A, cnt = engine.group_soft(ex, frm.L)
    scores = engine.sync_scores(A, cnt, frm.L)
    s_best = int(np.argmax(scores))
    soft = engine.softframe_from(A, cnt, frm.L, s_best)

    hard = np.where(soft > 0, 0.0, 1.0)          # +1 -> bit 0, -1 -> bit 1
    truth = (1.0 - frm.bits) / 2.0                # same convention
    decided = np.abs(soft) > 1e-9                 # blocks that contributed
    n = int(decided.sum())
    ber = float(np.mean(hard[decided] != truth[decided])) if n else 1.0

    valid = ex.valid
    soft_blocks = ex.soft.T                       # (n_blocks, 3)
    # agreement: sign of each block's soft value vs the frame bit it carries
    nb = ex.n_blocks
    r = ((np.arange(nb) // ex.w8) * spec.Q_STRIDE + (np.arange(nb) % ex.w8))
    p = (spec.BITS_PER_BLOCK * r[:, None] + np.arange(spec.N_CHANNELS)) % frm.L
    t = (1.0 - frm.bits[p]) / 2.0
    sign = np.where(soft_blocks > 0, 0.0, 1.0)
    if valid.any():
        agreement = float(np.mean(sign[valid] == t[valid]))
    else:
        agreement = 0.0

    norm_w = float(np.sqrt(spec.SYNC_BITS))
    norm_s = float(np.linalg.norm(soft[: spec.SYNC_BITS]))
    sync_norm = float(scores[s_best] / (norm_w * norm_s)) if norm_s > 1e-12 else 0.0

    return BerReport(
        ber=ber,
        valid_fraction=float(valid.mean()) if nb else 0.0,
        agreement=agreement,
        n_bits=n,
        sync_index=s_best,
        sync_score=float(scores[s_best]),
        sync_norm=sync_norm,
    )


@dataclass
class TimedResult:
    """Wall time + peak memory of a single measurement callable."""

    seconds: float
    peak_kib: int
    value: Any = None
    error: str | None = None


def timed(fn: Callable[[], Any], *, trace: bool = True) -> TimedResult:
    """Run ``fn`` measuring wall time and (optionally) peak memory."""
    if not trace:
        t0 = time.perf_counter()
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001 - metrics must never crash
            return TimedResult(time.perf_counter() - t0, 0, None, str(exc))
        return TimedResult(time.perf_counter() - t0, 0, value, None)

    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return TimedResult(time.perf_counter() - t0, peak // 1024, None, str(exc))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return TimedResult(time.perf_counter() - t0, peak // 1024, value, None)


@dataclass
class RecoveryStats:
    """Aggregated battery results."""

    total: int = 0
    recovered: int = 0
    signed_ok: int = 0
    per_transform: dict[str, list[bool]] = field(default_factory=dict)

    def add(self, name: str, ok: bool, signed: bool = False) -> None:
        self.total += 1
        self.recovered += int(ok)
        self.signed_ok += int(signed)
        self.per_transform.setdefault(name, []).append(ok)

    @property
    def recovery_rate(self) -> float:
        return self.recovered / self.total if self.total else 0.0

    @property
    def fpr(self) -> float:
        """False-positive rate: watermark declared present on clean images.

        Populated by the report generator with unwatermarked controls; stays 0
        until then.
        """
        return getattr(self, "_fpr", 0.0)

    def summary(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "recovered": self.recovered,
            "recovery_rate": round(self.recovery_rate, 4),
            "signed_ok": self.signed_ok,
            "per_transform": {
                k: f"{sum(v)}/{len(v)}" for k, v in sorted(self.per_transform.items())
            },
        }
