"""Video watermarking on top of FFmpeg.

Strategy: decode the container to raw ``yuv420p`` frames, embed the same
frame used for images into the **Y plane** of every frame (temporal
redundancy: the same payload is repeated on each frame, so a decoder can
average across frames and survive frame drops / trims), then re-encode with
the original audio stream copied untouched.

Pipeline (encode)::

    input.mp4 --ffmpeg--> rawvideo yuv420p --> per-frame embed_y --> rawvideo
    input.mp4 --ffmpeg--> audio only (-an copy) ------------------------\
    both --ffmpeg--> output.mp4 (video re-encoded, audio stream copied)

Decode averages the per-frame soft extraction over sampled frames, which is
what makes trimming and frame drops survivable: every frame carries a full
copy of the payload, and the average fills the frame positions a single
small picture cannot cover on its own.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np

from . import engine, frame as frame_mod, spec
from .payload import Payload, PayloadError

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


class VideoError(RuntimeError):
    pass


def have_ffmpeg() -> bool:
    return FFMPEG is not None and FFPROBE is not None


def _require_ffmpeg() -> None:
    if not have_ffmpeg():
        raise VideoError(
            "ffmpeg/ffprobe not found on PATH - install FFmpeg to watermark video"
        )


# ------------------------------------------------------------------- probing
@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frames: int
    duration: float
    has_audio: bool
    pix_fmt: str
    codec: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frames": self.frames,
            "duration": round(self.duration, 3),
            "has_audio": self.has_audio,
            "pix_fmt": self.pix_fmt,
            "codec": self.codec,
        }


def probe(path: str) -> VideoInfo:
    _require_ffmpeg()
    if not os.path.exists(path):
        raise VideoError(f"no such file: {path}")
    cmd = [
        FFPROBE, "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise VideoError(f"ffprobe failed: {proc.stderr.strip()[:400]}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoError("ffprobe returned invalid JSON") from exc

    vstreams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    astreams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not vstreams:
        raise VideoError("no video stream found")
    v = vstreams[0]

    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    if not fps:
        num, den = (v.get("r_frame_rate") or "0/1").split("/")
        fps = float(num) / float(den) if float(den) else 0.0

    frames = int(v.get("nb_frames") or 0)
    duration = float(v.get("duration") or data.get("format", {}).get("duration") or 0.0)
    if not frames and duration and fps:
        frames = int(round(duration * fps))

    return VideoInfo(
        path=path,
        width=int(v.get("width") or 0),
        height=int(v.get("height") or 0),
        fps=fps,
        frames=frames,
        duration=duration,
        has_audio=bool(astreams),
        pix_fmt=str(v.get("pix_fmt") or ""),
        codec=str(v.get("codec_name") or ""),
    )


# ------------------------------------------------------------------- raw I/O
def _run(cmd: list[str], *, timeout: int = 1800) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-800:]
        raise VideoError(f"ffmpeg failed ({proc.returncode}): {tail}")
    return proc


def _frame_size(width: int, height: int) -> int:
    return width * height + width * height // 2  # yuv420p


def read_frames(path: str, width: int, height: int) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield ``(Y, Cb, Cr)`` uint8 planes for every frame (yuv420p)."""
    _require_ffmpeg()
    cmd = [
        FFMPEG, "-v", "error", "-i", path,
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    plane = width * height
    chroma = plane // 4
    need = _frame_size(width, height)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(need)
            if not buf or len(buf) < need:
                break
            y = np.frombuffer(buf[:plane], dtype=np.uint8).reshape(height, width)
            cb = np.frombuffer(buf[plane:plane + chroma], dtype=np.uint8)
            cr = np.frombuffer(buf[plane + chroma:need], dtype=np.uint8)
            yield y, cb, cr
    finally:
        try:
            proc.stdout.close()
            proc.stderr.close()  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
        proc.wait(timeout=60)


def read_yuv(path: str, width: int, height: int) -> Iterator[np.ndarray]:
    """Yield just the Y plane of every frame (decode path)."""
    for y, _cb, _cr in read_frames(path, width, height):
        yield y


def _embed_frames(
    frames: Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]],
    frm: frame_mod.Frame,
    *,
    delta_scale: float = 1.0,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    for y, cb, cr in frames:
        Y = y.astype(np.float64)
        yield (
            engine.embed_y(Y, frm, delta=spec.DELTA * delta_scale).astype(np.uint8),
            cb,
            cr,
        )


def embed_video(
    src: str,
    dst: str,
    payload: Payload,
    *,
    delta_scale: float = 1.0,
    max_frames: int | None = None,
    keep_audio: bool = True,
    crf: int = 18,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Embed ``payload`` into every frame of ``src``, writing ``dst``.

    Audio is copied bit-for-bit when present (``keep_audio=True``).
    """
    _require_ffmpeg()
    info = probe(src)
    if info.width % 2 or info.height % 2:
        raise VideoError("frame dimensions must be even for yuv420p")

    from . import image as image_mod  # local import: avoid import cycle

    raw = payload.serialize()
    frm = frame_mod.build_frame(raw)

    tmpdir = tempfile.mkdtemp(prefix="wmark-vid-")
    yuv_path = os.path.join(tmpdir, "wm.yuv")
    try:
        gen: Iterator = read_frames(src, info.width, info.height)
        if max_frames is not None:
            def _limit(it, n=max_frames):
                for i, f in enumerate(it):
                    if i >= n:
                        break
                    yield f
            gen = _limit(gen)
        embedded = _embed_frames(gen, frm, delta_scale=delta_scale)

        count = 0
        with open(yuv_path, "wb") as out:
            for y, cb, cr in embedded:
                # Keep the source chroma planes: only the luma carries the
                # watermark, so colour is preserved bit-for-bit.
                out.write(y.tobytes())
                out.write(cb.tobytes())
                out.write(cr.tobytes())
                count += 1
        if count == 0:
            raise VideoError("no frames decoded from input")

        out_flags = ["-y"] if overwrite else []
        cmd = [
            FFMPEG, "-v", "error", *out_flags,
            "-f", "rawvideo", "-pix_fmt", "yuv420p",
            "-s", f"{info.width}x{info.height}",
            "-r", f"{info.fps or 25}",
            "-i", yuv_path,
            "-i", src,
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-pix_fmt", "yuv420p",
        ]
        if keep_audio and info.has_audio:
            cmd += ["-c:a", "copy"]
        else:
            cmd += ["-an"]
        cmd += ["-shortest", dst]
        _run(cmd)

        return {
            "input": src,
            "output": dst,
            "frames": count,
            "frame_bits": int(frm.L),
            "payload_bytes": len(raw),
            "has_audio": bool(keep_audio and info.has_audio),
            "audio_copied": bool(keep_audio and info.has_audio),
            "crf": crf,
            "probe": info.to_dict(),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------------------------------------------- decoding
@dataclass
class VideoDecodeResult:
    found: bool
    confidence: float = 0.0
    payload: Payload | None = None
    payload_bytes: bytes | None = None
    verify: Any = None
    frames_sampled: int = 0
    frames_total: int = 0
    per_frame: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "confidence": round(self.confidence, 4),
            "payload": self.payload.summary() if self.payload else None,
            "signature": None if self.verify is None else self.verify.to_dict(),
            "frames_sampled": self.frames_sampled,
            "frames_total": self.frames_total,
            "error": self.error,
        }


def decode_video(
    path: str,
    *,
    sample_every: int = 1,
    max_frames: int | None = 24,
    provided_pubkey: bytes | None = None,
    auto: bool = False,
) -> VideoDecodeResult:
    """Decode a watermark from ``path`` by averaging over sampled frames.

    Frames are sampled uniformly; ``max_frames`` bounds the work.  Because
    every frame carries the full payload, sampling a subset is enough and
    survives trims and dropped frames.  The soft extraction is averaged
    across the sampled frames (``engine.decode_y_temporal``): on small
    frames a single picture cannot cover every frame position, so no one
    frame alone would decode - the temporal average is what carries it.
    """
    _require_ffmpeg()
    info = probe(path)
    total = info.frames or 0

    step = max(1, int(sample_every))
    # Bound memory: at most ~192 MB of luma planes regardless of max_frames.
    per_frame_bytes = max(1, info.width * info.height)
    limit = max_frames if max_frames is not None else 300
    limit = max(1, min(limit, (192 * 1024 * 1024) // per_frame_bytes))

    ys: list[np.ndarray] = []
    idxs: list[int] = []
    for idx, y in enumerate(read_yuv(path, info.width, info.height)):
        if idx % step:
            continue
        if len(ys) >= limit:
            break
        ys.append(y)
        idxs.append(idx)

    if not ys:
        return VideoDecodeResult(
            found=False, frames_sampled=0, frames_total=total,
            per_frame=[], error="no frames decoded",
        )

    res = engine.decode_y_temporal(ys)

    threshold = spec.SYNC_THRESHOLD
    per_frame = [
        {
            "frame": idx,
            "found": bool(res.found and conf >= threshold),
            "confidence": round(conf, 4),
            "error": None,
        }
        for idx, conf in zip(idxs, res.frame_confidences)
    ]

    if res.found and res.payload_bytes is not None:
        try:
            pl = Payload.parse(res.payload_bytes)
        except PayloadError as exc:
            return VideoDecodeResult(
                found=False, confidence=res.confidence,
                frames_sampled=len(ys), frames_total=total,
                per_frame=per_frame, error=f"payload parse: {exc}",
            )
        from . import crypto

        vres = crypto.verify_payload_bytes(pl.raw, provided_pubkey)
        return VideoDecodeResult(
            found=True,
            confidence=res.confidence,
            payload=pl,
            payload_bytes=pl.raw,
            verify=vres,
            frames_sampled=len(ys),
            frames_total=total,
            per_frame=per_frame,
            error=None if vres.valid else vres.error,
        )
    return VideoDecodeResult(
        found=False,
        confidence=res.confidence,
        frames_sampled=len(ys),
        frames_total=total,
        per_frame=per_frame,
        error=res.error,
    )


# ----------------------------------------------------------------- transforms
def transcode(
    src: str,
    dst: str,
    *,
    crf: int = 30,
    scale: float | None = None,
    trim: tuple[float, float] | None = None,
    drop_frames: int = 0,
    reencode_audio: bool = False,
) -> dict[str, Any]:
    """Apply a video distortion with FFmpeg (used by the robustness suite).

    ``trim`` is ``(start_seconds, end_seconds)``.  ``drop_frames`` removes
    every Nth frame via the ``select`` filter, which is how frame-drop
    robustness is exercised.
    """
    _require_ffmpeg()
    cmd = [FFMPEG, "-v", "error", "-y"]
    if trim:
        cmd += ["-ss", str(trim[0]), "-to", str(trim[1])]
    cmd += ["-i", src]

    filters: list[str] = []
    if scale is not None:
        filters.append(f"scale=iw*{scale}:ih*{scale}")
    if drop_frames:
        filters.append(f"select=not(mod(n\\,{drop_frames}))")
        cmd += ["-vsync", "vfr"]
    if filters:
        cmd += ["-vf", ",".join(filters)]

    cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", str(crf)]
    if reencode_audio:
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-c:a", "copy"]
    cmd += [dst]
    _run(cmd)
    return {"input": src, "output": dst, "crf": crf, "scale": scale,
            "trim": trim, "drop_frames": drop_frames}
