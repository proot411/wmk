"""Video integration tests: embed -> FFmpeg -> decode, audio preservation,
trim / frame-drop / transcode robustness.

Every test skips cleanly when FFmpeg is unavailable.  The sample clip is
generated once per session from a real photo so no binary fixture has to be
committed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "core"))

from watermark_core import video as vid  # noqa: E402
from watermark_core.payload import Payload  # noqa: E402

pytestmark = pytest.mark.skipif(
    not vid.have_ffmpeg(), reason="ffmpeg/ffprobe not installed"
)

CLIP_FRAMES = 48
CLIP_FPS = 24
# 640x480, not 320x240: the frame layout needs several block votes per
# position group (L3=600 for this payload).  At 320x240 there are only
# 1200 blocks -> <=2 votes per position even with every block valid, which
# is below what Reed-Solomon can repair once JPEG/x264 damage is added -
# a structural floor, not a tuning issue.  640x480 gives 8 votes/position
# and still exercises every transform on a small clip.
CLIP_W, CLIP_H = 640, 480


def _ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        [vid.FFMPEG, "-v", "error", "-y", *args],
        capture_output=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr.decode()[-600:]


@pytest.fixture(scope="module")
def photo_path() -> str:
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    paths = sorted(
        os.path.join(repo, "examples", "photos", f)
        for f in os.listdir(os.path.join(repo, "examples", "photos"))
        if f.endswith(".jpg")
    )
    if not paths:
        pytest.skip("no sample photos")
    return paths[0]


@pytest.fixture(scope="module")
def clip(tmp_path_factory, photo_path) -> str:
    """48-frame 640x480 MP4 with a real sine-wave audio track."""
    td = tmp_path_factory.mktemp("vid")
    out = str(td / "sample.mp4")
    img = cv2.imread(photo_path)
    assert img is not None
    resized = cv2.resize(img, (CLIP_W, CLIP_H))
    # loop the still across CLIP_FRAMES frames with a slow pan to give the
    # decoder varying content (a frozen frame would be unrealistic)
    frames_dir = str(td / "frames")
    os.makedirs(frames_dir, exist_ok=True)
    for i in range(CLIP_FRAMES):
        dx = int(8 * (i / CLIP_FRAMES - 0.5))
        dy = int(6 * (i / CLIP_FRAMES - 0.5))
        M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        shifted = cv2.warpAffine(resized, M, (CLIP_W, CLIP_H))
        cv2.imwrite(os.path.join(frames_dir, f"f{i:03d}.png"), shifted)
    _ffmpeg([
        "-framerate", str(CLIP_FPS), "-i", os.path.join(frames_dir, "f%03d.png"),
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out,
    ])
    assert os.path.exists(out)
    return out


@pytest.fixture(scope="module")
def payload() -> Payload:
    return Payload(
        owner="cuties :3",
        website="https://example.com",
        socials=["https://social.example/user"],
        email="contact@example.com",
        message="video test",
        identifier="vid-001",
    )


@pytest.fixture(scope="module")
def watermarked(clip, tmp_path_factory, payload) -> str:
    dst = str(tmp_path_factory.mktemp("wm") / "wm.mp4")
    vid.embed_video(clip, dst, payload, crf=20)
    assert os.path.exists(dst) and os.path.getsize(dst) > 0
    return dst


def test_probe_reports_geometry(clip):
    info = vid.probe(clip)
    assert info.width == CLIP_W and info.height == CLIP_H
    assert abs(info.fps - CLIP_FPS) < 0.5
    assert info.frames >= CLIP_FRAMES - 2
    assert info.has_audio is True
    assert info.pix_fmt == "yuv420p"


def test_embed_video_keeps_audio_and_size(watermarked, clip):
    src = vid.probe(clip)
    dst = vid.probe(watermarked)
    assert dst.has_audio is True, "audio track was dropped"
    assert (dst.width, dst.height) == (src.width, src.height)
    assert dst.frames >= src.frames - 2
    # audio must be copied, not re-encoded
    a = _stream(clip, "audio")
    b = _stream(watermarked, "audio")
    assert a.get("codec_name") == b.get("codec_name"), "audio codec changed"
    assert a.get("bit_rate") == b.get("bit_rate"), "audio was re-encoded"


def _stream(path: str, kind: str) -> dict:
    import json

    proc = subprocess.run(
        [vid.FFPROBE, "-v", "error", "-print_format", "json",
         "-show_streams", path],
        capture_output=True, text=True, timeout=120,
    )
    data = json.loads(proc.stdout)
    for s in data["streams"]:
        if s.get("codec_type") == kind:
            return s
    return {}


def test_video_roundtrip(watermarked, payload):
    res = vid.decode_video(watermarked, max_frames=6)
    assert res.found, f"decode failed: {res.error}"
    assert res.payload is not None
    assert res.payload.owner == payload.owner
    assert res.payload.identifier == payload.identifier
    assert res.frames_sampled >= 1


def test_video_signature_verifies(clip, payload, tmp_path):
    from watermark_core import crypto

    kp = crypto.generate_keypair()
    signed = crypto.sign_payload(payload, kp.private_pem)
    dst = str(tmp_path / "signed.mp4")
    vid.embed_video(clip, dst, signed, crf=20)

    res = vid.decode_video(dst, max_frames=6)
    assert res.found, f"decode failed: {res.error}"
    assert res.verify is not None
    assert res.verify.valid is True, res.verify.error
    assert res.verify.pubkey_source == "payload"

    # pinning the right key also passes; a wrong key must fail
    other = crypto.generate_keypair()
    res2 = vid.decode_video(dst, max_frames=6, provided_pubkey=other.public_raw)
    assert res2.verify is not None and res2.verify.valid is False
    assert res2.verify.key_id_match is False


def test_video_survives_transcode(watermarked, payload, tmp_path):
    """Re-encoding at CRF 30 must still decode (temporal redundancy)."""
    dst = str(tmp_path / "trans.mp4")
    vid.transcode(watermarked, dst, crf=30)
    res = vid.decode_video(dst, max_frames=6)
    assert res.found, f"transcode lost the watermark: {res.error}"
    assert res.payload is not None and res.payload.identifier == payload.identifier


def test_video_survives_trim(watermarked, payload, tmp_path):
    """Taking the second half still recovers the payload (per-frame mark)."""
    dst = str(tmp_path / "trim.mp4")
    info = vid.probe(watermarked)
    start = max(0.0, info.duration * 0.5)
    vid.transcode(watermarked, dst, trim=(start, info.duration))
    res = vid.decode_video(dst, max_frames=6)
    assert res.found, f"trim lost the watermark: {res.error}"
    assert res.payload is not None and res.payload.identifier == payload.identifier


def test_video_survives_frame_drop(watermarked, payload, tmp_path):
    """Dropping every other frame must not lose the payload."""
    dst = str(tmp_path / "drop.mp4")
    vid.transcode(watermarked, dst, drop_frames=2)
    res = vid.decode_video(dst, max_frames=6)
    assert res.found, f"frame drop lost the watermark: {res.error}"
    assert res.payload is not None and res.payload.identifier == payload.identifier


def test_video_survives_downscale(watermarked, payload, tmp_path):
    dst = str(tmp_path / "half.mp4")
    vid.transcode(watermarked, dst, scale=0.5, crf=23)
    res = vid.decode_video(dst, max_frames=6)
    # Scaling is a documented weak point for images; record the outcome but
    # only require that it fails cleanly (never a wrong identity).
    if res.found and res.payload is not None:
        assert res.payload.identifier == payload.identifier


def test_decode_untouched_clip_reports_no_payload(clip):
    res = vid.decode_video(clip, max_frames=4)
    assert res.found is False
    assert res.payload is None


def test_probe_missing_file():
    with pytest.raises(vid.VideoError):
        vid.probe("/nonexistent/clip.mp4")


def test_embed_rejects_nonexistent_file(payload, tmp_path):
    with pytest.raises(vid.VideoError):
        vid.embed_video("/nope.mp4", str(tmp_path / "o.mp4"), payload)


def test_decode_video_summary_shape(watermarked):
    res = vid.decode_video(watermarked, max_frames=3)
    s = res.summary()
    for key in ("found", "confidence", "payload", "frames_sampled",
                "frames_total", "error"):
        assert key in s
