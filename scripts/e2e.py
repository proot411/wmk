"""End-to-end robustness check across the sample photos."""
import sys, time, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))

import cv2
import numpy as np

from watermark_core.image import embed_array, decode_array
from watermark_core.payload import Payload
from watermark_core.quality import quality_report

PAYLOAD = Payload(
    owner="cuties :3",
    website="https://example.com",
    socials=["https://social.example/user", "https://fb.example/cuties"],
    email="contact@example.com",
    message="please dont steal my art",
    identifier="id-001",
)


def transforms(wm):
    out = {}
    for q in (95, 85, 70, 50):
        ok, buf = cv2.imencode(".jpg", wm, [cv2.IMWRITE_JPEG_QUALITY, q])
        out[f"jpeg{q}"] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    for f in (0.75, 0.5, 0.25):
        h, w = wm.shape[:2]
        out[f"resize{int(f*100)}"] = cv2.resize(wm, (int(w * f) // 2 * 2, int(h * f) // 2 * 2))
    h, w = wm.shape[:2]
    for pct in (0.10, 0.20, 0.30, 0.50):
        mh, mw = int(h * pct / 2), int(w * pct / 2)
        out[f"crop{int(pct*100)}"] = wm[mh:-mh, mw:-mw]
    out["bright+30"] = cv2.convertScaleAbs(wm, alpha=1.0, beta=30)
    out["contrast1.3"] = cv2.convertScaleAbs(wm, alpha=1.3, beta=0)
    out["contrast0.7"] = cv2.convertScaleAbs(wm, alpha=0.7, beta=10)
    rng = np.random.default_rng(3)
    out["noise8"] = np.clip(wm.astype(np.int16) + rng.normal(0, 8, wm.shape), 0, 255).astype(np.uint8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 1.0)
    out["rot2"] = cv2.warpAffine(wm, M, (w, h))
    # chained: jpeg70 + resize50 + crop10
    im = out["jpeg70"]
    im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2))
    mh, mw = int(im.shape[0] * 0.05), int(im.shape[1] * 0.05)
    out["chain"] = im[mh:-mh, mw:-mw]
    return out


def main():
    photos = sorted(glob.glob("examples/photos/*.jpg"))[:6]
    auto = "--auto" in sys.argv
    names = None
    agg = {}
    for path in photos:
        img = cv2.imread(path)
        wm, frm = embed_array(img, PAYLOAD)
        q = quality_report(img, wm)
        print(f"\n== {os.path.basename(path)} PSNR={q['psnr']:.1f} SSIM={q['ssim']:.3f} L={frm.L}")
        tests = {"pristine": wm}
        tests.update(transforms(wm))
        if names is None:
            names = list(tests)
        for name, im in tests.items():
            t = time.time()
            r = decode_array(im, auto=auto)
            dt = time.time() - t
            ok = bool(r.found and r.payload and r.payload.owner == PAYLOAD.owner
                      and r.payload.identifier == PAYLOAD.identifier)
            agg.setdefault(name, []).append(ok)
            print(f"  {'OK ' if ok else 'FAIL'} {name:12s} conf={r.confidence:.3f} {dt:5.1f}s {r.error or ''}")
    print("\n=== summary ===")
    for name, results in agg.items():
        print(f"  {name:12s} {sum(results)}/{len(results)}")


if __name__ == "__main__":
    main()
