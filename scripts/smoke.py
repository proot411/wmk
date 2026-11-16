"""Quick smoke test for the image watermark engine (not part of pytest)."""
import sys, time, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))

import cv2
import numpy as np

from watermark_core.image import embed_array, decode_array
from watermark_core.payload import Payload
from watermark_core.quality import quality_report


def make_test_image(w=768, h=768, seed=7):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3), np.float64)
    img[..., 0] = 128 + 60 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
    img[..., 1] = 120 + 50 * np.cos(xx / 71.0 + yy / 41.0)
    img[..., 2] = 130 + 55 * np.sin((xx + yy) / 61.0)
    # textured region (noise blurred) to mimic photo detail
    noise = rng.normal(0, 40, (h, w))
    noise = cv2.GaussianBlur(noise, (0, 0), 2.0)
    img += noise[..., None]
    # a couple of sharp shapes
    cv2.rectangle(img, (80, 90), (300, 260), (40, 60, 200), -1)
    cv2.circle(img, (520, 480), 130, (230, 200, 60), -1)
    img8 = np.clip(img, 0, 255).astype(np.uint8)
    cv2.putText(img8, "WMK", (400, 120), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
    return img8


def main():
    img = make_test_image()
    p = Payload(
        owner="cuties :3",
        website="https://example.com",
        socials=["https://social.example/user"],
        email="contact@example.com",
        message="hello world",
        identifier="unique-content-id",
    )
    t0 = time.time()
    wm, frm = embed_array(img, p)
    t1 = time.time()
    q = quality_report(img, wm)
    print(f"frame: L={frm.L} b={frm.b} nsym={frm.nsym} chunks={frm.nchunks}")
    print(f"embed: {t1-t0:.3f}s  PSNR={q['psnr']:.2f}dB SSIM={q['ssim']:.4f}")

    t2 = time.time()
    res = decode_array(wm)
    t3 = time.time()
    print(f"decode: {t3-t2:.3f}s found={res.found} conf={res.confidence:.3f} err={res.error}")
    if res.payload:
        print("payload:", res.payload.summary())
        ok = res.payload.owner == p.owner and res.payload.website == p.website
        print("MATCH" if ok else "MISMATCH")

    # distortions
    tests = {}
    ok, buf = cv2.imencode(".jpg", wm, [cv2.IMWRITE_JPEG_QUALITY, 70])
    tests["jpeg70"] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    tests["crop20"] = wm[100:-100, 100:-100]
    tests["resize50"] = cv2.resize(wm, None, fx=0.5, fy=0.5)
    tests["resize75"] = cv2.resize(wm, None, fx=0.75, fy=0.75)
    bright = cv2.convertScaleAbs(wm, alpha=1.0, beta=25)
    tests["bright+25"] = bright
    tests["contrast130"] = cv2.convertScaleAbs(wm, alpha=1.3, beta=0)
    rng = np.random.default_rng(1)
    tests["noise"] = np.clip(wm.astype(np.int16) + rng.normal(0, 8, wm.shape), 0, 255).astype(np.uint8)
    M = cv2.getRotationMatrix2D((wm.shape[1] / 2, wm.shape[0] / 2), 2.0, 1.0)
    tests["rot2"] = cv2.warpAffine(wm, M, (wm.shape[1], wm.shape[0]))

    for name, im in tests.items():
        t = time.time()
        r = decode_array(im, auto=True)
        dt = time.time() - t
        status = "OK " if r.found else "FAIL"
        extra = ""
        if r.payload:
            extra = " match" if r.payload.owner == p.owner else " WRONG"
        print(f"{status} {name:12s} conf={r.confidence:.3f} {dt:.2f}s{extra} err={r.error}")


if __name__ == "__main__":
    main()
