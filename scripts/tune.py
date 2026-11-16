"""Parameter tuning: measure valid fraction, soft agreement, PSNR, decode."""
import sys, time, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))

import cv2
import numpy as np

from watermark_core import engine, spec
from watermark_core.image import embed_array, _to_y
from watermark_core.payload import Payload
from watermark_core.quality import quality_report

PAYLOAD = Payload(owner="cuties :3", website="https://example.com", identifier="id-001")


def stats(path, delta=0.14, s_min=120.0, t_busy=55.0):
    img = cv2.imread(path)
    wm, frm = embed_array(img, PAYLOAD, delta_scale=delta / spec.DELTA,
                          s_min=s_min, t_busy=t_busy)
    q = quality_report(img, wm)
    Y, _ = _to_y(wm)
    ex = engine.extract_soft(Y, 0, 0, s_min=s_min, t_busy=t_busy)
    soft = ex.soft.T
    n = ex.n_blocks
    p_idx = (3 * np.arange(n)[:, None] + np.arange(3)[None, :]) % frm.L
    truth = frm.bits[p_idx]
    m = ex.valid
    agree = float(np.mean(np.sign(soft[m]) == truth[m])) if m.any() else 0.0
    A, cnt = engine.group_soft(ex, frm.L)
    sc = engine.sync_scores(A, cnt, frm.L)
    return dict(valid=float(m.mean()), agree=agree, psnr=q["psnr"], ssim=q["ssim"],
                s0=float(sc[0]), smax=float(sc.max()), argmax=int(sc.argmax()), L=frm.L)


def main():
    photos = sorted(glob.glob("examples/photos/*.jpg"))
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    if mode == "sweep":
        for delta in (0.14, 0.25, 0.4):
            for s_min in (60.0, 120.0):
                for t_busy in (40.0, 80.0, 1e9):
                    rows = [stats(p, delta, s_min, t_busy) for p in photos]
                    v = np.mean([r["valid"] for r in rows])
                    a = np.mean([r["agree"] for r in rows])
                    ps = np.mean([r["psnr"] for r in rows])
                    ss = np.mean([r["ssim"] for r in rows])
                    hits = sum(1 for r in rows if r["argmax"] == 0)
                    print(f"delta={delta:<5} s_min={s_min:<5} busy={t_busy if t_busy<1e8 else 'off':<5} "
                          f"valid={v:.2f} agree={a:.3f} psnr={ps:.1f} ssim={ss:.3f} argmax0={hits}/{len(rows)}")
    else:
        delta = float(sys.argv[2]); s_min = float(sys.argv[3]); t_busy = float(sys.argv[4])
        for p in photos:
            t0 = time.time()
            r = stats(p, delta, s_min, t_busy)
            print(os.path.basename(p), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
                  f"{time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
