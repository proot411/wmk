#!/usr/bin/env python3
"""Real capture experiments: actual desktop screenshots of displayed
watermarked images.

Three capture paths per image:

  1. ``cdp_native``   - Chromium renders the image 1:1 in a viewport equal
                        to the image size; captured through the DevTools
                        protocol (real compositor output).
  2. ``x11_native``   - the same window shown on the real X screen
                        (DISPLAY=:0) and grabbed with ``scrot`` - a true
                        desktop screenshot incl. panel/compositor.
  3. ``cdp_scaled``   - viewport downscaled to 50% / 75% (display scaling
                        simulation) and ``cdp_dpr2`` - deviceScaleFactor 2.

Each capture is then decoded with the shipped decoder and appended to
``results/results.jsonl`` with suite ``screenshots``, op ``real_*``.

Android: ``adb devices`` is probed; if no device/emulator is attached the
attempt is recorded as a note (never faked).

Usage:
    .venv/bin/python benchmarks/real_screenshots.py            # all steps
    .venv/bin/python benchmarks/real_screenshots.py --no-x11   # CDP only
    .venv/bin/python benchmarks/real_screenshots.py --list
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import benchlib as B  # noqa: E402

SHOTS = "/home/wolfplayz/wmk_shots/bench_real"   # snap chromium-safe dir
CHROME = "/snap/bin/chromium"
CDP_PORT = 9471
PROFILE = os.path.join(SHOTS, "chrome-profile")
NOTES = os.path.join(HERE, "results", "real_capture_notes.json")

# images under test: sweep-tier baseline PNGs (watermarked evidence files)
IMAGES = [
    "photograph_1024x1024", "texture_1024x1024", "lineart_1024x1024",
]


def wm_png(image_id: str) -> str:
    return os.path.join(HERE, "baseline",
                        f"baseline__{image_id}__identity__none.png")


# ------------------------------------------------------------------ chromium
def _http(path: str, method: str = "GET") -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{CDP_PORT}{path}",
                                 method=method)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


def chrome_start() -> subprocess.Popen | None:
    if not os.path.exists(CHROME):
        return None
    os.makedirs(PROFILE, exist_ok=True)
    proc = subprocess.Popen(
        [CHROME, f"--remote-debugging-port={CDP_PORT}",
         f"--user-data-dir={PROFILE}",
         "--no-first-run", "--no-default-browser-check",
         "--disable-features=TranslateUI",
         "--window-position=0,0", "--window-size=1300,900",
         "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**os.environ, "DISPLAY": os.environ.get("DISPLAY", ":0.0")})
    for _ in range(60):
        try:
            _http("/json/version")
            return proc
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    return None


def page_ws(image_url: str) -> str:
    """Open (or reuse) a page target and return its DevTools ws URL."""
    targets = _http("/json/list")
    page = next((t for t in targets if t.get("type") == "page"), None)
    if page is None:
        try:
            page = _http(f"/json/new?{urllib.parse.quote(image_url, safe=':/')}",
                         method="PUT")
        except Exception:  # noqa: BLE001 - older Chrome uses GET
            page = _http(f"/json/new?{urllib.parse.quote(image_url, safe=':/')}")
    return page["webSocketDebuggerUrl"]


class CDP:
    def __init__(self, ws_url: str):
        import websocket
        self.ws = websocket.create_connection(ws_url, timeout=180)
        self.i = 0

    def send(self, method: str, params: dict | None = None) -> dict:
        self.i += 1
        self.ws.send(json.dumps({"id": self.i, "method": method,
                                 "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.i:
                return msg.get("result", {})

    def shot(self, path: str, width: int, height: int, dpr: float = 1.0,
             scale: float = 1.0) -> None:
        self.send("Emulation.setDeviceMetricsOverride", {
            "width": int(width * scale), "height": int(height * scale),
            "deviceScaleFactor": dpr, "mobile": False})
        res = self.send("Page.captureScreenshot",
                        {"format": "png", "captureBeyondViewport": False})
        with open(path, "wb") as f:
            f.write(__import__("base64").b64decode(res["data"]))

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------ shot helpers
def _tid(image_id: str, op: str) -> str:
    return f"screenshots__{image_id}__{op}__real"


def _done(image_id: str, op: str) -> bool:
    return any(r.get("id") == _tid(image_id, op) for r in B.read_records())


def safe_shot(url: str, path: str, w: int, h: int, **kw) -> bool:
    """Capture with a FRESH CDP session per attempt (the websocket can go
    half-dead after a long decode; a stale one hangs Page.captureScreenshot
    for minutes).  3 attempts, fresh connection + navigation each time."""
    last: Exception | None = None
    for attempt in range(3):
        cdp = None
        try:
            cdp = CDP(page_ws(url))
            cdp.send("Page.enable")
            cdp.send("Page.navigate", {"url": url})
            time.sleep(2.0)
            cdp.shot(path, w, h, **kw)
            cdp.close()
            return True
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  shot attempt {attempt + 1}/3 failed "
                  f"({type(e).__name__}) - reconnecting", flush=True)
            if cdp is not None:
                cdp.close()
            time.sleep(5)
    print(f"  shot FAILED after 3 attempts: {last}", flush=True)
    return False


# ------------------------------------------------------------------ records
def record(image_id: str, op: str, severity: str, path: str,
           decode_mode: str = "default", params: dict | None = None) -> dict:
    """Decode a real capture and append a results.jsonl record."""
    entry = B.load_manifest_index()[image_id] if hasattr(
        B, "load_manifest_index") else None
    if entry is None:
        entry = {e["id"]: e for e in B.load_manifest()}[image_id]
    tid = f"screenshots__{image_id}__{op}__real"
    if any(r.get("id") == tid for r in B.read_records()):
        print(f"  skip (done): {tid}")
        return {}
    with open(path, "rb") as f:
        data = f.read()
    kp = B.keypair()
    t0 = time.time()
    rec = {
        "id": tid, "suite": "screenshots", "image_id": image_id,
        "category": entry["category"], "res": f"{entry['width']}x{entry['height']}",
        "tier": "real-capture", "op": op, "severity": severity,
        "params": params or {}, "trial": 0, "seed": 0,
        "decode_mode": decode_mode, "baseline_ok": True,
        "evidence": os.path.relpath(path, HERE),
        "real_capture": True,
    }
    try:
        from watermark_core.image import decode_bytes
        res = decode_bytes(data, auto=(decode_mode == "auto"),
                           provided_pubkey=kp.public_raw)
        rec.update({
            "found": res.found,
            "confidence": round(res.confidence, 4),
            "rs_corrections": res.rs_corrections,
            "payload_bytes_len": len(res.payload_bytes) if res.payload_bytes else None,
        })
        match = sig = None
        if res.found and res.payload is not None:
            got, want = B.fields_of(res.payload), B.fields_of(B.canonical_payload())
            match = got == want
            rec["payload_match"] = match
            if res.verify is not None:
                sig = res.verify.signature_valid
            rec["signature"] = {"present": bool(res.verify.has_signature) if res.verify else False,
                                "valid": sig,
                                "key_id_match": res.verify.key_id_match if res.verify else None}
        rec["status"] = B.classify(res.found, res.confidence, match, sig, None)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        src = cv2.imread(wm_png(image_id), cv2.IMREAD_COLOR)
        if img is not None and src is not None and img.shape == src.shape:
            q = B.quality(img, src)
            rec["psnr_vs_ref"], rec["ssim_vs_ref"] = q["psnr"], q["ssim"]
    except Exception as exc:  # noqa: BLE001
        rec.update(status="FAIL", found=False, error=f"{type(exc).__name__}: {exc}")
    rec["total_seconds"] = round(time.time() - t0, 2)
    B.store(rec)
    print(f"  {tid}: {rec['status']} conf={rec.get('confidence')}")
    return rec


def android_note() -> dict:
    note = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        out = subprocess.run(["adb", "devices"], capture_output=True,
                             text=True, timeout=15).stdout
        note["adb_devices"] = out.strip().splitlines()[1:]
        note["device_available"] = any(
            l.strip().endswith("device") for l in out.splitlines()[1:])
    except Exception as exc:  # noqa: BLE001
        note["error"] = str(exc)
        note["device_available"] = False
    if not note.get("device_available"):
        note["status"] = "NO_DEVICE"
        note["detail"] = ("No Android device/emulator attached (adb empty); "
                          "real Android capture NOT executed - recorded as "
                          "missing evidence, not as a pass.")
    else:
        note["status"] = "DEVICE_PRESENT"
    os.makedirs(os.path.dirname(NOTES), exist_ok=True)
    with open(NOTES, "w") as f:
        json.dump(note, f, indent=1)
    return note


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-x11", action="store_true")
    ap.add_argument("--no-cdp", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for i in IMAGES:
            print(f"  {i} -> {wm_png(i)} exists={os.path.exists(wm_png(i))}")
        return 0

    missing = [i for i in IMAGES if not os.path.exists(wm_png(i))]
    if missing:
        print(f"missing watermarked baselines: {missing} - run "
              f"'run.py baseline' first", file=sys.stderr)
        return 2

    os.makedirs(SHOTS, exist_ok=True)
    B.capture_environment()
    results = []

    # ---- Android probe (always) -------------------------------------
    note = android_note()
    print(f"android: {note['status']}")

    chrome = None if args.no_cdp else chrome_start()
    if chrome is None and not args.no_cdp:
        print("chromium unavailable - CDP captures skipped", file=sys.stderr)

    try:
        for image_id in IMAGES:
            src = wm_png(image_id)
            # a self-contained HTML page: image at natural size, no margin
            html = os.path.join(SHOTS, f"view_{image_id}.html")
            with open(html, "w") as f:
                f.write(f'<html><body style="margin:0;padding:0">'
                        f'<img src="file://{src}" style="display:block">'
                        f'</body></html>')
            url = "file://" + html

            if chrome is not None:
                dims = cv2.imread(src).shape
                h, w = dims[:2]

                if _done(image_id, "real_cdp_native"):
                    print(f"  skip shot (done): {_tid(image_id, 'real_cdp_native')}",
                          flush=True)
                else:
                    p = os.path.join(SHOTS, f"{image_id}__cdp_native.png")
                    if safe_shot(url, p, w, h, dpr=1.0):
                        results.append(record(image_id, "real_cdp_native",
                                              "browser compositor capture, 1:1 viewport",
                                              p))

                if _done(image_id, "real_cdp_scaled050"):
                    print(f"  skip shot (done): {_tid(image_id, 'real_cdp_scaled050')}",
                          flush=True)
                else:
                    p = os.path.join(SHOTS, f"{image_id}__cdp_scaled050.png")
                    if safe_shot(url, p, w, h, dpr=1.0, scale=0.5):
                        results.append(record(image_id, "real_cdp_scaled050",
                                              "capture at 50% display scale", p,
                                              decode_mode="auto",
                                              params={"scale": 0.5}))

                if _done(image_id, "real_cdp_dpr2"):
                    print(f"  skip shot (done): {_tid(image_id, 'real_cdp_dpr2')}",
                          flush=True)
                else:
                    p = os.path.join(SHOTS, f"{image_id}__cdp_dpr2.png")
                    if safe_shot(url, p, w, h, dpr=2.0):
                        results.append(record(image_id, "real_cdp_dpr2",
                                              "capture on dPR 2 display", p,
                                              decode_mode="auto",
                                              params={"dpr": 2.0}))

                if _done(image_id, "real_cdp_jpg90"):
                    print(f"  skip shot (done): {_tid(image_id, 'real_cdp_jpg90')}",
                          flush=True)
                else:
                    p = os.path.join(SHOTS, f"{image_id}__cdp_jpg90.jpg")
                    native_png = os.path.join(SHOTS, f"{image_id}__cdp_native.png")
                    native = cv2.imread(native_png) if os.path.exists(native_png) else None
                    ok, buf = (False, None) if native is None else cv2.imencode(
                        ".jpg", native, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        with open(p, "wb") as f:
                            f.write(buf.tobytes())
                        results.append(record(
                            image_id, "real_cdp_jpg90",
                            "desktop capture re-saved as JPEG q90", p))
                    else:
                        print("  jpg90 skipped: native capture unavailable")

            # ---- real X11 screen grab --------------------------------
            if not args.no_x11 and shutil.which("scrot") and chrome is not None:
                try:
                    subprocess.run(
                        ["xdotool", "search", "--name", "view_" + image_id,
                         "windowminimize"], capture_output=True, timeout=10)
                except Exception:  # noqa: BLE001
                    pass
                # show the image window, then grab the actual screen
                viewer = subprocess.Popen(
                    ["xdg-open", html],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env={**os.environ, "DISPLAY": os.environ.get("DISPLAY", ":0.0")})
                time.sleep(3.0)
                p = os.path.join(SHOTS, f"{image_id}__x11_desktop.png")
                got = subprocess.run(["scrot", "-o", p], capture_output=True,
                                     text=True, timeout=30)
                viewer.terminate()
                if got.returncode == 0 and os.path.exists(p):
                    results.append(record(
                        image_id, "real_x11_desktop",
                        "true desktop screenshot of the displayed image "
                        "(full 1920x1080 screen)", p))
                else:
                    print(f"  x11 grab failed: {got.stderr.strip()}")
    finally:
        if chrome is not None:
            chrome.terminate()
            try:
                chrome.wait(timeout=10)
            except Exception:  # noqa: BLE001
                chrome.kill()

    n_ok = sum(1 for r in results if r.get("status") == "PASS")
    print(f"real captures: {len(results)} records, {n_ok} PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
