"""Check the OAK before collecting: measured fps, dropped frames, and a sample image to judge
framing / blur / lighting. No ROS needed.

    python3 rig/check_camera.py                       # 256x256 center crop
    python3 rig/check_camera.py --cam-size 512        # wider view, to pick an --roi
"""
import argparse
import time
import numpy as np
from PIL import Image
from oak import OakCamera

p = argparse.ArgumentParser()
p.add_argument("--fps", type=float, default=30)
p.add_argument("--cam-size", type=int, default=256)
p.add_argument("--roi", type=int, nargs=3, default=None, metavar=("X", "Y", "SIZE"))
p.add_argument("--exposure-us", type=int, default=3000)
p.add_argument("--iso", type=int, default=800)
p.add_argument("--focus", type=int, default=None)
p.add_argument("--frames", type=int, default=150)
p.add_argument("--out", default="rig/sample_frame.png")
a = p.parse_args()

cam = OakCamera(fps=a.fps, cam_size=a.cam_size, out_size=a.roi[2] if a.roi else a.cam_size, roi=a.roi,
                exposure_us=a.exposure_us, iso=a.iso, focus=a.focus)
ts, seqs, lags = [], [], []
try:
    for i in range(a.frames):
        img, t, seq = cam.get()
        lags.append(time.monotonic() - t)       # capture -> available on host
        ts.append(t); seqs.append(seq)
        if i == a.frames // 2:
            Image.fromarray(img).save(a.out)
finally:
    cam.close()

dt = np.diff(ts)
gaps = int(np.sum(np.diff(seqs) != 1))
print(f"image {img.shape}, mean brightness {img.mean():.0f}/255")
print(f"fps {1 / dt.mean():.2f}  dt min/max {dt.min() * 1e3:.1f}/{dt.max() * 1e3:.1f} ms  dropped-frame gaps {gaps}")
print(f"capture -> host latency: median {np.median(lags) * 1e3:.1f} ms, max {np.max(lags) * 1e3:.1f} ms")
print(f"sample frame saved to {a.out}")
