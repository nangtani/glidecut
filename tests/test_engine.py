"""Engine sanity test: a textured disc moves 24 px; the morph midpoint should be
much closer to the true midpoint than a cross dissolve is. numpy only."""
import os, sys, time, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
import numpy as np
from glidecut import bridge_frames, plan_cut, available_engines
from glidecut.imageio import write_png, read_png, write_ppm, read_ppm

H, W = 270, 480
rng = np.random.default_rng(1)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

def smooth_noise(h, w, r):
    from glidecut.flow import box
    return box(rng.random((h, w)).astype(np.float32), r)

bg = 0.3 + 2.0 * (smooth_noise(H, W, 4) - 0.5)
blob = 0.5 + 3.0 * (smooth_noise(200, 200, 3) - 0.5)          # texture carried by the disc

def scene(cx, cy):
    img = np.repeat(bg[..., None], 3, 2).copy()
    d = np.hypot(xx - cx, yy - cy)
    m = np.clip(60 - d, 0, 1)[..., None]
    ty = np.clip((yy - cy + 100).astype(int), 0, 199); tx = np.clip((xx - cx + 100).astype(int), 0, 199)
    tex = blob[ty, tx][..., None] * np.array([1.0, 0.7, 0.5], np.float32)
    return np.clip(img * (1 - m) + tex * m, 0, 1).astype(np.float32)

a, b, mid = scene(200, 135), scene(224, 141), scene(212, 138)
ok = True
print("engines:", available_engines())
for eng in ("dissolve", "flow"):
    t0 = time.time()
    fr, info = bridge_frames(a, b, 1, engine=eng)
    reg = (slice(70, 210), slice(130, 300))  # around the moving disc
    err = float(np.abs(fr[0] - mid)[reg].mean())
    print(f"{eng:9s} mid-frame error {err:.4f}  ({info['seconds']}s)")
    if eng == "dissolve": base = err
    else:
        ok &= err < base * 0.75

# plan
p = plan_cut(100, 6); assert (p.take_a, p.take_b, p.start, p.end, p.key_a, p.key_b) == (3, 3, 97, 103, 96, 103), p
p = plan_cut(100, 6, len_a=2, len_b=50); assert (p.take_a, p.take_b, p.frames) == (1, 3, 4), p
# image io round trip
d = tempfile.mkdtemp()
write_png(os.path.join(d, "x.png"), a); r = read_png(os.path.join(d, "x.png"))
ok &= float(np.abs(r - a).max()) <= 1 / 255 + 1e-6
write_ppm(os.path.join(d, "x.ppm"), a); r = read_ppm(os.path.join(d, "x.ppm"))
ok &= float(np.abs(r - a).max()) <= 1 / 255 + 1e-6
# full size timing
big_a = np.repeat(np.repeat(a, 4, 0), 4, 1); big_b = np.repeat(np.repeat(b, 4, 0), 4, 1)
fr, info = bridge_frames(big_a, big_b, 6, engine="flow")
print("1080p x6 flow:", info["seconds"], "s")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
