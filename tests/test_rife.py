"""AI engine test: RIFE vs flow vs dissolve on the moving-texture scene, plus 1080p timing.
  python tests/test_rife.py <deps_dir> <model.onnx>"""
import os, sys, time
deps, model = sys.argv[1], sys.argv[2]
sys.path.insert(0, deps)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engine"))
src = open(os.path.join(os.path.dirname(__file__), "test_engine.py"), encoding="utf-8").read()
import numpy as np
exec(src[src.index("H, W = 270, 480"):src.index("a, b, mid =")])  # scene() and helpers
import numpy as np
from glidecut import bridge_frames, available_engines
print("engines:", available_engines(model))
a, b, mid = scene(200, 135), scene(224, 141), scene(212, 138)
reg = (slice(70, 210), slice(130, 300))
res = {}
for eng in ("dissolve", "flow", "rife"):
    fr, info = bridge_frames(a, b, 1, engine=eng, model=model, log=print)
    res[eng] = float(np.abs(fr[0] - mid)[reg].mean())
    print(f"{eng:9s} mid-frame error {res[eng]:.4f}  ({info['seconds']} s)")
big_a = np.repeat(np.repeat(a, 4, 0), 4, 1); big_b = np.repeat(np.repeat(b, 4, 0), 4, 1)
fr, info = bridge_frames(big_a, big_b, 6, engine="rife", model=model)
print(f"1080p x6 rife: {info['seconds']} s ({info['seconds']/6:.2f} s/frame)")
ok = res["rife"] < res["dissolve"] * 0.75
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
