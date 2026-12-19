"""AI engine: RIFE v4.x through ONNX Runtime (CPU, OpenVINO or DirectML).

RIFE (Practical-RIFE, MIT licence) is not shipped here: point the engine at a
.onnx export of it.  Exports differ in how they take their inputs, so the
adapter inspects the model and supports the common layouts:

  3 inputs   img0 [1,3,H,W], img1 [1,3,H,W], timestep ([1,1,1,1], [1,1,H,W] or [1])
  1 input    [1,7,H,W]  = img0 | img1 | timestep plane
  1 input    [1,6,H,W]  = img0 | img1, fixed t = 0.5 (other times by bisection)

Images are RGB in [0, 1].  H and W are padded to a multiple of 64.
"""

from __future__ import annotations

import os

import numpy as np

_SESSIONS: dict = {}

PREFERRED_PROVIDERS = (
    "OpenVINOExecutionProvider",  # Intel CPUs / iGPUs (onnxruntime-openvino)
    "DmlExecutionProvider",  # any DirectX 12 GPU on Windows (onnxruntime-directml)
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "CPUExecutionProvider",
)


def session(model: str):
    import onnxruntime as ort

    key = os.path.abspath(model)
    if key not in _SESSIONS:
        avail = ort.get_available_providers()
        providers = [p for p in PREFERRED_PROVIDERS if p in avail] or avail
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _SESSIONS[key] = ort.InferenceSession(key, sess_options=opts, providers=providers)
    return _SESSIONS[key]


def _dtype(inp):
    return np.float16 if "float16" in inp.type else np.float32


def _pad(x: np.ndarray, m: int = 64):
    h, w = x.shape[:2]
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        x = np.pad(x, ((0, ph), (0, pw), (0, 0)), mode="edge")
    return x


def _chw(x):
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class _Runner:
    def __init__(self, sess):
        self.s = sess
        self.inputs = sess.get_inputs()
        n = len(self.inputs)
        if n == 3:
            self.mode = "three"
        elif n == 1:
            c = self.inputs[0].shape[1]
            if c == 7:
                self.mode = "cat7"
            elif c == 6:
                self.mode = "cat6"
            else:
                raise RuntimeError(self._describe(f"single input with {c!r} channels"))
        else:
            raise RuntimeError(self._describe(f"{n} inputs"))

    def _describe(self, what):
        sig = ", ".join(f"{i.name}{list(i.shape)}:{i.type}" for i in self.inputs)
        return f"unsupported RIFE export ({what}): {sig}"

    @property
    def any_time(self):
        return self.mode != "cat6"

    def __call__(self, a, b, t):
        H, W = a.shape[:2]
        pa, pb = _pad(a), _pad(b)
        h, w = pa.shape[:2]
        if self.mode == "three":
            feeds = {}
            imgs = [i for i in self.inputs if len(i.shape) == 4 and i.shape[1] in (3, "3")]
            tin = [i for i in self.inputs if i not in imgs]
            if len(imgs) != 2 or len(tin) != 1:
                # fall back to declared order
                imgs, tin = self.inputs[:2], self.inputs[2:]
            feeds[imgs[0].name] = _chw(pa).astype(_dtype(imgs[0]))
            feeds[imgs[1].name] = _chw(pb).astype(_dtype(imgs[1]))
            ti = tin[0]
            shp = ti.shape
            if len(shp) == 4 and (shp[2] not in (1, "1") or shp[3] not in (1, "1")):
                tv = np.full((1, 1, h, w), t)
            elif len(shp) == 4:
                tv = np.full((1, 1, 1, 1), t)
            else:
                tv = np.full([1] * max(1, len(shp)), t)
            feeds[ti.name] = tv.astype(_dtype(ti))
        else:
            parts = [_chw(pa), _chw(pb)]
            if self.mode == "cat7":
                parts.append(np.full((1, 1, h, w), t, np.float32))
            x = np.concatenate(parts, axis=1)
            feeds = {self.inputs[0].name: x.astype(_dtype(self.inputs[0]))}
        y = self.s.run(None, feeds)[0]
        y = np.asarray(y, dtype=np.float32)[0].transpose(1, 2, 0)[:H, :W, :3]
        return y


def interpolate(a, b, times, model, log=None):
    if not model or not os.path.isfile(model):
        raise RuntimeError("RIFE engine needs a model file (.onnx)")
    run = _Runner(session(model))
    if log:
        log(f"RIFE {os.path.basename(model)} via {session(model).get_providers()[0]} ({run.mode})")
    if run.any_time:
        return [run(a, b, float(t)) for t in times]
    # t fixed at 0.5: bisect until every requested time is close to a generated one
    known = {0.0: a, 1.0: b}
    tol = 0.25 / (len(times) + 1)
    depth = 1
    while True:
        step = 0.5**depth
        for k in range(1, 2**depth, 2):
            t = k * step
            known[t] = run(known[t - step], known[t + step], 0.5)
        if all(min(abs(t - k) for k in known) <= tol for t in times) or depth >= 5:
            break
        depth += 1
    return [known[min(known, key=lambda k: abs(k - t))] for t in times]
