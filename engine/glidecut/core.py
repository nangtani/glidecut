"""Cut planning and engine dispatch."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import flow as _flow

ENGINES = ("auto", "rife", "cvflow", "flow", "dissolve")


# --------------------------------------------------------------------------- planning


@dataclass
class CutPlan:
    """Where the bridge goes, in timeline frames, for a cut at frame `cut`.

    Like FilmCraft's transitions (align "CenterAtCut"), the bridge is centred on
    the cut: it replaces the last `take_a` frames of the outgoing clip and the
    first `take_b` frames of the incoming clip, so the timeline length and the
    audio are untouched.  Unlike a dissolve it does not use handles: the removed
    section is never shown, only the two kept edge frames are used.
    """

    cut: int  # first timeline frame of the incoming clip
    frames: int  # bridge length N
    take_a: int  # frames of A replaced (before the cut)
    take_b: int  # frames of B replaced (after the cut)

    @property
    def start(self) -> int:  # first timeline frame of the bridge
        return self.cut - self.take_a

    @property
    def end(self) -> int:  # one past the last bridge frame
        return self.cut + self.take_b

    @property
    def key_a(self) -> int:  # timeline frame of the last kept frame of A
        return self.start - 1

    @property
    def key_b(self) -> int:  # timeline frame of the first kept frame of B
        return self.end

    def times(self) -> list[float]:
        n = self.frames
        return [(i + 1) / (n + 1) for i in range(n)]


def plan_cut(cut: int, frames: int, len_a: int | None = None, len_b: int | None = None) -> CutPlan:
    """Split `frames` around the cut, shrinking it if a clip is too short.

    Each side keeps at least one frame of its clip (the key frame).
    """
    if frames < 1:
        raise ValueError("frames must be >= 1")
    take_a = (frames + 1) // 2
    take_b = frames - take_a
    if len_a is not None:
        take_a = max(0, min(take_a, len_a - 1))
    if len_b is not None:
        take_b = max(0, min(take_b, len_b - 1))
    if take_a + take_b < 1:
        raise ValueError("clips are too short to place a bridge")
    return CutPlan(cut=cut, frames=take_a + take_b, take_a=take_a, take_b=take_b)


# --------------------------------------------------------------------------- engines


def _have(mod: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def available_engines(model: str | None = None) -> list[str]:
    out = []
    if model and _have("onnxruntime"):
        import os

        if os.path.isfile(model):
            out.append("rife")
    if _have("cv2"):
        out.append("cvflow")
    out += ["flow", "dissolve"]
    return out


def resolve_engine(engine: str = "auto", model: str | None = None) -> str:
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; choose from {', '.join(ENGINES)}")
    avail = available_engines(model)
    if engine == "auto":
        return avail[0]
    if engine not in avail:
        why = {
            "rife": "needs onnxruntime installed and a RIFE .onnx model file",
            "cvflow": "needs opencv-python installed",
        }.get(engine, "")
        raise RuntimeError(f"engine {engine!r} is not available here ({why})")
    return engine


def _as_rgb(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    elif a.dtype == np.uint16:
        a = a.astype(np.float32) / 65535.0
    else:
        a = a.astype(np.float32, copy=False)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    if a.shape[2] == 4:
        a = a[:, :, :3]
    return np.ascontiguousarray(a)


def bridge_frames(
    a,
    b,
    n: int | None = None,
    *,
    times: list[float] | None = None,
    engine: str = "auto",
    model: str | None = None,
    work_size: int = 640,
    log=None,
) -> tuple[list[np.ndarray], dict]:
    """Make the in-between frames from A to B.

    Returns (frames, info). `times` overrides the default even spacing.
    """
    a = _as_rgb(a)
    b = _as_rgb(b)
    if a.shape != b.shape:
        raise ValueError(f"frame sizes differ: {a.shape} vs {b.shape}")
    if times is None:
        if not n or n < 1:
            raise ValueError("give n >= 1 or times")
        times = [(i + 1) / (n + 1) for i in range(n)]
    eng = resolve_engine(engine, model)
    t0 = time.perf_counter()
    if eng == "dissolve":
        frames = [((1 - t) * a + t * b) for t in times]
    elif eng in ("flow", "cvflow"):
        frames = _flow.morph(a, b, times, use_cv=(eng == "cvflow"), work_size=work_size, log=log)
    else:
        from . import rife

        frames = rife.interpolate(a, b, times, model, log=log)
    frames = [np.clip(f, 0.0, 1.0).astype(np.float32) for f in frames]
    info = {"engine": eng, "frames": len(frames), "seconds": round(time.perf_counter() - t0, 3)}
    return frames, info
