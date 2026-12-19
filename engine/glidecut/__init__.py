"""Glidecut: fill a jump cut with interpolated frames.

The engine is host-neutral. Blender, Kdenlive and (in future) FilmCraft adapters
hand it two frames -- the last frame kept before the cut (A) and the first frame
kept after it (B) -- and get back N in-between frames at t = i / (N + 1).

Frames are numpy float32 arrays, shape (H, W, 3), display-referred sRGB in [0, 1].

Engines, best first ("auto" picks the first one that is available):
  rife     AI interpolation (RIFE v4.x ONNX model + onnxruntime). Needs a model file.
  cvflow   OpenCV DIS optical flow, bidirectional warp + blend (needs opencv).
  flow     The same warp + blend with a pure-numpy pyramidal Lucas-Kanade flow.
  dissolve Plain cross dissolve (reference / last resort).
Only numpy is required.
"""

from .core import (  # noqa: F401
    ENGINES,
    available_engines,
    bridge_frames,
    plan_cut,
    resolve_engine,
)

__version__ = "0.1.0"
