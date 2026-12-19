"""Optical-flow morph: the classical (non-AI) engine.

This is the same family of method FilmCraft's built-in Morph Cut uses
(estimate motion between the two edge frames, warp both toward each other,
blend), with two additions that help on talking heads: flow is computed in both
directions, and each side is down-weighted where the two flows disagree
(occlusions such as a hand or a turning jaw).

Flow convention: F01(x) is the motion such that A(x) ~= B(x + F01(x)).
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- image helpers


def resize(x: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear resize of (H, W) or (H, W, C) arrays (pixel-centre aligned)."""
    H, W = x.shape[:2]
    if (H, W) == (h, w):
        return x

    def axis(n_out, n_in):
        c = (np.arange(n_out, dtype=np.float32) + 0.5) * (n_in / n_out) - 0.5
        c = np.clip(c, 0, n_in - 1)
        i0 = np.floor(c).astype(np.intp)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (c - i0).astype(np.float32)

    y0, y1, wy = axis(h, H)
    x0, x1, wx = axis(w, W)
    if x.ndim == 3:
        wy = wy[:, None, None]
        wx = wx[None, :, None]
    else:
        wy = wy[:, None]
        wx = wx[None, :]
    top = x[y0][:, x0] * (1 - wx) + x[y0][:, x1] * wx
    bot = x[y1][:, x0] * (1 - wx) + x[y1][:, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def box(x: np.ndarray, r: int) -> np.ndarray:
    """Mean filter with a (2r+1)^2 window, edge-replicated, via summed areas."""
    if r <= 0:
        return x
    k = 2 * r + 1
    p = np.pad(x, ((r + 1, r), (r + 1, r)), mode="edge").astype(np.float64)
    c = p.cumsum(0)
    c = c[k:] - c[:-k]
    c = c.cumsum(1)
    c = c[:, k:] - c[:, :-k]
    return (c / (k * k)).astype(np.float32)


_GRIDS: dict = {}


def warp(img: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Backward warp: out(x) = img(x + f(x)), bilinear, border-clamped."""
    H, W = img.shape[:2]
    grid = _GRIDS.get((H, W))
    if grid is None:
        grid = _GRIDS[(H, W)] = np.mgrid[0:H, 0:W].astype(np.float32)
    gy, gx = grid
    sx = np.clip(gx + fx, 0, W - 1)
    sy = np.clip(gy + fy, 0, H - 1)
    x0 = np.floor(sx).astype(np.intp)
    y0 = np.floor(sy).astype(np.intp)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = sx - x0
    wy = sy - y0
    if img.ndim == 3:
        wx = wx[:, :, None]
        wy = wy[:, :, None]
    top = img[y0, x0] * (1 - wx) + img[y0, x1] * wx
    bot = img[y1, x0] * (1 - wx) + img[y1, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.float32)


def gray(img: np.ndarray) -> np.ndarray:
    return (img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114).astype(np.float32)


# --------------------------------------------------------------------------- flow


def median3(x: np.ndarray, r: int = 2) -> np.ndarray:
    """(2r+1)^2 median filter (numpy only); removes flow outliers between levels."""
    p = np.pad(x, r, mode="edge")
    H, W = x.shape
    stack = [p[dy : dy + H, dx : dx + W] for dy in range(2 * r + 1) for dx in range(2 * r + 1)]
    return np.median(np.stack(stack), axis=0).astype(np.float32)


def lk_flow(a: np.ndarray, b: np.ndarray, *, levels: int = 7, iters: int = 8, radius: int = 6):
    """Dense pyramidal Lucas-Kanade flow between two grayscale images (numpy only)."""
    pa, pb = [a], [b]
    while len(pa) < levels and min(pa[-1].shape) >= 24:
        h, w = pa[-1].shape
        pa.append(resize(pa[-1], (h + 1) // 2, (w + 1) // 2))
        pb.append(resize(pb[-1], (h + 1) // 2, (w + 1) // 2))
    fx = fy = None
    # Regularisation: where the window has too little texture to pin the motion down (flat
    # walls, dark shadows, letterbox bars) the update is pulled towards zero instead of
    # drifting.  With eps 1e-5 the flow wandered tens of pixels on real, dark footage.
    eps = 2e-4
    for la, lb in zip(reversed(pa), reversed(pb)):
        h, w = la.shape
        if fx is None:
            fx = np.zeros((h, w), np.float32)
            fy = np.zeros((h, w), np.float32)
        else:
            sx, sy = w / fx.shape[1], h / fx.shape[0]
            fx = resize(fx, h, w) * sx
            fy = resize(fy, h, w) * sy
        for _ in range(iters):
            bw = warp(lb, fx, fy)
            iy, ix = np.gradient((la + bw) * 0.5)
            it = bw - la
            sxx = box(ix * ix, radius) + eps
            syy = box(iy * iy, radius) + eps
            sxy = box(ix * iy, radius)
            sxt = box(ix * it, radius)
            syt = box(iy * it, radius)
            det = sxx * syy - sxy * sxy
            du = -(syy * sxt - sxy * syt) / det
            dv = -(sxx * syt - sxy * sxt) / det
            fx = fx + np.clip(du, -1.5, 1.5)
            fy = fy + np.clip(dv, -1.5, 1.5)
        fx, fy = median3(fx), median3(fy)
    return box(fx, 1), box(fy, 1)


def cv_flow(a: np.ndarray, b: np.ndarray):
    import cv2

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a8 = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    b8 = np.clip(b * 255 + 0.5, 0, 255).astype(np.uint8)
    f = dis.calc(a8, b8, None)
    return f[..., 0].astype(np.float32), f[..., 1].astype(np.float32)


# --------------------------------------------------------------------------- morph


MIN_TRUSTED = 0.15  # below this share of trusted pixels the whole bridge is a plain dissolve
SPREAD = 1.0        # how strongly doubt spreads into the surrounding area
PHOTO_SIG = 0.10    # brightness mismatch (0..1) at which a pixel counts as unmatched


def flow_trust(ga, gb, f01, f10, c0, c1):
    """Per-pixel trust (0..1, work resolution) that warping is safe, and the trusted share.

    Combines flow agreement (c0, c1) with a brightness check: B pulled back along F01 must
    look like A, and A pulled along F10 must look like B.  Failures are spread out a little
    (any doubt near a pixel counts) so the fallback covers the whole moving part, not
    speckles inside it."""
    h, w = ga.shape
    pa = np.abs(ga - warp(gb, *f01))
    pb = np.abs(gb - warp(ga, *f10))
    ka = c0 * np.exp(-(box(pa, 1) / PHOTO_SIG) ** 2)
    kb = c1 * np.exp(-(box(pb, 1) / PHOTO_SIG) ** 2)
    # The bridge frame sits between both positions, so a failure at either one counts.
    bad = 1.0 - np.minimum(ka, kb)
    r = max(2, round(0.02 * max(h, w)))
    bad = np.clip(box(bad, r) * SPREAD, 0.0, 1.0)   # doubt spreads to neighbours
    trust = 1.0 - box(bad, r)                       # feather the edge of the fallback area
    return trust.astype(np.float32), float((trust > 0.5).mean())


def morph(a, b, times, *, use_cv=False, work_size=640, log=None):
    H, W = a.shape[:2]
    s = min(1.0, work_size / max(H, W))
    h, w = max(16, round(H * s)), max(16, round(W * s))
    ga, gb = resize(gray(a), h, w), resize(gray(b), h, w)
    est = cv_flow if use_cv else lk_flow
    if log:
        log(f"flow at {w}x{h} ({'opencv DIS' if use_cv else 'numpy LK'})")
    f01x, f01y = est(ga, gb)
    f10x, f10y = est(gb, ga)

    # forward/backward consistency -> confidence of each side (work res)
    e0 = np.hypot(f01x + warp(f10x, f01x, f01y), f01y + warp(f10y, f01x, f01y))
    e1 = np.hypot(f10x + warp(f01x, f10x, f10y), f10y + warp(f01y, f10x, f10y))
    sig = 1.0 + 0.02 * max(h, w)
    c0w, c1w = np.exp(-(e0 / sig) ** 2), np.exp(-(e1 / sig) ** 2)

    # Where is the flow believable at all?  A pixel is trusted only when the two flows agree
    # AND following the flow lands on matching brightness.  Large motion (a head turn, a hand
    # coming in) breaks both, and warping there smears the image -> use a plain dissolve there.
    trust, frac = flow_trust(ga, gb, (f01x, f01y), (f10x, f10y), c0w, c1w)
    if log:
        log(f"flow trusted on {frac:.0%} of the frame" + ("" if frac >= MIN_TRUSTED else " -> dissolve"))
    if frac < MIN_TRUSTED:
        return [(1 - t) * a + t * b for t in times]

    # to full resolution
    sx, sy = W / w, H / h
    up = lambda f, k: resize(f, H, W) * k  # noqa: E731
    f01x, f01y, f10x, f10y = up(f01x, sx), up(f01y, sy), up(f10x, sx), up(f10y, sy)
    c0 = resize(c0w, H, W)
    c1 = resize(c1w, H, W)
    trust = np.clip(resize(trust, H, W), 0.0, 1.0)[..., None]

    out = []
    for t in times:
        # flow from the intermediate frame back to A and on to B (Super SloMo approx.)
        ft0x = -(1 - t) * t * f01x + t * t * f10x
        ft0y = -(1 - t) * t * f01y + t * t * f10y
        ft1x = (1 - t) ** 2 * f01x - t * (1 - t) * f10x
        ft1y = (1 - t) ** 2 * f01y - t * (1 - t) * f10y
        wa = warp(a, ft0x, ft0y)
        wb = warp(b, ft1x, ft1y)
        v0 = (1 - t) * (warp(c0, ft0x, ft0y) + 1e-3)
        v1 = t * (warp(c1, ft1x, ft1y) + 1e-3)
        m = (wa * v0[..., None] + wb * v1[..., None]) / (v0 + v1)[..., None]
        out.append(trust * m + (1 - trust) * ((1 - t) * a + t * b))
    return out
