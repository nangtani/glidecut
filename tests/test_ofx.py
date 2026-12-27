"""Load the built Glidecut.ofx in a tiny fake OpenFX host and compare it with the Python engine.

  <python with numpy + onnxruntime> tests/test_ofx.py <clip A> <clip B> <ffmpeg>

e.g.  tests/test_ofx.py tests/xxyy/0001-0034.mkv tests/xxyy/0035-0048.mkv C:/.../ffmpeg.exe

Checks both contexts (transition, general), 8/16-bit and float pixels, linear light, the
key frames asked for, pass-through frames, one already-cut clip, the frame cache, keyed
video (transparency), and the "Fast" setting on big frames.
"""

import ctypes as C
import glob
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))
from glidecut import bridge_frames  # noqa: E402

W, H = 640, 360
ARCH = "Win64" if os.name == "nt" else "Linux-x86-64"
BUNDLE = os.path.join(ROOT, "dist", "Glidecut.ofx.bundle", "Contents")
MODEL = glob.glob(os.path.join(BUNDLE, "Resources", "*.onnx"))[0]
P, S, I, D = C.c_void_p, C.c_char_p, C.c_int, C.c_double
OK, REPLY_DEFAULT, UNKNOWN, BADHANDLE = 0, 14, 3, 9
KEEP = []  # ctypes objects the plugin holds pointers to

# ---------------------------------------------------------------- handles and properties

OBJ = {}


def handle(o):
    k = 0x1000 + len(OBJ) * 16
    OBJ[k] = o
    return k


class Props(dict):
    def __init__(self, **kw):
        super().__init__()
        self.h = handle(self)
        for k, v in kw.items():
            self[k] = v if isinstance(v, list) else [v]

    def put(self, name, i, v):
        lst = self.setdefault(name, [])
        while len(lst) <= i:
            lst.append(None)
        lst[i] = v


def setter(ty):
    def f(h, name, i, v):
        OBJ[h].put(name.decode(), i, v)
        return OK
    return C.CFUNCTYPE(I, P, S, I, ty)(f)


def setter_n(ty):
    def f(h, name, n, v):
        OBJ[h][name.decode()] = [v[i] for i in range(n)]
        return OK
    return C.CFUNCTYPE(I, P, S, I, C.POINTER(ty))(f)


def getter(ty):
    def f(h, name, i, out):
        lst = OBJ[h].get(name.decode())
        if not lst or i >= len(lst):
            return UNKNOWN
        out[0] = lst[i]
        return OK
    return C.CFUNCTYPE(I, P, S, I, C.POINTER(ty))(f)


def getter_n(ty):
    def f(h, name, n, out):
        lst = OBJ[h].get(name.decode())
        if not lst or len(lst) < n:
            return UNKNOWN
        for i in range(n):
            out[i] = lst[i]
        return OK
    return C.CFUNCTYPE(I, P, S, I, C.POINTER(ty))(f)


def table(funcs):
    arr = (P * len(funcs))(*[C.cast(f, P) for f in funcs])
    KEEP.extend(funcs + [arr])
    return C.addressof(arr)


ANY = C.CFUNCTYPE(I, P)(lambda h: UNKNOWN)
PROP_SUITE = table([setter(t) for t in (P, S, D, I)] + [setter_n(t) for t in (P, S, D, I)]
                   + [getter(t) for t in (P, S, D, I)] + [getter_n(t) for t in (P, S, D, I)] + [ANY, ANY])

# ---------------------------------------------------------------- the effect


class Effect:
    def __init__(self, context):
        self.h, self.pset = handle(self), handle(self)
        self.props = Props(OfxImageEffectPropContext=context.encode())
        self.clips, self.params = {}, {}
        self.messages, self.asked = [], []
        self.depth, self.pixels, self.live = "Float", {}, 0


class Param:
    def __init__(self):
        self.h, self.props, self.at = handle(self), Props(), None

    def value(self, t=None):
        if self.at and t is not None:
            return self.at(t)
        return self.props.get("OfxParamPropDefault", [0])[0] if not hasattr(self, "v") else self.v


class Clip:
    def __init__(self, eff, name):
        self.eff, self.name, self.h, self.props = eff, name, handle(self), Props()


NP = {"Float": np.float32, "Short": np.uint16, "Byte": np.uint8}


def as_image(eff, arr, pad):
    """Props of an OFX image (rows bottom to top, padded) over a copy of arr."""
    h, w, c = arr.shape
    buf = np.zeros((h, w + pad, c), arr.dtype)
    buf[:, :w] = arr[::-1]
    p = Props(OfxImagePropData=buf.ctypes.data, OfxImagePropBounds=[0, 0, w, h], OfxImagePropRowBytes=buf.strides[0],
              OfxImageEffectPropPixelDepth=("OfxBitDepth" + eff.depth).encode(),
              OfxImageEffectPropComponents=b"OfxImageComponentRGBA")
    p.buf = buf
    return p


def out(ptr, v):
    ptr[0] = v
    return OK


def clip_define(e, name, props):
    eff = OBJ[e]
    c = eff.clips[name.decode()] = Clip(eff, name.decode())
    return out(props, c.props.h)


def clip_handle(e, name, ph, props):
    c = OBJ[e].clips.get(name.decode())
    if not c:
        return BADHANDLE
    ph[0] = c.h
    if props:
        props[0] = c.props.h
    return OK


def clip_image(ch, t, region, ph):
    c = OBJ[ch]
    e = c.eff
    if c.name == "Output":
        im = e.output
    else:
        e.asked.append((c.name, t))
        src = e.pixels.get(c.name)
        if src is None:
            return 1
        im = as_image(e, src(t), 5)
    e.live += 1
    im.eff = e
    return out(ph, im.h)


def release(h):
    OBJ[h].eff.live -= 1
    return OK


PP = C.POINTER(P)
EFFECT_SUITE = table([
    C.CFUNCTYPE(I, P, PP)(lambda e, r: out(r, OBJ[e].props.h)),
    C.CFUNCTYPE(I, P, PP)(lambda e, r: out(r, OBJ[e].pset)),
    C.CFUNCTYPE(I, P, S, PP)(clip_define),
    C.CFUNCTYPE(I, P, S, PP, PP)(clip_handle),
    C.CFUNCTYPE(I, P, PP)(lambda c, r: out(r, OBJ[c].props.h)),
    C.CFUNCTYPE(I, P, D, P, PP)(clip_image),
    C.CFUNCTYPE(I, P)(release),
    ANY,
    C.CFUNCTYPE(I, P)(lambda e: 0),
    ANY, ANY, ANY, ANY])


def param_define(s, ty, name, props):
    p = OBJ[s].params[name.decode()] = Param()
    p.type = ty.decode()
    return out(props, p.props.h)


def param_handle(s, name, ph, props):
    p = OBJ[s].params.get(name.decode())
    return out(ph, p.h) if p else UNKNOWN


def param_value(h, ptr, t=None):
    p = OBJ[h]
    v = p.value(t)
    if p.type == "OfxParamTypeString":
        C.cast(ptr, C.POINTER(S))[0] = v
    else:
        C.cast(ptr, C.POINTER(D if p.type == "OfxParamTypeDouble" else I))[0] = v
    return OK


PARAM_SUITE = table([
    C.CFUNCTYPE(I, P, S, S, PP)(param_define),
    C.CFUNCTYPE(I, P, S, PP, PP)(param_handle),
    ANY, ANY,
    C.CFUNCTYPE(I, P, P)(param_value),  # variadic in C; one pointer argument in practice
    C.CFUNCTYPE(I, P, D, P)(lambda h, t, ptr: param_value(h, ptr, t))] + [ANY] * 12)


def message(h, ty, ident, fmt, text):
    OBJ[h].messages.append(text.decode())
    return OK


MESSAGE_SUITE = table([C.CFUNCTYPE(I, P, S, S, S, S)(message)])
SUITES = {b"OfxPropertySuite": PROP_SUITE, b"OfxImageEffectSuite": EFFECT_SUITE,
          b"OfxParameterSuite": PARAM_SUITE, b"OfxMessageSuite": MESSAGE_SUITE}
FETCH = C.CFUNCTYPE(P, P, S, I)(lambda h, n, v: SUITES.get(n))


class Host(C.Structure):
    _fields_ = [("host", P), ("fetch", type(FETCH))]


class Plugin(C.Structure):
    _fields_ = [("api", S), ("api_version", I), ("ident", S), ("major", C.c_uint), ("minor", C.c_uint),
                ("set_host", C.CFUNCTYPE(None, P)), ("main", C.CFUNCTYPE(I, S, P, P, P))]


lib = C.CDLL(os.path.join(BUNDLE, ARCH, "Glidecut.ofx"))
lib.OfxGetPlugin.restype = C.POINTER(Plugin)
plugin = lib.OfxGetPlugin(0).contents
host_props = Props(OfxPropName=b"glidecut.test.host")
host = Host(host_props.h, FETCH)
plugin.set_host(C.addressof(host))

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")


def make(context):
    e = Effect(context)
    assert plugin.main(b"OfxActionDescribe", e.h, None, None) == OK
    args = Props(OfxImageEffectPropContext=context.encode())
    assert plugin.main(b"OfxImageEffectActionDescribeInContext", e.h, args.h, None) == OK
    assert plugin.main(b"OfxActionCreateInstance", e.h, None, None) == OK
    return e


def identity(e, t):
    o = Props()
    r = plugin.main(b"OfxImageEffectActionIsIdentity", e.h, Props(OfxPropTime=float(t)).h, o.h)
    return o["OfxPropName"][0].decode() if r == OK else None


def render(e, t):
    """Rendered frame, top row first, in the effect's own pixel type."""
    e.asked.clear()
    e.output = as_image(e, np.zeros((H, W, 4), NP[e.depth]), 3)
    args = Props(OfxPropTime=float(t), OfxImageEffectPropRenderWindow=[0, 0, W, H])
    r = plugin.main(b"OfxImageEffectActionRender", e.h, args.h, None)
    return r, e.output.buf[:, :W][::-1].copy()


def decode(ffmpeg, path):
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(np.float32) / 255


def rgba(x, depth="Float"):
    x = np.dstack([x, np.ones(x.shape[:2], np.float32)])
    return x if depth == "Float" else (x * (65535 if depth == "Short" else 255) + 0.5).astype(NP[depth])


def lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def diff(x, y):
    return float(np.abs(x[..., :3] - y).mean()), float(np.abs(x[..., :3] - y).max())


def big_frames():
    """Above 1600 pixels "Fast" analyses a smaller picture: a pattern that moves 24 pixels
    sideways and 12 down must sit exactly half way in the middle frame."""
    global W, H
    small = W, H
    rng = np.random.default_rng(1)
    waves = [(rng.uniform(-1, 1, 2) / 8, rng.uniform(0, 6.28, 3)) for _ in range(12)]

    def pattern(dx, dy):
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        v = sum(np.sin((x - dx)[..., None] * k[0] + (y - dy)[..., None] * k[1] + p) for k, p in waves)
        return np.clip(0.5 + v / 8, 0, 1).astype(np.float32)

    for size, speeds in (((1920, 1080), (0, 1)), ((3840, 2160), (0,))):
        W, H = size
        a, b, middle = pattern(0, 0), pattern(24, 12), pattern(12, 6)
        e = make("OfxImageEffectContextGeneral")
        for c in ("SourceFrom", "SourceTo"):
            e.clips[c].props["OfxImageClipPropConnected"] = [1]
        e.params["frames"].v = 1
        e.pixels = {"SourceFrom": lambda t: rgba(a), "SourceTo": lambda t: rgba(b)}
        inner = (slice(64, -64), slice(64, -64))
        blend = np.abs((a + b) / 2 - middle)[inner].mean()
        for speed in speeds:
            e.params["speed"].v = speed
            t0 = time.perf_counter()
            r, im = render(e, 0)
            sec = time.perf_counter() - t0
            d = np.abs(im[..., :3] - middle)[inner].mean()
            check(f"{W}x{H} {'full size' if speed else 'fast'}: motion lands half way", r == OK and d < blend / 5,
                  f"(mean difference {d:.5f}, a dissolve has {blend:.5f}, {sec:.1f} s)")
        check(f"{W}x{H}: every image handed out was released", e.live == 0)
    W, H = small


def keyed_frames():
    """A keyed subject (colour premultiplied by alpha) that moves: the cut-out must move with the
    picture. If it only fades, a ghost outline shows and the colour spills outside the alpha."""
    global W, H
    small = W, H

    def subject(dx, dy):
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        x, y = x - W / 2 - dx, y - H / 2 - dy
        alpha = np.clip((H * 0.3 - np.hypot(x, y)) / 3 + 0.5, 0, 1)
        colour = np.dstack([0.6 + 0.25 * np.sin(x / 9 + p) * np.cos(y / 11 + p) for p in (0, 1, 2)])
        return np.dstack([colour * alpha[..., None], alpha]).astype(np.float32)

    for size, speed in (((640, 360), 0), ((1920, 1080), 0), ((1920, 1080), 1)):
        W, H = size
        a, b, middle = subject(0, 0), subject(24, 12), subject(12, 6)
        for linear in (False, True) if W == 640 else (False,):
            conv = (lambda im: np.dstack([lin(im[..., :3]), im[..., 3]])) if linear else (lambda im: im)
            pa, pb = conv(a), conv(b)
            e = make("OfxImageEffectContextGeneral")
            for c in ("SourceFrom", "SourceTo"):
                e.clips[c].props["OfxImageClipPropConnected"] = [1]
            e.params["frames"].v, e.params["speed"].v, e.params["colour"].v = 1, speed, 2 if linear else 1
            e.pixels = {"SourceFrom": lambda t: pa, "SourceTo": lambda t: pb}
            r, im = render(e, 0)
            d = np.abs(im[..., 3] - middle[..., 3]).mean()
            fade = np.abs((a + b)[..., 3] / 2 - middle[..., 3]).mean()
            spill = (im[..., :3].max(axis=2) - im[..., 3]).max()
            check(f"keyed {W}x{H} {'full size' if speed else 'fast'}{', linear light' if linear else ''}: "
                  "the cut-out moves with the picture", r == OK and d < fade / 4 and spill < 0.02,
                  f"(alpha is off by {d:.5f}, fading it by {fade:.5f}; most colour outside it {spill:.3f})")
    W, H = small


def main(path_a, path_b, ffmpeg):
    a, b = decode(ffmpeg, path_a), decode(ffmpeg, path_b)
    na = len(a)
    clip_a = lambda t: a[int(np.clip(t, 0, na - 1))]  # noqa: E731
    clip_b = lambda t: b[int(np.clip(t - na, 0, len(b) - 1))]  # noqa: E731  (B follows A on the timeline)
    assert plugin.main(b"OfxActionLoad", None, None, None) == OK

    n = 6
    ref, info = bridge_frames(a[na - 4], b[3], n, engine="rife", model=MODEL)
    print(f"reference: Python engine {info}, key frames A[{na - 4}] B[3]")

    # ---- general context, two clips
    e = make("OfxImageEffectContextGeneral")
    for c in ("SourceFrom", "SourceTo"):
        e.clips[c].props["OfxImageClipPropConnected"] = [1]
        e.clips[c].props["OfxImageEffectPropFrameRange"] = [0.0, float(na + len(b) - 1)]
    e.params["cutFrame"].v = na
    e.pixels = {"SourceFrom": lambda t: rgba(clip_a(t)), "SourceTo": lambda t: rgba(clip_b(t))}
    ids = [identity(e, t) for t in range(na - 5, na + 5)]
    check("general: only the 6 frames around the cut are replaced",
          ids == ["SourceFrom"] * 2 + [None] * 6 + ["SourceTo"] * 2, ids)
    o = Props()
    plugin.main(b"OfxImageEffectActionGetClipPreferences", e.h, None, o.h)
    check("tells the editor that its output changes over time", o.get("OfxImageEffectFrameVarying") == [1], dict(o))
    o = Props()
    plugin.main(b"OfxImageEffectActionGetFramesNeeded", e.h, Props(OfxPropTime=float(na)).h, o.h)
    check("general: asks for the right key frames",
          o.get("OfxImageClipPropFrameRange_SourceFrom") == [na - 4.0] * 2
          and o.get("OfxImageClipPropFrameRange_SourceTo") == [na + 3.0] * 2, dict(o))
    t0 = time.perf_counter()
    res = [render(e, na - 3 + i) for i in range(n)]
    first = time.perf_counter() - t0
    d = [diff(im, r) for (_, im), r in zip(res, ref)]
    check("general: AI frames equal the Python engine's", all(r == OK for r, _ in res) and max(x[1] for x in d) < 2e-3,
          f"(largest difference {max(x[1] for x in d):.5f}, {first:.1f} s for {n})")
    t0 = time.perf_counter()
    again = [render(e, na - 3 + i)[1] for i in range(n)]
    second = time.perf_counter() - t0
    check("general: second pass comes from the cache",
          second < first / 5 and max(np.abs(x - y[1]).max() for x, y in zip(again, res)) < 1e-4, f"({second:.2f} s)")

    # ---- one clip that is already cut
    whole = np.concatenate([a, b])
    e.clips["SourceTo"].props["OfxImageClipPropConnected"] = [0]
    e.pixels = {"SourceFrom": lambda t: rgba(whole[int(t)])}
    r, im = render(e, na)
    check("general: one already-cut clip gives the same frame", r == OK and diff(im, ref[3])[1] < 2e-3, e.asked)

    # ---- pixel types and linear light
    for depth, tol in (("Short", 2e-3), ("Byte", 8e-3)):
        e.depth = depth
        e.pixels = {"SourceFrom": lambda t: rgba(whole[int(t)], depth)}
        r, im = render(e, na)
        x = im.astype(np.float32) / (65535 if depth == "Short" else 255)
        check(f"general: {depth} pixels", r == OK and diff(x, ref[3])[1] < tol, f"(largest {diff(x, ref[3])[1]:.5f})")
    e.depth = "Float"
    e.params["colour"].v = 2
    e.pixels = {"SourceFrom": lambda t: rgba(lin(whole[int(t)]))}
    r, im = render(e, na)
    check("general: linear light", r == OK and diff(im, lin(ref[3]))[1] < 4e-3, f"(largest {diff(im, lin(ref[3]))[1]:.5f})")
    e.params["colour"].v = 0
    e.params["engine"].v = 2
    e.pixels = {"SourceFrom": lambda t: rgba(whole[int(t)])}
    r, im = render(e, na)
    dis = whole[na - 4] * (1 - 4 / 7) + whole[na + 3] * (4 / 7)
    check("general: dissolve", r == OK and diff(im, dis)[1] < 1e-5)
    e.params["engine"].v = 1
    e.params["model"].v = b"no/such/file.onnx"
    r, _ = render(e, na)
    check("general: a missing model gives a clear error", r != OK and e.messages, e.messages[-1:])

    # ---- transition: the editor's value runs 0..1; it may start anywhere on the timeline
    for start, dur in ((0, 7), (100, 7)):
        e = make("OfxImageEffectContextTransition")
        e.params["Transition"].at = lambda t: min(1.0, max(0.0, (t - start) / dur))
        for c in ("SourceFrom", "SourceTo"):
            e.clips[c].props["OfxImageClipPropConnected"] = [1]
        # value 0 shows A[na-4], value 1 shows B[3]
        e.pixels = {"SourceFrom": lambda t: rgba(clip_a(t - start + na - 4)), "SourceTo": lambda t: rgba(clip_b(t - start + na - 4))}
        ids = [identity(e, start + i) for i in range(dur + 1)]
        res = [render(e, start + 1 + i) for i in range(n)]
        worst = max(diff(im, r)[1] for (_, im), r in zip(res, ref))
        check(f"transition starting at {start}: same frames, ends pass through",
              ids == ["SourceFrom"] + [None] * 6 + ["SourceTo"] and all(r == OK for r, _ in res) and worst < 2e-3,
              f"(largest difference {worst:.5f}, last frame asked for {e.asked})")
    # ---- the same as DaVinci Resolve does it: times 0..7, values (i + 0.5) / 8, and always the
    # frames playing now, whatever time is asked for
    e = make("OfxImageEffectContextTransition")
    e.params["Transition"].at = lambda t: min(1.0, max(0.0, (t + 0.5) / 8))
    now = [0]
    for c in ("SourceFrom", "SourceTo"):
        e.clips[c].props["OfxImageClipPropConnected"] = [1]
        e.clips[c].props["OfxImageEffectPropFrameRange"] = [0.0, 7.0]
    e.pixels = {"SourceFrom": lambda t: rgba(a[25 + now[0]]), "SourceTo": lambda t: rgba(b[now[0]])}
    worst = 0
    for now[0] in (0, 4, 7):
        want, _ = bridge_frames(a[25 + now[0]], b[now[0]], times=[(now[0] + 0.5) / 8], engine="rife", model=MODEL)
        r, im = render(e, now[0])
        worst = max(worst, diff(im, want[0])[1] if r == OK else 9)
    check("transition the way Resolve does it", worst < 2e-3, f"(largest difference {worst:.5f})")
    check("every image handed out was released", e.live == 0)
    keyed_frames()
    big_frames()
    assert plugin.main(b"OfxActionUnload", None, None, None) == OK
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
