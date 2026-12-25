"""Render a jump cut through the built plugin in real Natron and check every frame.

  <python with numpy + onnxruntime> tests/test_natron.py <natron bin dir> <clip A> <clip B> <ffmpeg>

Three cases side by side: no plugin, one already-cut clip, two clips.  Each builds and saves
a Natron project, then opens and renders it in a second Natron run (settings made on a
reader from a script do not all take effect in the run that made them).
"""

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))
from glidecut import bridge_frames  # noqa: E402

W, H, N = 640, 360, 6
MODES = ("plain", "one", "two")
SCRIPT = """
import NatronEngine
def build(app):
    app.addFormat("clip {w}x{h} 1")
    app.getProjectParam("outputFormat").set("clip")
    def read(path, start, count):
        r = app.createReader(path)
        if r is None: raise RuntimeError("no reader for " + path)
        # a script-made reader does not look inside the file, so give it the range
        r.getParam("originalFrameRange").set(1, count)
        r.getParam("firstFrame").setValue(1)
        r.getParam("lastFrame").setValue(count)
        r.getParam("startingTime").setValue(start)
        r.getParam("timeOffset").setValue(start - 1)
        return r
    a = read({a!r}, 1, {count_a})
    last = a
    if {mode!r} != "plain":
        g = app.createNode("com.nangtani.glidecut")
        if g is None: raise RuntimeError("Natron did not load Glidecut")
        print("GLIDECUT inputs:", [g.getInputLabel(i) for i in range(g.getMaxInputCount())])
        g.connectInput(0, a)
        if {mode!r} == "two": g.connectInput(1, read({b!r}, {cut}, {count_b}))
        g.getParam("cutFrame").setValue({cut})
        g.getParam("frames").setValue({n})
        g.getParam("engine").setValue(1)
        last = g
    w = app.createWriter({out!r})
    w.connectInput(0, last)
    fmt = w.getParam("formatType")
    if fmt: fmt.setValue(0)  # size of the input, not of the project
    w.getParam("frameRange").setValue(2)
    w.getParam("firstFrame").setValue({first})
    w.getParam("lastFrame").setValue({last})
    if not app.saveProject({project!r}): raise RuntimeError("could not save the project")
build(app1)
"""


def decode(ff, path, *extra):
    raw = subprocess.run([ff, "-v", "error", *extra, "-i", path, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def main(natron, path_a, path_b, ff):
    d = tempfile.mkdtemp(prefix="glidecut_natron_").replace("\\", "/")
    a, b = decode(ff, path_a), decode(ff, path_b)
    cut = len(a) + 1  # Natron frames start at 1 here
    first, last = cut - 6, cut + 5

    def write(frames, name):  # lossless video
        subprocess.run([ff, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25",
                        "-i", "-", "-c:v", "png", name], input=np.ascontiguousarray(frames).tobytes(), check=True)

    write(np.concatenate([a, b]), f"{d}/whole.mov")
    write(a, f"{d}/a.mov")
    write(b, f"{d}/b.mov")
    exe = os.path.join(natron, "NatronRenderer" + (".exe" if os.name == "nt" else ""))
    env = {**os.environ, "OFX_PLUGIN_PATH": os.path.join(ROOT, "dist")}
    # Natron 2.6's default colour config has no "rec709", which its own video reader asks for
    ocio = os.path.join(natron, "Resources", "OpenColorIO-Configs", "nuke-default", "config.ocio")
    if os.path.isfile(ocio):
        env.setdefault("OCIO", os.path.abspath(ocio))
    t0 = time.time()
    for mode in MODES:
        os.makedirs(f"{d}/out_{mode}")
        s = f"{d}/{mode}.py"
        with open(s, "w") as f:
            f.write(SCRIPT.format(mode=mode, a=f"{d}/a.mov" if mode == "two" else f"{d}/whole.mov",
                                  b=f"{d}/b.mov", w=W, h=H, count_b=len(b),
                                  count_a=len(a) if mode == "two" else len(a) + len(b),
                                  project=f"{d}/{mode}.ntp", cut=cut, n=N, first=first, last=last,
                                  out=f"{d}/out_{mode}/f.####.png"))
    good = True
    def natron_run(tag, args):
        """Start one Natron per case, wait for all, stop any that hang."""
        runs = {}
        for mode in MODES:
            log = open(f"{d}/{mode}.{tag}.log", "wb")
            runs[mode] = subprocess.Popen([exe, "--no-settings", *args(mode)], env=env, stdout=log, stderr=log,
                                          stdin=subprocess.DEVNULL)
            if tag == "build" and mode == MODES[0]:
                runs[mode].wait(timeout=180)  # the first run fills Natron's plugin list
        try:
            for p in runs.values():
                p.wait(timeout=180)
        finally:
            for p in runs.values():
                if p.poll() is None:
                    p.kill()
        print(f"Natron {tag}: {time.time() - t0:.0f} s, exit codes {[p.returncode for p in runs.values()]}")

    natron_run("build", lambda m: ["-t", f"{d}/{m}.py"])
    natron_run("render", lambda m: [f"{d}/{m}.ntp"])

    got = {}
    for mode in MODES:
        n = len(glob.glob(f"{d}/out_{mode}/*.png"))
        if n != last - first + 1:
            print(f"FAIL  {mode}: {n} frames written\n" + "".join(open(f"{d}/{mode}.{t}.log", errors="replace").read()[-1500:] for t in ("build", "render")))
            good = False
        else:
            got[mode] = decode(ff, f"{d}/out_{mode}/f.%04d.png", "-start_number", str(first)).astype(np.float32) / 255
    if len(got) == 3:
        model = glob.glob(os.path.join(ROOT, "dist", "Glidecut.ofx.bundle", "Contents", "Resources", "*.onnx"))[0]
        # key frames as Natron shows them: it reads video as Rec.709 and writes PNG as sRGB
        ref, _ = bridge_frames(got["plain"][cut - 4 - first], got["plain"][cut + 3 - first], N, engine="rife",
                               model=model)
        i0 = cut - 3 - first
        src = np.concatenate([a, b]).astype(np.float32)[:, ::4, ::4] / 255
        x = np.where(src < 0.081, src / 4.5, ((src + 0.099) / 1.099) ** (1 / 0.45))  # Rec.709 -> linear
        src = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)    # -> sRGB, as Natron does
        shown = [int(np.argmin([np.abs(x[::4, ::4] - s).mean() for s in src])) + 1 for x in got["plain"]]
        right = shown == list(range(first, last + 1))
        good &= right
        print("PASS " if right else "FAIL ", "Natron without the plugin shows source frames", shown)
        for mode in ("one", "two"):
            x = got[mode]
            out = [i for i in range(len(x)) if not i0 <= i < i0 + N]
            same = max(float(np.abs(x[i] - got["plain"][i]).max()) for i in out)
            err = [float(np.abs(x[i0 + i] - ref[i]).mean()) for i in range(N)]
            changed = min(float(np.abs(x[i0 + i] - got["plain"][i0 + i]).mean()) for i in range(N))
            for name, cond, det in ((f"{mode}: frames outside the bridge unchanged", same == 0, f"{same:.4f}"),
                                    (f"{mode}: bridge frames match the Python engine", max(err) < 4e-3, np.round(err, 5)),
                                    (f"{mode}: bridge really replaced the frames", changed > 2e-3, f"{changed:.4f}")):
                good &= bool(cond)
                print("PASS " if cond else "FAIL ", name, det)
    if good and "--keep" not in sys.argv:
        shutil.rmtree(d)
    print("ALL PASS" if good else f"SOME CHECKS FAILED, files kept in {d}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
