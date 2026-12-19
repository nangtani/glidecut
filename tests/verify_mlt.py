"""Render an MLT project before and after Glidecut with melt and compare.

  python verify_mlt.py BIN_DIR before.(mlt|kdenlive) after.(mlt|kdenlive) CUT_FRAME [N]

Checks: same frame count, same audio (the bridge carries the original audio),
the bridge frames differ from a hard cut and lie between the two key frames.
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

bindir, before, after, cut = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
n = int(sys.argv[5]) if len(sys.argv) > 5 else 6
exe = lambda x: os.path.join(bindir, x + (".exe" if os.name == "nt" else ""))  # noqa: E731
tmp = tempfile.mkdtemp()


def render(proj, name):
    out = os.path.join(tmp, name + ".mov")
    r = subprocess.run([exe("melt"), "-silent", "xml:" + os.path.abspath(proj), "-consumer", "avformat:" + out,
                        "vcodec=rawvideo", "pix_fmt=rgb24", "acodec=pcm_s16le", "ar=48000", "ac=2"],
                       capture_output=True, text=True, timeout=300)
    if not os.path.isfile(out):
        sys.exit(f"melt failed for {proj}: {r.stderr[-1500:]}")
    return out


def frames(path):
    p = subprocess.run([exe("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    w, h = map(int, p.stdout.strip().split(",")[:2])
    raw = subprocess.run([exe("ffmpeg"), "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32) / 255


def audio(path):
    raw = subprocess.run([exe("ffmpeg"), "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32)


va, vb = frames(render(before, "before")), frames(render(after, "after"))
aa, ab = audio(os.path.join(tmp, "before.mov")), audio(os.path.join(tmp, "after.mov"))
ok = True
print(f"frames before {len(va)} after {len(vb)}")
ok &= len(va) == len(vb)
m = min(len(aa), len(ab))
adiff = float(np.abs(aa[:m] - ab[:m]).max()) if m else -1
print(f"audio samples before {len(aa)} after {len(ab)}  max diff {adiff:.0f} (of 32767)")
ok &= abs(len(aa) - len(ab)) <= 2000 and adiff <= 64

take_a = (n + 1) // 2
start = cut - take_a
ka, kb = vb[start - 1], vb[start + n]
d_ab = np.abs(ka - kb).mean()
das, dbs = [], []
for i in range(n):
    f = vb[start + i]
    da, db = np.abs(f - ka).mean(), np.abs(f - kb).mean()
    hard = np.abs(f - va[start + i]).mean()
    das.append(da); dbs.append(db)
    print(f"  bridge {i + 1}: vs A {da:.4f}  vs B {db:.4f}  (A-B {d_ab:.4f})  changed vs original {hard:.4f}")
    ok &= max(da, db) < 1.25 * d_ab and hard > 1e-3
# frames must travel from A to B: distance to A grows, distance to B shrinks
tol = 0.1 * d_ab
ok &= all(das[i + 1] >= das[i] - tol for i in range(n - 1)) and all(dbs[i + 1] <= dbs[i] + tol for i in range(n - 1))
ok &= das[0] < dbs[0] and dbs[-1] < das[-1]
outside = np.abs(vb[: start - 1] - va[: start - 1]).mean() + np.abs(vb[start + n + 1:] - va[start + n + 1:]).mean()
print(f"frames outside the bridge changed by {outside:.5f}")
ok &= outside < 2e-3
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
