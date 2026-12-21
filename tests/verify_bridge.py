"""Check a Glidecut window bridge as if it had been dropped on V2 at the cut.

  python tests/verify_bridge.py <editor bin dir> <project.mlt|.kdenlive> <bridge.mov> <cut frame>

<editor bin dir> is Shotcut's or Kdenlive's program folder (it needs melt and ffmpeg).

Writes a copy of the project with the bridge on a new track above V1, starting at
the cut (what dragging it onto V2 and snapping does), renders both projects with
melt and checks: same frame count, every frame outside the bridge is unchanged,
the bridge frames match the bridge clip, and they move steadily from the last
frame before the cut to the first frame after the bridge.
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

W, H = 480, 270


def render(melt, project):
    out = project + ".rgb"
    # full profile size (melt's width/height overrides change the framing), then shrink here
    prof = ET.parse(project).getroot().find("profile")
    pw, ph = int(prof.get("width")), int(prof.get("height"))
    subprocess.run([melt, project, "-consumer", f"avformat:{out}", "f=rawvideo", "pix_fmt=rgb24",
                    "an=1", "real_time=0"], check=True, capture_output=True, timeout=300)
    data = np.fromfile(out, np.uint8).reshape(-1, ph, pw, 3)
    os.remove(out)
    ys = (np.arange(H) * ph // H)
    xs = (np.arange(W) * pw // W)
    return data[:, ys][:, :, xs].astype(np.float32) / 255


def decode(ffmpeg, path):
    probe = subprocess.run([ffmpeg.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                           check=True, capture_output=True, text=True).stdout
    pw, ph = (int(x) for x in probe.strip().split(",")[:2])
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    data = np.frombuffer(raw, np.uint8).reshape(-1, ph, pw, 3)
    ys = (np.arange(H) * ph // H)
    xs = (np.arange(W) * pw // W)
    return data[:, ys][:, :, xs].astype(np.float32) / 255


def with_bridge(project, bridge, cut, n):
    tree = ET.parse(project)
    root = tree.getroot()
    prod = ET.Element("producer", id="glidecut_test", **{"in": "0", "out": str(n - 1)})
    for k, v in (("resource", os.path.abspath(bridge).replace("\\", "/")), ("mlt_service", "avformat-novalidate"),
                 ("length", str(n))):
        ET.SubElement(prod, "property", name=k).text = v
    first_pl = next(i for i, el in enumerate(root) if el.tag == "playlist")
    root.insert(first_pl, prod)
    pl = ET.Element("playlist", id="glidecut_v2")
    ET.SubElement(pl, "property", name="shotcut:video").text = "1"
    ET.SubElement(pl, "property", name="shotcut:name").text = "V2"
    ET.SubElement(pl, "blank", length=str(cut))
    ET.SubElement(pl, "entry", producer="glidecut_test", **{"in": "0", "out": str(n - 1)})
    tractors = root.findall("tractor")
    # Kdenlive: the timeline is the sequence tractor; Shotcut: the last tractor
    seq = [t for t in tractors if any((p.get("name") or "").startswith("kdenlive:sequenceproperties")
                                      for p in t.findall("property"))]
    tractor = seq[0] if seq else tractors[-1]
    root.insert(list(root).index(tractor), pl)
    tracks = tractor.findall("track")
    tractor.insert(list(tractor).index(tracks[-1]) + 1, ET.Element("track", producer="glidecut_v2"))
    # Shotcut disables V1's blend while V1 is the only video track; with V2 present melt
    # only composites V2 when that blend is on, so turn it on as Shotcut's own V2 would.
    for t in tractor.findall("transition"):
        for p in list(t.findall("property")):
            if p.get("name") == "disable":
                t.remove(p)
    tr = ET.SubElement(tractor, "transition")
    for k, v in (("a_track", "0"), ("b_track", str(len(tracks))), ("mlt_service", "qtblend"),
                 ("compositing", "0")):
        ET.SubElement(tr, "property", name=k).text = v
    stem, ext = os.path.splitext(project)
    out = stem + ".v2test" + ext
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def main(bin_dir, project, bridge, cut):
    exe = ".exe" if os.name == "nt" else ""
    melt, ffmpeg = os.path.join(bin_dir, "melt" + exe), os.path.join(bin_dir, "ffmpeg" + exe)
    cut = int(cut)
    br = decode(ffmpeg, bridge)
    n = len(br)
    after = with_bridge(project, bridge, cut, n)
    a, b = render(melt, project), render(melt, after)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")

    check("same frame count", len(a) == len(b), f"({len(a)} / {len(b)})")
    outside = [i for i in range(min(len(a), len(b))) if not cut <= i < cut + n]
    worst = max(float(np.abs(a[i] - b[i]).max()) for i in outside)
    check("frames outside the bridge unchanged", worst < 1e-6, f"(max diff {worst:.4f})")
    err = [float(np.abs(b[cut + i] - br[i]).mean()) for i in range(n)]
    check("bridge frames on screen match the clip", max(err) < 0.02, f"(mean diffs {np.round(err, 4)})")
    key_a, key_b = b[cut - 1], b[cut + n]
    da = [float(np.abs(b[cut + i] - key_a).mean()) for i in range(n)]
    db = [float(np.abs(b[cut + i] - key_b).mean()) for i in range(n)]
    steady = all(x < y for x, y in zip(da, da[1:])) and all(x > y for x, y in zip(db, db[1:]))
    check("bridge moves steadily from before the cut to after it", steady,
          f"(away from before: {np.round(da, 3)}, towards after: {np.round(db, 3)})")
    print("ALL PASS" if ok else "SOME CHECKS FAILED", f"- test project: {after}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
