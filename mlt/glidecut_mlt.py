#!/usr/bin/env python3
"""Glidecut for Kdenlive and Shotcut (MLT project files).

Kdenlive and Shotcut have no plugin API that can create frames, but both save
their timelines as MLT XML.  This tool reads a saved project, finds jump cuts
(two clips of the same source touching on a video track with source time
skipped between them), and for each one:

  1. trims the last frames of the outgoing clip and the first frames of the
     incoming clip (centred on the cut, like FilmCraft's "CenterAtCut");
  2. grabs the two kept edge frames with ffmpeg;
  3. makes the in-between frames with the Glidecut engine (AI if available);
  4. encodes them as a short ProRes clip that also carries the ORIGINAL audio of
     the replaced frames, so the soundtrack is sample-for-sample unchanged;
  5. inserts that clip on the timeline in the gap.

Timeline length, audio and every other track are untouched.  By default the
result is written next to the original as "<name>.glidecut.kdenlive/.mlt";
--in-place overwrites the original after making a .bak copy.  Close the
project in the editor first (or reopen it afterwards).

  python glidecut_mlt.py project.kdenlive --list
  python glidecut_mlt.py project.kdenlive [--frames 6] [--engine auto] [--model rife.onnx]
                          [--cuts 1,3 | --at 00:01:02.500] [--in-place]
  python glidecut_mlt.py                      # small window to pick a project

ffmpeg/ffprobe are found next to Kdenlive or Shotcut, on PATH, or via --ffmpeg.
Needs Python 3.9+ with numpy (see README for a one-line setup).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "engine")):
    if os.path.isdir(os.path.join(p, "glidecut")) and p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from glidecut import bridge_frames, plan_cut  # noqa: E402
from glidecut.imageio import parse_ppm  # noqa: E402

TAG = "Glidecut"

# --------------------------------------------------------------------------- tools


def _candidates(exe):
    win = os.name == "nt"
    name = exe + (".exe" if win else "")
    env = os.environ.get("GLIDECUT_" + exe.upper())
    if env:
        yield env
    w = shutil.which(exe)
    if w:
        yield w
    roots = []
    if win:
        pf = [os.environ.get(k) for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
        for r in filter(None, pf):
            roots += [os.path.join(r, "kdenlive", "bin"), os.path.join(r, "Shotcut"),
                      os.path.join(r, "Programs", "kdenlive", "bin")]
        roots += [os.path.join(d, sub) for d in (os.path.expanduser("~/Downloads"),)
                  if os.path.isdir(d) for sub in os.listdir(d) if "kdenlive" in sub.lower() or "shotcut" in sub.lower()]
        expanded = []
        for r in roots:
            expanded += [r, os.path.join(r, "bin"), os.path.join(r, "Shotcut")]
        roots = expanded
    else:
        roots += ["/usr/bin", "/usr/local/bin", "/opt/shotcut/Shotcut.app", "/app/bin"]
    for r in roots:
        p = os.path.join(r, name)
        if os.path.isfile(p):
            yield p


def find_tool(exe, override=None):
    if override:
        if os.path.isdir(override):
            override = os.path.join(override, exe + (".exe" if os.name == "nt" else ""))
        if os.path.isfile(override):
            return override
        raise SystemExit(f"{exe} not found at {override}")
    for c in _candidates(exe):
        return c
    raise SystemExit(f"{exe} not found: install ffmpeg, or pass --ffmpeg <folder> "
                     "(Kdenlive and Shotcut both ship one in their program folder)")


def run(cmd, data=None):
    r = subprocess.run(cmd, input=data, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(cmd[0])} failed: {r.stderr.decode(errors='replace')[-800:]}")
    return r.stdout


# --------------------------------------------------------------------------- time


class Clock:
    """MLT time values: frames ("123") or clock strings ("00:00:05.125")."""

    def __init__(self, fps: Fraction, style: str):
        self.fps = fps
        self.style = style  # "clock" or "frames"

    def to_frames(self, v: str) -> int:
        v = v.strip()
        if ":" not in v:
            return int(round(float(v)))
        parts = v.replace(",", ".").split(":")
        secs = Fraction(0)
        for p in parts:
            secs = secs * 60 + Fraction(p)
        return int(round(secs * self.fps))

    def fmt(self, frames: int) -> str:
        if self.style == "frames":
            return str(frames)
        ms = int(round(Fraction(frames) / self.fps * 1000))
        h, ms = divmod(ms, 3600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


# --------------------------------------------------------------------------- project model


def prop(el, name, default=None):
    for p in el.findall("property"):
        if p.get("name") == name:
            return p.text
    return default


def set_prop(el, name, value):
    for p in el.findall("property"):
        if p.get("name") == name:
            p.text = str(value)
            return
    ET.SubElement(el, "property", name=name).text = str(value)


def del_props(el, pred):
    for p in list(el.findall("property")):
        if pred(p.get("name") or ""):
            el.remove(p)


@dataclass
class Cut:
    index: int
    playlist: ET.Element
    track_name: str
    a: ET.Element
    b: ET.Element
    timeline: int  # timeline frame of B's first frame
    resource: str
    len_a: int
    len_b: int


class Project:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.tree = ET.parse(self.path)
        self.root = self.tree.getroot()
        prof = self.root.find("profile")
        if prof is None:
            raise SystemExit("not an MLT project (no <profile>)")
        self.fps = Fraction(int(prof.get("frame_rate_num")), int(prof.get("frame_rate_den")))
        self.kind = self._detect()
        first = next((e for e in self.root.iter("entry") if e.get("in")), None)
        style = "clock" if first is not None and ":" in first.get("in", "") else "frames"
        self.clock = Clock(self.fps, style)
        self.producers = {el.get("id"): el for el in self.root if el.tag in ("producer", "chain")}
        base = self.root.get("root") or os.path.dirname(self.path)
        self.base = base

    def _detect(self):
        if (self.root.get("title") or "").startswith("Shotcut") or any(
            (p.get("name") or "").startswith("shotcut") for p in self.root.iter("property")
        ):
            return "shotcut"
        if any((p.get("name") or "").startswith("kdenlive:") for p in self.root.iter("property")):
            return "kdenlive"
        return "mlt"

    # ---- tracks

    def video_playlists(self):
        out = []
        if self.kind == "kdenlive":
            byid = {pl.get("id"): pl for pl in self.root.findall("playlist")}
            n = 0
            for tr in self.root.findall("tractor"):
                if prop(tr, "kdenlive:audio_track") == "1":
                    continue
                if not any(t.get("producer") in byid for t in tr.findall("track")):
                    continue  # a sequence or project tractor, not a track
                n += 1
                name = prop(tr, "kdenlive:track_name") or f"V{n}"
                for t in tr.findall("track"):
                    pl = byid.get(t.get("producer"))
                    if pl is not None:
                        out.append((name, pl))
        else:
            for pl in self.root.findall("playlist"):
                if pl.get("id") in ("main_bin", "background"):
                    continue
                if self.kind == "shotcut" and prop(pl, "shotcut:audio") == "1":
                    continue
                out.append((prop(pl, "shotcut:name") or pl.get("id"), pl))
        return out

    def resource(self, el):
        r = prop(el, "resource") or ""
        if r and not os.path.isabs(r) and ":" not in r[:3]:
            r = os.path.normpath(os.path.join(self.base, r))
        return r

    def is_bridge(self, el):
        return prop(el, "glidecut") == "1" or prop(el, "smoothcut") == "1"  # earlier versions

    def find_cuts(self, all_cuts=False):
        cuts = []
        for name, pl in self.video_playlists():
            pos = 0
            prev = None
            for ch in list(pl):
                if ch.tag == "blank":
                    pos += self.clock.to_frames(ch.get("length"))
                    prev = None
                    continue
                if ch.tag != "entry":
                    continue
                pin = self.clock.to_frames(ch.get("in"))
                pout = self.clock.to_frames(ch.get("out"))
                prod = self.producers.get(ch.get("producer"))
                if prod is not None and prop(prod, "set.test_image") == "1":  # audio-only instance
                    prev = None
                    pos += pout - pin + 1
                    continue
                if prev is not None and prod is not None:
                    pa = self.producers.get(prev.get("producer"))
                    ra, rb = self.resource(pa), self.resource(prod)
                    aout = self.clock.to_frames(prev.get("out"))
                    same = ra and ra == rb
                    if not self.is_bridge(pa) and not self.is_bridge(prod) and \
                            ((same and pin != aout + 1) or (all_cuts and ra and rb)):
                        cuts.append(Cut(len(cuts) + 1, pl, name, prev, ch, pos, rb,
                                        aout - self.clock.to_frames(prev.get("in")) + 1, pout - pin + 1))
                prev = ch
                pos += pout - pin + 1
        return cuts

    # ---- edits

    def new_bridge_producer(self, cut, path, nframes, has_audio):
        uid = f"glidecut{int(time.time() * 1000) % 10**9}_{cut.index}"
        length = self.clock.fmt(nframes)
        out = self.clock.fmt(nframes - 1)
        base_props = {
            "length": length,
            "eof": "pause",
            "resource": path,
            "mlt_service": "avformat-novalidate",
            "seekable": "1",
            "video_index": "0",
            "audio_index": "1" if has_audio else "-1",
            "glidecut": "1",
        }
        elems = []
        if self.kind == "kdenlive":
            ids = [int(v) for el in self.root.iter() if el.tag in ("producer", "chain")
                   for v in [prop(el, "kdenlive:id")] if v and v.lstrip("-").isdigit()]
            kid = str(max(ids + [1]) + 1)
            import uuid

            kprops = {**base_props, "kdenlive:id": kid, "kdenlive:control_uuid": "{%s}" % uuid.uuid4(), "kdenlive:clipname": f"{TAG} bridge {cut.index}",
                      "kdenlive:clip_type": "3" if has_audio else "2", "kdenlive:folderid": "-1",
                      "kdenlive:duration": length}
            master = ET.Element("producer", id=uid + "_bin", **{"in": self.clock.fmt(0), "out": out})
            for k, v in kprops.items():
                set_prop(master, k, v)
            inst = ET.Element("producer", id=uid, **{"in": self.clock.fmt(0), "out": out})
            for k, v in kprops.items():
                set_prop(inst, k, v)
            set_prop(inst, "set.test_audio", "1")  # video-track instance: no audio
            set_prop(inst, "set.test_image", "0")
            elems = [master, inst]
            mb = next((pl for pl in self.root.findall("playlist") if pl.get("id") == "main_bin"), None)
            if mb is not None:
                ET.SubElement(mb, "entry", producer=master.get("id"), **{"in": self.clock.fmt(0), "out": out})
        else:
            el = ET.Element("producer", id=uid, **{"in": self.clock.fmt(0), "out": out})
            for k, v in base_props.items():
                set_prop(el, k, v)
            if self.kind == "shotcut":
                set_prop(el, "shotcut:caption", f"{TAG} bridge {cut.index}")
            elems = [el]
        # producers must precede the first playlist that references them
        first_pl = next(i for i, el in enumerate(self.root) if el.tag == "playlist")
        for k, e in enumerate(elems):
            self.root.insert(first_pl + k, e)
            self.producers[e.get("id")] = e
        return elems[-1].get("id"), (prop(elems[-1], "kdenlive:id") if self.kind == "kdenlive" else None)

    def save(self, path):
        ET.indent(self.tree, space="  ") if hasattr(ET, "indent") else None
        self.tree.write(path, encoding="utf-8", xml_declaration=True)


# --------------------------------------------------------------------------- media


class Media:
    def __init__(self, ffmpeg, ffprobe, fps):
        self.ffmpeg, self.ffprobe, self.fps = ffmpeg, ffprobe, fps
        self._probe = {}

    def probe(self, path):
        if path not in self._probe:
            out = run([self.ffprobe, "-v", "error", "-show_streams", "-of", "json", path])
            streams = json.loads(out)["streams"]
            self._probe[path] = {
                "audio": next((s for s in streams if s.get("codec_type") == "audio"), None),
                "video": next((s for s in streams if s.get("codec_type") == "video"), None),
            }
        return self._probe[path]

    def frame(self, path, k):
        """Decode source frame k (project frame rate) as float RGB."""
        t = max(0.0, (k - 0.5) / float(self.fps))
        data = run([self.ffmpeg, "-v", "error", "-ss", f"{t:.6f}", "-i", path, "-frames:v", "1",
                    "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "-"])
        return parse_ppm(data)[0]

    def encode(self, frames, out, audio_src, a_range, b_range):
        """frames: float RGB list.  a_range/b_range: (first_frame, count) of source audio."""
        h, w = frames[0].shape[:2]
        fr = f"{self.fps.numerator}/{self.fps.denominator}"
        cmd = [self.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", fr, "-i", "-"]
        fc = []
        if audio_src:
            n = 1
            for first, count in (a_range, b_range):
                if count > 0:
                    cmd += ["-ss", f"{first / float(self.fps):.6f}", "-t", f"{count / float(self.fps):.6f}",
                            "-i", audio_src]
                    fc.append(f"[{n}:a:0]")
                    n += 1
        if fc:
            cmd += ["-filter_complex", "".join(fc) + f"concat=n={len(fc)}:v=0:a=1[a]",
                    "-map", "0:v", "-map", "[a]", "-c:a", "pcm_s16le"]
        cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le",
                "-vendor", "apl0", "-frames:v", str(len(frames)), out]
        raw = b"".join(np.clip(f * 255 + 0.5, 0, 255).astype(np.uint8).tobytes() for f in frames)
        run(cmd, raw)


# --------------------------------------------------------------------------- main flow


def process(project_path, *, frames=6, engine="auto", model=None, cuts=None, at=None, all_cuts=False,
            in_place=False, out_path=None, ffmpeg=None, log=print, dry_run=False):
    pr = Project(project_path)
    found = pr.find_cuts(all_cuts=all_cuts)
    if at is not None:
        f = pr.clock.to_frames(at)
        found = [min(found, key=lambda c: abs(c.timeline - f))] if found else []
    elif cuts:
        found = [c for c in found if c.index in cuts]
    if not found:
        log("No jump cuts found (two clips of the same file touching on a video track).")
        return None
    log(f"{pr.kind} project, {float(pr.fps):.3f} fps, {len(found)} cut(s) to smooth")
    if dry_run:
        for c in found:
            log(f"  #{c.index} {c.track_name} at {pr.clock.fmt(c.timeline)}  {os.path.basename(c.resource)}")
        return None

    ff = find_tool("ffmpeg", ffmpeg)
    fp = find_tool("ffprobe", os.path.dirname(ff))
    media = Media(ff, fp, pr.fps)
    bridges_dir = os.path.join(os.path.dirname(pr.path), "glidecut_bridges")
    os.makedirs(bridges_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(pr.path))[0]

    for c in found:
        a_in, a_out = pr.clock.to_frames(c.a.get("in")), pr.clock.to_frames(c.a.get("out"))
        b_in, b_out = pr.clock.to_frames(c.b.get("in")), pr.clock.to_frames(c.b.get("out"))
        plan = plan_cut(c.timeline, frames, len_a=c.len_a, len_b=c.len_b)
        new_a_out, new_b_in = a_out - plan.take_a, b_in + plan.take_b
        src_a = pr.resource(pr.producers[c.a.get("producer")])
        src_b = c.resource
        log(f"#{c.index} {c.track_name} at {pr.clock.fmt(c.timeline)}: {plan.frames} frames "
            f"(-{plan.take_a} / +{plan.take_b})")
        img_a = media.frame(src_a, new_a_out)
        img_b = media.frame(src_b, new_b_in)
        if img_a.shape != img_b.shape:
            raise RuntimeError("the two sides of the cut have different frame sizes")
        imgs, info = bridge_frames(img_a, img_b, times=plan.times(), engine=engine, model=model,
                                   log=lambda m: log("   " + m))
        out = os.path.join(bridges_dir, f"{stem}_cut{c.index}_{pr.clock.fmt(c.timeline).replace(':', '-')}.mov")
        has_audio = src_a == src_b and media.probe(src_a)["audio"] is not None
        media.encode(imgs, out, src_a if has_audio else None,
                     (new_a_out + 1, plan.take_a), (b_in, plan.take_b))
        rel = os.path.relpath(out, pr.base) if pr.kind != "mlt" else out
        rel = rel.replace("\\", "/")
        pid, kid = pr.new_bridge_producer(c, rel, plan.frames, has_audio)
        c.a.set("out", pr.clock.fmt(new_a_out))
        c.b.set("in", pr.clock.fmt(new_b_in))
        kids = list(c.playlist)
        entry = ET.Element("entry", producer=pid, **{"in": pr.clock.fmt(0), "out": pr.clock.fmt(plan.frames - 1)})
        if kid:
            set_prop(entry, "kdenlive:id", kid)
        c.playlist.insert(kids.index(c.b), entry)
        log(f"   {info['engine']} in {info['seconds']} s -> {os.path.basename(out)}")

    if in_place:
        bak = pr.path + f".{time.strftime('%Y%m%d-%H%M%S')}.bak"
        shutil.copy2(pr.path, bak)
        target = pr.path
        log(f"backup: {bak}")
    else:
        root, ext = os.path.splitext(pr.path)
        target = out_path or f"{root}.glidecut{ext}"
    pr.save(target)
    log(f"saved: {target}")
    return target


def parse_cuts(s):
    return {int(x) for x in s.split(",") if x.strip()} if s else None


def gui():
    import threading
    import tkinter as tk
    from tkinter import filedialog, scrolledtext

    w = tk.Tk()
    w.title("Glidecut for Kdenlive / Shotcut")
    path = tk.StringVar()
    frames = tk.IntVar(value=6)
    engine = tk.StringVar(value="auto")
    model = tk.StringVar(value=os.environ.get("GLIDECUT_MODEL", ""))
    inplace = tk.BooleanVar(value=False)
    row = 0
    for label, var, browse in (("Project", path, [("Projects", "*.kdenlive *.mlt")]),
                               ("RIFE model (optional)", model, [("ONNX", "*.onnx")])):
        tk.Label(w, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        tk.Entry(w, textvariable=var, width=60).grid(row=row, column=1, padx=6)
        tk.Button(w, text="...", command=lambda v=var, b=browse: v.set(filedialog.askopenfilename(filetypes=b) or v.get())
                  ).grid(row=row, column=2, padx=6)
        row += 1
    tk.Label(w, text="Frames").grid(row=row, column=0, sticky="w", padx=6)
    tk.Spinbox(w, from_=1, to=48, textvariable=frames, width=5).grid(row=row, column=1, sticky="w", padx=6)
    row += 1
    tk.Label(w, text="Engine").grid(row=row, column=0, sticky="w", padx=6)
    tk.OptionMenu(w, engine, "auto", "rife", "cvflow", "flow", "dissolve").grid(row=row, column=1, sticky="w", padx=6)
    row += 1
    tk.Checkbutton(w, text="Overwrite project (keeps a .bak copy)", variable=inplace).grid(
        row=row, column=1, sticky="w", padx=6)
    row += 1
    out = scrolledtext.ScrolledText(w, width=90, height=14)
    out.grid(row=row + 1, column=0, columnspan=3, padx=6, pady=6)

    def log(m):
        w.after(0, lambda: (out.insert("end", m + "\n"), out.see("end")))

    def go(dry):
        def work():
            try:
                process(path.get(), frames=frames.get(), engine=engine.get(), model=model.get() or None,
                        in_place=inplace.get(), log=log, dry_run=dry)
            except BaseException as e:  # noqa: BLE001
                log(f"ERROR: {e}")
        threading.Thread(target=work, daemon=True).start()

    tk.Button(w, text="List cuts", command=lambda: go(True)).grid(row=row, column=0, pady=4)
    tk.Button(w, text="Smooth all jump cuts", command=lambda: go(False)).grid(row=row, column=1, pady=4)
    w.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Smooth jump cuts in Kdenlive / Shotcut projects")
    ap.add_argument("project", nargs="?")
    ap.add_argument("--list", action="store_true", help="only list the jump cuts")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--engine", default="auto", choices=["auto", "rife", "cvflow", "flow", "dissolve"])
    ap.add_argument("--model", default=os.environ.get("GLIDECUT_MODEL"), help="RIFE .onnx for the AI engine")
    ap.add_argument("--cuts", help="only these cut numbers (from --list), e.g. 1,3")
    ap.add_argument("--at", help="only the cut nearest this time (HH:MM:SS.mmm or frames)")
    ap.add_argument("--all-cuts", action="store_true", help="also cuts between different files")
    ap.add_argument("--in-place", action="store_true", help="overwrite the project (a .bak is kept)")
    ap.add_argument("--out", help="output project path")
    ap.add_argument("--ffmpeg", help="ffmpeg executable or folder")
    a = ap.parse_args(argv)
    if not a.project:
        return gui()
    process(a.project, frames=a.frames, engine=a.engine, model=a.model, cuts=parse_cuts(a.cuts), at=a.at,
            all_cuts=a.all_cuts, in_place=a.in_place, out_path=a.out, ffmpeg=a.ffmpeg, dry_run=a.list)
    return 0


if __name__ == "__main__":
    sys.exit(main())
