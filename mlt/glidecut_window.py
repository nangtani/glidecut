#!/usr/bin/env python3
"""Glidecut companion window for Shotcut and Kdenlive.

Keep this window open next to your editor.  It follows the project Shotcut or
Kdenlive has open (or one you pick), and every time you save (Ctrl+S, no need to
close anything) it finds the jump cuts and makes a bridge clip for each one in
the background.

Each bridge starts exactly on its cut and covers the first frames of the
incoming clip.  Drag it onto the track ABOVE the cut (V2) and let it snap to the
cut: your clips on V1 stay untouched, the bridge just plays over them.  Delete
the bridge clip to undo.  The bridge is silent, so the soundtrack is unchanged.

  python glidecut_window.py                  # the window
  python glidecut_window.py --once [project] # make the bridges once, no window
  python glidecut_window.py --watch [project]# keep watching, no window

Bridges are written to "glidecut_bridges" next to the project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import glidecut_mlt as gm  # noqa: E402
from glidecut import bridge_frames  # noqa: E402
from glidecut.core import CutPlan, resolve_engine  # noqa: E402

APP = "Glidecut for Shotcut and Kdenlive"
EDITORS = ("shotcut", "kdenlive")

# --------------------------------------------------------------------------- settings


def _config_dir():
    if os.name == "nt":
        return os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Glidecut")
    return os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config")), "glidecut")


SETTINGS_FILE = os.path.join(_config_dir(), "window.json")
OLD_SETTINGS_FILE = os.path.join(_config_dir(), "shotcut.json")  # before Kdenlive support
DEFAULTS = {"frames": 6, "engine": "auto", "all_cuts": True, "follow": True, "project": "",
            "ffmpeg": "", "model": "", "on_top": True}


def load_settings():
    s = dict(DEFAULTS)
    for f in (SETTINGS_FILE, OLD_SETTINGS_FILE):
        try:
            with open(f, encoding="utf-8") as fh:
                s.update(json.load(fh))
            break
        except (OSError, ValueError):
            continue
    return s


def save_settings(s):
    try:
        os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
    except OSError:
        pass


# --------------------------------------------------------------------------- finding the editor


_running_cache = [0.0, []]


def running_editors():
    """Shotcut / Kdenlive processes: [{"name", "path", "title", "cmd"}].  Cached for 5 s."""
    now = time.monotonic()
    if now - _running_cache[0] < 5:
        return _running_cache[1]
    found = []
    try:
        if os.name == "nt":
            ps = ("$o=@(); foreach($n in 'shotcut','kdenlive'){ foreach($p in "
                  "(Get-Process $n -ErrorAction SilentlyContinue)){ $c=(Get-CimInstance Win32_Process "
                  "-Filter \"ProcessId=$($p.Id)\").CommandLine; $o+=[pscustomobject]@{name=$n;"
                  "path=$p.Path;title=$p.MainWindowTitle;cmd=$c} } }; ConvertTo-Json -InputObject $o -Compress")
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                                 text=True, timeout=20,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
            data = json.loads(out) if out else []
            found = [d for d in (data if isinstance(data, list) else [data]) if d.get("path")]
        else:
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    exe = os.readlink(f"/proc/{pid}/exe")
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
                except OSError:
                    continue
                name = os.path.basename(exe).lower()
                if name in EDITORS:
                    found.append({"name": name, "path": exe, "title": "", "cmd": args})
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    _running_cache[:] = [now, found]
    return found


def _cmd_projects(cmd, ext):
    """Project files named on an editor's command line (string on Windows, list on Linux)."""
    if isinstance(cmd, str):
        import shlex
        try:
            args = shlex.split(cmd, posix=False)
        except ValueError:
            args = cmd.split()
        args = [a.strip('"') for a in args]
    else:
        args = list(cmd or [])
    return [os.path.normpath(a) for a in args if a.lower().endswith(ext) and os.path.isfile(a)]


def _shotcut_data_dirs():
    if os.name == "nt":
        yield os.path.join(os.environ.get("LOCALAPPDATA", ""), "Meltytech", "Shotcut")
    else:
        yield os.path.expanduser("~/.local/share/Meltytech/Shotcut")
        yield os.path.expanduser("~/.var/app/org.shotcut.Shotcut/data/Meltytech/Shotcut")  # Flatpak
        yield os.path.expanduser("~/snap/shotcut/current/.local/share/Meltytech/Shotcut")


def shotcut_current_project():
    """The project Shotcut opened or saved last (top of its recent-projects list)."""
    for d in _shotcut_data_dirs():
        ini = os.path.join(d, "recent.ini")
        try:
            with open(ini, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("projects="):
                        for p in line.split("=", 1)[1].split(","):
                            p = p.strip().strip('"')
                            if p and os.path.isfile(p) and "__untitled__" not in p:
                                return os.path.normpath(p)
        except OSError:
            continue
    return None


def _kdenlive_rc_files():
    if os.name == "nt":
        yield os.path.join(os.environ.get("LOCALAPPDATA", ""), "kdenliverc")
    else:
        yield os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config")), "kdenliverc")
        yield os.path.expanduser("~/.var/app/org.kde.kdenlive/config/kdenliverc")  # Flatpak
        yield os.path.expanduser("~/snap/kdenlive/current/.config/kdenliverc")


def kdenlive_recent_projects():
    """Kdenlive's recent projects, oldest first (it adds each one it opens at the end)."""
    import re
    entries = []
    for rc in _kdenlive_rc_files():
        try:
            with open(rc, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        section = None
        for line in lines:
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                continue
            m = re.match(r"File(\d+)(\[\$e\])?=(.*)", line)
            if section == "Recent Files" and m:
                p = m.group(3).strip()
                if m.group(2):  # "[$e]": KDE expands $HOME and other variables
                    p = os.path.expandvars(p.replace("$HOME", os.path.expanduser("~")))
                if p.startswith("file://"):
                    p = p[7:]
                if p and os.path.isfile(p):
                    entries.append((int(m.group(1)), os.path.normpath(p)))
        if entries:
            break
    return [p for _, p in sorted(entries)]


def kdenlive_current_project(procs=None):
    """The project Kdenlive has open: its window title names it; else the newest recent one."""
    procs = [p for p in (running_editors() if procs is None else procs) if p["name"] == "kdenlive"]
    cands = kdenlive_recent_projects()
    for p in procs:
        cands += _cmd_projects(p.get("cmd"), ".kdenlive")  # opened from Explorer / command line
    if not cands:
        return None
    for p in procs:
        # title looks like "talk / 1920x1080 25fps - Kdenlive" (with a * when unsaved)
        stem = (p.get("title") or "").split(" / ")[0].replace("*", "").strip()
        if stem and " - Kdenlive" in (p.get("title") or ""):
            named = [c for c in cands if os.path.splitext(os.path.basename(c))[0] == stem]
            if named:
                return named[-1]
    return cands[-1]


def current_project():
    """The project to follow: the one open in a running Shotcut or Kdenlive (the more recently
    saved one if both run); with neither running, the more recently saved of their last projects."""
    procs = running_editors()
    running = {p["name"] for p in procs}
    found = {"shotcut": shotcut_current_project(), "kdenlive": kdenlive_current_project(procs)}
    pick = [p for ed, p in found.items() if p and (ed in running or not running)]
    if not pick:
        return None
    return max(pick, key=lambda p: os.path.getmtime(p) if os.path.isfile(p) else 0)


def editor_program_dirs():
    """Folders of running Shotcut / Kdenlive (each ships ffmpeg and ffprobe next to itself)."""
    return [(p["name"], os.path.dirname(p["path"])) for p in running_editors()]


def find_ffmpeg(settings, log=print):
    """ffmpeg path: saved setting, then a running Shotcut or Kdenlive, then the usual places."""
    exe = "ffmpeg" + (".exe" if os.name == "nt" else "")
    saved = settings.get("ffmpeg")
    if saved and os.path.isfile(saved):
        return saved
    for name, d in editor_program_dirs():
        if os.path.isfile(os.path.join(d, exe)):
            settings["ffmpeg"] = os.path.join(d, exe)
            save_settings(settings)
            log(f"Using {name.capitalize()}'s ffmpeg: {d}")
            return settings["ffmpeg"]
    try:
        return gm.find_tool("ffmpeg")
    except SystemExit:
        return None


def find_model(settings):
    for m in (settings.get("model"), os.environ.get("GLIDECUT_MODEL")):
        if m and os.path.isfile(m):
            return m
    for d in (os.path.join(HERE, "models"), os.path.join(HERE, "..", "models")):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith(".onnx"):
                    return os.path.normpath(os.path.join(d, f))
    return None


def ai_status(model):
    try:
        eng = resolve_engine("auto", model)
    except Exception:  # noqa: BLE001
        eng = "flow"
    if eng == "rife":
        return "AI on (RIFE)"
    try:
        import onnxruntime  # noqa: F401
        have_ort = True
    except ImportError:
        have_ort = False
    if not have_ort:
        return "AI off: onnxruntime not installed (using flow)"
    return "AI off: no RIFE model found (using flow)"


# --------------------------------------------------------------------------- bridges


@dataclass
class Bridge:
    cut: gm.Cut
    frames: int
    label: str  # e.g. "V1 00:00:01:11"
    path: str
    signature: str
    status: str = "waiting"  # waiting / making / ready / error
    note: str = ""


def shotcut_timecode(frames, fps):
    r = max(1, round(float(fps)))
    s, ff = divmod(frames, r)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def plan_after(cut: gm.Cut, frames: int) -> CutPlan:
    """Bridge that starts exactly on the cut: it covers the first frames of B."""
    n = max(1, min(frames, cut.len_b - 1))
    if cut.len_b < 2:
        raise ValueError("the clip after the cut is too short")
    return CutPlan(cut=cut.timeline, frames=n, take_a=0, take_b=n)


def list_bridges(pr: gm.Project, frames, engine, all_cuts):
    out_dir = os.path.join(os.path.dirname(pr.path), "glidecut_bridges")
    stem = os.path.splitext(os.path.basename(pr.path))[0]
    res = []
    for c in pr.find_cuts(all_cuts=all_cuts):
        src_a = pr.resource(pr.producers[c.a.get("producer")])
        if any("glidecut_bridges" in r.replace("\\", "/").split("/") for r in (src_a, c.resource)):
            continue  # a bridge that was dropped onto a track is not a cut
        try:
            plan = plan_after(c, frames)
        except ValueError as e:
            b = Bridge(c, 0, "", "", "", "error", str(e))
            res.append(b)
            continue
        src_a = pr.resource(pr.producers[c.a.get("producer")])
        key = json.dumps([src_a, c.a.get("out"), c.resource, c.b.get("in"),
                          plan.frames, engine, str(pr.fps)])
        sig = hashlib.sha1(key.encode()).hexdigest()[:8]
        tc = shotcut_timecode(c.timeline, pr.fps)
        name = f"{stem}_{c.track_name}_{tc.replace(':', '-')}_{plan.frames}f_{sig}.mov"
        res.append(Bridge(c, plan.frames, f"{c.track_name} {tc}", os.path.join(out_dir, name), sig,
                          "ready" if os.path.isfile(os.path.join(out_dir, name)) else "waiting"))
    return res


def make_bridge(pr: gm.Project, b: Bridge, media: gm.Media, engine, model, log=print):
    c = b.cut
    a_out = pr.clock.to_frames(c.a.get("out"))
    b_in = pr.clock.to_frames(c.b.get("in"))
    plan = plan_after(c, b.frames)
    src_a = pr.resource(pr.producers[c.a.get("producer")])
    img_a = media.frame(src_a, a_out)  # last frame shown before the cut
    img_b = media.frame(c.resource, b_in + plan.take_b)  # first real frame after the bridge
    if img_a.shape != img_b.shape:
        raise RuntimeError("the two sides of the cut have different frame sizes")
    imgs, info = bridge_frames(img_a, img_b, times=plan.times(), engine=engine, model=model,
                               log=lambda m: log("   " + m))
    os.makedirs(os.path.dirname(b.path), exist_ok=True)
    tmp = b.path[:-4] + ".part.mov"
    media.encode(imgs, tmp, None, (0, 0), (0, 0))  # silent: V1 keeps the sound
    os.replace(tmp, b.path)
    return info


NO_FFMPEG = "needs Shotcut or Kdenlive running (for its ffmpeg), or pick its program folder"


def make_all(project, settings, log=print, on_update=None):
    """Make every missing bridge for `project`.  Returns the Bridge list."""
    pr = gm.Project(project)
    model = find_model(settings)
    engine = settings.get("engine", "auto")
    bridges = list_bridges(pr, int(settings.get("frames", 6)), engine, settings.get("all_cuts", True))
    if on_update:
        on_update(bridges)
    todo = [b for b in bridges if b.status == "waiting"]
    if not todo:
        return bridges
    ff = find_ffmpeg(settings, log)
    if not ff:
        for b in todo:
            b.status, b.note = "error", NO_FFMPEG
        if on_update:
            on_update(bridges)
        return bridges
    media = gm.Media(ff, gm.find_tool("ffprobe", os.path.dirname(ff)), pr.fps)
    for b in todo:
        b.status = "making"
        if on_update:
            on_update(bridges)
        try:
            info = make_bridge(pr, b, media, engine, model, log)
            b.status, b.note = "ready", f"{info['engine']}, {info['seconds']} s"
            log(f"{b.label}: bridge ready ({b.note}) -> {os.path.basename(b.path)}")
        except Exception as e:  # noqa: BLE001
            b.status, b.note = "error", str(e)
            log(f"{b.label}: ERROR {e}")
        if on_update:
            on_update(bridges)
    return bridges


# --------------------------------------------------------------------------- watcher


class Watcher:
    """Polls the project file; when it changes, makes the missing bridges."""

    def __init__(self, settings, log=print, on_update=None, on_project=None):
        self.s = settings
        self.log = log
        self.on_update = on_update
        self.on_project = on_project
        self.project = None
        self.stamp = None
        self.busy = False
        self.force = False

    def current(self):
        if self.s.get("follow"):
            return current_project()
        p = self.s.get("project")
        return p if p and os.path.isfile(p) else None

    def tick(self):
        p = self.current()
        if p != self.project:
            self.project, self.stamp = p, None
            if self.on_project:
                self.on_project(p)
        if not p or self.busy:
            return False
        try:
            st = os.stat(p)
        except OSError:
            return False
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp == self.stamp and not self.force:
            return False
        self.stamp, self.force, self.busy = stamp, False, True
        try:
            bridges = make_all(p, self.s, self.log, self.on_update)
            if any(b.note == NO_FFMPEG for b in bridges):
                self.stamp = None  # try again on the next tick: the editor may start any moment
                time.sleep(4)
        except Exception as e:  # noqa: BLE001
            self.log(f"Could not read {os.path.basename(p)}: {e}")
        finally:
            self.busy = False
        return True


# --------------------------------------------------------------------------- window


def open_in_files(path):
    if os.name == "nt":
        if os.path.isfile(path):
            subprocess.Popen(["explorer", "/select,", path])
        else:
            os.startfile(path if os.path.isdir(path) else os.path.dirname(path))  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", path if os.path.isdir(path) else os.path.dirname(path)])


def gui():
    import tkinter as tk
    from tkinter import filedialog, ttk

    s = load_settings()
    w = tk.Tk()
    w.title(APP)
    w.minsize(520, 300)
    w.attributes("-topmost", bool(s.get("on_top")))

    project_var = tk.StringVar(value="(looking for the Shotcut or Kdenlive project...)")
    frames_var = tk.IntVar(value=int(s["frames"]))
    all_var = tk.BooleanVar(value=bool(s["all_cuts"]))
    follow_var = tk.BooleanVar(value=bool(s["follow"]))
    top_var = tk.BooleanVar(value=bool(s["on_top"]))
    status_var = tk.StringVar(value=ai_status(find_model(s)))

    top = ttk.Frame(w, padding=6)
    top.pack(fill="x")
    ttk.Label(top, text="Project:").grid(row=0, column=0, sticky="w")
    ttk.Label(top, textvariable=project_var, width=60).grid(row=0, column=1, columnspan=3, sticky="w")

    def pick():
        p = filedialog.askopenfilename(filetypes=[("Shotcut or Kdenlive project", "*.mlt *.kdenlive")])
        if p:
            s["project"], s["follow"] = os.path.normpath(p), False
            follow_var.set(False)
            save_settings(s)
            watcher.force = True

    ttk.Button(top, text="Choose...", command=pick).grid(row=0, column=4, padx=4)
    ttk.Checkbutton(top, text="Follow the project open in Shotcut or Kdenlive", variable=follow_var,
                    command=lambda: (s.update(follow=follow_var.get()), save_settings(s))
                    ).grid(row=1, column=1, columnspan=3, sticky="w")

    opts = ttk.Frame(w, padding=(6, 0))
    opts.pack(fill="x")
    ttk.Label(opts, text="Frames:").pack(side="left")

    def frames_changed(*_):
        try:
            n = int(frames_var.get())
        except (tk.TclError, ValueError):
            return
        if 1 <= n <= 48 and n != s["frames"]:
            s["frames"] = n
            save_settings(s)
            watcher.force = True

    sp = ttk.Spinbox(opts, from_=1, to=48, width=4, textvariable=frames_var, command=frames_changed)
    sp.bind("<FocusOut>", frames_changed)
    sp.bind("<Return>", frames_changed)
    sp.pack(side="left", padx=(2, 12))
    ttk.Checkbutton(opts, text="Also cuts between different files", variable=all_var,
                    command=lambda: (s.update(all_cuts=all_var.get()), save_settings(s),
                                     setattr(watcher, "force", True))).pack(side="left")
    ttk.Checkbutton(opts, text="Keep on top", variable=top_var,
                    command=lambda: (s.update(on_top=top_var.get()), save_settings(s),
                                     w.attributes("-topmost", top_var.get()))).pack(side="right")

    cols = ("cut", "frames", "status", "file")
    tree = ttk.Treeview(w, columns=cols, show="headings", height=7)
    for c, label, width in (("cut", "Cut", 130), ("frames", "Frames", 60),
                            ("status", "Status", 170), ("file", "Bridge clip", 300)):
        tree.heading(c, text=label)
        tree.column(c, width=width, anchor="w")
    tree.pack(fill="both", expand=True, padx=6, pady=4)
    rows = {}

    def show(bridges):
        def do():
            tree.delete(*tree.get_children())
            rows.clear()
            if not bridges:
                tree.insert("", "end", values=("No jump cuts found", "", "", ""))
            for b in bridges:
                st = {"ready": "ready - drag onto V2", "making": "making...", "waiting": "waiting",
                      "error": "error"}[b.status]
                if b.note and b.status != "making":
                    st += f" ({b.note})"
                iid = tree.insert("", "end", values=(b.label, b.frames or "", st, os.path.basename(b.path)))
                rows[iid] = b
        w.after(0, do)

    btns = ttk.Frame(w, padding=6)
    btns.pack(fill="x")

    def selected_path():
        sel = tree.selection()
        b = rows.get(sel[0]) if sel else None
        if b and b.path:
            return b.path
        if watcher.project:
            return os.path.join(os.path.dirname(watcher.project), "glidecut_bridges")
        return None

    def reveal():
        p = selected_path()
        if p:
            if not os.path.exists(p):
                p = os.path.dirname(p)
            if os.path.exists(p):
                open_in_files(p)

    tree.bind("<Double-1>", lambda e: reveal())
    ttk.Button(btns, text="Show in folder", command=reveal).pack(side="left")
    ttk.Button(btns, text="Check now", command=lambda: setattr(watcher, "force", True)).pack(side="left", padx=6)

    def pick_shotcut():
        d = filedialog.askdirectory(title="Shotcut's or Kdenlive's program folder (where shotcut.exe or kdenlive.exe is)")
        exe = os.path.join(d, "ffmpeg" + (".exe" if os.name == "nt" else "")) if d else ""
        if exe and os.path.isfile(exe):
            s["ffmpeg"] = os.path.normpath(exe)
            save_settings(s)
            log(f"Using ffmpeg from {d}")
            watcher.force = True
        elif d:
            log(f"No ffmpeg in {d}: pick the folder that has shotcut.exe or kdenlive.exe in it.")

    ttk.Button(btns, text="Program folder...", command=pick_shotcut).pack(side="left")
    ttk.Label(btns, textvariable=status_var).pack(side="right")

    logbox = tk.Text(w, height=5, wrap="word", state="disabled")
    logbox.pack(fill="x", padx=6, pady=(0, 6))

    def log(m):
        def do():
            logbox.configure(state="normal")
            logbox.insert("end", time.strftime("%H:%M:%S ") + m + "\n")
            logbox.see("end")
            logbox.configure(state="disabled")
        w.after(0, do)

    def on_project(p):
        w.after(0, lambda: project_var.set(p or "(no project: open or save one in Shotcut or Kdenlive)"))
        if p:
            log(f"Watching {p}. Save in the editor (Ctrl+S) to update the bridges.")

    watcher = Watcher(s, log, show, on_project)

    def loop():
        while True:
            try:
                watcher.tick()
            except Exception as e:  # noqa: BLE001
                log(f"ERROR {e}")
            time.sleep(1.0)

    threading.Thread(target=loop, daemon=True).start()
    log("Bridges start on the cut: drag each one onto the track above the cut (V2) "
        "and let it snap to the cut.")
    w.mainloop()


# --------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=APP)
    ap.add_argument("project", nargs="?", help="Shotcut .mlt or Kdenlive .kdenlive (default: the one open in the editor)")
    ap.add_argument("--once", action="store_true", help="make the bridges once, no window")
    ap.add_argument("--watch", action="store_true", help="keep making bridges on every save, no window")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--engine", choices=["auto", "rife", "cvflow", "flow", "dissolve"])
    ap.add_argument("--model")
    ap.add_argument("--ffmpeg", help="ffmpeg executable or folder")
    ap.add_argument("--same-file-only", action="store_true", help="ignore cuts between different files")
    a = ap.parse_args(argv)
    if not (a.once or a.watch):
        return gui()
    s = load_settings()
    for k in ("frames", "engine", "model"):
        if getattr(a, k):
            s[k] = getattr(a, k)
    if a.ffmpeg:
        s["ffmpeg"] = gm.find_tool("ffmpeg", a.ffmpeg)
    if a.same_file_only:
        s["all_cuts"] = False
    if a.project:
        s["project"], s["follow"] = os.path.abspath(a.project), False
    print(ai_status(find_model(s)))
    if a.once:
        p = s["project"] if not s["follow"] else current_project()
        if not p:
            raise SystemExit("no project: pass one, or open/save one in Shotcut or Kdenlive")
        bridges = make_all(p, s)
        if not bridges:
            print("No jump cuts found.")
        for b in bridges:
            print(f"{b.label}: {b.status} {b.note} {b.path}")
        return 0 if all(b.status == "ready" for b in bridges) else 1
    w = Watcher(s, on_project=lambda p: print(f"Watching {p}"))
    while True:
        w.tick()
        time.sleep(1.0)


if __name__ == "__main__":
    sys.exit(main())
