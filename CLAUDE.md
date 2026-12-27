# Glidecut: notes for Claude

Hides jump cuts in talking-head video by replacing a few frames either side of the cut
with generated in-between frames. One engine, three front ends. Repo:
github.com/nangtani/glidecut (public, MIT, branch `main`). README.md is the user guide; this
file is the working context.

## Owner and setup

- The maintainer is not a developer: explain plainly, and say what was tested and what wasn't.
- Main test machine: Windows 11, 4-core laptop CPU, Intel integrated graphics, **no GPU**.
  Everything must run on CPU. It must also stay Linux-ready (paths, `.sh` launcher, LF endings).
- Machine-specific tool paths (Blender, Kdenlive, Shotcut, FilmCraft) live in
  `CLAUDE.local.md`, which is git-ignored.

## Layout

- `engine/glidecut/`: the engine and the **only source of truth**. It is pure numpy;
  onnxruntime and OpenCV are optional.
  - `core.py`: `plan_cut` (the bridge is centred on the cut: `ceil(N/2)` frames off the
    end of A, `floor(N/2)` off the start of B; key frames are the last kept frame of A and
    the first kept frame of B; `t = i/(N+1)`) and `bridge_frames`.
  - `flow.py`: numpy pyramidal Lucas-Kanade (or OpenCV DIS), Super-SloMo-style
    intermediate flows, plus `flow_trust`. Wherever the two flow directions disagree or the
    matched brightness differs, it blends to a dissolve. If under 15% of the frame is
    trusted, the whole bridge becomes a dissolve.
  - `rife.py`: RIFE v4.x ONNX through onnxruntime. Supported input layouts: 3 separate
    inputs, 7-channel, or 6-channel (fixed t=0.5, bisected). The 11-channel layout is
    **not** supported.
  - `__main__.py`: CLI (`engines`, `bridge`) and the JSON-lines helper protocol (`serve`)
    that FilmCraft would call.
- `blender/glide_cut/`: Blender extension (VSE). Its operator is `sequencer.glide_cut`.
- `mlt/glidecut_mlt.py`: edits Kdenlive and Shotcut project files. It writes ProRes
  bridge clips that carry the original audio, and saves `<name>.glidecut.<ext>`.
  `.cmd`/`.sh` launchers create a venv on first run.
- `mlt/glidecut_window.py`: the Glidecut window for Shotcut and Kdenlive (tkinter). Nothing
  can edit a project an editor has open, so it never touches the project: it follows the
  open project, polls the file, and on each save writes a silent ProRes bridge per cut to
  `glidecut_bridges/`.
  - Shotcut's project: first entry of `projects=` in `recent.ini` under its data folder.
  - Kdenlive's project: `[Recent Files]` in `kdenliverc` (`%LOCALAPPDATA%` on Windows,
    `~/.config` on Linux). Newest is the **highest** `FileN`; `[$e]` keys use `$HOME`.
    Kdenlive adds a project there when opened through File > Open, but **not** when opened
    from the command line or Explorer. So the window also reads the running kdenlive.exe's
    command line and matches its window title (`<name> / <profile> - Kdenlive`) to pick one.
    (Checked with Kdenlive 26.12 on 2026-12-21.)
  - If both editors run, it follows the more recently saved project; if neither runs, the
    more recently saved of their last projects.
  - The bridge starts **on** the cut (`CutPlan(take_a=0, take_b=N)`) so it snaps there when
    dragged onto V2. File names carry a hash of the cut, N and engine, so unchanged cuts
    are not remade. Clips from a `glidecut_bridges` folder never count as cuts.
  - ffmpeg comes from the running shotcut.exe's or kdenlive.exe's folder (saved in
    `%APPDATA%\Glidecut\window.json`; the older `shotcut.json` is still read).
  - `glidecut-window.cmd/.sh` install numpy and onnxruntime into the shared `.venv` and add
    a "Glidecut" Start menu / applications-menu entry, removing the older "Glidecut for
    Shotcut" one. They need a Python with tkinter, which Blender's Python lacks.
- `ofx/glidecut_ofx.cpp`: OpenFX plugin prototype (C++17, raw OpenFX C API, RIFE through the
  ONNX Runtime C++ API, no `flow` engine). `ofx/build_ofx.py` makes
  `dist/Glidecut.ofx.bundle`; `build.py` does not build it.
  - Two contexts. Transition: key frames are where the host's `Transition` value is 0 and 1,
    worked out from its slope. The
    bridge is always the whole transition, so the block on the timeline shows what changes (a
    `frames` setting inside a longer transition was tried and rejected by the maintainer). The host picks
    the length. OpenFX has no way to ask for one, so the plugin sets a property of our own,
    `org.filmcraft.PreferredTransitionDuration` (6); the maintainer's FilmCraft fork reads it from
    any plugin and otherwise uses its 30-frame setting. Other hosts ignore it. General: `cutFrame`/`frames`, same split as `plan_cut`; with
    B unconnected, A is one already-cut clip.
  - It must set `kOfxImageEffectFrameVarying` in GetClipPreferences, or Natron reuses one frame.
  - Natron and Nuke hand over linear light, which is converted to sRGB for RIFE (`colour`).
  - onnxruntime.dll is loaded by full path: System32 has an older one.
  - DaVinci Resolve 21.2.2 (checked by exporting a cut): transition times are 0..N-1, values
    (i + 0.5) / N, GetFramesNeeded is never called, and clipGetImage ignores the time asked for
    and returns the current frames. Its scripting can add the transition:
    `item:AddTransition({type="Glidecut", category="ofx", ...})`, run from Workspace > Scripts.
  - Speed: RIFE v4.25 ends in "warp both frames, mix with a mask". The plugin adds the warp grid
    and the mask as model outputs (`kGrid`, `kMask`; appended to the file's bytes in memory), runs
    RIFE at 1/2 (1080p) or 1/4 (4K) size and warps the full-size frames itself. Same error against
    held-back real frames as full size, about 3x faster. `speed` = Full size turns it off. Only
    the plugin does this; `rife.py` still runs at full size.
  - Keyed video: the alpha is warped along the same motion as the colour. It used to only fade,
    which left a ghost outline and white specks round a keyed subject. A RIFE export without
    `kGrid`/`kMask` can still only fade it. The plugin goes on the cut as a transition, with the
    key on both clips.
  - OpenFX only gives a plugin its input frames inside a render call, so it can't make frames
    ahead in Resolve. Resolve's own render cache is the way to get them made in the background.
  - `GLIDECUT_LOG=<file>` records what a host asks for and hands over.
  - Linux: the build uses `-fvisibility=hidden` and `OfxExport` only exports on Windows, so the two
    entry points set their visibility themselves. Without that no host can load the plugin.
  - Natron 2.5.0 on Ubuntu 24.04: both tests pass; in its window the plugin loads, its controls
    appear and a bridge frame shows in the viewer.
  - Not tested: playback and the controls in Resolve's window, Resolve on Linux, other editors,
    Natron's window on Windows.
- `filmcraft/SPEC.md`: proposed `ai_morph_cut` transition for FilmCraft. FilmCraft has no
  plugin host; see storytold/filmcraft#5515 and #5892.
- `build.py`: copies `engine/glidecut` into `blender/glide_cut/` and `mlt/`, then zips
  both into `dist/`. Those copies and `dist/` are git-ignored, so **never edit the copies**.

## Build and test

```
python build.py
"<blender python>" -I tests/test_engine.py
blender --factory-startup --command extension validate dist/glide_cut-0.2.0.zip
blender -b --factory-startup --python tests/test_blender.py -- tests/media/test.mov [engine]
"<blender python>" -I tests/test_rife.py <deps dir> <model.onnx>
python ofx/build_ofx.py
PYTHONPATH=.deps "<blender python>" tests/test_ofx.py <clip A> <clip B> <ffmpeg>
PYTHONPATH=.deps "<blender python>" tests/test_natron.py <natron bin dir> <clip A> <clip B> <ffmpeg>
"<blender python>" -I tests/verify_mlt.py <melt bin dir> <before.mlt|kdenlive> <after> <cut frame> <N>
"<blender python>" -I tests/verify_bridge.py <shotcut or kdenlive bin dir> <project.mlt|kdenlive> <bridge.mov> <cut frame>
```

- `verify_bridge.py` adds the bridge on a V2 track at the cut and renders with melt. In a
  Kdenlive project it adds the track to the sequence tractor (the one with
  `kdenlive:sequenceproperties.*`), in Shotcut to the last tractor.
  Shotcut writes V1's blend transition with `disable=1` while V1 is the only video track;
  melt then ignores V2, so the test removes `disable` (as Shotcut does when V2 exists).
  Passes for both editors; dropping a bridge in either real GUI has not been checked yet.

- OpenFX downloads, unpacked under the git-ignored `.deps/openfx/`: `ofx/` (AcademySoftwareFoundation
  openfx 1.5.1, `openfx-windows-no-cuda-1.5.1.tar.gz`), `ort/` (`onnxruntime-win-x64-1.32.0.zip`)
  and `natron/` (Natron 2.5.0 Windows zip). `tests/xxyy/*.mkv` are the A and B clips.
  On Linux: `openfx-linux-ubuntu-1.5.1.tar.gz`, `onnxruntime-linux-x64-1.32.0.tgz` and
  `Natron-2.5.0-Linux-x86_64-no-installer.tar.xz` (its top folder is the `<natron bin dir>`).
- `test_natron.py` builds a project in one Natron run and renders it in a second, because reader
  settings made by a script don't fully apply in the same run. The first run ends with a crash
  code (Natron's own, it happens without Glidecut too), after the project is saved.
  It also passes on a Natron 2.6 test build (2026-12-20, Linux). That one's default colour config
  lacks the `rec709` its video reader asks for, so the test sets `OCIO` to Natron's `nuke-default`.
- CI (`.github/workflows/ci.yml`) runs on every push: the packages and `test_engine.py` on Linux;
  the OpenFX build, `test_ofx.py` and `test_rife.py` on Linux and Windows; `test_natron.py` with
  Natron 2.5.0 on Linux. Blender, Shotcut and Kdenlive are not tested there.

- The manifest's `[permissions]` text must be 64 characters or fewer, or validate fails.
- `verify_mlt.py` renders both projects with melt and checks four things: same frame count,
  identical audio, the bridge moves steadily from A to B, and every other frame is
  untouched. melt can occasionally hang, so it has a 300 s timeout.
- Test media is not in git. Recreate it with:
  ```
  ffmpeg -f lavfi -i testsrc2=s=640x360:r=25:d=6 -c:v mjpeg -q:v 3 tests/media/test.mov
  ffmpeg -f lavfi -i testsrc2=s=640x360:r=25:d=6 -f lavfi -i sine=f=440:r=48000:d=6 -c:v mjpeg -q:v 3 -c:a pcm_s16le tests/media/test_av.mov
  ```
  Jump-cut test projects (`tests/shotcut_case`, `tests/kdenlive_case`) are git-ignored too.
  Make them by putting one source in two playlist entries with a gap in source time. A
  Kdenlive project should be re-saved by Kdenlive itself so the format is genuine.
- Git-ignored local extras: `.deps/` (onnxruntime 1.32, installed with
  `pip --target`), `models/rife_v4.25.onnx`, and `wheels/` for the AI build.
- `python build.py --ai` also makes `dist/glide_cut-ai-<ver>.zip`. It contains the add-on,
  onnxruntime wheels (Blender installs them at install time) and the model, so the user can
  install one file. `wheels/` holds onnxruntime 1.32.0 cp313 for win_amd64 and
  manylinux_2_28_x86_64, plus flatbuffers, packaging and protobuf (the pure-Python
  wheel). Get them with
  `pip download --only-binary=:all: --python-version 3.13 --platform <tag> onnxruntime==1.32.0`.
  Leave numpy out, because Blender ships its own. Blender 5.2+ only, since that is
  Python 3.13; 4.x is 3.11. Tested by installing into a throwaway profile
  (`BLENDER_USER_RESOURCES` and the other `BLENDER_USER_*` variables pointed at a temp
  folder), then running `tests/test_blender.py` against the installed module.
- The add-on finds its model in this order: the preference, then `$GLIDECUT_MODEL`,
  then a `.onnx` in its own `models/` folder. The sidebar and preferences show
  `ai_status()`: "AI on (RIFE)", or what is missing.
- Names: Blender extension id `glide_cut`; engine package `glidecut`; `GLIDECUT_*`
  environment variables; Kdenlive/Shotcut output `<name>.glidecut.<ext>`. The repo lives in
  the nangtani organisation (Blender add-ons). The code also accepts one older property
  key when reading existing bridges (see `bridge_info` and `is_bridge`); keep it.
- Stretching bigger: Blender clamps a dragged strip edge at the strip's content. So
  `make_bridge` pads the content with `STRETCH_ROOM` (24) hidden copies of the end frames
  on each side, limited by the clips, and trims the visible range with `set_handles`.
  `transform.seq_slide` can't be run from a script (its poll fails even in a real window),
  so a real mouse drag can only be checked by hand. The maintainer confirmed outward and inward
  drags plus Update Bridge work in Blender 5.2 with 0.2.0 (2026-12-19).
- Bridge length in Blender:
  - `Scene.glidecut_frames` is the sidebar's Frames box. It uses get/set storage in
    `scene["glidecut_frames_value"]`, falling back to the `default_frames` preference.
  - The operator's `frames` has `SKIP_SAVE`. It is read in `execute`, not `invoke`
    (background Blender skips `invoke`): when not given, it comes from the box.
  - Stretching: `bridge_plan()` reads the bridge strip's current handles, so the bridge
    can be lopsided (`CutPlan(cut, N, take_a, take_b)`). `sequencer.glide_cut_update`
    regenerates it on the same channel, then deletes the old `bridge_*.png` files.
  - `make_bridge()` is shared by both operators and always writes to a new folder.
- The maintainer's own Blender is 5.2. Their first install was the plain 0.1.0 zip with no
  onnxruntime, so it silently fell back to flow, which looks like a cross-dissolve on
  head moves.

## AI model

RIFE v4.25 from the vs-mlrt GitHub releases (AmusementClub/vs-mlrt, release
`external-models`, `rife_v4.25.7z`, SHA-256 `172fe975…26b8`). Use
`rife_v2/rife_v4.25.onnx` (7-channel input). Hugging Face refused connections from the
test machine. Ask the maintainer before any download.

## Results so far (Dec 2026)

- Synthetic mid-frame error: dissolve 0.050, flow 0.023, RIFE 0.008.
- Time for 6 frames at 1080p on this CPU: flow ~14–19 s, RIFE ~18–23 s. At 640x360 both
  take ~2.4 s.
- Two real clips, compared against FilmCraft's built-in Morph Cut (6 frames, centred):
  - Clip 1: dark scene with a head turn.
  - Clip 2: a locked-off camera on a person talking, with three cuts.
  - **RIFE** was clean on every cut.
  - **FilmCraft Morph Cut** ghosts and breaks up blockily when eyes open or close, or the
    head turns.
  - **flow** is safe but becomes a cross-fade on big head movement.
- Not verified yet: whether Shotcut's GUI opens a processed `.mlt` (its window never
  appeared under automation), and any run on Linux.

## Working rules

- Edit `engine/`, then run `build.py`. Never hand-edit the vendored copies.
- Only touch your own files and the copies in `tests/`. The maintainer's source videos and FilmCraft
  projects are read-only inputs.
- Ask before downloads, and before posting anything to GitHub issues (that is public). For
  issues, draft the text for the maintainer instead.
