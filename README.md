# Glidecut: hide jump cuts with in-between frames

Cut a stretch out of someone talking and Glidecut fills the cut with a few generated
frames that move from the last frame you kept to the next one, like Premiere's Morph
Cut. One engine, three front ends:

| Editor | How it hooks in | Package |
|---|---|---|
| **Blender** 4.2–5.x (VSE) | Real add-on: *Strip > Glidecut* and a *Glidecut* sidebar tab | `dist/glide_cut-0.2.0.zip` |
| **Shotcut** 26.x / **Kdenlive** 26.x | Neither has a plugin API that can make frames. A small window next to the editor makes a bridge clip for each jump cut every time you save; drag it onto V2 at the cut | `dist/glidecut-kdenlive-shotcut-ai-0.2.0.zip` (or the plain zip below) |
| **Kdenlive** / **Shotcut** (older way) | A tool edits the saved, closed project (`.kdenlive` / `.mlt`) | `dist/glidecut-kdenlive-0.2.0.zip` |
| **OpenFX hosts** (prototype) | A real OpenFX plugin: a transition for editors, a node for compositors. Tested in DaVinci Resolve 21 (Windows) and Natron 2.5 (Windows and Linux) | build it with `ofx/build_ofx.py` |
| **FilmCraft** | No plugin host yet: specification for an `ai_morph_cut` transition | `filmcraft/SPEC.md` |

Works on Windows and Linux (and macOS). No GPU needed.

## Engines (picked automatically, best first)

| engine | what it is | needs |
|---|---|---|
| `rife` | **AI** frame interpolation (RIFE v4.x, MIT licence) on CPU / OpenVINO / DirectML | `onnxruntime` and a RIFE `.onnx` model |
| `cvflow` | optical flow (OpenCV DIS), two-way warp and blend | `opencv-python-headless` |
| `flow` | the same warp and blend with built-in flow | nothing (numpy only) |
| `dissolve` | plain cross dissolve | nothing |

Out of the box you get `flow`. It checks where its motion tracking can be trusted (both directions agree and the matched pixels look alike) and cross-fades instead wherever it can't, such as a turning head. So on big movements it is never worse than a dissolve; only RIFE actually moves the head. That is the same family as FilmCraft's own Morph Cut,
plus occlusion weighting. Install onnxruntime and point Glidecut at a RIFE ONNX model
to get the AI engine.

**Tested model:** `rife_v4.25.7z` from the vs-mlrt GitHub releases
(github.com/AmusementClub/vs-mlrt, release `external-models`, 21 MB, SHA-256
`172fe975…26b8`). Unpack it and use **`rife_v2/rife_v4.25.onnx`**: one input with 7
channels, frame A + frame B + time. The `rife/` variant in the same archive uses an
11-channel input that Glidecut does not support yet.

Measured on an i5-10300H with no graphics card (onnxruntime 1.32, CPU):

| | moving-texture test error (lower is better) | 6 frames at 640x360 | 6 frames at 1080p |
|---|---|---|---|
| dissolve | 0.050 | instant | instant |
| flow | 0.023 | ~2–3 s | ~14 s |
| **rife v4.25** | **0.008** | ~2.4 s | ~18 s |

**Tips:** 4–8 frames works best. Long bridges warp faces. Cuts where the head is in
roughly the same place on both sides come out best.

## Blender

1. *Edit > Preferences > Get Extensions > (menu) Install from Disk…* and pick
   `glide_cut-0.2.0.zip`. On Blender 4.1 or older use *Add-ons > Install*.
2. In the Video Sequencer, select the two strips either side of a jump cut (or put the
   playhead on it), then choose *Strip > Glidecut*, or use the *Glidecut* tab in
   the sidebar (N).
3. The bridge appears as an image strip on the channel above, centred on the cut. The
   original strips are not touched; delete the bridge strip to undo. Frames are saved
   in `glidecut_frames/` next to the .blend file (or in a temp folder if the .blend
   is unsaved).

**Choosing the length.**

* **Before:** set **Frames** in the *Glidecut* sidebar tab (1–48, 4–8 works best). It
  starts at the *Default frames* preference and then remembers the last length used.
* **Right after a run:** change **Frames** in the *Adjust Last Operation* box at the
  bottom left (or press F9).
* **Later, by stretching:** drag either edge of the bridge strip on the timeline, then
  click **Update Bridge** in the sidebar or the *Strip* menu. The bridge is regenerated to
  fit. You can drag one side only (for example 5 frames before the cut and 2 after). The
  sidebar shows the bridge's frames before and after the cut, and warns when it reaches
  past the start or end of the clips. Each edge can be dragged out by up to 24 frames
  (less if a clip is shorter). Until you click Update, the extra frames just repeat the
  bridge's end frame.

**Easiest: the AI build.** `glide_cut-ai-0.2.0.zip` (about 66 MB, made with
`python build.py --ai`) has the AI engine and the RIFE model inside. Install it the same
way, and Blender installs the AI runtime itself; there is nothing else to set up. It needs
Blender 5.2 or newer on Windows or Linux (64-bit). It replaces the plain add-on if that is
installed.

**Turning on the AI engine by hand** (plain zip). Without it you get optical flow, which turns into a
cross-dissolve wherever the head moves a lot. The sidebar tab says *AI on (RIFE)* or what
is missing.

1. *Edit > Preferences > Add-ons > Glidecut*: click **Install onnxruntime** (needs
   internet once). Packages go into the add-on's own folder, not into Blender itself.
2. Set **RIFE model (.onnx)** to the `rife_v2/rife_v4.25.onnx` file (see Engines above).
3. The preferences line turns to *AI on (RIFE)*. Restart Blender if it still says
   onnxruntime is missing.

## Shotcut and Kdenlive: the Glidecut window

Neither Shotcut nor Kdenlive can take add-ons that make frames, and nothing outside
them can change a project while it is open. So Glidecut works alongside them: a small
window that makes **bridge clips**, which you drop onto the timeline yourself. The editor
stays open the whole time.

**Install once.** You need Python 3.10+ from python.org (or `winget install
Python.Python.3.13`). Unzip `glidecut-kdenlive-shotcut-ai-0.2.0.zip` somewhere permanent,
for example `Documents\Glidecut`, and double-click `glidecut-window.cmd`. The first run
sets up its own Python environment with the AI (needs internet once) and adds
**Glidecut** to the Start menu. On Linux run `sh glidecut-window.sh` instead; it adds an
applications-menu entry and needs `python3-venv` and `python3-tk`.

**Each time:**

1. Start **Glidecut**. It follows the project open in Shotcut or Kdenlive (if both are
   running, the one saved last); you can also pick one with *Choose...*. It uses the
   editor's own ffmpeg, found the first time the editor is running and remembered after
   that (or set it with *Program folder...*).
2. Edit as usual. Whenever you save (**Ctrl+S**), Glidecut finds the jump cuts and
   makes a bridge for each one in the background, in `glidecut_bridges` next to the
   project. Each takes about 20–30 s at 1080p on a laptop CPU.
3. Drag the bridge from that folder (*Show in folder* opens it) onto **V2**, the video
   track above the cut, near the cut. Its start snaps to the cut.
   * Shotcut: if there's no V2 yet, add one (*Timeline > Add Video Track*, Ctrl+I).
     Shotcut's Files panel can also show the folder.
   * Kdenlive: new projects already have V2; otherwise right-click a track name and
     choose *Insert Track*. Kdenlive adds the bridge to the Project Bin as well.

The bridge starts exactly on the cut and plays over the first frames of the next clip:
it morphs from the last frame before the cut to the first frame after the bridge. It
has no sound, so the soundtrack from V1 is unchanged. Your V1 clips are never touched;
delete the bridge clip to undo. To try another length, change **Frames** and save again
(the old clip stays in the folder).

*Also cuts between different files* (on by default) treats any two clips touching on a
track as a cut, which suits clips rendered in pieces. Untick it to only bridge two
pieces of the same file.

No window: `glidecut_window.py --once project.kdenlive` (or `.mlt`) makes the bridges
once; `--watch` keeps going.

## Kdenlive / Shotcut: project-file tool

The older way, without dropping clips yourself. Unzip `glidecut-kdenlive-0.2.0.zip`
anywhere, **save and close the project**, then:

```
glidecut-kdenlive.cmd                       (Windows, opens a small window)
glidecut-kdenlive.cmd "C:\video\talk.kdenlive" --list
glidecut-kdenlive.cmd "C:\video\talk.kdenlive" --frames 6
sh glidecut-kdenlive.sh ~/video/talk.mlt      (Linux)
```

The first run creates a private Python environment next to the script and installs
numpy (needs Python 3.9+ and internet once). Set `GLIDECUT_EXTRAS="onnxruntime"` before
the first run to add the AI runtime, and `GLIDECUT_MODEL=path\to\rife.onnx` to use it.

What it does to the project:

* finds **jump cuts**: two clips from the same file touching on a video track, with
  source time skipped between them (`--all-cuts` also takes cuts between different
  files; `--cuts 1,3` or `--at 00:01:02.500` picks specific ones);
* trims 3 frames off each side and inserts a 6-frame bridge clip (ProRes `.mov` in
  `glidecut_bridges/` next to the project);
* the bridge clip carries **the original audio of the frames it replaces**, so the
  soundtrack is sample-for-sample unchanged (this matters in Shotcut, where audio
  lives in the video clip);
* writes `talk.glidecut.kdenlive` next to the original (`--in-place` overwrites the
  original after making a `.bak`).

ffmpeg and ffprobe are taken from the Kdenlive or Shotcut program folder, from PATH,
or from `--ffmpeg <folder>`.

## OpenFX plugin (prototype)

`ofx/glidecut_ofx.cpp` is Glidecut as a compiled OpenFX plugin, with the RIFE model and
ONNX Runtime inside its bundle. It has the AI engine and a plain dissolve, not `flow`.

* **As a transition** (for editors that take OpenFX transitions): put it on the cut like a
  cross dissolve and make it short: 5-9 frames works best, and it morphs over its whole length.
  It morphs from the outgoing frame at the start of the transition to the
  incoming frame at its end. DaVinci Resolve only hands over the two frames playing at each
  moment, so there it morphs between the two clips while both keep moving. As with any
  transition, both clips need spare frames beyond the cut.
* **As a node** (Natron): connect the clip to **A** and set **Cut frame** to the first frame
  after the cut and **Frames** to the bridge length. If the two sides are separate clips,
  connect the second to **B**, placed on the timeline where it should play.

Build with `python ofx/build_ofx.py`, then copy `dist/Glidecut.ofx.bundle` to
`C:\Program Files\Common Files\OFX\Plugins` (Linux: `/usr/OFX/Plugins`), or point the
`OFX_PLUGIN_PATH` environment variable at the folder that holds it. New frames
take a few seconds each at 1080p on a laptop without a graphics card; finished ones are kept in
memory, so replaying is much faster. **AI speed** is Fast by default: above 1600 pixels the AI
finds the motion on a smaller copy, then moves the full-size frames. Full size is slower.

## Helper protocol (for FilmCraft or any other host)

`python -m glidecut serve` speaks JSON lines on stdin/stdout (`hello`, `bridge`,
`quit`). See `engine/glidecut/__main__.py` and `filmcraft/SPEC.md`.

## Tests

```
python build.py
<blender-python> tests/test_engine.py
blender -b --factory-startup --python tests/test_blender.py -- tests/media/test.mov
<python+numpy> mlt/glidecut_mlt.py tests/shotcut_case/jump.mlt
<python+numpy> tests/verify_mlt.py <shotcut-or-kdenlive-bin> tests/shotcut_case/jump.mlt tests/shotcut_case/jump.glidecut.mlt 50 6
<python+numpy> mlt/glidecut_window.py --once tests/shotcut_case/jump.mlt
<python+numpy> tests/verify_bridge.py <shotcut-or-kdenlive-bin> tests/shotcut_case/jump.mlt tests/shotcut_case/glidecut_bridges/<bridge>.mov 50
<python+numpy> mlt/glidecut_window.py --once tests/kdenlive_case/jump.kdenlive
<python+numpy> tests/verify_bridge.py <kdenlive-bin> tests/kdenlive_case/jump.kdenlive tests/kdenlive_case/glidecut_bridges/<bridge>.mov 50
```

`verify_bridge.py` puts the bridge on a new V2 track at the cut (what dragging it
there does), renders with melt and checks that only the bridge frames change, that
they show the bridge clip, and that they move from before the cut to after it.

`test_ofx.py` loads the built OpenFX plugin in a small stand-in editor and compares it with
the Python engine; `test_natron.py` does the same in real Natron (usage is at the top of each).

`verify_mlt.py` renders the project before and after with melt (the engine inside
Kdenlive and Shotcut) and checks: same length, identical audio, unchanged frames outside
the bridge, and bridge frames moving from A to B.

## Licence

MIT: see [LICENSE](LICENSE). The packaged Blender add-on declares GPL-3.0-or-later in its
manifest, as Blender's extension platform requires for add-ons; the MIT licence allows that.
The RIFE model and onnxruntime are not part of this repository and keep their own licences
(both MIT).
