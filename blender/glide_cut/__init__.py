"""Glidecut for Blender's Video Sequencer.

Select the two strips either side of a jump cut (or put the playhead on the cut)
and run Strip > Glidecut (or the Glidecut tab in the sidebar).  The add-on:

  1. renders the last kept frame before the cut and the first kept frame after it,
     each with only that strip visible (so strip effects/transforms are included);
  2. makes N in-between frames with the Glidecut engine (AI RIFE if installed,
     otherwise optical flow, otherwise a dissolve);
  3. adds them as an image strip on the channel above, centred on the cut.

Nothing on the original strips is changed; delete the bridge strip to undo.
"""

bl_info = {  # for Blender < 4.2 (legacy add-on install)
    "name": "Glidecut",
    "author": "Glidecut contributors",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "Sequencer > Strip > Glidecut, and Sidebar > Glidecut",
    "description": "Hide jump cuts with interpolated in-between frames (optional AI)",
    "category": "Sequencer",
}

import json
import os
import struct
import subprocess
import sys
import tempfile
import time

import bpy
import numpy as np
from bpy.props import EnumProperty, IntProperty, StringProperty

from .glidecut import ENGINES, available_engines, bridge_frames, plan_cut
from .glidecut.core import CutPlan
from .glidecut.imageio import write_png

ADDON_ID = __package__
STRETCH_ROOM = 24  # hidden spare frames each side of a bridge, so it can be dragged bigger

# --------------------------------------------------------------------------- deps


def deps_dir() -> str:
    try:
        return bpy.utils.extension_path_user(ADDON_ID, path="deps", create=True)
    except Exception:
        return bpy.utils.user_resource("SCRIPTS", path="glidecut_deps", create=True)


def add_deps_to_path():
    # Appended, not prepended: Blender's own packages (numpy above all) must win over the
    # copies pip puts in this folder as onnxruntime's dependencies.
    d = deps_dir()
    if d and d not in sys.path:
        sys.path.append(d)


def prefs():
    try:
        return bpy.context.preferences.addons[ADDON_ID].preferences
    except (KeyError, AttributeError):
        return None


# --------------------------------------------------------------------------- strips (API 3.6 .. 5.x)


def sed_strips(sed, all_levels=False):
    for name in (("strips_all", "sequences_all") if all_levels else ("strips", "sequences")):
        s = getattr(sed, name, None)
        if s is not None:
            return s
    raise RuntimeError("cannot find the strip collection in this Blender version")


def s_start(s):  # Blender 5.x: left_handle; older: frame_final_start
    v = getattr(s, "left_handle", None)
    return int(s.frame_final_start if v is None else v)


def s_end(s):  # exclusive
    v = getattr(s, "right_handle", None)
    return int(s.frame_final_end if v is None else v)


VISUAL_SKIP = {"SOUND"}


def find_cut(scene, selected_only=True):
    """Return (strip_a, strip_b) meeting at a cut on the same channel."""
    sed = scene.sequence_editor
    strips = [s for s in sed_strips(sed) if s.type not in VISUAL_SKIP]
    pool = [s for s in strips if s.select] if selected_only else strips
    pairs = []
    for a in pool:
        for b in pool:
            if a is not b and a.channel == b.channel and s_end(a) == s_start(b):
                pairs.append((a, b))
    if not pairs and selected_only:
        return find_cut(scene, selected_only=False)
    if not pairs:
        return None
    f = scene.frame_current
    return min(pairs, key=lambda p: abs(s_end(p[0]) - f))


def free_channel_above(scene, ch, start, end):
    strips = list(sed_strips(scene.sequence_editor))
    c = ch + 1
    while c <= 128:
        if not any(s.channel == c and s_start(s) < end and s_end(s) > start for s in strips):
            return c
        c += 1
    raise RuntimeError("no free channel above the cut")


# --------------------------------------------------------------------------- frame grab


def read_bmp(path):
    with open(path, "rb") as f:
        d = f.read()
    off = struct.unpack_from("<I", d, 10)[0]
    w, h = struct.unpack_from("<ii", d, 18)
    bpp = struct.unpack_from("<H", d, 28)[0]
    if bpp not in (24, 32):
        raise RuntimeError(f"unexpected BMP depth {bpp}")
    c = bpp // 8
    stride = (w * c + 3) & ~3
    rows = np.frombuffer(d, np.uint8, stride * abs(h), off).reshape(abs(h), stride)[:, : w * c]
    img = rows.reshape(abs(h), w, c)[:, :, 2::-1]  # BGR(A) -> RGB
    if h > 0:
        img = img[::-1]  # bottom-up
    return img.astype(np.float32) / 255.0


def render_strip_frame(scene, strip, frame, path):
    """Render one timeline frame with only `strip` visible, as display-referred sRGB."""
    r = scene.render
    vs = scene.view_settings
    saved = {
        "frame": scene.frame_current,
        "filepath": r.filepath,
        # Blender 5.0+: with output set to video, file_format only offers FFMPEG until
        # media_type goes back to IMAGE.  Older Blender has no media_type.
        "media": getattr(r.image_settings, "media_type", None),
        "fmt": r.image_settings.file_format,
        "mode": r.image_settings.color_mode,
        "pct": r.resolution_percentage,
        "seq": r.use_sequencer,
        "comp": r.use_compositing,
        "vt": vs.view_transform,
        "look": vs.look,
        "exp": vs.exposure,
        "gamma": vs.gamma,
        "curve": vs.use_curve_mapping,
    }
    all_strips = list(sed_strips(scene.sequence_editor, all_levels=True))
    mutes = {s.name: s.mute for s in all_strips}
    keep = {strip.name}
    # keep a meta/effect strip's inputs visible
    for attr in ("input_1", "input_2"):
        inp = getattr(strip, attr, None)
        if inp is not None:
            keep.add(inp.name)
    if strip.type == "META":
        keep.update(s.name for s in sed_strips(strip, all_levels=False))
    try:
        for s in all_strips:
            s.mute = s.name not in keep
        if saved["media"] is not None:
            r.image_settings.media_type = "IMAGE"
        r.image_settings.file_format = "BMP"
        r.image_settings.color_mode = "RGB"
        r.resolution_percentage = 100
        r.use_sequencer = True
        r.use_compositing = False
        vs.view_transform = "Standard"
        try:
            vs.look = "None"
        except TypeError:
            pass
        vs.exposure, vs.gamma, vs.use_curve_mapping = 0.0, 1.0, False
        scene.frame_set(frame)
        r.filepath = path
        bpy.ops.render.render(write_still=True, scene=scene.name)
    finally:
        for s in all_strips:
            s.mute = mutes[s.name]
        r.filepath = saved["filepath"]
        if saved["media"] is not None:
            r.image_settings.media_type = saved["media"]
        r.image_settings.file_format = saved["fmt"]
        r.image_settings.color_mode = saved["mode"]
        r.resolution_percentage = saved["pct"]
        r.use_sequencer = saved["seq"]
        r.use_compositing = saved["comp"]
        vs.view_transform = saved["vt"]
        try:
            vs.look = saved["look"]
        except TypeError:
            pass
        vs.exposure, vs.gamma, vs.use_curve_mapping = saved["exp"], saved["gamma"], saved["curve"]
        scene.frame_set(saved["frame"])
    if not os.path.isfile(path):
        # Blender appends the extension when "use_file_extension" is on
        for p in (path + ".bmp",):
            if os.path.isfile(p):
                return read_bmp(p)
        raise RuntimeError("render produced no file")
    return read_bmp(path)


# --------------------------------------------------------------------------- operator


def bundled_model() -> str | None:
    """A RIFE .onnx shipped inside the add-on (the all-in-one AI build), if any."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(".onnx"):
                return os.path.join(d, f)
    return None


def model_path() -> str | None:
    """Model to use: the one chosen in preferences, else $GLIDECUT_MODEL, else the bundled one."""
    p = prefs()
    if p and p.model_path:
        return bpy.path.abspath(p.model_path)
    return os.environ.get("GLIDECUT_MODEL") or bundled_model()


def ai_status() -> tuple[bool, str]:
    """Whether the AI engine can run, and if not, the one thing to fix first."""
    import importlib.util

    if importlib.util.find_spec("onnxruntime") is None:
        return False, "AI off: onnxruntime not installed"
    m = model_path()
    if not m:
        return False, "AI off: no RIFE model file chosen"
    if not os.path.isfile(m):
        return False, "AI off: model file not found"
    return True, "AI on (RIFE)"


def engine_items(self, context):
    p = prefs()
    model = model_path()
    avail = set(available_engines(model))
    label = {
        "auto": "Auto (best available)",
        "rife": "AI (RIFE)",
        "cvflow": "Optical flow (OpenCV)",
        "flow": "Optical flow (built-in)",
        "dissolve": "Cross dissolve",
    }
    return [
        (e, label[e] + ("" if e == "auto" or e in avail else "  - not installed"), "")
        for e in ENGINES
    ]


def make_bridge(op, context, a, b, plan, engine, channel=None):
    """Render the two key frames, interpolate, and add the bridge image strip. None on error."""
    scene = context.scene
    cut = plan.cut
    p = prefs()
    model = model_path()
    work = p.work_size if p else 640

    if bpy.data.filepath:
        root = bpy.path.abspath("//glidecut_frames")
    else:
        root = os.path.join(tempfile.gettempdir(), "glidecut_frames")
    # a fresh folder every time, so Update Bridge never writes into the folder it then tidies
    base = os.path.join(root, f"{bpy.path.clean_name(scene.name)}_cut{cut}_{int(time.time())}")
    out, n = base, 1
    while os.path.exists(out):
        n += 1
        out = f"{base}_{n}"
    os.makedirs(out, exist_ok=True)

    wm = context.window_manager
    wm.progress_begin(0, 3)
    try:
        img_a = render_strip_frame(scene, a, plan.key_a, os.path.join(out, "key_a.bmp"))
        wm.progress_update(1)
        img_b = render_strip_frame(scene, b, plan.key_b, os.path.join(out, "key_b.bmp"))
        wm.progress_update(2)
        frames, info = bridge_frames(img_a, img_b, times=plan.times(), engine=engine,
                                     model=model, work_size=work)
        names = []
        for i, f in enumerate(frames, 1):
            n = f"bridge_{i:04d}.png"
            write_png(os.path.join(out, n), f)
            names.append(n)
        for k in ("key_a.bmp", "key_b.bmp"):
            try:
                os.remove(os.path.join(out, k))
            except OSError:
                pass
    except Exception as e:
        op.report({"ERROR"}, f"Glidecut failed: {e}")
        return None
    finally:
        wm.progress_end()

    # Blender won't let a strip's edge be dragged past the frames it holds, so give the
    # bridge hidden spare frames (copies of its end frames) on both sides, as far as a
    # stretched bridge could legally reach. The visible part is then trimmed to the plan.
    pad_a = max(0, min(STRETCH_ROOM, plan.start - (s_start(a) + 1)))
    pad_b = max(0, min(STRETCH_ROOM, (s_end(b) - 1) - plan.end))
    content = [names[0]] * pad_a + names + [names[-1]] * pad_b
    ch = channel or free_channel_above(scene, max(a.channel, b.channel),
                                       plan.start - pad_a, plan.end + pad_b)
    first = os.path.join(out, content[0])
    if bpy.data.filepath:
        first = bpy.path.relpath(first)
    strips = sed_strips(scene.sequence_editor)
    s = strips.new_image(name=f"Glidecut {cut}", filepath=first, channel=ch, frame_start=plan.start - pad_a)
    for n in content[1:]:
        s.elements.append(n)
    set_handles(s, plan.start, plan.end)
    try:
        s.blend_type = "REPLACE"
    except (TypeError, AttributeError):
        pass
    if hasattr(s, "color_tag"):
        s.color_tag = "COLOR_05"
    s["glidecut"] = json.dumps({"cut": cut, "frames": plan.frames, "take_a": plan.take_a,
                                 "take_b": plan.take_b, "engine": info["engine"],
                                 "a": a.name, "b": b.name})
    ok, why = ai_status()
    hint = "" if info["engine"] == "rife" or ok else f" - {why}, see add-on preferences"
    op.report({"INFO"}, f"Glidecut: {plan.frames} frames ({info['engine']}, {info['seconds']} s) "
                          f"on channel {ch}{hint}")
    return s


def set_handles(strip, start, end):
    """Set the visible range of a strip (Blender 4.x and 5.x property names)."""
    if hasattr(strip, "left_handle"):
        strip.left_handle, strip.right_handle = start, end
    else:
        strip.frame_final_start, strip.frame_final_end = start, end


def bridge_info(strip):
    for key in ("glidecut", "smoothcut"):  # second key: bridges made by earlier versions
        try:
            return json.loads(strip[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def bridge_plan(scene, strip):
    """(a, b, plan, problem) for a bridge strip as it now sits on the timeline.

    The user may have dragged either edge: the plan follows the strip's handles, so the
    bridge can be lopsided (more frames before the cut than after, or the other way)."""
    meta = bridge_info(strip)
    if not meta:
        return None, None, None, "not a Glidecut bridge"
    strips = {s.name: s for s in sed_strips(scene.sequence_editor)}
    a, b = strips.get(meta.get("a")), strips.get(meta.get("b"))
    if not a or not b:
        return None, None, None, "its two clips were renamed or deleted"
    if s_end(a) != s_start(b):
        return None, None, None, "its two clips no longer meet at a cut"
    cut = s_end(a)
    start, end = s_start(strip), s_end(strip)
    take_a, take_b = cut - start, end - cut
    if take_a < 0 or take_b < 0:
        return None, None, None, "the bridge no longer covers the cut"
    if start - 1 < s_start(a):
        return None, None, None, f"too long before the cut (at most {cut - s_start(a) - 1} frames)"
    if end >= s_end(b):
        return None, None, None, f"too long after the cut (at most {s_end(b) - cut - 1} frames)"
    return a, b, CutPlan(cut, take_a + take_b, take_a, take_b), None


def bridge_changed(strip, plan) -> bool:
    meta = bridge_info(strip) or {}
    return plan is not None and (plan.take_a != meta.get("take_a") or plan.take_b != meta.get("take_b"))


class SEQUENCER_OT_glide_cut_update(bpy.types.Operator):
    """Regenerate the selected Glidecut bridge to fit its current length on the timeline
(drag either edge of the bridge strip first)"""

    bl_idname = "sequencer.glide_cut_update"
    bl_label = "Update Bridge"
    bl_options = {"REGISTER", "UNDO"}

    engine: EnumProperty(name="Engine", items=engine_items)

    @classmethod
    def poll(cls, context):
        sed = context.scene.sequence_editor if context.scene else None
        st = sed.active_strip if sed else None
        return st is not None and bridge_info(st) is not None

    def execute(self, context):
        scene = context.scene
        br = scene.sequence_editor.active_strip
        a, b, plan, problem = bridge_plan(scene, br)
        if problem:
            self.report({"ERROR"}, f"Can't update the bridge: {problem}")
            return {"CANCELLED"}
        old_dir = bpy.path.abspath(br.directory)
        old_files = [e.filename for e in br.elements]
        channel = br.channel
        sed_strips(scene.sequence_editor).remove(br)
        s = make_bridge(self, context, a, b, plan, self.engine, channel=channel)
        if s is None:
            return {"CANCELLED"}
        s.select = True
        scene.sequence_editor.active_strip = s
        # tidy up the old frames, only the ones this add-on wrote
        for f in old_files:
            if f.startswith("bridge_") and f.endswith(".png"):
                try:
                    os.remove(os.path.join(old_dir, f))
                except OSError:
                    pass
        try:
            os.rmdir(old_dir)
        except OSError:
            pass
        return {"FINISHED"}


class SEQUENCER_OT_glide_cut(bpy.types.Operator):
    """Fill the jump cut with interpolated in-between frames on the channel above"""

    bl_idname = "sequencer.glide_cut"
    bl_label = "Glidecut"
    bl_options = {"REGISTER", "UNDO"}

    frames: IntProperty(name="Frames", default=6, min=1, max=48, options={"SKIP_SAVE"},
                        description="Length of the bridge, centred on the cut (2-8 works best)")
    engine: EnumProperty(name="Engine", items=engine_items)

    @classmethod
    def poll(cls, context):
        return context.scene is not None and context.scene.sequence_editor is not None


    def execute(self, context):
        scene = context.scene
        pair = find_cut(scene)
        if not pair:
            self.report({"ERROR"}, "No cut found: select two touching strips on one channel")
            return {"CANCELLED"}
        a, b = pair
        cut = s_end(a)
        # Not given (button, menu): use the sidebar's Frames box, which defaults to the
        # preference. Given (script, or changed in the Adjust Last Operation panel): use it,
        # and the box follows the last length used.
        if not self.properties.is_property_set("frames"):
            self.frames = scene.glidecut_frames
        scene.glidecut_frames = self.frames
        plan = plan_cut(cut, self.frames, len_a=s_end(a) - s_start(a), len_b=s_end(b) - s_start(b))

        s = make_bridge(self, context, a, b, plan, self.engine)
        if s is None:
            return {"CANCELLED"}
        return {"FINISHED"}


# --------------------------------------------------------------------------- deps installer


class GLIDECUT_OT_install(bpy.types.Operator):
    """Download and install an optional engine into this add-on's private folder (needs internet)"""

    bl_idname = "glidecut.install_package"
    bl_label = "Install"

    package: StringProperty()

    def execute(self, context):
        target = deps_dir()
        py = sys.executable
        try:
            subprocess.run([py, "-m", "ensurepip", "--upgrade"], check=False, capture_output=True)
            r = subprocess.run([py, "-m", "pip", "install", "--upgrade", "--target", target, self.package],
                               capture_output=True, text=True)
        except Exception as e:
            self.report({"ERROR"}, f"pip failed: {e}")
            return {"CANCELLED"}
        if r.returncode != 0:
            print(r.stdout, r.stderr)
            self.report({"ERROR"}, f"pip install {self.package} failed (see the system console)")
            return {"CANCELLED"}
        add_deps_to_path()
        self.report({"INFO"}, f"Installed {self.package}. Restart Blender if the engine is not listed.")
        return {"FINISHED"}


class GlidecutPrefs(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    model_path: StringProperty(name="RIFE model (.onnx)", subtype="FILE_PATH",
                               description="A RIFE v4.x ONNX export, enables the AI engine. "
                                           "Leave empty to use the model bundled with the AI build")
    default_frames: IntProperty(name="Default frames", default=6, min=1, max=48)
    work_size: IntProperty(name="Flow resolution", default=640, min=160, max=2048,
                           description="Longest side used for optical-flow estimation")

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "default_frames")
        col.prop(self, "work_size")
        col.separator()
        col.label(text="AI engine (optional): onnxruntime + a RIFE v4.x .onnx model (vs-mlrt rife_v2 export)")
        ok, why = ai_status()
        col.label(text=why, icon="CHECKMARK" if ok else "ERROR")
        col.prop(self, "model_path")
        col.label(text="Available engines: " + ", ".join(available_engines(model_path())))
        if bundled_model() and not self.model_path:
            col.label(text="Using the RIFE model bundled with this add-on")
        row = col.row()
        row.operator("glidecut.install_package", text="Install onnxruntime").package = "onnxruntime"
        row.operator("glidecut.install_package", text="Install OpenVINO runtime").package = "onnxruntime-openvino"
        row.operator("glidecut.install_package", text="Install OpenCV").package = "opencv-python-headless"
        col.label(text=f"Packages go to: {deps_dir()}")


class SEQUENCER_PT_glide_cut(bpy.types.Panel):
    bl_space_type = "SEQUENCE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Glidecut"
    bl_label = "Glidecut"

    def draw(self, context):
        col = self.layout.column()
        pair = find_cut(context.scene) if context.scene and context.scene.sequence_editor else None
        col.label(text=f"Cut at frame {s_end(pair[0])}" if pair else "No cut selected", icon="SEQ_SEQUENCER")
        col.prop(context.scene, "glidecut_frames")
        col.operator(SEQUENCER_OT_glide_cut.bl_idname, icon="IPO_EASE_IN_OUT")
        col.label(text="Bridge goes on the channel above.")
        sed = context.scene.sequence_editor if context.scene else None
        br = sed.active_strip if sed else None
        if br is not None and bridge_info(br):
            box = col.box()
            _a, _b, plan, problem = bridge_plan(context.scene, br)
            if problem:
                box.label(text=f"Bridge: {problem}", icon="ERROR")
            else:
                box.label(text=f"Bridge: {plan.frames} frames ({plan.take_a} before, {plan.take_b} after the cut)")
                if bridge_changed(br, plan):
                    box.label(text="Stretched: update to regenerate", icon="INFO")
            box.label(text="Drag its edges to stretch it, then:")
            box.operator(SEQUENCER_OT_glide_cut_update.bl_idname, icon="FILE_REFRESH")
        ok, why = ai_status()
        col.separator()
        col.label(text=why if ok else why + " (uses optical flow)", icon="CHECKMARK" if ok else "ERROR")
        if not ok:
            col.operator("preferences.addon_show", text="Set up AI", icon="PREFERENCES").module = ADDON_ID


def menu_func(self, context):
    self.layout.separator()
    self.layout.operator(SEQUENCER_OT_glide_cut.bl_idname, icon="IPO_EASE_IN_OUT")
    self.layout.operator(SEQUENCER_OT_glide_cut_update.bl_idname, icon="FILE_REFRESH")


CLASSES = (GlidecutPrefs, GLIDECUT_OT_install, SEQUENCER_OT_glide_cut, SEQUENCER_OT_glide_cut_update,
           SEQUENCER_PT_glide_cut)


def _get_frames(scene):
    # Stored per scene (saved in the .blend); until set, the preference's default.
    v = scene.get("glidecut_frames_value")
    if v is None:
        p = prefs()
        v = p.default_frames if p else 6
    return int(v)


def _set_frames(scene, value):
    scene["glidecut_frames_value"] = int(value)


def register():
    bpy.types.Scene.glidecut_frames = IntProperty(
        name="Frames", min=1, max=48, get=_get_frames, set=_set_frames,
        description="Length of the bridge in frames, centred on the cut: half come off the end "
                    "of the first clip, half off the start of the second (4-8 works best)")
    add_deps_to_path()
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.SEQUENCER_MT_strip.append(menu_func)


def unregister():
    del bpy.types.Scene.glidecut_frames
    bpy.types.SEQUENCER_MT_strip.remove(menu_func)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
