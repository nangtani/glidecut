"""Headless Blender test.

  blender -b --factory-startup --python tests/test_blender.py -- tests/media/test.mov

Builds a jump cut (source frames 0-49, then 75-149) in the VSE, runs the Glidecut
operator, and checks the bridge strip and that scene settings were restored.
"""

import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "blender"))
import glide_cut  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
movie = os.path.abspath(args[0])
ENGINE = args[1] if len(args) > 1 else "auto"
if os.environ.get("GLIDECUT_DEPS"):
    sys.path.insert(0, os.environ["GLIDECUT_DEPS"])
glide_cut.register()

scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y = 640, 360
scene.render.fps = 25
scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
before_vt = scene.view_settings.view_transform
im = scene.render.image_settings
if hasattr(im, "media_type"):  # Blender 5.0+: output set to video, as in a real edit
    im.media_type = "VIDEO"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
before_out = (getattr(im, "media_type", None), im.file_format, scene.render.ffmpeg.format,
              scene.render.ffmpeg.codec)
print("output before:", before_out)
sed =scene.sequence_editor_create()
strips = glide_cut.sed_strips(sed)

a = strips.new_movie(name="A", filepath=movie, channel=1, frame_start=1)
setattr(a, "right_handle" if hasattr(a, "right_handle") else "frame_final_end", 51)  # source 0..49 on frames 1..50
b = strips.new_movie(name="B", filepath=movie, channel=1, frame_start=-74 + 50)  # source 75 at frame 51
setattr(b, "left_handle" if hasattr(b, "left_handle") else "frame_final_start", 51)
for s in strips:
    s.select = s.name in ("A", "B")
scene.frame_end = glide_cut.s_end(b)
print("A", glide_cut.s_start(a), glide_cut.s_end(a), "B", glide_cut.s_start(b), glide_cut.s_end(b))

res = bpy.ops.sequencer.glide_cut(frames=6, engine=ENGINE)
print("operator:", res)
assert res == {"FINISHED"}, res

bridge = [s for s in glide_cut.sed_strips(sed) if s.name.startswith("Glidecut")]
assert len(bridge) == 1, [s.name for s in glide_cut.sed_strips(sed)]
br = bridge[0]
print("bridge:", br.name, "channel", br.channel, "frames", glide_cut.s_start(br), glide_cut.s_end(br),
      "elements", len(br.elements), "dir", br.directory, "meta", br["glidecut"])
assert ENGINE == "auto" or ENGINE in br["glidecut"], br["glidecut"]
assert br.channel == 2 and glide_cut.s_start(br) == 48 and glide_cut.s_end(br) == 54
c0 = br.content_start if hasattr(br, "content_start") else br.frame_start  # 5.3+: content_start
c1 = br.content_end if hasattr(br, "content_end") else br.frame_start + len(br.elements)
assert c0 < glide_cut.s_start(br) and c1 > glide_cut.s_end(br), ("no spare frames to drag into", c0, c1)
assert scene.view_settings.view_transform == before_vt, "view transform not restored"
after_out = (getattr(im, "media_type", None), im.file_format, scene.render.ffmpeg.format,
             scene.render.ffmpeg.codec)
assert after_out == before_out, ("output settings not restored", before_out, after_out)
assert not a.mute and not b.mute, "mutes not restored"

# Compare the first bridge frame against the key frame A and B: it must lie between them.
d = bpy.path.abspath(br.directory)
key_a = glide_cut.render_strip_frame(scene, a, 47, os.path.join(d, "chk_a.bmp"))
key_b = glide_cut.render_strip_frame(scene, b, 54, os.path.join(d, "chk_b.bmp"))
mid = glide_cut.render_strip_frame(scene, br, 50, os.path.join(d, "chk_mid.bmp"))
da, db, dab = np.abs(mid - key_a).mean(), np.abs(mid - key_b).mean(), np.abs(key_a - key_b).mean()
print(f"mid vs A {da:.4f}  mid vs B {db:.4f}  A vs B {dab:.4f}")
assert da < dab and db < dab, "bridge frame is not between the two key frames"
# Frames box: defaults to 6, follows the last run, and drives a run started from the UI.
assert scene.glidecut_frames == 6, scene.glidecut_frames
scene.glidecut_frames = 4
for s in glide_cut.sed_strips(sed):
    s.select = s.name in ("A", "B")
res = bpy.ops.sequencer.glide_cut("INVOKE_DEFAULT", engine=ENGINE)
assert res == {"FINISHED"}, res
new = [s for s in glide_cut.sed_strips(sed) if s.name.startswith("Glidecut") and s != br]
assert len(new) == 1 and glide_cut.s_end(new[0]) - glide_cut.s_start(new[0]) == 4, [(s.name, glide_cut.s_start(s), glide_cut.s_end(s)) for s in new]
assert glide_cut.s_start(new[0]) == 49 and glide_cut.s_end(new[0]) == 53, (glide_cut.s_start(new[0]), glide_cut.s_end(new[0]))
bpy.ops.sequencer.glide_cut(frames=8, engine=ENGINE)
assert scene.glidecut_frames == 8, scene.glidecut_frames
print("frames box: ok")

# Stretch: drag the first bridge's edges (2 more before the cut, 1 more after), then update.
def put(strip, left, right):
    setattr(strip, "left_handle" if hasattr(strip, "left_handle") else "frame_final_start", left)
    setattr(strip, "right_handle" if hasattr(strip, "right_handle") else "frame_final_end", right)
for s in glide_cut.sed_strips(sed):
    s.select = False
put(br, 46, 55)
assert (glide_cut.s_start(br), glide_cut.s_end(br)) == (46, 55), (glide_cut.s_start(br), glide_cut.s_end(br))
ch = br.channel
_a, _b, plan, problem = glide_cut.bridge_plan(scene, br)
assert problem is None and (plan.take_a, plan.take_b, plan.frames) == (5, 4, 9), (problem, plan)
assert glide_cut.bridge_changed(br, plan)
sed.active_strip = br
br.select = True
res = bpy.ops.sequencer.glide_cut_update(engine=ENGINE)
assert res == {"FINISHED"}, res
up = sed.active_strip
import json
meta = json.loads(up["glidecut"])
print("updated:", up.name, up.channel, glide_cut.s_start(up), glide_cut.s_end(up), len(up.elements), meta)
assert up.channel == ch and glide_cut.s_start(up) == 46 and glide_cut.s_end(up) == 55
assert (meta["take_a"], meta["take_b"]) == (5, 4)
assert not glide_cut.bridge_changed(up, glide_cut.bridge_plan(scene, up)[2])
frames_ok = [os.path.isfile(os.path.join(bpy.path.abspath(up.directory), e.filename)) for e in up.elements]
assert all(frames_ok), frames_ok
# too long: past the start of clip A must be refused, not crash
put(up, 1, 55)
assert glide_cut.bridge_plan(scene, up)[3], "expected a problem for an over-long bridge"
print("stretch: ok")
print("PASS")
