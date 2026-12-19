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
sed = scene.sequence_editor_create()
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
assert br.channel == 2 and glide_cut.s_start(br) == 48 and glide_cut.s_end(br) == 54 and len(br.elements) == 6
assert scene.view_settings.view_transform == before_vt, "view transform not restored"
assert not a.mute and not b.mute, "mutes not restored"

# Compare the first bridge frame against the key frame A and B: it must lie between them.
d = bpy.path.abspath(br.directory)
key_a = glide_cut.render_strip_frame(scene, a, 47, os.path.join(d, "chk_a.bmp"))
key_b = glide_cut.render_strip_frame(scene, b, 54, os.path.join(d, "chk_b.bmp"))
mid = glide_cut.render_strip_frame(scene, br, 50, os.path.join(d, "chk_mid.bmp"))
da, db, dab = np.abs(mid - key_a).mean(), np.abs(mid - key_b).mean(), np.abs(key_a - key_b).mean()
print(f"mid vs A {da:.4f}  mid vs B {db:.4f}  A vs B {dab:.4f}")
assert da < dab and db < dab, "bridge frame is not between the two key frames"
print("PASS")
