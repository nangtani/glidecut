"""Build installable packages into dist/.

  python build.py

dist/glide_cut-<ver>.zip           Blender extension (Edit > Preferences > Get Extensions >
                                    Install from Disk), also works as a legacy add-on zip.
dist/glidecut-kdenlive-<ver>.zip   Kdenlive / Shotcut tool (engine + glidecut_mlt.py).
Both carry their own copy of the engine, so nothing else needs installing.

  python build.py --ai

also writes dist/glide_cut-ai-<ver>.zip: the Blender extension with the AI engine inside
(onnxruntime wheels from wheels/, which Blender installs itself, plus the RIFE model from
models/). Blender 5.2+ (Python 3.13), Windows and Linux x64. wheels/ and models/ are not
in git; see CLAUDE.md for where they come from.
"""

import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(ROOT, "engine", "glidecut")
import re  # noqa: E402

VER = re.search(r'__version__ = "([^"]+)"', open(os.path.join(ENGINE, "__init__.py")).read()).group(1)


def vendor(dst_pkg_parent):
    dst = os.path.join(dst_pkg_parent, "glidecut")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(ENGINE, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def zipdir(src, zpath, arc_root):
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for base, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".venv")]
            for f in files:
                if f.endswith(".pyc"):
                    continue
                full = os.path.join(base, f)
                z.write(full, os.path.join(arc_root, os.path.relpath(full, src)))


AI_PLATFORMS = {"win_amd64": "windows-x64", "manylinux": "linux-x64"}


def build_ai(addon, dist):
    """Stage a copy of the add-on with wheels + model and a manifest that lists them."""
    wheels = sorted(f for f in os.listdir(os.path.join(ROOT, "wheels")) if f.endswith(".whl")
                    and not f.startswith("numpy"))  # Blender ships its own numpy
    models = sorted(f for f in os.listdir(os.path.join(ROOT, "models")) if f.endswith(".onnx"))
    if not any(w.startswith("onnxruntime") for w in wheels) or not models:
        sys.exit("--ai needs onnxruntime wheels in wheels/ and a RIFE .onnx in models/")
    platforms = sorted({p for w in wheels for k, p in AI_PLATFORMS.items() if k in w})
    stage = os.path.join(dist, "_ai_stage")
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(addon, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.makedirs(os.path.join(stage, "wheels"))
    os.makedirs(os.path.join(stage, "models"))
    for w in wheels:
        shutil.copy2(os.path.join(ROOT, "wheels", w), os.path.join(stage, "wheels", w))
    shutil.copy2(os.path.join(ROOT, "models", models[0]), os.path.join(stage, "models", models[0]))

    man = os.path.join(stage, "blender_manifest.toml")
    text = open(man, encoding="utf-8").read()
    text = re.sub(r'blender_version_min = "[^"]+"', 'blender_version_min = "5.2.0"', text)
    text = text.replace('name = "Glidecut"', 'name = "Glidecut (AI)"')
    extra = ("platforms = [" + ", ".join(f'"{p}"' for p in platforms) + "]\n"
             "wheels = [\n" + "".join(f'  "./wheels/{w}",\n' for w in wheels) + "]\n\n")
    text = text.replace("[permissions]", extra + "[permissions]", 1)  # top-level keys before tables
    open(man, "w", encoding="utf-8", newline="\n").write(text)

    zipdir(stage, os.path.join(dist, f"glide_cut-ai-{VER}.zip"), "glide_cut")
    shutil.rmtree(stage)


def main():
    dist = os.path.join(ROOT, "dist")
    os.makedirs(dist, exist_ok=True)

    addon = os.path.join(ROOT, "blender", "glide_cut")
    vendor(addon)
    zipdir(addon, os.path.join(dist, f"glide_cut-{VER}.zip"), "glide_cut")
    if "--ai" in sys.argv:
        build_ai(addon, dist)

    tool = os.path.join(ROOT, "mlt")
    if os.path.isdir(tool):
        vendor(tool)
        zipdir(tool, os.path.join(dist, f"glidecut-kdenlive-{VER}.zip"), "glidecut-kdenlive")
        if "--ai" in sys.argv:  # same tool with the RIFE model inside (the Glidecut window finds it)
            stage = os.path.join(dist, "_mlt_stage")
            shutil.rmtree(stage, ignore_errors=True)
            shutil.copytree(tool, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv"))
            models = sorted(f for f in os.listdir(os.path.join(ROOT, "models")) if f.endswith(".onnx"))
            os.makedirs(os.path.join(stage, "models"))
            shutil.copy2(os.path.join(ROOT, "models", models[0]), os.path.join(stage, "models", models[0]))
            zipdir(stage, os.path.join(dist, f"glidecut-kdenlive-shotcut-ai-{VER}.zip"), "glidecut")
            shutil.rmtree(stage)
    print("built:", *sorted(os.listdir(dist)), sep="\n  ")


if __name__ == "__main__":
    main()
