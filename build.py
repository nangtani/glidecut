"""Build installable packages into dist/.

  python build.py

dist/glide_cut-<ver>.zip           Blender extension (Edit > Preferences > Get Extensions >
                                    Install from Disk), also works as a legacy add-on zip.
dist/glidecut-kdenlive-<ver>.zip   Kdenlive / Shotcut tool (engine + glidecut_mlt.py).
Both carry their own copy of the engine, so nothing else needs installing.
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


def main():
    dist = os.path.join(ROOT, "dist")
    os.makedirs(dist, exist_ok=True)

    addon = os.path.join(ROOT, "blender", "glide_cut")
    vendor(addon)
    zipdir(addon, os.path.join(dist, f"glide_cut-{VER}.zip"), "glide_cut")

    tool = os.path.join(ROOT, "mlt")
    if os.path.isdir(tool):
        vendor(tool)
        zipdir(tool, os.path.join(dist, f"glidecut-kdenlive-{VER}.zip"), "glidecut-kdenlive")
    print("built:", *sorted(os.listdir(dist)), sep="\n  ")


if __name__ == "__main__":
    main()
