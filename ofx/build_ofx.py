"""Build dist/Glidecut.ofx.bundle (Windows: Visual Studio Build Tools; Linux: g++).

  python ofx/build_ofx.py

Needs, under .deps/openfx: ofx/ (OpenFX 1.5.1 release archive) and ort/ (ONNX Runtime 1.32
release archive), and a RIFE .onnx in models/.  See CLAUDE.md for the downloads.
"""

import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, ".deps", "openfx")
SRC = os.path.join(ROOT, "ofx", "glidecut_ofx.cpp")
BUNDLE = os.path.join(ROOT, "dist", "Glidecut.ofx.bundle")


def one(pattern):
    hits = sorted(glob.glob(os.path.join(DEPS, pattern)))
    if not hits:
        sys.exit(f"missing: {os.path.join(DEPS, pattern)}")
    return hits[0]


def main():
    win = os.name == "nt"
    ofx = one("ofx/OpenFX/include/openfx")
    ort = one("ort/onnxruntime-*/include")
    lib = os.path.join(os.path.dirname(ort), "lib")
    arch = os.path.join(BUNDLE, "Contents", "Win64" if win else "Linux-x86-64")
    res = os.path.join(BUNDLE, "Contents", "Resources")
    work = os.path.join(ROOT, "dist", "_ofx_build")
    for d in (arch, res, work):
        os.makedirs(d, exist_ok=True)
    target = os.path.join(arch, "Glidecut.ofx")
    if win:
        vswhere = os.path.join(os.environ["ProgramFiles(x86)"], "Microsoft Visual Studio", "Installer", "vswhere.exe")
        vs = subprocess.run([vswhere, "-products", "*", "-latest", "-property", "installationPath"],
                            capture_output=True, text=True, check=True).stdout.strip()
        # static C++ runtime (/MT): the plugin must not depend on what the host ships
        bat = os.path.join(work, "build.bat")
        with open(bat, "w") as f:
            f.write(f'@call "{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\n'
                    f'@cl /nologo /std:c++17 /O2 /EHsc /MT /W3 /LD /utf-8 /D_CRT_SECURE_NO_WARNINGS '
                    f'/I"{ofx}" /I"{ort}" "{SRC}" /Fo"{work}\\\\" /Fe"{target}" '
                    f'/link /IMPLIB:"{work}\\glidecut.lib"\n')
        subprocess.run(["cmd", "/c", bat], check=True)
        shutil.copy2(os.path.join(lib, "onnxruntime.dll"), arch)
    else:
        subprocess.run(["g++", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread", "-fvisibility=hidden", f"-I{ofx}", f"-I{ort}",
                        SRC, "-o", target, "-ldl"], check=True)
        shutil.copy2(os.path.join(lib, "libonnxruntime.so"), arch)
    models = sorted(glob.glob(os.path.join(ROOT, "models", "*.onnx")))
    if models:
        shutil.copy2(models[0], res)
    else:
        print("no .onnx in models/: the plugin will only dissolve")
    shutil.copy2(os.path.join(os.path.dirname(ort), "LICENSE"), os.path.join(res, "onnxruntime-LICENSE.txt"))
    shutil.copy2(os.path.join(os.path.dirname(ort), "ThirdPartyNotices.txt"),
                 os.path.join(res, "onnxruntime-ThirdPartyNotices.txt"))
    shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(res, "Glidecut-LICENSE.txt"))
    shutil.rmtree(work)
    print("built", BUNDLE)


if __name__ == "__main__":
    main()
