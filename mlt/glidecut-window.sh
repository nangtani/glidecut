#!/bin/sh
# Glidecut window (Linux): sits next to Shotcut or Kdenlive and makes bridge clips.
# First run: makes a private Python environment next to this file, installs numpy and
# onnxruntime (the AI) into it (needs internet once), and adds "Glidecut" to the
# applications menu.  Needs python3 with venv and tkinter
# (Debian/Ubuntu: sudo apt install python3-venv python3-tk).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/.venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "Setting up Glidecut (one time)..."
  python3 -c "import tkinter" 2>/dev/null || {
    echo "Python's tkinter is missing (e.g. sudo apt install python3-tk)"; exit 1; }
  python3 -m venv "$VENV" || { echo "python3 venv is missing (e.g. sudo apt install python3-venv)"; exit 1; }
fi
if ! "$VENV/bin/python" -c "import numpy, onnxruntime" 2>/dev/null; then
  echo "Installing numpy and onnxruntime (one time, needs internet)..."
  "$VENV/bin/python" -m pip install --quiet --upgrade pip numpy onnxruntime || {
    echo "onnxruntime could not be installed: Glidecut will use its non-AI engine."
    "$VENV/bin/python" -m pip install --quiet numpy; }
fi
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
rm -f "$APPS/glidecut-shotcut.desktop"  # the Shotcut-only version's entry
DESK="$APPS/glidecut.desktop"
if [ ! -f "$DESK" ]; then
  mkdir -p "$APPS"
  cat > "$DESK" <<EOF
[Desktop Entry]
Type=Application
Name=Glidecut
Comment=Bridge clips that hide jump cuts in Shotcut and Kdenlive
Exec="$VENV/bin/python" "$HERE/glidecut_window.py"
Terminal=false
Categories=AudioVideo;Video;
EOF
  echo "Added \"Glidecut\" to the applications menu."
fi
exec "$VENV/bin/python" "$HERE/glidecut_window.py" "$@"
