#!/bin/sh
# Glidecut for Kdenlive / Shotcut (Linux/macOS). First run makes a private Python
# environment next to this file and installs numpy into it (needs internet once).
# Usage: ./glidecut-kdenlive.sh [project.kdenlive|project.mlt] [options]   (no args = window)
# Set GLIDECUT_EXTRAS="onnxruntime opencv-python-headless" before the first run for extras.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="$HERE/.venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "Setting up Glidecut (one time)..."
  python3 -m venv "$VENV" || { echo "Python 3.9+ with venv is needed (e.g. sudo apt install python3-venv)"; exit 1; }
  "$VENV/bin/python" -m pip install --quiet --upgrade pip numpy
  [ -n "$GLIDECUT_EXTRAS" ] && "$VENV/bin/python" -m pip install --quiet $GLIDECUT_EXTRAS
fi
exec "$VENV/bin/python" "$HERE/glidecut_mlt.py" "$@"
