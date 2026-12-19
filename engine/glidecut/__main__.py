"""Command line and helper process.

  python -m glidecut engines [--model rife.onnx]
  python -m glidecut bridge A.png B.png --frames 6 --out DIR [--engine auto] [--model rife.onnx]
  python -m glidecut serve        # JSON-lines helper on stdin/stdout (see filmcraft/SPEC.md)

Helper protocol, one JSON object per line:
  -> {"op": "hello"}
  <- {"ok": true, "name": "glidecut", "version": "...", "protocol": 1, "engines": [...]}
  -> {"op": "bridge", "id": 7, "a": "a.png", "b": "b.png", "frames": 6,
      "times": [..]?, "engine": "auto", "model": null, "out": "dir", "prefix": "bridge_",
      "format": "png"}
  <- {"ok": true, "id": 7, "engine": "flow", "seconds": 1.9, "files": ["dir/bridge_0001.png", ...]}
  <- {"ok": false, "id": 7, "error": "..."}
  -> {"op": "quit"}
Progress lines {"progress": "..."} may precede a reply.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__, available_engines, bridge_frames
from .imageio import read_image, write_image


def run_bridge(req: dict, log=None) -> dict:
    a = read_image(req["a"])
    b = read_image(req["b"])
    frames, info = bridge_frames(
        a,
        b,
        req.get("frames"),
        times=req.get("times"),
        engine=req.get("engine", "auto"),
        model=req.get("model"),
        work_size=int(req.get("work_size", 640)),
        log=log,
    )
    out = req.get("out") or "."
    os.makedirs(out, exist_ok=True)
    prefix = req.get("prefix", "bridge_")
    ext = req.get("format", "png").lstrip(".")
    files = []
    for i, f in enumerate(frames, 1):
        p = os.path.join(out, f"{prefix}{i:04d}.{ext}")
        write_image(p, f)
        files.append(p)
    return {**info, "files": files}


def serve(stdin=sys.stdin, stdout=sys.stdout) -> int:
    def send(obj):
        stdout.write(json.dumps(obj) + "\n")
        stdout.flush()

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            send({"ok": False, "error": f"bad json: {e}"})
            continue
        op, rid = req.get("op"), req.get("id")
        try:
            if op == "hello":
                send({"ok": True, "id": rid, "name": "glidecut", "version": __version__,
                      "protocol": 1, "engines": available_engines(req.get("model"))})
            elif op == "bridge":
                res = run_bridge(req, log=lambda m: send({"progress": m, "id": rid}))
                send({"ok": True, "id": rid, **res})
            elif op == "quit":
                send({"ok": True, "id": rid})
                return 0
            else:
                send({"ok": False, "id": rid, "error": f"unknown op {op!r}"})
        except Exception as e:  # report, keep serving
            send({"ok": False, "id": rid, "error": f"{type(e).__name__}: {e}"})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="glidecut", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("engines", help="list engines usable here")
    e.add_argument("--model")
    b = sub.add_parser("bridge", help="make in-between frames from A to B")
    b.add_argument("a")
    b.add_argument("b")
    b.add_argument("--frames", type=int, default=6)
    b.add_argument("--out", default="bridge")
    b.add_argument("--prefix", default="bridge_")
    b.add_argument("--format", default="png", choices=["png", "ppm", "npy"])
    b.add_argument("--engine", default="auto")
    b.add_argument("--model")
    b.add_argument("--work-size", type=int, default=640)
    sub.add_parser("serve", help="JSON-lines helper on stdin/stdout")
    args = ap.parse_args(argv)

    if args.cmd == "engines":
        print(json.dumps(available_engines(args.model)))
        return 0
    if args.cmd == "serve":
        return serve()
    res = run_bridge(
        {"a": args.a, "b": args.b, "frames": args.frames, "out": args.out, "prefix": args.prefix,
         "format": args.format, "engine": args.engine, "model": args.model, "work_size": args.work_size},
        log=lambda m: print(m, file=sys.stderr),
    )
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
