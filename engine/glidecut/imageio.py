"""Dependency-free image files: PNG (read/write) and PPM (read/write).

Pillow is used for reading when it is installed; otherwise a small decoder
handles 8/16-bit grey, grey+alpha, RGB and RGBA non-interlaced PNGs.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np


def _to_u8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return np.clip(np.asarray(img, np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- PNG


def write_png(path: str, img: np.ndarray, level: int = 3) -> None:
    a = _to_u8(img)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, c = a.shape
    ctype = {1: 0, 2: 4, 3: 2, 4: 6}[c]
    raw = np.empty((h, 1 + w * c), np.uint8)
    raw[:, 0] = 2  # "Up" filter: cheap and decodes fast
    rows = a.reshape(h, w * c).astype(np.int16)
    up = np.vstack([rows[:1] * 0, rows[:-1]])
    raw[:, 1:] = ((rows - up) % 256).astype(np.uint8)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw.tobytes(), level)))
        f.write(chunk(b"IEND", b""))


def _unfilter(data: bytes, h: int, stride: int, bpp: int) -> np.ndarray:
    buf = np.frombuffer(data, np.uint8).reshape(h, stride + 1)
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        ft = buf[y, 0]
        line = buf[y, 1:].astype(np.int32)
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) % 256
        elif ft == 1:
            # Recon(x) = Filt(x) + Recon(x - bpp): a running sum per channel
            pad = (-stride) % bpp
            l2 = np.concatenate([line, np.zeros(pad, np.int32)]).reshape(-1, bpp)
            cur = (np.cumsum(l2, axis=0) % 256).reshape(-1)[:stride]
        else:
            cur = np.zeros(stride, np.int32)
            for x in range(stride):
                left = cur[x - bpp] if x >= bpp else 0
                up = prev[x]
                if ft == 3:
                    p = (left + up) >> 1
                else:  # 4: Paeth
                    ul = prev[x - bpp] if x >= bpp else 0
                    pa_, pb_, pc_ = abs(up - ul), abs(left - ul), abs(left + up - 2 * ul)
                    p = left if (pa_ <= pb_ and pa_ <= pc_) else (up if pb_ <= pc_ else ul)
                cur[x] = (line[x] + p) & 255
        out[y] = cur
        prev = cur
    return out


def read_png(path: str) -> np.ndarray:
    """Return float32 (H, W, 3) in [0, 1]."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            a = np.asarray(im.convert("RGB"))
        return a.astype(np.float32) / 255.0
    except ImportError:
        pass
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, idat = 8, []
    w = h = depth = ctype = interlace = None
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        t = data[pos + 4 : pos + 8]
        d = data[pos + 8 : pos + 8 + n]
        pos += 12 + n
        if t == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", d)
        elif t == b"IDAT":
            idat.append(d)
        elif t == b"IEND":
            break
    if interlace or ctype not in (0, 2, 4, 6) or depth not in (8, 16):
        raise ValueError(f"{path}: unsupported PNG (type {ctype}, depth {depth}, interlace {interlace})")
    c = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bps = depth // 8
    raw = _unfilter(zlib.decompress(b"".join(idat)), h, w * c * bps, c * bps)
    if depth == 16:
        a = raw.reshape(h, w * c, 2).astype(np.uint16)
        a = ((a[..., 0] << 8) | a[..., 1]).reshape(h, w, c).astype(np.float32) / 65535.0
    else:
        a = raw.reshape(h, w, c).astype(np.float32) / 255.0
    if c in (1, 2):
        a = np.repeat(a[:, :, :1], 3, axis=2)
    return np.ascontiguousarray(a[:, :, :3])


# --------------------------------------------------------------------------- PPM


def parse_ppm(data: bytes) -> tuple[np.ndarray, int]:
    """Parse one binary P6 image from the start of `data`; returns (img, bytes used)."""
    if data[:2] != b"P6":
        raise ValueError("not a P6 PPM")
    fields, pos = [], 2
    while len(fields) < 3:
        while data[pos : pos + 1].isspace():
            pos += 1
        if data[pos : pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end : end + 1].isspace():
            end += 1
        fields.append(int(data[pos:end]))
        pos = end
    pos += 1
    w, h, mx = fields
    bps = 2 if mx > 255 else 1
    n = w * h * 3 * bps
    if bps == 1:
        a = np.frombuffer(data, np.uint8, n, pos).reshape(h, w, 3).astype(np.float32) / mx
    else:
        a = np.frombuffer(data, ">u2", w * h * 3, pos).reshape(h, w, 3).astype(np.float32) / mx
    return a, pos + n


def read_ppm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        return parse_ppm(f.read())[0]


def write_ppm(path: str, img: np.ndarray) -> None:
    a = _to_u8(img)[:, :, :3]
    h, w = a.shape[:2]
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(np.ascontiguousarray(a).tobytes())


def read_image(path: str) -> np.ndarray:
    low = path.lower()
    if low.endswith((".ppm", ".pnm")):
        return read_ppm(path)
    if low.endswith(".npy"):
        return np.load(path).astype(np.float32)
    return read_png(path)


def write_image(path: str, img: np.ndarray) -> None:
    low = path.lower()
    if low.endswith((".ppm", ".pnm")):
        write_ppm(path, img)
    elif low.endswith(".npy"):
        np.save(path, np.asarray(img, np.float32))
    else:
        write_png(path, img)
