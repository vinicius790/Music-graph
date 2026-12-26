"""Motor grafico raster PNG + GIF89a animado 100% Python puro (zlib + struct)."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Sequence

RGB = tuple[int, int, int]

_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "*": ("00000", "00100", "10101", "01110", "10101", "00100", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00100", "01000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    ";": ("00000", "01100", "01100", "00000", "01100", "00100", "01000"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ">": ("01000", "00100", "00010", "00001", "00010", "00100", "01000"),
    "@": ("01110", "10001", "10111", "10101", "10111", "10000", "01110"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "{": ("00010", "00100", "00100", "01000", "00100", "00100", "00010"),
    "}": ("01000", "00100", "00100", "00010", "00100", "00100", "01000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "#": ("01010", "01010", "11111", "01010", "11111", "01010", "01010"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "a": ("00000", "00000", "01110", "00001", "01111", "10001", "01111"),
    "b": ("10000", "10000", "11110", "10001", "10001", "10001", "11110"),
    "c": ("00000", "00000", "01110", "10000", "10000", "10001", "01110"),
    "d": ("00001", "00001", "01111", "10001", "10001", "10001", "01111"),
    "e": ("00000", "00000", "01110", "10001", "11111", "10000", "01110"),
    "f": ("00110", "01001", "01000", "11100", "01000", "01000", "01000"),
    "g": ("00000", "01111", "10001", "01111", "00001", "00001", "01110"),
    "h": ("10000", "10000", "11110", "10001", "10001", "10001", "10001"),
    "i": ("00100", "00000", "01100", "00100", "00100", "00100", "01110"),
    "j": ("00010", "00000", "00110", "00010", "00010", "10010", "01100"),
    "k": ("10000", "10000", "10010", "10100", "11000", "10100", "10010"),
    "l": ("01100", "00100", "00100", "00100", "00100", "00100", "01110"),
    "m": ("00000", "00000", "11010", "10101", "10101", "10101", "10001"),
    "n": ("00000", "00000", "11110", "10001", "10001", "10001", "10001"),
    "o": ("00000", "00000", "01110", "10001", "10001", "10001", "01110"),
    "p": ("00000", "00000", "11110", "10001", "11110", "10000", "10000"),
    "q": ("00000", "00000", "01111", "10001", "01111", "00001", "00001"),
    "r": ("00000", "00000", "10110", "11001", "10000", "10000", "10000"),
    "s": ("00000", "00000", "01111", "10000", "01110", "00001", "11110"),
    "t": ("01000", "01000", "11100", "01000", "01000", "01001", "00110"),
    "u": ("00000", "00000", "10001", "10001", "10001", "10011", "01101"),
    "v": ("00000", "00000", "10001", "10001", "10001", "01010", "00100"),
    "w": ("00000", "00000", "10001", "10101", "10101", "11011", "10001"),
    "x": ("00000", "00000", "10001", "01010", "00100", "01010", "10001"),
    "y": ("00000", "00000", "10001", "10001", "01111", "00001", "01110"),
    "z": ("00000", "00000", "11111", "00010", "00100", "01000", "11111"),
}


class Canvas:
    """Buffer RGB com primitivas anti-aliased, alfa-blending, texto e saida PNG."""

    def __init__(self, width: int, height: int, bg: RGB = (255, 255, 255)) -> None:
        self.width = width
        self.height = height
        self.buf = bytearray([bg[0], bg[1], bg[2]]) * (width * height)

    def blend_px(self, x: int, y: int, color: RGB, alpha: float = 1.0) -> None:
        if x < 0 or y < 0 or x >= self.width or y >= self.height or alpha <= 0.0:
            return
        idx = (y * self.width + x) * 3
        if alpha >= 0.999:
            self.buf[idx] = color[0]
            self.buf[idx + 1] = color[1]
            self.buf[idx + 2] = color[2]
        else:
            inv = 1.0 - alpha
            self.buf[idx] = int(self.buf[idx] * inv + color[0] * alpha)
            self.buf[idx + 1] = int(self.buf[idx + 1] * inv + color[1] * alpha)
            self.buf[idx + 2] = int(self.buf[idx + 2] * inv + color[2] * alpha)

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color: RGB, alpha: float = 1.0) -> None:
        xa, xb = max(0, x0), min(self.width, x1)
        ya, yb = max(0, y0), min(self.height, y1)
        if xa >= xb or ya >= yb:
            return
        if alpha >= 0.999:
            row = bytes([color[0], color[1], color[2]]) * (xb - xa)
            stride = self.width * 3
            for y in range(ya, yb):
                p = y * stride + xa * 3
                self.buf[p : p + len(row)] = row
        else:
            for y in range(ya, yb):
                for x in range(xa, xb):
                    self.blend_px(x, y, color, alpha)

    def fill_round_rect(self, x0: int, y0: int, x1: int, y1: int, radius: int, color: RGB, alpha: float = 1.0) -> None:
        r = max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
        self.fill_rect(x0 + r, y0, x1 - r, y1, color, alpha)
        self.fill_rect(x0, y0 + r, x0 + r, y1 - r, color, alpha)
        self.fill_rect(x1 - r, y0 + r, x1, y1 - r, color, alpha)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r - 1, y0 + r), (x0 + r, y1 - r - 1), (x1 - r - 1, y1 - r - 1)):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    px, py = cx + dx, cy + dy
                    if (x0 <= px < x1) and (y0 <= py < y1) and (px < x0 + r or px >= x1 - r) and (py < y0 + r or py >= y1 - r):
                        dist = math.hypot(dx, dy)
                        if dist <= r + 0.5:
                            self.blend_px(px, py, color, alpha * max(0.0, min(1.0, r + 0.5 - dist)))

    def fill_circle(self, cx: float, cy: float, radius: float, color: RGB, alpha: float = 1.0) -> None:
        for y in range(max(0, int(math.floor(cy - radius - 1))), min(self.height - 1, int(math.ceil(cy + radius + 1))) + 1):
            for x in range(max(0, int(math.floor(cx - radius - 1))), min(self.width - 1, int(math.ceil(cx + radius + 1))) + 1):
                d = math.hypot(x - cx, y - cy)
                if d <= radius + 0.7:
                    self.blend_px(x, y, color, alpha * max(0.0, min(1.0, radius + 0.5 - d)))

    def draw_line(self, x0: float, y0: float, x1: float, y1: float, color: RGB, width: float = 1.5, alpha: float = 1.0) -> None:
        pad = width * 0.5 + 1.0
        dx, dy = x1 - x0, y1 - y0
        seg_len2 = dx * dx + dy * dy
        hw = width * 0.5
        if seg_len2 < 1e-9:
            self.fill_circle(x0, y0, hw, color, alpha)
            return
        inv = 1.0 / seg_len2
        for y in range(max(0, int(math.floor(min(y0, y1) - pad))), min(self.height - 1, int(math.ceil(max(y0, y1) + pad))) + 1):
            wy = y - y0
            for x in range(max(0, int(math.floor(min(x0, x1) - pad))), min(self.width - 1, int(math.ceil(max(x0, x1) + pad))) + 1):
                t = ((x - x0) * dx + wy * dy) * inv
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                dist = math.hypot(x - (x0 + t * dx), y - (y0 + t * dy))
                if dist <= hw + 0.75:
                    self.blend_px(x, y, color, alpha * max(0.0, min(1.0, hw + 0.5 - dist)))

    def draw_polyline(self, pts: Sequence[tuple[float, float] | None], color: RGB, width: float = 2.0, alpha: float = 1.0) -> None:
        prev: tuple[float, float] | None = None
        for pt in pts:
            if pt is None or math.isnan(pt[0]) or math.isnan(pt[1]):
                prev = None
                continue
            if prev is not None:
                self.draw_line(prev[0], prev[1], pt[0], pt[1], color, width=width, alpha=alpha)
            prev = pt

    def fill_quad(
        self, p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float],
        color: RGB, alpha: float = 0.25,
    ) -> None:
        poly = (p0, p1, p2, p3)
        ys = [p[1] for p in poly]
        edges = [(poly[i], poly[(i + 1) % 4]) for i in range(4)]
        for y in range(max(0, int(math.floor(min(ys)))), min(self.height - 1, int(math.ceil(max(ys)))) + 1):
            yf = y + 0.5
            xs: list[float] = []
            for (ax, ay), (bx, by) in edges:
                if (ay <= yf < by) or (by <= yf < ay):
                    xs.append(ax + ((yf - ay) / (by - ay)) * (bx - ax))
            if len(xs) < 2:
                continue
            xs.sort()
            for x in range(max(0, int(math.ceil(xs[0]))), min(self.width - 1, int(math.floor(xs[-1]))) + 1):
                self.blend_px(x, y, color, alpha)

    def draw_arrow(self, x0: float, y0: float, x1: float, y1: float, color: RGB, width: float = 2.0, head: float = 10.0) -> None:
        self.draw_line(x0, y0, x1, y1, color, width=width)
        ang = math.atan2(y1 - y0, x1 - x0)
        for delta in (2.6, -2.6):
            self.draw_line(x1, y1, x1 + head * math.cos(ang + delta), y1 + head * math.sin(ang + delta), color, width=width)

    def measure_text(self, text: str, scale: int = 2, spacing: int = 1) -> tuple[int, int]:
        return (0, 0) if not text else (len(text) * (5 + spacing) * scale - spacing * scale, 7 * scale)

    def draw_text(
        self, x: int, y: int, text: str, color: RGB = (0, 0, 0), scale: int = 2,
        align: str = "left", bold: bool = False, italic: bool = False, alpha: float = 1.0,
    ) -> None:
        w, _ = self.measure_text(text, scale=scale)
        cx = x if align == "left" else (x - w // 2 if align == "center" else x - w)
        for ch in text:
            glyph = _FONT_5X7.get(ch) or _FONT_5X7.get(ch.upper()) or _FONT_5X7[" "]
            for row_i, bits in enumerate(glyph):
                slant = (6 - row_i) * scale // 5 if italic else 0
                for col_i, bit in enumerate(bits):
                    if bit == "1":
                        px, py = cx + col_i * scale + slant, y + row_i * scale
                        self.fill_rect(px, py, px + scale + (1 if bold else 0), py + scale, color, alpha)
            cx += 6 * scale

    def to_png_bytes(self) -> bytes:
        stride = self.width * 3
        raw = bytearray((stride + 1) * self.height)
        for y in range(self.height):
            dst = y * (stride + 1)
            src = y * stride
            raw[dst] = 0
            raw[dst + 1 : dst + 1 + stride] = self.buf[src : src + stride]

        def chunk(ctype: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")

    def save_png(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_png_bytes())
        return out


def _lzw_encode_gif(indices: bytes, min_code_size: int = 8) -> bytes:
    clear_code = 1 << min_code_size
    end_code = clear_code + 1
    code_size = min_code_size + 1
    next_code = end_code + 1
    table: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}
    out = bytearray()
    bit_buf = 0
    bit_count = 0

    def emit(code: int) -> None:
        nonlocal bit_buf, bit_count
        bit_buf |= code << bit_count
        bit_count += code_size
        while bit_count >= 8:
            out.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_count -= 8

    emit(clear_code)
    prefix = b""
    for b in indices:
        cand = prefix + bytes([b])
        if cand in table:
            prefix = cand
        else:
            emit(table[prefix])
            if next_code < 4096:
                table[cand] = next_code
                next_code += 1
                if next_code > (1 << code_size) and code_size < 12:
                    code_size += 1
            else:
                emit(clear_code)
                table = {bytes([i]): i for i in range(clear_code)}
                next_code = end_code + 1
                code_size = min_code_size + 1
            prefix = bytes([b])
    if prefix:
        emit(table[prefix])
    emit(end_code)
    if bit_count > 0:
        out.append(bit_buf & 0xFF)

    packed = bytearray()
    for i in range(0, len(out), 255):
        blk = out[i : i + 255]
        packed.append(len(blk))
        packed.extend(blk)
    packed.append(0)
    return bytes(packed)


def save_animated_gif(frames: Sequence[Canvas], path: str | Path, fps: int = 10, scale_down: int = 2) -> Path:
    if not frames:
        raise ValueError("Nenhuma frame fornecida para o GIF.")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = max(1, frames[0].width // scale_down)
    h = max(1, frames[0].height // scale_down)
    delay_cs = max(2, int(round(100.0 / max(1, fps))))
    palette = bytearray()
    for r in range(6):
        for g in range(6):
            for b in range(6):
                palette.extend((r * 51, g * 51, b * 51))
    for i in range(40):
        v = int(round(i * 255 / 39))
        palette.extend((v, v, v))

    def quantize(c: Canvas) -> bytes:
        idx = bytearray(w * h)
        src, sw = c.buf, c.width
        for y in range(h):
            roff, doff = (y * scale_down) * sw * 3, y * w
            for x in range(w):
                p = roff + x * scale_down * 3
                r, g, b = src[p], src[p + 1], src[p + 2]
                if abs(r - g) <= 8 and abs(g - b) <= 8:
                    idx[doff + x] = 216 + min(39, (r * 39 + 127) // 255)
                else:
                    idx[doff + x] = ((r * 5 + 127) // 255) * 36 + ((g * 5 + 127) // 255) * 6 + ((b * 5 + 127) // 255)
        return bytes(idx)

    gif = bytearray(b"GIF89a" + struct.pack("<HHBBB", w, h, 0xF7, 0, 0) + palette)
    gif.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")
    for frame in frames:
        gif.extend(b"\x21\xF9\x04\x04" + struct.pack("<H", delay_cs) + b"\x00\x00")
        gif.extend(b"\x2C" + struct.pack("<HHHHB", 0, 0, w, h, 0) + b"\x08")
        gif.extend(_lzw_encode_gif(quantize(frame), 8))
    gif.append(0x3B)
    out.write_bytes(bytes(gif))
    return out
