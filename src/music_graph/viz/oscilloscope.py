"""Osciloscopio / Waveform digital (ciano -> azul-royal, grade verde e playhead vermelho) fiel a Imagem 4."""

from __future__ import annotations

from pathlib import Path

from music_graph.audio.io import AudioBuffer
from music_graph.viz.palettes import OSC_LUT, sample_lut
from music_graph.viz.png_canvas import Canvas

_BG = (0, 2, 4)
_GRID = (14, 54, 28)
_PLAYHEAD = (255, 42, 42)
_TEXT = (150, 225, 210)


def render_oscilloscope(
    buf: AudioBuffer,
    out_path: str | Path,
    playhead_frac: float = 0.5,
    width: int = 1100,
    height: int = 580,
    title: str = "",
) -> Path:
    """Renderiza forma de onda bipolar em barras finas densas com cursor vertical vermelho."""
    mono = buf.to_mono()
    n = len(mono)
    c = Canvas(width, height, bg=_BG)
    mid = height // 2
    half_h = (height - 46) * 0.5

    # Grade verde escura sutil.
    for gx in range(0, width, 72):
        c.draw_line(gx, 0, gx, height, _GRID, width=1.0)
    for gy in range(0, height, 68):
        c.draw_line(0, gy, width, gy, _GRID, width=1.0)
    c.draw_line(0, mid, width, mid, (26, 92, 48), width=1.2)

    # Barras verticais densas (efeito LED/osciloscopio da Imagem 4).
    peak = max((abs(v) for v in mono), default=1.0) or 1.0
    step_px = 4
    margin_x = 12
    usable_w = max(1, width - 2 * margin_x)
    for px in range(margin_x, width - margin_x, step_px):
        frac = (px - margin_x) / usable_w
        a = int(frac * n)
        b = max(a + 1, int((frac + step_px / usable_w) * n))
        seg = mono[a:min(n, b)] or [0.0]
        lo = min(seg) / peak
        hi = max(seg) / peak
        ya = int(round(mid - hi * half_h * 0.96))
        yb = int(round(mid - lo * half_h * 0.96))
        if yb - ya < 2:
            ya, yb = mid - 1, mid + 1
        col = sample_lut(OSC_LUT, frac)
        # Halo leve + barra central nitida.
        c.fill_rect(px - 1, ya, px + 3, yb, col, alpha=0.22)
        c.fill_rect(px, ya, px + 2, yb, col, alpha=0.96)

    # Playhead vertical vermelho fino.
    ph_x = int(round(max(0.0, min(1.0, playhead_frac)) * (width - 1)))
    c.draw_line(ph_x, 0, ph_x, height, _PLAYHEAD, width=3.5, alpha=0.28)
    c.draw_line(ph_x, 0, ph_x, height, _PLAYHEAD, width=1.6, alpha=1.0)

    if title:
        c.draw_text(16, 12, title, color=_TEXT, scale=2, bold=True, alpha=0.85)
    t_now = playhead_frac * buf.duration_s
    c.draw_text(width - 16, 12, f"t = {t_now:.2f}s / {buf.duration_s:.2f}s", color=_TEXT, scale=2, align="right", alpha=0.8)

    return c.save_png(out_path)
