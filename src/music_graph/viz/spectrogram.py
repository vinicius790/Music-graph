"""Espectrograma logaritmico `magma` (-80 dB a +0 dB) fiel a Imagem 1."""

from __future__ import annotations

import math
from pathlib import Path

from music_graph.audio.dsp import STFTResult
from music_graph.config import SPECTROGRAM_HZ_TICKS
from music_graph.viz.palettes import MAGMA_LUT, sample_lut
from music_graph.viz.png_canvas import Canvas

_WHITE, _BLACK = (255, 255, 255), (0, 0, 0)


def _hz_to_log_pos(hz: float, f_max: float) -> float:
    f_ref, lin_band = 32.0, 0.08
    if hz <= 0.0:
        return 0.0
    if hz < f_ref:
        return lin_band * (hz / f_ref)
    return lin_band + (1.0 - lin_band) * (math.log2(hz / f_ref) / max(1e-9, math.log2(f_max / f_ref)))


def _log_pos_to_hz(pos: float, f_max: float) -> float:
    f_ref, lin_band = 32.0, 0.08
    if pos <= lin_band:
        return f_ref * max(0.0, pos / lin_band)
    return f_ref * (2.0 ** (((pos - lin_band) / (1.0 - lin_band)) * math.log2(f_max / f_ref)))


def render_spectrogram_magma(
    stft: STFTResult,
    out_path: str | Path,
    title: str = "Spectrogram",
    min_db: float = -80.0,
    max_db: float = 0.0,
    width: int = 1000,
    height: int = 620,
) -> Path:
    c = Canvas(width, height, bg=_WHITE)
    left, right, top, bottom = 96, width - 166, 62, height - 68
    plot_w, plot_h = right - left, bottom - top
    c.draw_text((left + right) // 2, 18, title, color=_BLACK, scale=3, align="center", bold=True)
    f_max = min(stft.freqs_hz[-1] if stft.freqs_hz else 8192.0, 11025.0)
    n_bins, n_frames = len(stft.freqs_hz), len(stft.times_s)
    df = stft.freqs_hz[1] - stft.freqs_hz[0] if n_bins > 1 else 1.0
    db_span = max(1e-6, max_db - min_db)

    for py in range(plot_h):
        hz = _log_pos_to_hz(1.0 - py / max(1, plot_h - 1), f_max)
        k = max(0, min(n_bins - 1, int(round(hz / df))))
        row_db = stft.db[k]
        cy = top + py
        for px in range(plot_w):
            fi = min(n_frames - 1, int((px / max(1, plot_w - 1)) * (n_frames - 1)))
            col = sample_lut(MAGMA_LUT, (row_db[fi] - min_db) / db_span)
            idx = (cy * width + left + px) * 3
            c.buf[idx], c.buf[idx + 1], c.buf[idx + 2] = col

    for a, b in (((left, top), (right, top)), ((left, bottom), (right, bottom)), ((left, top), (left, bottom)), ((right, top), (right, bottom))):
        c.draw_line(a[0], a[1], b[0], b[1], _BLACK, 1.5)
    for hz in SPECTROGRAM_HZ_TICKS:
        if hz <= f_max:
            yy = int(round(bottom - _hz_to_log_pos(float(hz), f_max) * plot_h))
            c.draw_line(left - 6, yy, left, yy, _BLACK, 1.5)
            c.draw_text(left - 12, yy - 7, str(hz), color=_BLACK, scale=2, align="right")
    c.draw_text(10, (top + bottom) // 2 - 7, "Hz", color=_BLACK, scale=2, bold=True)

    dur = stft.times_s[-1] if stft.times_s else 1.0
    for i in range(7):
        frac = i / 6.0
        xx = int(round(left + frac * plot_w))
        c.draw_line(xx, bottom, xx, bottom + 6, _BLACK, 1.5)
        c.draw_text(xx, bottom + 12, f"{frac * dur:.1f}", color=_BLACK, scale=2, align="center")
    c.draw_text((left + right) // 2, bottom + 38, "Time (s)", color=_BLACK, scale=2, align="center", bold=True)

    cb_x0, cb_x1 = right + 24, right + 54
    for py in range(plot_h):
        c.fill_rect(cb_x0, top + py, cb_x1, top + py + 1, sample_lut(MAGMA_LUT, 1.0 - py / max(1, plot_h - 1)))
    for a, b in (((cb_x0, top), (cb_x1, top)), ((cb_x0, bottom), (cb_x1, bottom)), ((cb_x0, top), (cb_x0, bottom)), ((cb_x1, top), (cb_x1, bottom))):
        c.draw_line(a[0], a[1], b[0], b[1], _BLACK, 1.4)
    for db_tick in range(0, -81, -10):
        norm = (db_tick - min_db) / db_span
        if 0.0 <= norm <= 1.0:
            yy = int(round(bottom - norm * plot_h))
            c.draw_line(cb_x1, yy, cb_x1 + 5, yy, _BLACK, 1.4)
            c.draw_text(cb_x1 + 10, yy - 7, f"{'+' if db_tick == 0 else ''}{db_tick} dB", color=_BLACK, scale=2, align="left")
    return c.save_png(out_path)
