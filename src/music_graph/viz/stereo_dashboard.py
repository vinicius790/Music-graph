"""Dashboard estereo 4 paineis (Waveform L/R + Espectrograma L/R) fiel a Imagem 2."""

from __future__ import annotations

from pathlib import Path

from music_graph.audio.dsp import compute_stft
from music_graph.audio.io import AudioBuffer
from music_graph.viz.palettes import THERMAL_LUT, sample_lut
from music_graph.viz.png_canvas import Canvas

_MINT = (135, 232, 188)
_BG = (8, 8, 10)
_AXIS = (180, 185, 195)
_GRID = (38, 42, 48)


def _draw_wave(c: Canvas, samples: list[float], x0: int, y0: int, x1: int, y1: int, label: str) -> None:
    pw, ph = x1 - x0, y1 - y0
    mid, half_h = (y0 + y1) // 2, (ph - 8) * 0.5
    c.fill_rect(x0, y0, x1, y1, _BG)
    for db in (-3, -6, -15, -30):
        lin = 10.0 ** (db / 20.0)
        for sgn in (1.0, -1.0):
            yy = int(round(mid - sgn * lin * half_h))
            c.draw_line(x0, yy, x1, yy, _GRID, width=1.0)
    c.draw_line(x0, mid, x1, mid, (75, 95, 85), width=1.0)
    n = len(samples)
    if n:
        for px in range(pw):
            a = int(px * n / pw)
            b = max(a + 1, int((px + 1) * n / pw))
            seg = samples[a : min(n, b)]
            ya = int(round(mid - max(-1.0, min(1.0, max(seg))) * half_h))
            yb = int(round(mid - max(-1.0, min(1.0, min(seg))) * half_h))
            c.draw_line(x0 + px, ya, x0 + px, yb, _MINT, width=1.2)
    c.draw_text(x0 + 8, y0 + 6, label, color=_MINT, scale=2, bold=True)
    for db_lbl, lin in ((" -3", 0.708), (" -6", 0.501), ("-15", 0.178)):
        c.draw_text(x1 + 6, int(mid - lin * half_h) - 6, db_lbl, color=_AXIS, scale=1)
        c.draw_text(x1 + 6, int(mid + lin * half_h) - 6, db_lbl, color=_AXIS, scale=1)
    c.draw_text(x1 + 6, mid - 5, "-inf", color=_AXIS, scale=1)
    c.draw_line(x0, y0, x1, y0, _GRID, 1.2)
    c.draw_line(x0, y1, x1, y1, _GRID, 1.2)


def _draw_spec(c: Canvas, samples: list[float], sr: int, x0: int, y0: int, x1: int, y1: int, label: str) -> None:
    pw, ph = x1 - x0, y1 - y0
    hop = max(128, len(samples) // 220) if len(samples) > 40000 else 256
    stft = compute_stft(samples, sr, n_fft=1024, hop_length=hop, min_db=-80.0)
    f_max = min(10000.0, stft.freqs_hz[-1])
    df = stft.freqs_hz[1] - stft.freqs_hz[0]
    n_bins, n_frames = len(stft.freqs_hz), len(stft.times_s)
    for py in range(ph):
        hz = (1.0 - py / max(1, ph - 1)) * f_max
        k = max(0, min(n_bins - 1, int(round(hz / df))))
        row, yy = stft.db[k], y0 + py
        for px in range(pw):
            fi = min(n_frames - 1, int((px / max(1, pw - 1)) * (n_frames - 1)))
            col = sample_lut(THERMAL_LUT, (row[fi] + 80.0) / 80.0)
            idx = (yy * c.width + x0 + px) * 3
            c.buf[idx], c.buf[idx + 1], c.buf[idx + 2] = col
    c.draw_text(x0 + 8, y0 + 6, label, color=(255, 220, 120), scale=2, bold=True)
    for hz in (1000, 2000, 4000, 6000, 10000):
        if hz <= f_max:
            yy = int(round(y1 - (hz / f_max) * ph))
            c.draw_line(x1, yy, x1 + 4, yy, _AXIS, 1.0)
            c.draw_text(x1 + 8, yy - 5, f"{hz // 1000}k", color=_AXIS, scale=1)
    c.draw_line(x0, y0, x1, y0, _GRID, 1.2)
    c.draw_line(x0, y1, x1, y1, _GRID, 1.2)


def render_stereo_dashboard(
    buf: AudioBuffer,
    out_path: str | Path,
    title: str = "Stereo Audio Editor View (Waveform + Spectrogram L/R)",
    width: int = 1200,
    height: int = 720,
) -> Path:
    left_ch, right_ch = buf.to_stereo()
    c = Canvas(width, height, bg=(18, 18, 22))
    x0, x1, top_bar = 28, width - 72, 46
    c.fill_rect(0, 0, width, top_bar, (34, 34, 40))
    c.draw_text(x0, 15, title, color=(235, 238, 244), scale=2, bold=True)
    c.draw_text(x1, 15, f"SR={buf.sample_rate} Hz | {buf.duration_s:.2f}s", color=_MINT, scale=2, align="right")
    ry = top_bar + 4
    for i in range(11):
        frac = i / 10.0
        xx = int(round(x0 + frac * (x1 - x0)))
        t_s = frac * buf.duration_s
        c.draw_line(xx, ry + 14, xx, ry + 20, _AXIS, 1.0)
        c.draw_text(xx, ry + 2, f"{int(t_s // 60)}:{t_s % 60:04.1f}", color=_AXIS, scale=1, align="center")
    by0 = ry + 24
    ph = (height - by0 - 32) // 4
    _draw_wave(c, left_ch, x0, by0, x1, by0 + ph, "L WAVEFORM (dB)")
    _draw_wave(c, right_ch, x0, by0 + ph + 4, x1, by0 + 2 * ph + 4, "R WAVEFORM (dB)")
    _draw_spec(c, left_ch, buf.sample_rate, x0, by0 + 2 * ph + 8, x1, by0 + 3 * ph + 8, "L SPECTROGRAM (Hz)")
    _draw_spec(c, right_ch, buf.sample_rate, x0, by0 + 3 * ph + 12, x1, by0 + 4 * ph + 12, "R SPECTROGRAM (Hz)")
    return c.save_png(out_path)
