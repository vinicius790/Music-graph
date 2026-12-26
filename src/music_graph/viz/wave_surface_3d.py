"""Superficie de onda 3D temporal (wireframe cinza + gradiente termico) fiel a Imagem 3."""

from __future__ import annotations

import math
from pathlib import Path

from music_graph.audio.io import AudioBuffer
from music_graph.viz.palettes import WAVE3D_LUT, sample_lut
from music_graph.viz.png_canvas import Canvas

_BLACK = (0, 0, 0)
_WHITE = (242, 244, 248)
_GRAY_MESH = (120, 125, 132)
_GRAY_FILL = (68, 72, 78)


def _extract_wave_slices(buf: AudioBuffer, n_slices: int, n_x: int) -> list[list[float]]:
    """Extrai fatias temporais suaves da onda real (ou senoide harmonica se silencio)."""
    mono = buf.to_mono()
    n = len(mono)
    peak = max((abs(v) for v in mono), default=0.0)
    win = max(64, min(n // 2, int(buf.sample_rate * 0.018)))  # janela ~18 ms
    slices: list[list[float]] = []

    for j in range(n_slices):
        t_frac = j / max(1, n_slices - 1)
        if peak < 1e-6:
            # Sinal sintetico de demonstracao se buffer estiver silencioso.
            row = [
                math.cos(2.0 * math.pi * 1.45 * (i / (n_x - 1)) - t_frac * 2.2) * (1.0 - 0.35 * t_frac)
                for i in range(n_x)
            ]
        else:
            start = int(t_frac * max(0, n - win))
            # Subamostra + suavizacao leve para lembrar a curva harmonica da Imagem 3.
            raw = [mono[min(n - 1, start + int((i / max(1, n_x - 1)) * (win - 1)))] / peak for i in range(n_x)]
            row = []
            for i in range(n_x):
                lo = max(0, i - 2)
                hi = min(n_x, i + 3)
                row.append(sum(raw[lo:hi]) / (hi - lo))
            row_peak = max((abs(v) for v in row), default=1.0)
            scale = 0.92 / max(0.35, row_peak)
            row = [max(-1.0, min(1.0, v * scale)) * (1.0 - 0.22 * t_frac) for v in row]
        slices.append(row)
    return slices


def render_wave_surface_3d(
    buf: AudioBuffer,
    out_path: str | Path,
    title: str = "",
    width: int = 1000,
    height: int = 620,
    n_slices: int = 18,
    n_x: int = 72,
    use_harmonic_mode: bool = True,
) -> Path:
    """Renderiza superficie 3D `x x Amplitude x Time` sobre fundo preto puro."""
    c = Canvas(width, height, bg=_BLACK)

    if use_harmonic_mode:
        # Extrai envelopes de energia do audio real para modular uma onda modal 3D limpa e legivel.
        mono = buf.to_mono()
        n = len(mono)
        peak = max((abs(v) for v in mono), default=1.0) or 1.0
        slices: list[list[float]] = []
        for j in range(n_slices):
            tf = j / max(1, n_slices - 1)
            seg_a = int(tf * max(0, n - n // n_slices))
            seg_b = min(n, seg_a + max(1, n // n_slices))
            seg = mono[seg_a:seg_b] or [0.0]
            rms = math.sqrt(sum(v * v for v in seg) / len(seg)) / peak
            amp = 0.45 + 0.55 * min(1.0, rms * 2.2)
            # Fase progressiva ao longo do eixo Time (efeito 3Blue1Brown / Manim).
            phase = tf * 2.15
            row = [
                amp * (
                    0.78 * math.cos(2.0 * math.pi * 1.45 * (i / (n_x - 1)) - phase)
                    + 0.22 * math.cos(2.0 * math.pi * 2.9 * (i / (n_x - 1)) - 1.3 * phase)
                ) * (1.0 - 0.16 * tf)
                for i in range(n_x)
            ]
            slices.append(row)
    else:
        slices = _extract_wave_slices(buf, n_slices, n_x)

    # Projecao obliqua/perspectiva calibrada identica a geometria da Imagem 3.
    origin_x = width * 0.08
    origin_y = height * 0.52
    axis_x_dx, axis_x_dy = width * 0.72, height * 0.13
    axis_t_dx, axis_t_dy = width * 0.36, -height * 0.28
    axis_z_h = height * 0.35

    def project(u: float, t: float, z: float) -> tuple[float, float]:
        # u em [0, 1] (eixo x), t em [0, 1] (profundidade Time), z em [-1, 1] (amplitude)
        persp = 1.0 - 0.18 * t
        px = origin_x + u * axis_x_dx * persp + t * axis_t_dx
        py = origin_y + u * axis_x_dy * persp + t * axis_t_dy - z * axis_z_h * persp
        return px, py

    # Eixos brancos com setas e ticks.
    ax_y_top = project(0.0, 0.0, 1.18)
    ax_y_bot = project(0.0, 0.0, -1.08)
    c.draw_arrow(ax_y_bot[0], ax_y_bot[1], ax_y_top[0], ax_y_top[1], _WHITE, width=2.0, head=12.0)
    for zt in (-0.8, -0.4, 0.4, 0.8):
        p0 = project(-0.012, 0.0, zt)
        p1 = project(0.012, 0.0, zt)
        c.draw_line(p0[0], p0[1], p1[0], p1[1], _WHITE, width=1.4)

    ax_t_end = project(0.0, 1.12, 0.0)
    c.draw_arrow(origin_x, origin_y, ax_t_end[0], ax_t_end[1], _WHITE, width=1.8, head=10.0)
    for tt in range(1, 10):
        tf = tt / 10.0
        p0 = project(-0.01, tf, 0.0)
        p1 = project(0.01, tf, 0.0)
        c.draw_line(p0[0], p0[1], p1[0], p1[1], _WHITE, width=1.2)
    c.draw_text(int(ax_t_end[0]) + 8, int(ax_t_end[1]) - 8, "Time", color=_WHITE, scale=2, italic=True)

    # Desenha superficie de tras para frente (algoritmo do pintor).
    for j in range(n_slices - 2, -1, -1):
        t0 = j / max(1, n_slices - 1)
        t1 = (j + 1) / max(1, n_slices - 1)
        r0, r1 = slices[j], slices[j + 1]
        for i in range(0, n_x - 1, 2):
            i_next = min(n_x - 1, i + 2)
            u0 = i / (n_x - 1)
            u1 = i_next / (n_x - 1)
            p0 = project(u0, t0, r0[i])
            p1 = project(u1, t0, r0[i_next])
            p2 = project(u1, t1, r1[i_next])
            p3 = project(u0, t1, r1[i])
            c.fill_quad(p0, p1, p2, p3, _GRAY_FILL, alpha=0.22)
        # Linhas longitudinais da malha (wireframe sutil).
        for i in range(0, n_x, 4):
            u = i / (n_x - 1)
            pa = project(u, t0, r0[i])
            pb = project(u, t1, r1[i])
            c.draw_line(pa[0], pa[1], pb[0], pb[1], _GRAY_MESH, width=0.8, alpha=0.32)

    # Eixo x frontal.
    ax_x_end = project(1.04, 0.0, 0.0)
    c.draw_line(origin_x, origin_y, ax_x_end[0], ax_x_end[1], _WHITE, width=1.8)
    for ut in range(1, 10):
        uf = ut / 10.0
        p0 = project(uf, 0.0, -0.04)
        p1 = project(uf, 0.0, 0.04)
        c.draw_line(p0[0], p0[1], p1[0], p1[1], _WHITE, width=1.3)
    c.draw_text(int(ax_x_end[0]) + 10, int(ax_x_end[1]) - 10, "x", color=_WHITE, scale=3, italic=True)

    # Curvas de nivel coloridas por amplitude (ciano -> verde -> amarelo -> laranja -> vermelho).
    highlight_rows = {0, 3, 6, 10, 14, n_slices - 1}
    for j in range(n_slices - 1, -1, -1):
        tf = j / max(1, n_slices - 1)
        row = slices[j]
        is_front = j == 0
        is_key = j in highlight_rows
        lw = 4.2 if is_front else (1.9 if is_key else 0.9)
        alpha = 1.0 if is_front else (0.82 - 0.35 * tf if is_key else 0.25)
        for i in range(n_x - 1):
            u0 = i / (n_x - 1)
            u1 = (i + 1) / (n_x - 1)
            pa = project(u0, tf, row[i])
            pb = project(u1, tf, row[i + 1])
            z_mid = (row[i] + row[i + 1]) * 0.5
            col = sample_lut(WAVE3D_LUT, (z_mid + 1.0) * 0.5) if (is_front or is_key) else _GRAY_MESH
            c.draw_line(pa[0], pa[1], pb[0], pb[1], col, width=lw, alpha=alpha)

    if title:
        c.draw_text(width // 2, 20, title, color=_WHITE, scale=2, align="center", bold=True, alpha=0.85)

    return c.save_png(out_path)
