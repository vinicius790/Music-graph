"""Visualizacoes cientificas avancadas (Capitulos 3.5 e 5.2/5.3 do Plano Mestre) em Python puro:
    1. `cqt_synchrosqueezed.png`: Constant-Q Transform (C1..B6) vs Synchrosqueezed Reassigned STFT.
    2. `tonal_geometry.svg` + `tonal_geometry.png`: DFT de Classes de Altura Z_12, Tonnetz Neo-Riemanniano e Spiral Array 3D.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

from music_graph.audio.io import AudioBuffer
from music_graph.audio.time_frequency import compute_cqt, compute_synchrosqueezed_stft
from music_graph.math_core.score_schema import ScoreProject
from music_graph.math_core.theory import PITCH_CLASSES, SymbolicAnalysis
from music_graph.math_core.tonal_spaces import (
    pitch_class_dft,
    spiral_array_center_of_effect,
    spiral_array_pitch_3d,
    tonnetz_centroid_6d,
)
from music_graph.viz.palettes import MAGMA_LUT, sample_lut
from music_graph.viz.png_canvas import Canvas


def render_cqt_and_synchrosqueezed_png(
    buf: AudioBuffer,
    out_path: str | Path,
    width: int = 1120,
    height: int = 680,
) -> Path:
    """Renderiza comparacao dupla: Constant-Q Transform (superior) e Synchrosqueezed STFT (inferior)."""
    mono = buf.to_mono()
    sr = buf.sample_rate
    hop_cqt = max(256, len(mono) // 180)
    cqt = compute_cqt(mono, sr, f_min_hz=32.7032, n_bins=72, bins_per_octave=12, hop_length=hop_cqt)
    hop_sst = max(256, len(mono) // 200)
    sst = compute_synchrosqueezed_stft(mono, sr, n_fft=1024, hop_length=hop_sst)

    width = max(320, int(width))
    height = max(240, int(height))
    t_scale = 2 if (width >= 900 and height >= 520) else 1
    header_h = 46 if t_scale == 2 else 28

    c = Canvas(width, height, bg=(14, 16, 22))
    c.fill_rect(0, 0, width, header_h, (22, 26, 36))
    c.draw_text(
        24 if t_scale == 2 else 14,
        15 if t_scale == 2 else 9,
        "ADVANCED TIME-FREQUENCY: CONSTANT-Q (CQT) & SYNCHROSQUEEZED STFT",
        color=(238, 242, 248),
        scale=t_scale,
        bold=True,
    )

    x0 = 84 if t_scale == 2 else 52
    x1 = width - (40 if t_scale == 2 else 20)
    pw = max(16, x1 - x0)

    # Painel Superior: CQT (72 semitons: C1..B6)
    y0_a = header_h + (26 if t_scale == 2 else 18)
    y1_a = int(round(height * 0.494))
    ph_a = max(16, y1_a - y0_a)
    c.draw_text(x0, y0_a - (18 if t_scale == 2 else 12), "1. CONSTANT-Q TRANSFORM (12 BINS/OCTAVE, C1..B6, -80..0 DB)", color=(0, 229, 255), scale=t_scale, bold=True)
    nb_cqt, nf_cqt = len(cqt.db), len(cqt.times_s)
    for py in range(ph_a):
        bi = max(0, min(nb_cqt - 1, int((1.0 - py / max(1, ph_a - 1)) * (nb_cqt - 1))))
        row = cqt.db[bi]
        yy = y0_a + py
        for px in range(pw):
            fi = min(nf_cqt - 1, int((px / max(1, pw - 1)) * (nf_cqt - 1)))
            col = sample_lut(MAGMA_LUT, (row[fi] + 80.0) / 80.0)
            idx = (yy * width + x0 + px) * 3
            c.buf[idx], c.buf[idx + 1], c.buf[idx + 2] = col

    for oct_i, lbl in enumerate(("C1", "C2", "C3", "C4", "C5", "C6")):
        yy = int(round(y1_a - (oct_i * 12 / 71.0) * ph_a))
        c.draw_line(x0 - 5, yy, x0, yy, (220, 225, 235), 1.4)
        c.draw_text(x0 - 10, yy - (6 if t_scale == 2 else 4), lbl, color=(220, 225, 235), scale=t_scale, align="right")

    # Painel Inferior: Synchrosqueezed Reassigned STFT (ate 4000 Hz para exibir cristas ultra-finas!)
    y0_b = int(round(height * 0.562))
    y1_b = height - (44 if t_scale == 2 else 26)
    ph_b = max(16, y1_b - y0_b)
    c.draw_text(x0, y0_b - (18 if t_scale == 2 else 12), "2. SYNCHROSQUEEZED REASSIGNED STFT (SHARPENED INSTANTANEOUS FREQUENCY RIDGES)", color=(255, 168, 76), scale=t_scale, bold=True)
    f_max_sst = min(4000.0, sst.freqs_hz[-1] if sst.freqs_hz else 4000.0)
    df_sst = sst.freqs_hz[1] - sst.freqs_hz[0] if len(sst.freqs_hz) > 1 else 1.0
    nb_sst, nf_sst = len(sst.squeezed_db), len(sst.times_s)
    for py in range(ph_b):
        pos = 1.0 - py / max(1, ph_b - 1)
        hz = 40.0 * ((f_max_sst / 40.0) ** pos)
        bi = max(0, min(nb_sst - 1, int(round(hz / df_sst))))
        row = sst.squeezed_db[bi]
        yy = y0_b + py
        for px in range(pw):
            fi = min(nf_sst - 1, int((px / max(1, pw - 1)) * (nf_sst - 1)))
            col = sample_lut(MAGMA_LUT, (row[fi] + 80.0) / 80.0)
            idx = (yy * width + x0 + px) * 3
            c.buf[idx], c.buf[idx + 1], c.buf[idx + 2] = col

    for hz_t in (64, 125, 250, 500, 1000, 2000, 4000):
        if hz_t <= f_max_sst:
            pos = math.log(hz_t / 40.0) / math.log(f_max_sst / 40.0)
            yy = int(round(y1_b - pos * ph_b))
            c.draw_line(x0 - 5, yy, x0, yy, (220, 225, 235), 1.4)
            c.draw_text(x0 - 10, yy - 4, str(hz_t), color=(220, 225, 235), scale=1, align="right")

    dur = buf.duration_s
    for i in range(6):
        frac = i / 5.0
        xx = int(round(x0 + frac * pw))
        c.draw_text(xx, y1_b + (12 if t_scale == 2 else 8), f"{frac * dur:.1f}s", color=(180, 190, 210), scale=t_scale, align="center")

    return c.save_png(out_path)


def render_tonal_geometry_artifacts(
    score: ScoreProject,
    symbolic: SymbolicAnalysis,
    svg_path: str | Path,
    png_path: str | Path,
) -> tuple[Path, Path]:
    """Renderiza Geometria Tonal Algebrica (DFT Z_12 + Tonnetz Neo-Riemanniano + Spiral Array 3D) em SVG e PNG."""
    chroma_vec = [symbolic.pitch_class_weights[p] for p in PITCH_CLASSES]
    dft = pitch_class_dft(chroma_vec)
    t6d = tonnetz_centroid_6d(chroma_vec)
    ce3d = spiral_array_center_of_effect(chroma_vec)

    W, H = 1260, 560
    bg, card, line, fg, acc, org = "#0d1017", "#151b26", "#273146", "#eef2f8", "#00e5ff", "#ff9f43"
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
        f'<text x="28" y="38" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="20" font-weight="800" fill="{fg}">Algebraic &amp; Geometric Tonal Spaces — {html.escape(score.title)} ({html.escape(symbolic.key)})</text>',
    ]
    for bx, ttl in ((24, "1. Z_12 Pitch-Class DFT Magnitudes |f_k| (Quinn / Lewin)"),
                    (436, "2. Neo-Riemannian Tonnetz Lattice (P / L / R)"),
                    (848, "3. Elaine Chew 3D Spiral Array &amp; Center of Effect")):
        s.append(f'<rect x="{bx}" y="58" width="388" height="476" rx="10" fill="{card}" stroke="{line}" stroke-width="1.2"/>')
        s.append(f'<text x="{bx+16}" y="86" font-family="Segoe UI, Arial, sans-serif" font-size="13.5" font-weight="700" fill="{fg}">{ttl}</text>')

    # Painel 1: Barras dos 6 coeficientes de Fourier |f1|..|f6|
    labels_f = [
        ("f1", "Chromaticity"), ("f2", "Dyadicity"), ("f3", "Aug Triad"),
        ("f4", "Octatonic"), ("f5", "Diatonic 5ths"), ("f6", "Whole-Tone"),
    ]
    for idx, (fk, desc) in enumerate(labels_f):
        val = dft.magnitudes[fk]
        ry = 122 + idx * 62
        col = org if fk == "f5" else acc
        s.append(f'<text x="42" y="{ry}" font-family="Consolas, monospace" font-size="13" font-weight="700" fill="{fg}">|{fk}| {desc}: {val:.3f}</text>')
        s.append(f'<rect x="42" y="{ry+8}" width="{min(345.0, val * 420.0):.1f}" height="18" rx="4" fill="{col}"/>')

    # Painel 2: Reticulado Tonnetz 2D (eixo horizontal = quintas +7, obliquo = tercas maiores +4)
    for row in range(4):
        for col_i in range(5):
            pc = (col_i * 7 + row * 4) % 12
            nx = 486 + col_i * 72 + (row % 2) * 20
            ny = 450 - row * 92
            w_pc = symbolic.pitch_class_weights[PITCH_CLASSES[pc]]
            rad = 15 + w_pc * 38
            fill = org if w_pc > 0.14 else "#243049"
            s.append(f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="{rad:.1f}" fill="{fill}" stroke="{acc}" stroke-width="1.6"/>')
            s.append(f'<text x="{nx:.1f}" y="{ny+5:.1f}" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="13" font-weight="700" fill="#fff">{PITCH_CLASSES[pc]}</text>')
    s.append(f'<text x="452" y="514" font-family="Consolas, monospace" font-size="11.5" fill="#98a6be">6D Centroid norm: {math.sqrt(sum(v*v for v in t6d)):.4f}</text>')

    # Painel 3: Projecao 3D da Helice do Spiral Array (-5..+6 na linha das quintas) + C.E.
    cx0, cy0 = 1042.0, 305.0
    helix_pts: list[str] = []
    nodes_2d: list[tuple[float, float, str, float]] = []
    for k in range(-5, 7):
        px, py, pz = spiral_array_pitch_3d(k, radius=1.0)
        sx = cx0 + (px * 105.0 + py * 38.0)
        sy = cy0 - (pz * 78.0 - py * 24.0)
        pc_name = PITCH_CLASSES[(k * 7) % 12]
        helix_pts.append(f"{sx:.1f},{sy:.1f}")
        nodes_2d.append((sx, sy, pc_name, symbolic.pitch_class_weights[pc_name]))
    s.append(f'<polyline fill="none" stroke="#485a7e" stroke-width="2.0" points="{" ".join(helix_pts)}"/>')
    for sx, sy, pcn, wt in nodes_2d:
        s.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{6 + wt*22:.1f}" fill="{acc if wt > 0.05 else "#2a354d"}"/>')
        s.append(f'<text x="{sx+10:.1f}" y="{sy+4:.1f}" font-family="Consolas, monospace" font-size="12" fill="{fg}">{pcn}</text>')
    cex = cx0 + (ce3d[0] * 105.0 + ce3d[1] * 38.0)
    cey = cy0 - (ce3d[2] * 78.0 - ce3d[1] * 24.0)
    s.append(f'<circle cx="{cex:.1f}" cy="{cey:.1f}" r="10" fill="#ff3b5c" stroke="#fff" stroke-width="2"/>')
    s.append(f'<text x="864" y="514" font-family="Consolas, monospace" font-size="11.5" fill="#ff8fa3">C.E. = ({ce3d[0]:.2f}, {ce3d[1]:.2f}, {ce3d[2]:.2f})</text>')
    s.append("</svg>")

    svg_out = Path(svg_path)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(s), encoding="utf-8")

    # Versao PNG rasterizada correspondente
    c = Canvas(W, H, bg=(13, 16, 23))
    c.fill_rect(0, 0, W, 46, (21, 27, 38))
    c.draw_text(24, 15, f"ALGEBRAIC & GEOMETRIC TONAL SPACES - {symbolic.key.upper()}", color=(238, 242, 248), scale=2, bold=True)
    for bx, ttl in ((24, "1. Z12 FOURIER |Fk|"), (436, "2. NEO-RIEMANNIAN TONNETZ"), (848, "3. 3D SPIRAL ARRAY HELIX")):
        c.fill_round_rect(bx, 58, bx + 388, 534, 8, (21, 27, 38))
        c.draw_text(bx + 14, 72, ttl, color=(0, 229, 255), scale=2, bold=True)

    for idx, (fk, desc) in enumerate(labels_f):
        val = dft.magnitudes[fk]
        ry = 116 + idx * 64
        c.draw_text(40, ry, f"{fk.upper()} {desc.upper()}: {val:.3f}", color=(235, 240, 248), scale=1, bold=True)
        bar_col = (255, 159, 67) if fk == "f5" else (0, 229, 255)
        c.fill_rect(40, ry + 14, 40 + int(min(345.0, val * 420.0)), ry + 32, bar_col)

    for row in range(4):
        for col_i in range(5):
            pc = (col_i * 7 + row * 4) % 12
            nx = 486 + col_i * 72 + (row % 2) * 20
            ny = 445 - row * 90
            w_pc = symbolic.pitch_class_weights[PITCH_CLASSES[pc]]
            c.fill_circle(nx, ny, 14 + w_pc * 32, (255, 159, 67) if w_pc > 0.14 else (42, 56, 84))
            c.draw_text(nx, ny - 6, PITCH_CLASSES[pc], color=(255, 255, 255), scale=2, align="center", bold=True)

    prev_pt: tuple[float, float] | None = None
    for sx, sy, pcn, wt in nodes_2d:
        if prev_pt is not None:
            c.draw_line(prev_pt[0], prev_pt[1], sx, sy, (82, 102, 142), 2.0)
        prev_pt = (sx, sy)
        c.fill_circle(sx, sy, 5 + wt * 20, (0, 229, 255) if wt > 0.05 else (52, 64, 92))
        c.draw_text(int(sx) + 10, int(sy) - 5, pcn, color=(230, 236, 245), scale=1)
    c.fill_circle(cex, cey, 9.5, (255, 59, 92))
    c.draw_text(864, 504, f"CE=({ce3d[0]:.2f},{ce3d[1]:.2f},{ce3d[2]:.2f})", color=(255, 143, 163), scale=1, bold=True)

    png_out = c.save_png(png_path)
    return svg_out, png_out


def render_psychoacoustics_and_va_dashboard(
    svg_path: str | Path,
    png_path: str | Path,
) -> tuple[Path, Path]:
    """Painel cientifico 4-em-1 (Capitulos 3.4, 4.4 e 4.6) em SVG e PNG:
      1. Contornos ISO 226:2023 (20, 40, 60, 80 phon)
      2. Escalas Psicoacusticas Normalizadas (Mel HTK, Mel Slaney, Bark, ERB)
      3. Resposta em Frequencia Zavalishin ZDF-SVF (LP, BP, HP, Notch a 1200 Hz, Q=2.0)
      4. Espectro de Bandas Laterais Bessel FM de Chowning |J_n(I=3.0)| + Largura de Carson
    """
    from music_graph.audio.dsp import compute_fft
    from music_graph.audio.va_models import ZavalishinZDFSVF, bessel_jn, carson_fm_bandwidth_hz
    from music_graph.math_core.psychoacoustics import (
        hz_to_bark,
        hz_to_erb_rate,
        hz_to_mel_htk,
        hz_to_mel_slaney,
        iso226_equal_loudness_spl,
    )

    W, H = 1280, 760
    bg, card, line, fg = "#0d1017", "#151b26", "#273146", "#eef2f8"

    # Dados Painel 1: ISO 226:2023
    iso_freqs = [20.0 * ((12500.0 / 20.0) ** (i / 60.0)) for i in range(61)]
    iso_curves = {
        phon: [iso226_equal_loudness_spl(f, phon=float(phon)) for f in iso_freqs]
        for phon in (20, 40, 60, 80)
    }

    # Dados Painel 2: Escalas psicoacusticas normalizadas 0..1 em [0, 8000 Hz]
    scale_freqs = [8000.0 * (i / 60.0) for i in range(61)]
    mel_h_max = float(hz_to_mel_htk(8000.0))
    mel_s_max = float(hz_to_mel_slaney(8000.0))
    bark_max = float(hz_to_bark(8000.0))
    erb_max = float(hz_to_erb_rate(8000.0))
    scales_data = {
        "Mel HTK": ([float(hz_to_mel_htk(f)) / mel_h_max for f in scale_freqs], "#00e5ff", (0, 229, 255)),
        "Mel Slaney": ([float(hz_to_mel_slaney(f)) / mel_s_max for f in scale_freqs], "#2ecc71", (46, 204, 113)),
        "Bark": ([float(hz_to_bark(f)) / bark_max for f in scale_freqs], "#ff9f43", (255, 159, 67)),
        "ERB": ([float(hz_to_erb_rate(f)) / erb_max for f in scale_freqs], "#ff4d6d", (255, 77, 109)),
    }

    # Dados Painel 3: Resposta ao impulso real do ZavalishinZDFSVF (fc=1200 Hz, Q=2.0, sr=16000)
    from music_graph.audio.dsp import _fft_radix2
    sr_f, n_imp = 16000, 1024
    svf = ZavalishinZDFSVF(sr_f, cutoff_hz=1200.0, q=2.0, drive=0.05)
    lp_ir, bp_ir, hp_ir, nt_ir = [], [], [], []
    for k in range(n_imp):
        yl, yb, yh, yn = svf.process_multi(1.0 if k == 0 else 0.0)
        lp_ir.append(yl); bp_ir.append(yb); hp_ir.append(yh); nt_ir.append(yn)

    def _ir_mag(ir_vec: list[float]) -> list[float]:
        re_v, im_v = list(ir_vec), [0.0] * len(ir_vec)
        _fft_radix2(re_v, im_v)
        return [math.hypot(re_v[i], im_v[i]) for i in range(len(ir_vec) // 2 + 1)]

    ff_hz = [k * sr_f / n_imp for k in range(n_imp // 2 + 1)]
    lp_m, bp_m, hp_m, nt_m = _ir_mag(lp_ir), _ir_mag(bp_ir), _ir_mag(hp_ir), _ir_mag(nt_ir)
    svf_curves = {
        "LP": ([max(-36.0, min(12.0, 20.0 * math.log10(max(v / (lp_m[1] or 1e-9), 1e-6)))) for v in lp_m[1:256]], "#00e5ff", (0, 229, 255)),
        "BP": ([max(-36.0, min(12.0, 20.0 * math.log10(max(v / (max(bp_m) or 1e-9), 1e-6)))) for v in bp_m[1:256]], "#ff9f43", (255, 159, 67)),
        "HP": ([max(-36.0, min(12.0, 20.0 * math.log10(max(v / (hp_m[-1] or 1e-9), 1e-6)))) for v in hp_m[1:256]], "#a29bfe", (162, 155, 254)),
        "Notch": ([max(-36.0, min(12.0, 20.0 * math.log10(max(v / (nt_m[1] or 1e-9), 1e-6)))) for v in nt_m[1:256]], "#2ecc71", (46, 204, 113)),
    }
    svf_freqs = ff_hz[1:256]

    # Dados Painel 4: Bandas laterais Bessel FM J_n(3.0)
    mod_idx = 3.0
    fm_orders = list(range(-6, 7))
    bessel_vals = [abs(bessel_jn(n, mod_idx)) for n in fm_orders]
    carson_bw = carson_fm_bandwidth_hz(220.0, mod_idx)

    # --- SVG ---
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
        f'<text x="26" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="19" font-weight="800" fill="{fg}">Psychoacoustics (ISO 226:2023 / Mel / Bark / ERB) &amp; Virtual-Analog Models (ZDF-SVF / FM Bessel)</text>',
    ]
    panels = [
        (24, 52, 604, 336, "1. ISO 226:2023 Equal-Loudness Contours (20..80 phon)"),
        (652, 52, 604, 336, "2. Psychoacoustic Frequency Scales (Normalized 0..8 kHz)"),
        (24, 404, 604, 336, "3. Zavalishin ZDF-SVF 4-Mode Response (fc=1200 Hz, Q=2.0)"),
        (652, 404, 604, 336, f"4. Chowning FM Bessel Sidebands |J_n(I=3.0)| (Carson BW={carson_bw:.0f} Hz)"),
    ]
    for bx, by, bw, bh, ttl in panels:
        s.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="10" fill="{card}" stroke="{line}" stroke-width="1.2"/>')
        s.append(f'<text x="{bx+14}" y="{by+26}" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700" fill="{fg}">{html.escape(ttl)}</text>')

    # Plot 1 (ISO 226)
    p1x, p1y, p1w, p1h = 74, 96, 524, 250
    iso_cols = {20: ("#636e72", (130, 145, 165)), 40: ("#00e5ff", (0, 229, 255)), 60: ("#ff9f43", (255, 159, 67)), 80: ("#ff4d6d", (255, 77, 109))}
    for phon, vals in iso_curves.items():
        pts = []
        for f, spl in zip(iso_freqs, vals):
            u = math.log(f / 20.0) / math.log(12500.0 / 20.0)
            v = max(0.0, min(1.0, (spl + 10.0) / 130.0))
            pts.append(f"{p1x + u*p1w:.1f},{p1y + (1.0-v)*p1h:.1f}")
        s.append(f'<polyline fill="none" stroke="{iso_cols[phon][0]}" stroke-width="2.2" points="{" ".join(pts)}"/>')

    # Plot 2 (Mel / Bark / ERB)
    p2x, p2y, p2w, p2h = 702, 96, 524, 250
    for name, (vals, hx, _) in scales_data.items():
        pts = [f"{p2x + (f/8000.0)*p2w:.1f},{p2y + (1.0-v)*p2h:.1f}" for f, v in zip(scale_freqs, vals)]
        s.append(f'<polyline fill="none" stroke="{hx}" stroke-width="2.2" points="{" ".join(pts)}"/>')

    # Plot 3 (ZDF-SVF)
    p3x, p3y, p3w, p3h = 74, 448, 524, 250
    f_lo_svf, f_hi_svf = svf_freqs[0], svf_freqs[-1]
    for name, (vals, hx, _) in svf_curves.items():
        pts = []
        for f, dbv in zip(svf_freqs, vals):
            u = math.log(f / f_lo_svf) / math.log(f_hi_svf / f_lo_svf)
            v = (dbv + 36.0) / 48.0
            pts.append(f"{p3x + u*p3w:.1f},{p3y + (1.0-v)*p3h:.1f}")
        s.append(f'<polyline fill="none" stroke="{hx}" stroke-width="2.0" points="{" ".join(pts)}"/>')

    # Plot 4 (FM Bessel Bars)
    p4x, p4y, p4w, p4h = 702, 448, 524, 250
    bw_bar = p4w / len(fm_orders)
    for idx, (ord_n, bv) in enumerate(zip(fm_orders, bessel_vals)):
        bh_px = (bv / 0.55) * p4h
        bx_i = p4x + idx * bw_bar + 6
        col_h = "#ff9f43" if abs(ord_n) <= 4 else "#4a5a78"
        s.append(f'<rect x="{bx_i:.1f}" y="{p4y + p4h - bh_px:.1f}" width="{bw_bar - 12:.1f}" height="{bh_px:.1f}" rx="3" fill="{col_h}"/>')
        s.append(f'<text x="{bx_i + (bw_bar-12)/2:.1f}" y="{p4y + p4h + 16}" text-anchor="middle" font-family="Consolas, monospace" font-size="11" fill="#b8c4d8">{ord_n:+d}</text>')
    s.append("</svg>")

    svg_out = Path(svg_path)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(s), encoding="utf-8")

    # --- PNG Rasterizado Correspondente ---
    c = Canvas(W, H, bg=(13, 16, 23))
    c.fill_rect(0, 0, W, 44, (21, 27, 38))
    c.draw_text(24, 14, "PSYCHOACOUSTICS (ISO 226:2023 / MEL / BARK / ERB) & VA MODELS (ZDF-SVF / FM BESSEL)", color=(238, 242, 248), scale=2, bold=True)
    for bx, by, bw, bh, ttl in panels:
        c.fill_round_rect(bx, by, bx + bw, by + bh, 8, (21, 27, 38))
        c.draw_text(bx + 14, by + 12, ttl.upper()[:56], color=(0, 229, 255), scale=1, bold=True)

    for phon, vals in iso_curves.items():
        pts_2d = [(p1x + (math.log(f / 20.0) / math.log(12500.0 / 20.0)) * p1w, p1y + (1.0 - max(0.0, min(1.0, (spl + 10.0) / 130.0))) * p1h) for f, spl in zip(iso_freqs, vals)]
        c.draw_polyline(pts_2d, iso_cols[phon][1], 2.2)
    c.draw_text(p1x, p1y + p1h + 12, "20HZ -> 12.5KHZ  |  20/40/60/80 PHON", color=(170, 182, 204), scale=1)

    for name, (vals, _, rgb) in scales_data.items():
        pts_2d = [(p2x + (f / 8000.0) * p2w, p2y + (1.0 - v) * p2h) for f, v in zip(scale_freqs, vals)]
        c.draw_polyline(pts_2d, rgb, 2.2)
    c.draw_text(p2x, p2y + p2h + 12, "CYAN=MEL HTK  GREEN=SLANEY  ORANGE=BARK  RED=ERB", color=(170, 182, 204), scale=1)

    for name, (vals, _, rgb) in svf_curves.items():
        pts_2d = [(p3x + (math.log(f / f_lo_svf) / math.log(f_hi_svf / f_lo_svf)) * p3w, p3y + (1.0 - (dbv + 36.0) / 48.0) * p3h) for f, dbv in zip(svf_freqs, vals)]
        c.draw_polyline(pts_2d, rgb, 2.0)
    c.draw_text(p3x, p3y + p3h + 12, "CYAN=LP  ORANGE=BP  PURPLE=HP  GREEN=NOTCH  (-36..+12 DB)", color=(170, 182, 204), scale=1)

    for idx, (ord_n, bv) in enumerate(zip(fm_orders, bessel_vals)):
        bh_px = int((bv / 0.55) * p4h)
        bx_i = int(p4x + idx * bw_bar + 6)
        bw_i = max(6, int(bw_bar - 12))
        col_rgb = (255, 159, 67) if abs(ord_n) <= 4 else (74, 90, 120)
        c.fill_rect(bx_i, p4y + p4h - bh_px, bx_i + bw_i, p4y + p4h, col_rgb)
        c.draw_text(bx_i + bw_i // 2, p4y + p4h + 10, str(ord_n), color=(190, 202, 220), scale=1, align="center")

    return svg_out, c.save_png(png_path)
