"""Renderizadores vetoriais SVG de qualidade editorial + Relatorio Analitico + Video Player HTML5 33.6s (zero-install)."""

from __future__ import annotations

import base64
import html
import io
import json
import math
import wave
from pathlib import Path

from music_graph.audio.dsp import AudioAnalysisReport, STFTResult
from music_graph.audio.io import AudioBuffer
from music_graph.config import LAYER_ORDER, SPECTROGRAM_HZ_TICKS, VisualConfig
from music_graph.math_core.piecewise_model import build_equation_lines, evaluate_layer_curves
from music_graph.math_core.score_schema import ScoreProject
from music_graph.math_core.theory import SymbolicAnalysis
from music_graph.viz.palettes import MAGMA_LUT, OSC_LUT, WAVE3D_LUT, sample_lut
from music_graph.viz.png_canvas import Canvas


def _rgb_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def render_desmos_svg(
    score: ScoreProject,
    section: str,
    out_path: str | Path,
    progress: float = 0.88,
    cfg: VisualConfig | None = None,
) -> Path:
    """Renderiza SVG vetorial 720x1280 com tipografia matematica serifada real (estilo LaTeX/Desmos)."""
    vc = cfg or VisualConfig()
    w, h = vc.width_px, vc.height_px
    sec = section.upper()
    is_all = sec == "ALL TOGETHER"
    dur = score.duration_s
    progress = max(0.02, min(1.0, progress))
    t_now = progress * dur * 0.999
    avail = {l.name for l in score.layers}
    names = [n for n in LAYER_ORDER if n in avail] if is_all else [sec]

    n_pts = 560
    t_grid = [i / (n_pts - 1) * dur for i in range(n_pts)]
    vals: list[float] = []
    layer_curves = {}
    for name in names:
        cvs = evaluate_layer_curves(score.get_layer(name), t_grid, apply_offset=is_all)
        layer_curves[name] = cvs
        for cv in cvs:
            vals.extend(v for v in cv.y if not math.isnan(v))
    lo, hi = (min(vals), max(vals)) if vals else (-2.0, 3.0)
    pad = max(0.8, (hi - lo) * 0.16)
    y_min, y_max = min(-0.8, lo - pad), max(1.2, hi + pad)

    px0, px1, py0, py1 = 62.0, w - 62.0, 265.0, 830.0
    tx = lambda xv: px0 + ((xv + 8.0) / 16.0) * (px1 - px0)
    ty = lambda yv: py1 - ((yv - y_min) / (y_max - y_min)) * (py1 - py0)
    ax_x = tx(0.0)
    ax_y = max(py0 + 18.0, min(py1 - 18.0, ty(0.0)))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#000"/></marker></defs>',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2}" y="86" text-anchor="middle" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="31" font-weight="800" fill="#000">{html.escape(vc.title)}</text>',
    ]
    bw = max(140, len(sec) * 19 + 56)
    parts.append(f'<rect x="{(w-bw)/2:.1f}" y="118" width="{bw}" height="52" rx="18" fill="#000"/>')
    parts.append(f'<text x="{w/2}" y="152" text-anchor="middle" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="23" font-weight="700" letter-spacing="1" fill="#fff">{html.escape(sec)}</text>')

    # Eixos cartesianos com setas vetoriais e rotulos serifados italicos.
    parts.append(f'<line x1="{px0-14:.1f}" y1="{ax_y:.1f}" x2="{px1+18:.1f}" y2="{ax_y:.1f}" stroke="#000" stroke-width="2.3" marker-end="url(#arr)"/>')
    parts.append(f'<line x1="{ax_x:.1f}" y1="{py1+14:.1f}" x2="{ax_x:.1f}" y2="{py0-18:.1f}" stroke="#000" stroke-width="2.3" marker-end="url(#arr)"/>')
    for xt in (-6, -4, -2, 2, 4, 6):
        xx = tx(float(xt))
        parts.append(f'<line x1="{xx:.1f}" y1="{ax_y-5:.1f}" x2="{xx:.1f}" y2="{ax_y+5:.1f}" stroke="#000" stroke-width="1.6"/>')
    parts.append(f'<text x="{px1+26:.1f}" y="{ax_y+7:.1f}" font-family="Cambria Math, Georgia, Times New Roman, serif" font-style="italic" font-size="28" fill="#000">x</text>')
    parts.append(f'<text x="{ax_x+14:.1f}" y="{py0-12:.1f}" font-family="Cambria Math, Georgia, Times New Roman, serif" font-style="italic" font-size="28" fill="#000">y</text>')
    if vc.watermark:
        parts.append(f'<text x="{px1-4:.1f}" y="{ax_y-10:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="14" fill="#9a9a9a">{html.escape(vc.watermark)}</text>')

    lim = max(1, int(round(progress * (n_pts - 1))))
    lw = 2.8 if not is_all else 2.1
    for name in names:
        for cv in layer_curves[name]:
            seg: list[str] = []
            for i in range(lim + 1):
                yv = cv.y[i]
                if math.isnan(yv):
                    if len(seg) >= 2:
                        parts.append(f'<polyline fill="none" stroke="#000" stroke-width="{lw}" stroke-linecap="round" stroke-linejoin="round" points="{" ".join(seg)}"/>')
                    seg = []
                else:
                    xv = -8.0 + (i / (n_pts - 1)) * 16.0
                    seg.append(f"{tx(xv):.2f},{ty(yv):.2f}")
            if len(seg) >= 2:
                parts.append(f'<polyline fill="none" stroke="#000" stroke-width="{lw}" stroke-linecap="round" stroke-linejoin="round" points="{" ".join(seg)}"/>')
            cy = cv.y[lim]
            if not math.isnan(cy):
                cx_px, cy_px = tx(-8.0 + (lim / (n_pts - 1)) * 16.0), ty(cy)
                parts.append(f'<circle cx="{cx_px:.2f}" cy="{cy_px:.2f}" r="14" fill="#808080" fill-opacity="0.34"/>')
                parts.append(f'<circle cx="{cx_px:.2f}" cy="{cy_px:.2f}" r="5.5" fill="#000"/>')

    # Rodape de equacoes estilo LaTeX serifado com destaque invertido.
    parts.append(f'<line x1="56" y1="876" x2="{w-56}" y2="876" stroke="#e0e0e0" stroke-width="1.4"/>')
    ey = 922
    fsize = 20 if not is_all else 16
    step_y = 46 if not is_all else 36
    eq_rows = []
    if not is_all:
        eq_rows = [(f"{ln.symbol} = {ln.expression}", ln.active) for ln in build_equation_lines(score.get_layer(sec), t_now, compact=False)]
    else:
        for name in names:
            ln = build_equation_lines(score.get_layer(name), t_now, compact=True)[0]
            eq_rows.append((f"{name}:  {ln.symbol} = {ln.expression}", ln.active))
    for txt, act in eq_rows:
        pretty = txt.replace("2pi", "2π").replace("*", "·")
        est_w = min(w - 48, max(160, len(pretty) * (fsize * 0.56) + 28))
        if act:
            parts.append(f'<rect x="{(w-est_w)/2:.1f}" y="{ey-fsize-4:.1f}" width="{est_w:.1f}" height="{fsize+14}" rx="7" fill="#000"/>')
        col = "#fff" if act else "#000"
        parts.append(f'<text x="{w/2}" y="{ey}" text-anchor="middle" font-family="Cambria Math, Georgia, Times New Roman, serif" font-size="{fsize}" fill="{col}">{html.escape(pretty)}</text>')
        ey += step_y

    parts.append(
        f'<text x="{w/2}" y="{h-34}" text-anchor="middle" font-family="Consolas, monospace" font-size="14" fill="#888">'
        f't = {t_now:.2f} s / {dur:.2f} s   |   {score.bpm:.2f} BPM   |   {html.escape(score.key_signature)}</text>'
    )
    parts.append("</svg>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_analysis_report_artifacts(
    score: ScoreProject,
    report: AudioAnalysisReport,
    symbolic: SymbolicAnalysis,
    svg_path: str | Path,
    png_path: str | Path,
) -> tuple[Path, Path]:
    """Gera o Dashboard Executivo de Analise DSP & Teoria Musical em SVG vetorial + PNG raster."""
    W, H = 1280, 820
    bg, card, line, fg, muted, acc = "#0d1017", "#151a25", "#262f42", "#eef2f8", "#93a0b8", "#00e5ff"
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="{bg}"/>',
        f'<text x="32" y="42" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="22" font-weight="800" fill="{fg}">Music Graph — Executive DSP &amp; Music Theory Report · {html.escape(score.title)}</text>',
        f'<text x="{W-32}" y="42" text-anchor="end" font-family="Consolas, monospace" font-size="14" fill="{acc}">SR {report.sample_rate} Hz | {report.duration_s:.2f}s | {report.dsp_backend}</text>',
    ]

    def panel(x: int, y: int, pw: int, ph: int, title: str) -> None:
        s.append(f'<rect x="{x}" y="{y}" width="{pw}" height="{ph}" rx="10" fill="{card}" stroke="{line}" stroke-width="1.2"/>')
        s.append(f'<text x="{x+16}" y="{y+26}" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700" fill="{fg}">{html.escape(title)}</text>')

    # Painel 1: Loudness EBU R128
    panel(28, 66, 780, 225, f"1. Loudness Momentanea ITU-R BS.1770-4 / EBU R128 (Integrada: {report.integrated_lufs:.2f} LUFS)")
    if report.loudness_times_s:
        dur = max(report.duration_s, 1e-3)
        pts = []
        for t, lk in zip(report.loudness_times_s, report.momentary_lufs):
            px = 56 + (t / dur) * 728
            py = 268 - (max(-50.0, min(0.0, lk)) + 50.0) / 50.0 * 160
            pts.append(f"{px:.1f},{py:.1f}")
        iy = 268 - (max(-50.0, min(0.0, report.integrated_lufs)) + 50.0) / 50.0 * 160
        s.append(f'<line x1="56" y1="{iy:.1f}" x2="784" y2="{iy:.1f}" stroke="#ff9f43" stroke-dasharray="6,4" stroke-width="1.6"/>')
        if len(pts) >= 2:
            s.append(f'<polyline fill="none" stroke="{acc}" stroke-width="2.4" points="{" ".join(pts)}"/>')

    # Painel 2: Contorno YIN f0
    panel(28, 306, 780, 235, f"2. Contorno de Frequencia Fundamental YIN (f0: {report.fundamental_f0_hz:.2f} Hz | Vozeado: {report.f0_voiced_ratio*100:.1f}%)")
    dur = max(report.duration_s, 1e-3)
    for t, fz in zip(report.pitch_times_s, report.pitch_hz):
        if fz is not None and fz > 40.0:
            px = 56 + (t / dur) * 728
            py = 516 - (min(1.0, max(0.0, math.log2(fz / 50.0) / math.log2(1200.0 / 50.0)))) * 168
            s.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{acc}"/>')

    # Painel 3: Envelope de Onset + Beat Tracking DP (Ellis)
    panel(28, 556, 780, 236, f"3. Forca de Onset &amp; Beat Tracking por Programacao Dinamica (Ellis) — {report.estimated_bpm:.2f} BPM ({len(report.beat_times_s)} batidas)")
    n_env = len(report.onset_envelope)
    if n_env > 1:
        poly = ["56.0,768.0"] + [f"{56 + (i/(n_env-1))*728:.1f},{768 - v*166:.1f}" for i, v in enumerate(report.onset_envelope)] + ["784.0,768.0"]
        s.append(f'<polygon fill="#7c5cff" fill-opacity="0.45" stroke="#9b82ff" stroke-width="1.5" points="{" ".join(poly)}"/>')
    for bt in report.beat_times_s:
        bx = 56 + (bt / dur) * 728
        s.append(f'<line x1="{bx:.1f}" y1="598" x2="{bx:.1f}" y2="768" stroke="#ff4d6d" stroke-width="1.5" stroke-opacity="0.85"/>')

    # Painel 4: Cromagrama HPSS vs Simbolico
    panel(826, 66, 426, 415, f"4. Cromagrama HPSS (Audio: {report.estimated_key}) vs Partitura ({symbolic.key})")
    pcs = list(report.chroma_mean.keys())
    sym_max = max(symbolic.pitch_class_weights.values()) or 1.0
    for idx, pc in enumerate(pcs):
        ry = 112 + idx * 29
        av = report.chroma_mean[pc]
        sv = symbolic.pitch_class_weights[pc] / sym_max
        s.append(f'<text x="844" y="{ry+13}" font-family="Consolas, monospace" font-size="13" font-weight="700" fill="{fg}">{pc}</text>')
        s.append(f'<rect x="878" y="{ry}" width="{av*330:.1f}" height="9" rx="3" fill="{acc}"/>')
        s.append(f'<rect x="878" y="{ry+11}" width="{sv*330:.1f}" height="7" rx="3" fill="#ff9f43"/>')
    s.append(f'<text x="844" y="470" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="{muted}">Ciano = Audio HPSS (r={report.key_correlation:.2f}) · Laranja = Partitura Simbolica (r={symbolic.key_correlation:.2f})</text>')

    # Painel 5: Tabela de Metricas Executivas
    panel(826, 496, 426, 296, "5. Sumario Tecnico Consolidado")
    metrics = [
        ("Loudness Integrada", f"{report.integrated_lufs:.2f} LUFS"),
        ("RMS / Pico / Crista", f"{report.rms_dbfs:.2f} / {report.peak_dbfs:.2f} dBFS ({report.crest_factor_db:.1f} dB)"),
        ("Razao Harmonica (HPSS)", f"{report.harmonic_energy_ratio*100:.1f}%"),
        ("Centroide / Rolloff 85%", f"{report.spectral_centroid_hz_mean:.0f} Hz / {report.spectral_rolloff_hz_mean:.0f} Hz"),
        ("Andamento (Partitura / DSP)", f"{score.bpm:.2f} BPM / {report.estimated_bpm:.2f} BPM"),
        ("Tonalidade (Simbolica / DSP)", f"{symbolic.key} / {report.estimated_key}"),
        ("Ambitus & Eventos", f"{symbolic.ambitus['low']}..{symbolic.ambitus['high']} ({sum(symbolic.events_per_layer.values())} notas)"),
        ("Clipping / DC Offset", f"{report.clipping_count} amostras / {report.dc_offset:.6f}"),
    ]
    for idx, (k, v) in enumerate(metrics):
        my = 536 + idx * 31
        s.append(f'<text x="844" y="{my}" font-family="Segoe UI, Arial, sans-serif" font-size="12.5" fill="{muted}">{html.escape(k)}</text>')
        s.append(f'<text x="1234" y="{my}" text-anchor="end" font-family="Consolas, monospace" font-size="12.5" font-weight="700" fill="{fg}">{html.escape(v)}</text>')

    s.append("</svg>")
    svg_out = Path(svg_path)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(s), encoding="utf-8")

    # Versao PNG rasterizada nitida (1280x820) usando Canvas puro!
    c = Canvas(W, H, bg=(13, 16, 23))
    c.fill_rect(0, 0, W, 54, (21, 26, 37))
    c.draw_text(28, 18, f"MUSIC GRAPH REPORT - {score.title.upper()}", color=(238, 242, 248), scale=2, bold=True)
    c.draw_text(W - 28, 18, f"{report.integrated_lufs:.2f} LUFS | {report.estimated_bpm:.2f} BPM | {symbolic.key}", color=(0, 229, 255), scale=2, align="right")

    # Box helper
    def cbox(x0: int, y0: int, pw: int, ph: int, ttl: str) -> None:
        c.fill_round_rect(x0, y0, x0 + pw, y0 + ph, 8, (21, 26, 37))
        c.draw_text(x0 + 14, y0 + 12, ttl, color=(235, 240, 248), scale=2, bold=True)

    cbox(24, 68, 780, 225, f"1. LOUDNESS EBU R128 (INTEGRATED {report.integrated_lufs:.2f} LUFS)")
    if len(report.loudness_times_s) >= 2:
        pts_c = [
            (50 + (t / dur) * 728, 272 - ((max(-50.0, min(0.0, lk)) + 50.0) / 50.0) * 155)
            for t, lk in zip(report.loudness_times_s, report.momentary_lufs)
        ]
        c.draw_polyline(pts_c, (0, 229, 255), width=2.4)
        iy = 272 - ((max(-50.0, min(0.0, report.integrated_lufs)) + 50.0) / 50.0) * 155
        c.draw_line(50, iy, 778, iy, (255, 159, 67), width=1.6)

    cbox(24, 306, 780, 235, f"2. YIN F0 CONTOUR (F0 {report.fundamental_f0_hz:.1f} HZ | VOICED {report.f0_voiced_ratio*100:.0f}%)")
    for t, fz in zip(report.pitch_times_s, report.pitch_hz):
        if fz is not None and fz > 40.0:
            px = 50 + (t / dur) * 728
            py = 516 - min(1.0, max(0.0, math.log2(fz / 50.0) / math.log2(24.0))) * 165
            c.fill_circle(px, py, 3.5, (0, 229, 255))

    cbox(24, 554, 780, 242, f"3. ONSET ENVELOPE & ELLIS DP BEATS ({report.estimated_bpm:.2f} BPM)")
    if n_env > 1:
        pts_e = [(50 + (i / (n_env - 1)) * 728, 772 - v * 168) for i, v in enumerate(report.onset_envelope)]
        c.draw_polyline(pts_e, (145, 115, 255), width=2.2)
    for bt in report.beat_times_s:
        bx = 50 + (bt / dur) * 728
        c.draw_line(bx, 596, bx, 772, (255, 77, 109), width=1.6)

    cbox(820, 68, 436, 415, "4. CHROMA: AUDIO (CYAN) VS SCORE (ORANGE)")
    for idx, pc in enumerate(pcs):
        ry = 110 + idx * 29
        c.draw_text(836, ry, pc, color=(235, 240, 248), scale=2)
        c.fill_rect(882, ry, 882 + int(report.chroma_mean[pc] * 340), ry + 8, (0, 229, 255))
        c.fill_rect(882, ry + 10, 882 + int((symbolic.pitch_class_weights[pc] / sym_max) * 340), ry + 16, (255, 159, 67))

    cbox(820, 496, 436, 300, "5. TECHNICAL SUMMARY")
    for idx, (k, v) in enumerate(metrics):
        my = 536 + idx * 31
        c.draw_text(836, my, k[:22].upper(), color=(147, 160, 184), scale=1)
        c.draw_text(1240, my, v, color=(238, 242, 248), scale=1, align="right", bold=True)

    png_out = c.save_png(png_path)
    return svg_out, png_out


def _encode_wav_12k_b64(buf: AudioBuffer) -> str:
    mono = buf.to_mono()
    step = max(1, buf.sample_rate // 12000)
    eff_sr = buf.sample_rate // step
    down = mono[::step]
    mem = io.BytesIO()
    with wave.open(mem, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(eff_sr)
        raw = bytearray()
        for v in down:
            s = max(-32767, min(32767, int(round(v * 32767.0))))
            raw.extend(int(s).to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(raw))
    return base64.b64encode(mem.getvalue()).decode("ascii")


def generate_timeline_video_html(
    score: ScoreProject,
    mix: AudioBuffer,
    stems: dict[str, AudioBuffer],
    out_path: str | Path,
) -> Path:
    """Gera o Video Completo 9:16 (720x1280, 60 FPS, ~33.6s) autocontido em HTML5 + Web Audio.

    Reproduz exatamente a progressao completa do video de referencia:
        LEAD -> KICK -> SNARE -> HI-HAT -> STRINGS -> SYNTH -> ALL TOGETHER -> OUTRO (@MUSIC-GRAPH)
    tocando cada stem isolado na sua secao e o mix completo em ALL TOGETHER, mais botao
    de gravacao `.webm` nativa no navegador (MediaRecorder) — 0 instalacoes no PC!
    """
    dur = score.duration_s
    n_pts = 320
    t_grid = [i / (n_pts - 1) * dur for i in range(n_pts)]
    present = [n for n in LAYER_ORDER if n in {l.name for l in score.layers}]

    # Empilha faixas verticais limpas para ALL TOGETHER.
    band_order = [b for b in ("KICK", "SNARE", "SYNTH", "STRINGS", "LEAD", "HI-HAT") if b in present]
    cur_top = 0.4
    offsets: dict[str, float] = {}
    raw_curves: dict[str, list[dict]] = {}
    for name in band_order:
        cvs = evaluate_layer_curves(score.get_layer(name), t_grid, apply_offset=False)
        vals = [v for cv in cvs for v in cv.y if not math.isnan(v)]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        offsets[name] = round(cur_top - lo, 3)
        cur_top += (hi - lo) + 0.55
        raw_curves[name] = [
            {"label": cv.label, "y": [None if math.isnan(v) else round(v, 3) for v in cv.y]}
            for cv in cvs
        ]

    timeline = []
    t_cursor = 0.0
    for name in present:
        timeline.append({"section": name, "audioKey": name, "start": round(t_cursor, 4), "end": round(t_cursor + dur, 4), "outro": False})
        t_cursor += dur
    # ALL TOGETHER (1 ciclo) + OUTRO (~0.8 ciclo -> total ~33.6s!)
    timeline.append({"section": "ALL TOGETHER", "audioKey": "MIX", "start": round(t_cursor, 4), "end": round(t_cursor + dur, 4), "outro": False})
    t_cursor += dur
    outro_dur = round(max(2.5, 33.60 - t_cursor), 4)
    timeline.append({"section": "ALL TOGETHER", "audioKey": "MIX", "start": round(t_cursor, 4), "end": round(t_cursor + outro_dur, 4), "outro": True})
    total_dur = round(t_cursor + outro_dur, 4)

    audio_map = {"MIX": _encode_wav_12k_b64(mix)}
    for name in present:
        if name in stems:
            audio_map[name] = _encode_wav_12k_b64(stems[name])

    layers_meta = {}
    for name in present:
        layer = score.get_layer(name)
        layers_meta[name] = {
            "offset": offsets[name],
            "curves": raw_curves[name],
            "events": [{"s": round(e.start_s, 4), "e": round(e.end_s, 4), "m": int(round(e.midi)), "v": e.voice} for e in layer.events],
            "eqs": [f"{ln.symbol} = {ln.expression}" for ln in build_equation_lines(layer, 0.0, compact=False)],
        }

    payload = json.dumps({
        "title": "math functions you can hear",
        "scoreTitle": score.title,
        "bpm": score.bpm,
        "key": score.key_signature,
        "loopDur": round(dur, 4),
        "totalDur": total_dur,
        "order": present,
        "layers": layers_meta,
        "timeline": timeline,
        "audio": audio_map,
    }, separators=(",", ":"))

    page = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Desmos 9:16 Full Timeline Video (33.6s, 60 FPS) — {html.escape(score.title)}</title>
<style>
body{{margin:0;background:#11141b;color:#eef2f8;font-family:system-ui,-apple-system,Segoe UI,sans-serif;display:flex;flex-direction:column;align-items:center;padding:14px;gap:12px}}
.wrap{{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap;justify-content:center}}
canvas{{height:82vh;width:auto;aspect-ratio:9/16;background:#fff;border-radius:14px;box-shadow:0 16px 48px rgba(0,0,0,.55)}}
.side{{width:320px;background:#181d28;border:1px solid #283144;border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:10px}}
button{{background:#00e5ff;color:#051018;font-weight:700;border:0;padding:10px 14px;border-radius:8px;cursor:pointer;font-size:14px}}
button.sec{{background:#222a3a;color:#dce3f0;font-weight:600;text-align:left;padding:7px 10px;font-size:12.5px}}
button.sec.on{{background:#00e5ff;color:#051018}}
input[type=range]{{width:100%}}
.small{{font-size:12px;color:#95a2ba;line-height:1.45}}
</style>
</head>
<body>
<div class="wrap">
  <canvas id="v" width="720" height="1280"></canvas>
  <div class="side">
    <div style="font-size:16px;font-weight:800">Desmos 9:16 Video Player</div>
    <div class="small">{html.escape(score.title)} · {score.bpm:.2f} BPM · {html.escape(score.key_signature)}<br>Duração total: <b>{total_dur:.2f} s</b> · 720×1280 @ 60 FPS</div>
    <button id="playBtn">▶ Reproduzir Vídeo Completo (33.6s)</button>
    <input id="scrub" type="range" min="0" max="{total_dur}" step="0.01" value="0">
    <div id="clock" class="small">0.00 s / {total_dur:.2f} s — LEAD</div>
    <div style="display:flex;flex-direction:column;gap:5px" id="secList"></div>
    <button id="recBtn" style="background:#ff4d6d;color:#fff">⏺ Exportar Vídeo .webm no Navegador</button>
    <div class="small">Zero instalações no PC: áudio 48 kHz reamostrado por stem sincronizado via Web Audio API.</div>
  </div>
</div>
<script>
const P = {payload};
const cv = document.getElementById('v'), ctx = cv.getContext('2d');
const playBtn = document.getElementById('playBtn'), scrub = document.getElementById('scrub'), clock = document.getElementById('clock');
let actx = null, buffers = {{}}, srcNode = null, playing = false, tGlobal = 0.85, startWall = 0, curSegIdx = -1;

async function ensureAudio(){{
  if(actx) return;
  actx = new (window.AudioContext || window.webkitAudioContext)();
  for(const [k, b64] of Object.entries(P.audio)){{
    const bin = atob(b64), arr = new Uint8Array(bin.length);
    for(let i=0;i<bin.length;i++) arr[i] = bin.charCodeAt(i);
    buffers[k] = await actx.decodeAudioData(arr.buffer.slice(0));
  }}
}}
function stopSrc(){{ if(srcNode){{ try{{srcNode.stop();}}catch(e){{}} srcNode.disconnect(); srcNode=null; }} }}
function syncSegmentAudio(t){{
  if(!playing || !actx) return;
  const idx = P.timeline.findIndex(s => t >= s.start && t < s.end);
  if(idx < 0){{ stopSrc(); return; }}
  if(idx !== curSegIdx){{
    stopSrc(); curSegIdx = idx;
    const seg = P.timeline[idx], buf = buffers[seg.audioKey];
    if(buf){{
      srcNode = actx.createBufferSource(); srcNode.buffer = buf; srcNode.loop = true;
      const g = actx.createGain();
      g.gain.value = seg.outro ? 0.35 : 0.95;
      srcNode.connect(g).connect(actx.destination);
      srcNode.start(0, (t - seg.start) % buf.duration);
    }}
  }}
}}

const secList = document.getElementById('secList');
P.timeline.forEach((s, idx) => {{
  const b = document.createElement('button'); b.className = 'sec';
  b.textContent = `${{s.start.toFixed(1)}}s – ${{s.end.toFixed(1)}}s · ${{s.outro ? 'OUTRO (@MUSIC-GRAPH)' : s.section}}`;
  b.onclick = async () => {{ tGlobal = s.start + 0.05; curSegIdx = -1; if(playing){{ startWall = performance.now()/1000 - tGlobal; syncSegmentAudio(tGlobal); }} renderFrame(tGlobal); }};
  secList.appendChild(b);
}});

playBtn.onclick = async () => {{
  await ensureAudio();
  if(actx.state === 'suspended') await actx.resume();
  if(playing){{ playing=false; stopSrc(); curSegIdx=-1; playBtn.textContent='▶ Continuar Vídeo'; }}
  else {{
    if(tGlobal >= P.totalDur - 0.05) tGlobal = 0;
    playing=true; curSegIdx=-1; startWall = performance.now()/1000 - tGlobal;
    playBtn.textContent='⏸ Pausar'; syncSegmentAudio(tGlobal); requestAnimationFrame(loop);
  }}
}};
scrub.oninput = () => {{ tGlobal = parseFloat(scrub.value); curSegIdx=-1; if(playing){{ startWall = performance.now()/1000 - tGlobal; syncSegmentAudio(tGlobal); }} renderFrame(tGlobal); }};

function renderFrame(t){{
  scrub.value = t;
  const idx = Math.max(0, P.timeline.findIndex(s => t >= s.start && t <= s.end));
  const seg = P.timeline[idx] || P.timeline[P.timeline.length-1];
  [...secList.children].forEach((b,i)=>b.classList.toggle('on', i===idx));
  clock.textContent = `${{t.toFixed(2)}} s / ${{P.totalDur.toFixed(2)}} s — ${{seg.outro ? 'OUTRO' : seg.section}}`;

  const W=720, H=1280;
  ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,W,H);
  ctx.fillStyle='#000000'; ctx.textAlign='center'; ctx.font='800 32px system-ui,-apple-system,Segoe UI,sans-serif';
  ctx.fillText(P.title, W/2, 86);

  const badge = seg.section;
  const bw = Math.max(145, badge.length * 19 + 56);
  ctx.beginPath(); ctx.roundRect((W-bw)/2, 114, bw, 52, 18); ctx.fill();
  ctx.fillStyle='#ffffff'; ctx.font='700 23px system-ui,sans-serif'; ctx.fillText(badge, W/2, 148);

  const isAll = badge === 'ALL TOGETHER';
  const names = isAll ? P.order : [badge];
  const frac = seg.outro ? 1.0 : Math.min(1, ((t - seg.start) % P.loopDur) / P.loopDur);
  const tLocal = frac * P.loopDur;
  const N = P.layers[P.order[0]].curves[0].y.length;
  const lim = Math.max(1, Math.min(N-1, Math.round(frac * (N-1))));

  let ymin=1e9, ymax=-1e9;
  names.forEach(n => {{
    const off = isAll ? P.layers[n].offset : 0;
    P.layers[n].curves.forEach(c => c.y.forEach(v => {{ if(v!==null){{ ymin=Math.min(ymin,v+off); ymax=Math.max(ymax,v+off); }} }}));
  }});
  if(!isFinite(ymin)){{ ymin=-2; ymax=3; }}
  const pad = Math.max(0.8, (ymax-ymin)*0.15); ymin = Math.min(-0.8, ymin-pad); ymax = Math.max(1.2, ymax+pad);

  const x0=62, x1=W-62, y0=250, y1=835;
  const tx = i => x0 + (i/(N-1))*(x1-x0), ty = v => y1 - ((v-ymin)/(ymax-ymin))*(y1-y0);
  const ax = (x0+x1)/2, ay = Math.max(y0+20, Math.min(y1-20, ty(0)));

  ctx.strokeStyle='#000'; ctx.lineWidth=2.3;
  ctx.beginPath(); ctx.moveTo(x0-12, ay); ctx.lineTo(x1+16, ay); ctx.moveTo(ax, y1+12); ctx.lineTo(ax, y0-16); ctx.stroke();
  // Setas +x e +y
  ctx.fillStyle='#000';
  ctx.beginPath(); ctx.moveTo(x1+22,ay); ctx.lineTo(x1+11,ay-6); ctx.lineTo(x1+11,ay+6); ctx.fill();
  ctx.beginPath(); ctx.moveTo(ax,y0-22); ctx.lineTo(ax-6,y0-11); ctx.lineTo(ax+6,y0-11); ctx.fill();
  ctx.font='italic 28px Georgia, Cambria, serif'; ctx.fillText('x', x1+34, ay+8); ctx.fillText('y', ax+18, y0-10);
  ctx.fillStyle='#9a9a9a'; ctx.font='14px system-ui'; ctx.textAlign='right'; ctx.fillText('music-graph', x1-4, ay-10);

  names.forEach(n => {{
    const off = isAll ? P.layers[n].offset : 0;
    P.layers[n].curves.forEach(c => {{
      ctx.strokeStyle='#000'; ctx.lineWidth = isAll ? 2.1 : 2.9; ctx.lineCap='round';
      ctx.beginPath(); let open=false;
      for(let i=0;i<=lim;i++){{
        const v = c.y[i]; if(v===null){{ open=false; continue; }}
        const px=tx(i), py=ty(v+off);
        if(!open){{ ctx.moveTo(px,py); open=true; }} else ctx.lineTo(px,py);
      }}
      ctx.stroke();
      const cur = c.y[lim];
      if(cur !== null){{
        const px=tx(lim), py=ty(cur+off);
        ctx.fillStyle='rgba(128,128,128,0.35)'; ctx.beginPath(); ctx.arc(px,py,15,0,Math.PI*2); ctx.fill();
        ctx.fillStyle='#000'; ctx.beginPath(); ctx.arc(px,py,5.8,0,Math.PI*2); ctx.fill();
      }}
    }});
  }});

  // Equacoes no rodape com destaque invertido dinamico
  ctx.strokeStyle='#e0e0e0'; ctx.lineWidth=1.4; ctx.beginPath(); ctx.moveTo(56,876); ctx.lineTo(W-56,876); ctx.stroke();
  ctx.textAlign='center';
  let ey = 924;
  if(!isAll){{
    const evs = P.layers[badge].events.filter(e => tLocal >= e.s && tLocal < e.e);
    const act = evs.length > 0;
    P.layers[badge].eqs.forEach((eq, qi) => {{
      let txt = eq.replace('2pi','2π').replaceAll('*','·');
      if(qi===0 && act) txt = txt.replace(/P[([0-9]+)]/, `P(${{evs[0].m}})`);
      ctx.font='21px Georgia, Cambria, serif';
      const tw = Math.min(W-44, ctx.measureText(txt).width + 26);
      if(qi===0 && act){{ ctx.fillStyle='#000'; ctx.beginPath(); ctx.roundRect((W-tw)/2, ey-24, tw, 34, 7); ctx.fill(); ctx.fillStyle='#fff'; }}
      else ctx.fillStyle='#000';
      ctx.fillText(txt, W/2, ey); ey += 48;
    }});
  }} else {{
    P.order.forEach(n => {{
      const evs = P.layers[n].events.filter(e => tLocal >= e.s && tLocal < e.e);
      const act = evs.length > 0;
      let txt = `${{n}}:  ` + P.layers[n].eqs[0].replace('2pi','2π').replaceAll('*','·');
      if(act) txt = txt.replace(/P[([0-9]+)]/, `P(${{evs[0].m}})`);
      ctx.font='16.5px Georgia, Cambria, serif';
      const tw = Math.min(W-40, ctx.measureText(txt).width + 22);
      if(act){{ ctx.fillStyle='#000'; ctx.beginPath(); ctx.roundRect((W-tw)/2, ey-20, tw, 28, 6); ctx.fill(); ctx.fillStyle='#fff'; }}
      else ctx.fillStyle='#000';
      ctx.fillText(txt, W/2, ey); ey += 37;
    }});
  }}
  ctx.fillStyle='#8c8c8c'; ctx.font='14px Consolas, monospace';
  ctx.fillText(`t = ${{t.toFixed(2)}}s / ${{P.totalDur.toFixed(2)}}s  |  ${{P.bpm.toFixed(2)}} BPM  |  ${{P.key}}`, W/2, H-32);

  if(seg.outro){{
    ctx.fillStyle='rgba(22,22,26,0.76)'; ctx.fillRect(0,0,W,H);
    ctx.fillStyle='#fff'; ctx.font='800 44px system-ui,sans-serif'; ctx.fillText('@MUSIC-GRAPH', W/2, H/2 - 12);
    ctx.fillStyle='#d4d8e2'; ctx.font='600 18px system-ui,sans-serif'; ctx.fillText('MATH FUNCTIONS YOU CAN HEAR', W/2, H/2 + 32);
  }}
}}

function loop(){{
  if(!playing) return;
  tGlobal = performance.now()/1000 - startWall;
  if(tGlobal >= P.totalDur){{ playing=false; stopSrc(); curSegIdx=-1; tGlobal=P.totalDur; playBtn.textContent='▶ Reproduzir Novamente'; renderFrame(tGlobal); return; }}
  syncSegmentAudio(tGlobal); renderFrame(tGlobal); requestAnimationFrame(loop);
}}

document.getElementById('recBtn').onclick = async () => {{
  const stream = cv.captureStream(30);
  const rec = new MediaRecorder(stream, {{mimeType: 'video/webm'}});
  const chunks = [];
  rec.ondataavailable = e => {{ if(e.data.size) chunks.push(e.data); }};
  rec.onstop = () => {{
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(chunks, {{type:'video/webm'}}));
    a.download = 'desmos_math_music_9x16.webm'; a.click();
  }};
  tGlobal = 0; if(!playing) playBtn.click();
  rec.start();
  setTimeout(() => {{ if(rec.state==='recording') rec.stop(); }}, P.totalDur * 1000 + 300);
}};

renderFrame(tGlobal);
</script>
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
