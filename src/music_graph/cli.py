"""Interface de linha de comando completa do pacote `music_graph` (Edicao Integral v2.0)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from music_graph.audio.dsp import analyze_audio, compute_stft, hpss_split, yin_pitch_contour
from music_graph.audio.io import read_audio, write_audio
from music_graph.audio.midi_loader import load_midi_to_score, write_simple_midi
from music_graph.audio.pitch_advanced import pyin_pitch_contour, swipe_pitch_contour
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import synthesize_score
from music_graph.audio.time_frequency import dtw_align_chroma
from music_graph.config import VisualConfig
from music_graph.integrations.exporters import export_all_integrations, load_musicxml_to_score
from music_graph.integrations.telemetry import export_jupyter_widget_html, stream_score_telemetry
from music_graph.math_core.score_schema import ScoreProject
from music_graph.math_core.symbolic import run_math_audit
from music_graph.math_core.theory import PITCH_CLASSES, TONAL_LAYERS, analyze_score
from music_graph.math_core.tonal_spaces import pitch_class_dft, spiral_array_center_of_effect, tonnetz_centroid_6d
from music_graph.optional_deps import backend_report, ffmpeg_executable, pro_backend_available
from music_graph.viz.advanced_plots import (
    render_cqt_and_synchrosqueezed_png,
    render_psychoacoustics_and_va_dashboard,
    render_tonal_geometry_artifacts,
)
from music_graph.viz.desmos_style import (
    render_desmos_animation,
    render_desmos_frame,
    render_desmos_storyboard,
)
from music_graph.viz.interactive_html import generate_interactive_studio_html
from music_graph.viz.oscilloscope import render_oscilloscope
from music_graph.viz.spectrogram import render_spectrogram_magma
from music_graph.viz.stereo_dashboard import render_stereo_dashboard
from music_graph.viz.svg_pro import (
    generate_timeline_video_html,
    render_analysis_report_artifacts,
    render_desmos_svg,
)
from music_graph.viz.wave_surface_3d import render_wave_surface_3d
from music_graph.viz.webgpu_studio import generate_webgpu_worklet_studio_html


def _render_score_bundle(
    score: ScoreProject,
    out_dir: Path,
    make_gif: bool = True,
    engine: str = "classic",
    reverb_wet: float = 0.0,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vc = VisualConfig()

    synth = synthesize_score(score, target_peak_dbfs=-1.0, engine=engine, reverb_wet=reverb_wet)
    master_wav = write_audio(out_dir / "master_mix.wav", synth.mix, subtype="PCM_16")
    stems_dir = out_dir / "stems"
    stem_files = [str(write_audio(stems_dir / f"{name.lower()}.wav", sb, subtype="PCM_16")) for name, sb in synth.stems.items()]
    score_json = score.to_json(out_dir / "score.json")
    midi_file = write_simple_midi(score, out_dir / "score.mid")
    integrations_manifest = export_all_integrations(score, out_dir / "integrations")
    jup_html = export_jupyter_widget_html(score, out_dir / "integrations" / "jupyter_widget.html")
    integrations_manifest["jupyter_widget_html"] = str(jup_html)

    report = analyze_audio(synth.mix)
    symbolic = analyze_score(score)
    sym_chroma = [symbolic.pitch_class_weights[p] for p in PITCH_CLASSES]
    combined_analysis = {
        "synthesis_engine": engine,
        "reverb_wet": reverb_wet,
        "dsp": report.to_dict(),
        "symbolic_theory": symbolic.to_dict(),
        "algebraic_tonal_spaces": {
            "pitch_class_dft": pitch_class_dft(sym_chroma).to_dict(),
            "tonnetz_centroid_6d": tonnetz_centroid_6d(sym_chroma),
            "spiral_array_center_of_effect_3d": spiral_array_center_of_effect(sym_chroma),
        },
        "environment": backend_report(),
    }
    analysis_json = out_dir / "analysis.json"
    analysis_json.write_text(json.dumps(combined_analysis, indent=2, ensure_ascii=False), encoding="utf-8")

    mono = synth.mix.to_mono()
    hop = max(256, len(mono) // 240)
    stft = compute_stft(mono, synth.mix.sample_rate, n_fft=2048, hop_length=hop, min_db=-80.0)

    desmos_lead = render_desmos_frame(score, "LEAD", progress=0.78, cfg=vc).save_png(out_dir / "desmos_lead.png")
    desmos_all = render_desmos_frame(score, "ALL TOGETHER", progress=0.92, cfg=vc).save_png(out_dir / "desmos_all_together.png")
    desmos_board = render_desmos_storyboard(score, out_dir / "desmos_storyboard.png", cfg=vc)
    desmos_lead_svg = render_desmos_svg(score, "LEAD", out_dir / "desmos_lead.svg", progress=0.78, cfg=vc)
    desmos_all_svg = render_desmos_svg(score, "ALL TOGETHER", out_dir / "desmos_all_together.svg", progress=0.92, cfg=vc)

    spec_png = render_spectrogram_magma(stft, out_dir / "spectrogram_magma.png", title="Spectrogram")
    stereo_png = render_stereo_dashboard(synth.mix, out_dir / "stereo_dashboard.png")
    wave3d_png = render_wave_surface_3d(synth.mix, out_dir / "wave_surface_3d.png")
    osc_png = render_oscilloscope(synth.mix, out_dir / "oscilloscope.png", playhead_frac=0.5)
    cqt_sst_png = render_cqt_and_synchrosqueezed_png(synth.mix, out_dir / "cqt_synchrosqueezed.png")
    tonal_svg, tonal_png = render_tonal_geometry_artifacts(score, symbolic, out_dir / "tonal_geometry.svg", out_dir / "tonal_geometry.png")
    psy_svg, psy_png = render_psychoacoustics_and_va_dashboard(out_dir / "psychoacoustics_and_va.svg", out_dir / "psychoacoustics_and_va.png")
    rep_svg, rep_png = render_analysis_report_artifacts(
        score, report, symbolic, out_dir / "analysis_report.svg", out_dir / "analysis_report.png"
    )

    studio_html = generate_interactive_studio_html(score, synth.mix, stft, report, out_dir / "studio_interactive.html")
    video_html = generate_timeline_video_html(score, synth.mix, synth.stems, out_dir / "desmos_timeline_video.html")
    webgpu_html = generate_webgpu_worklet_studio_html(score, stft, out_dir / "webgpu_worklet_studio.html")

    anim_info: dict[str, str] = {}
    if make_gif:
        anim_info = render_desmos_animation(
            score, out_dir / "desmos_animation.gif", audio_wav_path=master_wav, mp4_path=out_dir / "desmos_animation.mp4", cfg=vc
        )

    return {
        "master_wav": str(master_wav),
        "stems": stem_files,
        "score_json": str(score_json),
        "midi_file": str(midi_file),
        "integrations": integrations_manifest,
        "analysis_json": str(analysis_json),
        "images": {
            "desmos_lead": str(desmos_lead),
            "desmos_all_together": str(desmos_all),
            "desmos_storyboard": str(desmos_board),
            "desmos_lead_svg": str(desmos_lead_svg),
            "desmos_all_together_svg": str(desmos_all_svg),
            "spectrogram_magma": str(spec_png),
            "stereo_dashboard": str(stereo_png),
            "wave_surface_3d": str(wave3d_png),
            "oscilloscope": str(osc_png),
            "cqt_synchrosqueezed": str(cqt_sst_png),
            "tonal_geometry_png": str(tonal_png),
            "tonal_geometry_svg": str(tonal_svg),
            "psychoacoustics_and_va_png": str(psy_png),
            "psychoacoustics_and_va_svg": str(psy_svg),
            "analysis_report_png": str(rep_png),
            "analysis_report_svg": str(rep_svg),
        },
        "interactive": {
            "studio_html": str(studio_html),
            "timeline_video_html": str(video_html),
            "webgpu_worklet_studio_html": str(webgpu_html),
        },
        "animation": anim_info,
        "summary": {
            "synthesis_engine": engine,
            "reverb_wet": reverb_wet,
            "integrated_lufs": report.integrated_lufs,
            "true_peak_dbtp": report.true_peak_dbtp,
            "rms_dbfs": report.rms_dbfs,
            "peak_dbfs": report.peak_dbfs,
            "harmonic_energy_ratio": report.harmonic_energy_ratio,
            "estimated_bpm": report.estimated_bpm,
            "beats_tracked": len(report.beat_times_s),
            "estimated_key_audio": report.estimated_key,
            "estimated_key_symbolic": symbolic.key,
            "diatonicity_f5": round(pitch_class_dft(sym_chroma).magnitudes["f5"], 4),
            "fundamental_f0_hz": report.fundamental_f0_hz,
            "onsets": len(report.onset_times_s),
        },
    }


def _cmd_generate_all(args: argparse.Namespace) -> int:
    res = _render_score_bundle(
        build_sunline_math_groove(),
        Path(args.out),
        make_gif=not args.no_gif,
        engine=args.engine,
        reverb_wet=args.reverb_wet,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    buf = read_audio(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = analyze_audio(buf)
    (out_dir / "analysis.json").write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    mono = buf.to_mono()
    stft = compute_stft(mono, buf.sample_rate, n_fft=2048, hop_length=max(256, len(mono) // 240), min_db=-80.0)
    render_spectrogram_magma(stft, out_dir / "spectrogram_magma.png")
    render_stereo_dashboard(buf, out_dir / "stereo_dashboard.png")
    render_wave_surface_3d(buf, out_dir / "wave_surface_3d.png")
    render_oscilloscope(buf, out_dir / "oscilloscope.png")
    render_cqt_and_synchrosqueezed_png(buf, out_dir / "cqt_synchrosqueezed.png")
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_midi(args: argparse.Namespace) -> int:
    res = _render_score_bundle(
        load_midi_to_score(args.input),
        Path(args.out),
        make_gif=not args.no_gif,
        engine=args.engine,
        reverb_wet=args.reverb_wet,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_musicxml(args: argparse.Namespace) -> int:
    res = _render_score_bundle(
        load_musicxml_to_score(args.input),
        Path(args.out),
        make_gif=not args.no_gif,
        engine=args.engine,
        reverb_wet=args.reverb_wet,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    res = _render_score_bundle(
        ScoreProject.from_json(args.input),
        Path(args.out),
        make_gif=not args.no_gif,
        engine=args.engine,
        reverb_wet=args.reverb_wet,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_export_integrations(args: argparse.Namespace) -> int:
    score = ScoreProject.from_json(args.score) if args.score else build_sunline_math_groove()
    manifest = export_all_integrations(score, args.out)
    manifest["jupyter_widget_html"] = str(export_jupyter_widget_html(score, Path(args.out) / "jupyter_widget.html"))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _cmd_align_dtw(args: argparse.Namespace) -> int:
    buf = read_audio(args.audio)
    score = ScoreProject.from_json(args.score) if args.score else build_sunline_math_groove()
    mono = buf.to_mono()
    stft = compute_stft(mono, buf.sample_rate, n_fft=1024, hop_length=max(256, len(mono) // 80))
    harm, _ = hpss_split(stft.magnitude)
    audio_chroma: list[list[float]] = []
    for fi in range(len(stft.times_s)):
        vec = [0.0] * 12
        for k, f in enumerate(stft.freqs_hz):
            if 55.0 <= f <= 3600.0:
                pc = int(round(69.0 + 12.0 * math.log2(f / 440.0))) % 12
                vec[pc] += harm[k][fi] ** 2
        audio_chroma.append(vec)

    n_sc = max(8, len(stft.times_s))
    score_chroma: list[list[float]] = []
    for j in range(n_sc):
        tj = (j / (n_sc - 1)) * score.duration_s
        vec = [0.0] * 12
        for layer in score.layers:
            if layer.name in TONAL_LAYERS:
                for ev in layer.events:
                    if ev.start_s <= tj < ev.end_s:
                        vec[int(round(ev.midi)) % 12] += ev.velocity
        score_chroma.append(vec)

    mean_cost, path = dtw_align_chroma(audio_chroma, score_chroma)
    print(json.dumps({"mean_cosine_cost": mean_cost, "aligned_steps": len(path), "audio_frames": len(audio_chroma), "score_frames": len(score_chroma)}, indent=2))
    return 0


def _cmd_pitch_compare(args: argparse.Namespace) -> int:
    buf = read_audio(args.audio)
    mono = buf.to_mono()
    sr = buf.sample_rate
    _, yin_f0, yin_v = yin_pitch_contour(mono, sr, max_frames=40)
    yin_med = sorted(f for f in yin_f0 if f is not None and f > 0.0)
    pyin_res = pyin_pitch_contour(mono, sr, hop_length=max(512, len(mono) // 40))
    swipe_res = swipe_pitch_contour(mono, sr, hop_length=max(512, len(mono) // 40))
    out = {
        "yin": {"median_f0_hz": round(yin_med[len(yin_med) // 2], 2) if yin_med else 0.0, "voiced_ratio": round(yin_v, 4), "frames": len(yin_f0)},
        "pyin_hmm_viterbi": {"median_f0_hz": pyin_res.median_f0_hz, "voiced_ratio": pyin_res.voiced_ratio, "frames": len(pyin_res.f0_hz)},
        "swipe_prime": {"median_f0_hz": swipe_res.median_f0_hz, "voiced_ratio": swipe_res.voiced_ratio, "frames": len(swipe_res.f0_hz)},
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_stream(args: argparse.Namespace) -> int:
    score = ScoreProject.from_json(args.score) if args.score else build_sunline_math_groove()
    stats = asyncio.run(
        stream_score_telemetry(
            score,
            host=args.host,
            osc_port=args.osc_port,
            fps=args.fps,
            duration_s=args.duration,
            send_udp=not args.dry_run,
        )
    )
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_verify_math(_args: argparse.Namespace) -> int:
    audit = run_math_audit()
    print(json.dumps(asdict(audit), indent=2, ensure_ascii=False))
    return 0 if (audit.inverse_residual_ok and audit.freq_equivalence_ok and audit.sample_wrap_ok) else 1


def _cmd_doctor(_args: argparse.Namespace) -> int:
    print(json.dumps(backend_report(), indent=2, ensure_ascii=False))
    return 0


def _cmd_render_video(args: argparse.Namespace) -> int:
    score = ScoreProject.from_json(args.score) if args.score else build_sunline_math_groove()
    out = Path(args.out)
    if out.suffix.lower() == ".html" or not (pro_backend_available() and ffmpeg_executable()):
        synth = synthesize_score(score, target_peak_dbfs=-1.0)
        html_out = out if out.suffix.lower() == ".html" else out.with_suffix(".html")
        generate_timeline_video_html(score, synth.mix, synth.stems, html_out)
        print(json.dumps({"mode": "html5-60fps-zero-install", "path": str(html_out)}, indent=2, ensure_ascii=False))
        return 0
    from music_graph.video.render import render_video
    print(json.dumps(render_video(score, out, fps=args.fps), indent=2, ensure_ascii=False))
    return 0


def _cmd_gui(_args: argparse.Namespace) -> int:
    from music_graph.ui.desktop_app import launch_desktop_app
    return launch_desktop_app()


def _add_synth_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--engine", choices=("classic", "va_pro"), default="classic", help="Motor de sintese: classic ou va_pro (ZDF-SVF/PolyBLEP4/FM/Modal).")
    p.add_argument("--reverb-wet", type=float, default=0.0, help="Mistura wet (0..1) do reverberador Householder FDN 8x8.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="music-graph", description="Plataforma completa de modelagem matematica musical, sintese VA/fisica, DSP/MIR e visualizacao v2.0.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-all", help="Gera todos os artefatos (WAV, stems, MIDI, MusicXML, Faust, Desmos API, PNGs, SVGs, GIF, WebGPU/HTML5 e Jupyter Widget).")
    p.add_argument("--out", default="output")
    p.add_argument("--no-gif", action="store_true")
    _add_synth_flags(p)
    p.set_defaults(func=_cmd_generate_all)

    p = sub.add_parser("analyze", help="Analisa um arquivo WAV/FLAC/OGG autorizado e gera graficos + CQT/Synchrosqueezing.")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="analysis_out")
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("midi", help="Importa MIDI SMF Type 0/1, sintetiza e renderiza pacote completo.")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="midi_out")
    p.add_argument("--no-gif", action="store_true")
    _add_synth_flags(p)
    p.set_defaults(func=_cmd_midi)

    p = sub.add_parser("musicxml", help="Importa partitura MusicXML 4.0 (.musicxml/.xml) e gera pacote completo.")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="musicxml_out")
    p.add_argument("--no-gif", action="store_true")
    _add_synth_flags(p)
    p.set_defaults(func=_cmd_musicxml)

    p = sub.add_parser("score", help="Carrega partitura JSON customizada e gera pacote completo.")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="score_out")
    p.add_argument("--no-gif", action="store_true")
    _add_synth_flags(p)
    p.set_defaults(func=_cmd_score)

    p = sub.add_parser("export-integrations", help="Exporta Desmos API v1.9, MusicXML 4.0, Faust DSP, Csound, SuperCollider, MIDI 2.0 UMP e Jupyter Widget.")
    p.add_argument("--score", default="")
    p.add_argument("--out", default="output/integrations")
    p.set_defaults(func=_cmd_export_integrations)

    p = sub.add_parser("align-dtw", help="Alinha um arquivo de audio a uma partitura via Dynamic Time Warping (DTW).")
    p.add_argument("--audio", required=True)
    p.add_argument("--score", default="")
    p.set_defaults(func=_cmd_align_dtw)

    p = sub.add_parser("pitch-compare", help="Compara os rastreadores de pitch YIN, pYIN (HMM/Viterbi) e SWIPE' em um audio WAV.")
    p.add_argument("--audio", required=True)
    p.set_defaults(func=_cmd_pitch_compare)

    p = sub.add_parser("stream", help="Transmite telemetria em tempo real via UDP OSC 1.0 (Blueprint 6).")
    p.add_argument("--score", default="")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--osc-port", type=int, default=57120)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--duration", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=_cmd_stream)

    p = sub.add_parser("render-video", help="Gera video completo 9:16 (HTML5 60fps zero-install ou MP4 H.264/AAC se pro+ffmpeg).")
    p.add_argument("--score", default="")
    p.add_argument("--out", default="output/desmos_timeline_video.html")
    p.add_argument("--fps", type=int, default=30)
    p.set_defaults(func=_cmd_render_video)

    p = sub.add_parser("verify-math", help="Auditoria matematica (numerica + SymPy se disponivel).")
    p.set_defaults(func=_cmd_verify_math)

    p = sub.add_parser("doctor", help="Inspeciona ambiente Python e backends disponiveis.")
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("gui", help="Inicia GUI desktop opcional PySide6 + PyQtGraph.")
    p.set_defaults(func=_cmd_gui)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
