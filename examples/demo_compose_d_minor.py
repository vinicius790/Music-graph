"""Receita A (Capitulo 16.2): Compor algoritmicamente em Re menor (D minor, 100 BPM), sintetizar com VA-Pro e auditar."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from music_graph.audio.dsp import analyze_audio
from music_graph.audio.io import write_audio
from music_graph.audio.synth import synthesize_score
from music_graph.math_core.mapping import note_name_to_midi
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent, ScoreProject
from music_graph.math_core.theory import analyze_score
from music_graph.viz.svg_pro import render_analysis_report_artifacts, render_desmos_svg


def build_d_minor_demo_score(sample_rate: int = 48_000) -> ScoreProject:
    bpm = 100.0
    beat = 60.0 / bpm
    loop_samples = int(round(8 * beat * sample_rate))
    melody_notes = [("D5", 0.0, 0.75), ("F5", 0.75, 0.75), ("A5", 1.5, 1.0), ("G5", 2.5, 0.5), ("F5", 3.0, 1.0), ("E5", 4.0, 0.75), ("F5", 4.75, 0.75), ("D5", 5.5, 2.3)]
    lead = InstrumentLayer(
        name="LEAD",
        events=tuple(
            NoteEvent(start_s=pos * beat, duration_s=dur * beat, midi=float(note_name_to_midi(n)), velocity=0.88, vibrato=True)
            for n, pos, dur in melody_notes
        ),
    )
    strings = InstrumentLayer(
        name="STRINGS",
        events=(
            NoteEvent(start_s=0.0, duration_s=3.9 * beat, midi=float(note_name_to_midi("F3")), velocity=0.76, vibrato=True),
            NoteEvent(start_s=4.0 * beat, duration_s=3.8 * beat, midi=float(note_name_to_midi("D3")), velocity=0.76, vibrato=True),
        ),
    )
    synth = InstrumentLayer(
        name="SYNTH",
        events=(
            NoteEvent(start_s=0.0, duration_s=1.95 * beat, midi=float(note_name_to_midi("D2")), velocity=0.88, voice=0),
            NoteEvent(start_s=2.0 * beat, duration_s=1.95 * beat, midi=float(note_name_to_midi("Bb1")), velocity=0.84, voice=0),
            NoteEvent(start_s=4.0 * beat, duration_s=1.95 * beat, midi=float(note_name_to_midi("G2")), velocity=0.84, voice=0),
            NoteEvent(start_s=6.0 * beat, duration_s=1.85 * beat, midi=float(note_name_to_midi("A2")), velocity=0.82, voice=0),
            NoteEvent(start_s=0.0, duration_s=1.95 * beat, midi=float(note_name_to_midi("F4")), velocity=0.70, voice=1),
            NoteEvent(start_s=2.0 * beat, duration_s=1.95 * beat, midi=float(note_name_to_midi("D4")), velocity=0.68, voice=1),
            NoteEvent(start_s=4.0 * beat, duration_s=1.95 * beat, midi=float(note_name_to_midi("Bb3")), velocity=0.68, voice=1),
            NoteEvent(start_s=6.0 * beat, duration_s=1.85 * beat, midi=float(note_name_to_midi("A3")), velocity=0.66, voice=1),
        ),
    )
    return ScoreProject(
        title="Algoritmo D Menor",
        bpm=bpm,
        sample_rate=sample_rate,
        loop_samples=loop_samples,
        key_signature="D minor",
        layers=(lead, strings, synth),
    )


def run_demo(out_dir: str | Path, sample_rate: int = 48_000) -> dict[str, object]:
    project = build_d_minor_demo_score(sample_rate=sample_rate)
    synth_res = synthesize_score(project, target_peak_dbfs=-1.0, engine="va_pro", reverb_wet=0.14)
    report = analyze_audio(synth_res.mix)
    sym = analyze_score(project)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wav_p = write_audio(out / "dm_master.wav", synth_res.mix, subtype="PCM_24")
    svg_p = render_desmos_svg(project, "ALL TOGETHER", out / "dm_desmos.svg", progress=0.95)
    rep_svg, rep_png = render_analysis_report_artifacts(project, report, sym, out / "dm_report.svg", out / "dm_report.png")
    return {"wav": str(wav_p), "svg": str(svg_p), "report_svg": str(rep_svg), "report_png": str(rep_png), "lufs": report.integrated_lufs, "key": sym.key}


if __name__ == "__main__":
    print(run_demo(ROOT / "output" / "demo_d_minor"))
