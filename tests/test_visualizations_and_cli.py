"""Testes de renderizacao real (PNG/SVG/GIF/HTML) e integracao end-to-end da CLI."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.dsp import analyze_audio, compute_stft
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import synthesize_score
from music_graph.cli import main
from music_graph.viz.desmos_style import render_desmos_frame
from music_graph.viz.interactive_html import generate_interactive_studio_html
from music_graph.viz.oscilloscope import render_oscilloscope
from music_graph.viz.spectrogram import render_spectrogram_magma
from music_graph.viz.stereo_dashboard import render_stereo_dashboard
from music_graph.viz.wave_surface_3d import render_wave_surface_3d


def _png_dims(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Assinatura PNG invalida em {path}"
    return struct.unpack(">II", data[16:24])


class TestVisualizationsAndCLI(unittest.TestCase):
    def test_all_renderers_produce_valid_outputs(self) -> None:
        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)
        synth = synthesize_score(score)
        report = analyze_audio(synth.mix)
        stft = compute_stft(synth.mix.to_mono(), 16000, n_fft=1024, hop_length=512)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_desmos = render_desmos_frame(score, "LEAD", progress=0.75).save_png(d / "lead.png")
            self.assertEqual(_png_dims(p_desmos), (720, 1280))
            p_spec = render_spectrogram_magma(stft, d / "spec.png", width=480, height=300)
            self.assertEqual(_png_dims(p_spec), (480, 300))
            p_stereo = render_stereo_dashboard(synth.mix, d / "stereo.png", width=600, height=360)
            self.assertEqual(_png_dims(p_stereo), (600, 360))
            p_3d = render_wave_surface_3d(synth.mix, d / "w3d.png", width=500, height=310, n_slices=10, n_x=36)
            self.assertEqual(_png_dims(p_3d), (500, 310))
            p_osc = render_oscilloscope(synth.mix, d / "osc.png", width=550, height=290)
            self.assertEqual(_png_dims(p_osc), (550, 290))
            p_html = generate_interactive_studio_html(score, synth.mix, stft, report, d / "studio.html")
            txt = p_html.read_text(encoding="utf-8")
            self.assertIn("data:audio/wav;base64,", txt)
            self.assertIn("ALL TOGETHER", txt)

    def test_cli_verify_doctor_and_generate_all(self) -> None:
        self.assertEqual(main(["verify-math"]), 0)
        self.assertEqual(main(["doctor"]), 0)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            rc = main(["generate-all", "--out", str(out), "--no-gif"])
            self.assertEqual(rc, 0)
            for name in (
                "master_mix.wav", "score.json", "score.mid", "analysis.json",
                "desmos_lead.png", "desmos_all_together.png", "desmos_storyboard.png",
                "desmos_lead.svg", "desmos_all_together.svg",
                "spectrogram_magma.png", "stereo_dashboard.png", "wave_surface_3d.png",
                "oscilloscope.png", "analysis_report.png", "analysis_report.svg",
                "studio_interactive.html", "desmos_timeline_video.html",
            ):
                p = out / name
                self.assertTrue(p.exists(), f"Faltando {name}")
                self.assertGreater(p.stat().st_size, 100)
            rep = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["dsp"]["num_channels"], 2)
            self.assertEqual(rep["symbolic_theory"]["key"], "F minor")


if __name__ == "__main__":
    unittest.main()
