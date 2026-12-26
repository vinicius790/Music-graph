"""Testes de teoria musical simbolica, HPSS, Loudness ITU-R BS.1770-4, YIN e Ellis DP Beats."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.dsp import (
    analyze_audio,
    compute_loudness_lufs,
    compute_stft,
    hpss_split,
    yin_pitch_contour,
)
from music_graph.audio.io import AudioBuffer
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import synthesize_score
from music_graph.math_core.theory import analyze_score
from music_graph.optional_deps import backend_report
from music_graph.viz.svg_pro import (
    generate_timeline_video_html,
    render_analysis_report_artifacts,
    render_desmos_svg,
)


class TestTheoryAndAdvancedDSP(unittest.TestCase):
    def test_symbolic_theory_detects_f_minor_on_preset(self) -> None:
        score = build_sunline_math_groove()
        sym = analyze_score(score)
        self.assertEqual(sym.key, "F minor")
        self.assertGreater(sym.key_correlation, 0.7)
        self.assertEqual(sum(sym.events_per_layer.values()), 49)
        self.assertEqual(sym.ambitus["low"], "C2")
        self.assertEqual(sym.ambitus["high"], "G5")
        self.assertGreater(len(sym.lead_intervals), 2)

    def test_hpss_energy_partition(self) -> None:
        sr = 16000
        # Senoide continua (harmonica) + impulsos curtos (percussivos)
        sig = [0.4 * math.sin(2 * math.pi * 440.0 * i / sr) for i in range(sr)]
        for imp in (2000, 6000, 10000, 14000):
            for k in range(30):
                sig[imp + k] += 0.5 * (1.0 if k % 2 == 0 else -1.0)
        stft = compute_stft(sig, sr, n_fft=512, hop_length=128)
        harm, perc = hpss_split(stft.magnitude)
        # Soma pontual de harm + perc deve reconstruir mag exatamente.
        max_diff = max(
            abs(harm[r][c] + perc[r][c] - stft.magnitude[r][c])
            for r in range(len(harm))
            for c in range(len(harm[0]))
        )
        self.assertLess(max_diff, 1e-9)

    def test_itu_bs1770_lufs_scaling(self) -> None:
        sr = 16000
        s1 = [0.5 * math.sin(2 * math.pi * 1000.0 * i / sr) for i in range(sr * 2)]
        s2 = [0.25 * math.sin(2 * math.pi * 1000.0 * i / sr) for i in range(sr * 2)]
        l1, _, _ = compute_loudness_lufs(AudioBuffer(sr, (s1,)))
        l2, _, _ = compute_loudness_lufs(AudioBuffer(sr, (s2,)))
        # Reduzir amplitude pela metade deve reduzir LUFS em ~6.02 LU.
        self.assertAlmostEqual(l1 - l2, 6.02, delta=0.25)

    def test_yin_pitch_contour_accuracy(self) -> None:
        sr = 16000
        sig = [0.5 * math.sin(2 * math.pi * 330.0 * i / sr) for i in range(sr)]
        times, f0s, voiced = yin_pitch_contour(sig, sr)
        self.assertGreater(len(times), 5)
        self.assertGreater(voiced, 0.85)
        valid = [v for v in f0s if v is not None]
        median_f0 = sorted(valid)[len(valid) // 2]
        self.assertAlmostEqual(median_f0, 330.0, delta=2.5)

    def test_svg_report_and_33s_timeline_video_html(self) -> None:
        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)
        synth = synthesize_score(score)
        rep = analyze_audio(synth.mix)
        sym = analyze_score(score)
        info = backend_report()
        self.assertIn("python", info)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            svg_lead = render_desmos_svg(score, "LEAD", d / "lead.svg", progress=0.8)
            svg_all = render_desmos_svg(score, "ALL TOGETHER", d / "all.svg", progress=0.9)
            self.assertIn("<svg", svg_lead.read_text(encoding="utf-8"))
            self.assertIn("ALL TOGETHER", svg_all.read_text(encoding="utf-8"))

            r_svg, r_png = render_analysis_report_artifacts(score, rep, sym, d / "rep.svg", d / "rep.png")
            self.assertIn("LUFS", r_svg.read_text(encoding="utf-8"))
            self.assertEqual(r_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            v_html = generate_timeline_video_html(score, synth.mix, synth.stems, d / "video.html")
            v_txt = v_html.read_text(encoding="utf-8")
            self.assertIn("@MUSIC-GRAPH", v_txt)
            self.assertIn("MediaRecorder", v_txt)


if __name__ == "__main__":
    unittest.main()
