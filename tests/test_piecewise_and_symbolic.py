"""Testes das curvas piecewise, envelopes, vibrato e auditoria matematica."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.math_core.piecewise_model import (
    build_equation_lines,
    evaluate_layer_curves,
    format_desmos_piecewise_string,
    kick_pitch_envelope_hz,
    snare_pitch_envelope_hz,
    vibrato_offset_y,
)
from music_graph.math_core.symbolic import run_math_audit


class TestPiecewiseAndSymbolic(unittest.TestCase):
    def test_kick_and_snare_exponential_envelopes(self) -> None:
        k0 = kick_pitch_envelope_hz(0.0, f_start=175.0, f_end=49.0)
        kt = kick_pitch_envelope_hz(0.09, f_start=175.0, f_end=49.0)
        self.assertAlmostEqual(k0, 175.0, places=9)
        self.assertAlmostEqual(kt, 49.0 + (175.0 - 49.0) * math.exp(-1.0), places=9)

        s0 = snare_pitch_envelope_hz(0.0, f_start=510.0, f_end=185.0)
        st = snare_pitch_envelope_hz(1.0 / 135.0, f_start=510.0, f_end=185.0)
        self.assertAlmostEqual(s0, 510.0, places=9)
        self.assertAlmostEqual(st, 185.0 + (510.0 - 185.0) * math.exp(-1.0), places=9)

    def test_vibrato_ramp_and_amplitude(self) -> None:
        self.assertAlmostEqual(vibrato_offset_y(0.0), 0.0, places=12)
        h_peak = 0.25 / 5.2
        expected = 0.16 * math.sin(2.0 * math.pi * 5.2 * h_peak) * (h_peak / 0.5)
        self.assertAlmostEqual(vibrato_offset_y(h_peak), expected, places=12)
        self.assertLessEqual(abs(vibrato_offset_y(1.23)), 0.16 + 1e-12)

    def test_piecewise_nan_gaps_and_synth_two_voices(self) -> None:
        score = build_sunline_math_groove()
        t_grid = [i / 200.0 * score.duration_s for i in range(201)]
        lead_curves = evaluate_layer_curves(score.get_layer("LEAD"), t_grid)
        self.assertEqual(len(lead_curves), 1)
        self.assertTrue(any(math.isnan(v) for v in lead_curves[0].y))
        self.assertTrue(any(not math.isnan(v) for v in lead_curves[0].y))

        synth_curves = evaluate_layer_curves(score.get_layer("SYNTH"), t_grid)
        self.assertEqual([c.label for c in synth_curves], ["y", "y2"])
        self.assertTrue(any(not math.isnan(v) for v in synth_curves[0].y))
        self.assertTrue(any(not math.isnan(v) for v in synth_curves[1].y))

        eq_active = build_equation_lines(score.get_layer("LEAD"), 0.05)
        self.assertTrue(eq_active[0].active)
        txt = format_desmos_piecewise_string(score.get_layer("KICK"), max_terms=3)
        self.assertIn("0/0", txt)
        self.assertIn("exp(-1000*", txt)

    def test_math_audit(self) -> None:
        audit = run_math_audit()
        self.assertTrue(audit.inverse_residual_ok)
        self.assertTrue(audit.freq_equivalence_ok)
        self.assertTrue(audit.sample_wrap_ok)
        self.assertAlmostEqual(audit.kick_tau_s, 0.09, places=12)
        self.assertAlmostEqual(audit.snare_tau_s, 1.0 / 135.0, places=12)
        self.assertAlmostEqual(audit.implied_bpm_value, 97.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
