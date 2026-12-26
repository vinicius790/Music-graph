"""Testes baseados em propriedades (Capitulo 14.2: Hypothesis + gerador deterministico 300 casos) e Regressao Visual SSIM."""

from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.va_models import HouseholderFDNReverb
from music_graph.math_core.mapping import freq_to_y, midi_to_y, x_to_sample, y_to_freq, y_to_midi
from music_graph.math_core.psychoacoustics import (
    bark_to_hz,
    erb_rate_to_hz,
    hz_to_bark,
    hz_to_erb_rate,
    hz_to_mel_htk,
    hz_to_mel_slaney,
    mel_htk_to_hz,
    mel_slaney_to_hz,
)
from music_graph.math_core.tonal_spaces import pitch_class_dft
from music_graph.viz.color_science import compute_rgb_ssim, oklab_to_srgb, rgb_to_ycbcr_bt709, srgb_to_oklab, ycbcr_to_rgb_bt709
from music_graph.viz.desmos_style import render_desmos_frame


class TestPropertyBasedAndVisualRegression(unittest.TestCase):
    def test_300_randomized_bijection_and_invariance_properties(self) -> None:
        """Verifica propriedades universais em 300 casos pseudoaleatorios deterministicos (zero-install)."""
        rng = random.Random(20261226)
        for _ in range(300):
            # 1. Bijeccao MIDI <-> y
            m = rng.uniform(0.0, 127.0)
            self.assertTrue(math.isclose(float(y_to_midi(midi_to_y(m))), m, rel_tol=1e-11, abs_tol=1e-11))

            # 2. Bijeccao Hz <-> y
            f = 10.0 ** rng.uniform(math.log10(16.0), math.log10(22000.0))
            self.assertTrue(math.isclose(float(y_to_freq(freq_to_y(f))), f, rel_tol=1e-11, abs_tol=1e-11))

            # 3. Limites modulares x_to_sample para qualquer x real
            x = rng.uniform(-1e4, 1e4)
            idx = int(x_to_sample(x, loop_samples=237_526))
            self.assertTrue(0 <= idx < 237_526)

            # 4. Inversas exatas Mel HTK, Mel Slaney, Bark e ERB
            self.assertAlmostEqual(float(mel_htk_to_hz(hz_to_mel_htk(f))), f, delta=1e-6 * max(1.0, f))
            self.assertAlmostEqual(float(mel_slaney_to_hz(hz_to_mel_slaney(f))), f, delta=1e-6 * max(1.0, f))
            self.assertAlmostEqual(float(bark_to_hz(hz_to_bark(f))), f, delta=1e-5 * max(1.0, f))
            self.assertAlmostEqual(float(erb_rate_to_hz(hz_to_erb_rate(f))), f, delta=1e-6 * max(1.0, f))

            # 5. Invariancia a transposicao da DFT Z_12
            vec = [rng.random() for _ in range(12)]
            shift = rng.randint(1, 11)
            shifted = vec[-shift:] + vec[:-shift]
            d1 = pitch_class_dft(vec).magnitudes
            d2 = pitch_class_dft(shifted).magnitudes
            for k in d1:
                self.assertAlmostEqual(d1[k], d2[k], places=9)

            # 6. Roundtrip Oklab e BT.709 (tolerancia +-1 LSB de quantizacao 8-bit)
            rgb = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            rec_ok = oklab_to_srgb(srgb_to_oklab(rgb))
            rec_bt = ycbcr_to_rgb_bt709(rgb_to_ycbcr_bt709(rgb))
            for ch in range(3):
                self.assertLessEqual(abs(rec_ok[ch] - rgb[ch]), 1)
                self.assertLessEqual(abs(rec_bt[ch] - rgb[ch]), 1)

    def test_householder_matrix_orthogonality_energy_preservation(self) -> None:
        """Verifica que a matriz de Householder H_8 = I - (2/8)11^T conserva exatamente norma euclidiana."""
        rng = random.Random(77)
        for _ in range(50):
            v = [rng.uniform(-2.0, 2.0) for _ in range(8)]
            s = sum(v) * 0.25  # (2 / 8) * sum(v)
            hv = [x - s for x in v]
            e_in = sum(x * x for x in v)
            e_out = sum(x * x for x in hv)
            self.assertAlmostEqual(e_in, e_out, places=12)
        # Confirma estabilidade do FDN completo
        from music_graph.audio.io import AudioBuffer
        fdn = HouseholderFDNReverb(sample_rate=16000, rt60_s=1.0)
        imp = [1.0] + [0.0] * 1599
        out_buf = fdn.process_stereo(AudioBuffer(16000, (imp, imp)), wet_mix=0.35)
        self.assertTrue(all(math.isfinite(x) for x in out_buf.channels[0] + out_buf.channels[1]))

    def test_perceptual_ssim_visual_regression_on_desmos_canvas(self) -> None:
        """Regressao visual SSIM: re-render deterministico == 1.0; cenas distintas < 0.99."""
        score = build_sunline_math_groove()
        c_lead_1 = render_desmos_frame(score, "LEAD", progress=0.78)
        c_lead_2 = render_desmos_frame(score, "LEAD", progress=0.78)
        c_all = render_desmos_frame(score, "ALL TOGETHER", progress=0.92)
        self.assertAlmostEqual(compute_rgb_ssim(c_lead_1.buf, c_lead_2.buf), 1.0, places=12)
        ssim_diff = compute_rgb_ssim(c_lead_1.buf, c_all.buf)
        self.assertLess(ssim_diff, 0.99)
        self.assertGreater(ssim_diff, 0.20)


# Ativa propriedades extras do Hypothesis automaticamente caso esteja instalado em CI
try:
    from hypothesis import given, strategies as st  # type: ignore[import-not-found]

    class TestHypothesisOptionalProperties(unittest.TestCase):
        @given(st.floats(min_value=0.0, max_value=127.0, allow_nan=False, allow_infinity=False))
        def test_hypothesis_midi_bijection(self, m: float) -> None:
            self.assertTrue(math.isclose(float(y_to_midi(midi_to_y(m))), m, rel_tol=1e-11, abs_tol=1e-11))
except ImportError:
    pass


if __name__ == "__main__":
    unittest.main()
