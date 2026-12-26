"""Testes exatos de afinacao, escalas psicoacusticas (Mel/Bark/ERB/ISO 226) e espacos tonais (DFT Z_12/Tonnetz/Spiral Array)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.math_core.psychoacoustics import (
    PYTHAGOREAN_COMMA_CENTS,
    SYNTONIC_COMMA_CENTS,
    bark_to_hz,
    cents_between,
    edo_step_to_freq,
    erb_bandwidth_hz,
    erb_rate_to_hz,
    hz_to_bark,
    hz_to_erb_rate,
    hz_to_mel_htk,
    hz_to_mel_slaney,
    iso226_equal_loudness_spl,
    just_intonation_freq,
    mel_htk_to_hz,
    mel_slaney_to_hz,
    shift_by_cents,
)
from music_graph.math_core.tonal_spaces import (
    apply_neo_riemannian_plr,
    harmonic_change_detection_function,
    pitch_class_dft,
    spiral_array_center_of_effect,
    tonnetz_centroid_6d,
)


class TestPsychoacousticsAndTonalSpaces(unittest.TestCase):
    def test_commas_cents_just_intonation_and_nedo(self) -> None:
        self.assertAlmostEqual(PYTHAGOREAN_COMMA_CENTS, 23.4600, places=3)
        self.assertAlmostEqual(SYNTONIC_COMMA_CENTS, 21.5063, places=3)
        self.assertAlmostEqual(cents_between(440.0, 880.0), 1200.0, places=9)
        self.assertAlmostEqual(shift_by_cents(440.0, 1200.0), 880.0, places=9)

        # Terceira maior justa (5/4 = 386.314 cents) vs 12-TET (400 cents)
        c4_hz = just_intonation_freq(60, tonic_midi=60)
        e4_just = just_intonation_freq(64, tonic_midi=60)
        self.assertAlmostEqual(e4_just / c4_hz, 1.25, places=12)
        self.assertAlmostEqual(edo_step_to_freq(69 + 24, divisions=24), 880.0, places=9)

    def test_mel_bark_erb_roundtrips_and_iso226(self) -> None:
        for f in (50.0, 250.0, 1000.0, 3400.0, 8000.0):
            self.assertAlmostEqual(float(mel_htk_to_hz(hz_to_mel_htk(f))), f, places=7)
            self.assertAlmostEqual(float(mel_slaney_to_hz(hz_to_mel_slaney(f))), f, places=7)
            self.assertAlmostEqual(float(bark_to_hz(hz_to_bark(f))), f, places=5)
            self.assertAlmostEqual(float(erb_rate_to_hz(hz_to_erb_rate(f))), f, places=6)

        self.assertAlmostEqual(erb_bandwidth_hz(1000.0), 24.7 * 5.37, places=6)
        # Pela definicao de phon na ISO 226, em 1000 Hz SPL == phon (~60 dB para 60 phons)
        self.assertAlmostEqual(iso226_equal_loudness_spl(1000.0, phon=60.0), 60.0, delta=0.35)
        # Graves profundos exigem muito mais SPL para soar igualmente altos a 60 phons
        self.assertGreater(iso226_equal_loudness_spl(31.5, phon=60.0), 85.0)

    def test_z12_dft_transposition_invariance(self) -> None:
        c_major = [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]
        fs_major = c_major[-6:] + c_major[:-6]  # transposicao T_6
        d1 = pitch_class_dft(c_major)
        d2 = pitch_class_dft(fs_major)
        for k in range(1, 7):
            self.assertAlmostEqual(d1.magnitudes[f"f{k}"], d2.magnitudes[f"f{k}"], places=9)
        # Acorde diminuto simetrico (0, 3, 6, 9) maximiza |f4| = 1.0!
        dim7 = [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]
        self.assertAlmostEqual(pitch_class_dft(dim7).magnitudes["f4"], 1.0, places=9)

    def test_neo_riemannian_plr_involutions_and_spiral_array(self) -> None:
        # P, L, R sao involucoes: aplicar duas vezes retorna a triade original!
        for op in ("PP", "LL", "RR"):
            r, m, _ = apply_neo_riemannian_plr(5, "minor", op)  # F minor
            self.assertEqual((r, m), (5, "minor"))
        # F minor --R--> Ab major (G# major); F minor --L--> Db major (C# major)
        self.assertEqual(apply_neo_riemannian_plr(5, "minor", "R")[2], "G# major")
        self.assertEqual(apply_neo_riemannian_plr(5, "minor", "L")[2], "C# major")

        c_maj = [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]
        fs_maj = c_maj[-6:] + c_maj[:-6]
        hcdf = harmonic_change_detection_function([c_maj, c_maj, fs_maj])
        self.assertAlmostEqual(hcdf[1], 0.0, places=6)
        self.assertGreater(hcdf[2], 0.5)
        ce = spiral_array_center_of_effect(c_maj)
        self.assertEqual(len(ce), 3)
        self.assertEqual(len(tonnetz_centroid_6d(c_maj)), 6)


if __name__ == "__main__":
    unittest.main()
