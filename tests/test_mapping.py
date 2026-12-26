"""Testes de precisao matematica para os mapeamentos x<->amostra e MIDI<->y<->Hz."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.config import DEFAULT_LOOP_SAMPLES, DEFAULT_SAMPLE_RATE, REF_FREQ_HZ
from music_graph.math_core.mapping import (
    freq_to_midi,
    freq_to_y,
    implied_bpm,
    midi_to_freq,
    midi_to_note_name,
    midi_to_y,
    note_name_to_midi,
    sample_to_x,
    time_to_x,
    x_to_sample,
    x_to_time,
    y_to_freq,
    y_to_midi,
)


class TestMapping(unittest.TestCase):
    def test_sample_map_wrap_and_midpoint(self) -> None:
        self.assertEqual(x_to_sample(-8.0), 0)
        self.assertEqual(x_to_sample(8.0), 0)  # modulo N_loop fecha periodicamente
        mid = x_to_sample(0.0)
        self.assertEqual(mid, DEFAULT_LOOP_SAMPLES // 2)
        self.assertAlmostEqual(float(sample_to_x(0)), -8.0, places=12)
        self.assertAlmostEqual(float(sample_to_x(mid)), 0.0, places=4)

    def test_time_roundtrip(self) -> None:
        dur = DEFAULT_LOOP_SAMPLES / DEFAULT_SAMPLE_RATE
        for x in (-8.0, -4.0, 0.0, 3.25, 7.99):
            t = float(x_to_time(x))
            self.assertAlmostEqual(float(time_to_x(t, dur)), x, places=10)

    def test_midi_y_freq_identities(self) -> None:
        self.assertAlmostEqual(float(y_to_freq(0.0)), REF_FREQ_HZ, places=10)
        self.assertAlmostEqual(float(midi_to_freq(69)), 440.0, places=10)
        self.assertAlmostEqual(float(freq_to_midi(440.0)), 69.0, places=10)
        for m in (0, 24, 36, 53, 60, 69, 77, 96, 127):
            y = float(midi_to_y(m))
            f = float(midi_to_freq(m))
            self.assertAlmostEqual(float(y_to_midi(y)), m, places=11)
            self.assertAlmostEqual(float(y_to_freq(y)), f, places=9)
            self.assertAlmostEqual(float(freq_to_y(f)), y, places=11)

    def test_octave_and_semitone_spacing(self) -> None:
        dy_oct = float(midi_to_y(72)) - float(midi_to_y(60))
        self.assertAlmostEqual(dy_oct, math.log(2.0) / 0.45, places=12)
        dy_semi = float(midi_to_y(61)) - float(midi_to_y(60))
        self.assertAlmostEqual(dy_semi, math.log(2.0) / (12.0 * 0.45), places=12)

    def test_implied_bpm_is_97(self) -> None:
        self.assertAlmostEqual(implied_bpm(), 97.0, delta=0.01)

    def test_note_names_roundtrip(self) -> None:
        for name, expected in (("C4", 60), ("A4", 69), ("F#3", 54), ("Bb2", 46)):
            self.assertEqual(note_name_to_midi(name), expected)
        self.assertEqual(midi_to_note_name(69), "A4")
        self.assertEqual(midi_to_note_name(60), "C4")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            freq_to_midi(0.0)
        with self.assertRaises(ValueError):
            freq_to_y(-10.0)
        with self.assertRaises(ValueError):
            x_to_sample(0.0, loop_samples=0)
        with self.assertRaises(ValueError):
            note_name_to_midi("H4")


if __name__ == "__main__":
    unittest.main()
