"""Testes do parser/gravador MIDI SMF nativo e validacao do schema JSON."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.midi_loader import load_midi_to_score, write_simple_midi
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent, ScoreProject


class TestMidiAndSchema(unittest.TestCase):
    def test_schema_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            NoteEvent(start_s=-0.1, duration_s=0.2, midi=60)
        with self.assertRaises(ValueError):
            NoteEvent(start_s=0.0, duration_s=0.0, midi=60)
        with self.assertRaises(ValueError):
            NoteEvent(start_s=0.0, duration_s=0.2, midi=130)
        with self.assertRaises(ValueError):
            InstrumentLayer(name="INVALID", events=())

    def test_json_and_midi_roundtrip(self) -> None:
        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "score.json"
            score.to_json(jp)
            loaded = ScoreProject.from_json(jp)
            self.assertEqual(loaded.title, score.title)
            self.assertEqual(len(loaded.layers), 6)

            mp = Path(td) / "score.mid"
            write_simple_midi(score, mp)
            from_mid = load_midi_to_score(mp, sample_rate=16000)
            self.assertAlmostEqual(from_mid.bpm, score.bpm, delta=0.5)
            orig_total = sum(len(l.events) for l in score.layers)
            mid_total = sum(len(l.events) for l in from_mid.layers)
            self.assertEqual(mid_total, orig_total)

    def test_missing_and_corrupt_midi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                load_midi_to_score(Path(td) / "nope.mid")
            bad = Path(td) / "bad.mid"
            bad.write_bytes(b"NOTAMIDI00000000")
            with self.assertRaises(ValueError):
                load_midi_to_score(bad)


if __name__ == "__main__":
    unittest.main()
