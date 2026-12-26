"""Testes de sintese, I/O WAV (16/24/32f), FFT/STFT, f0, harmonicos, BPM e tonalidade."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.dsp import analyze_audio, compute_fft, compute_stft
from music_graph.audio.io import AudioBuffer, read_audio, write_audio
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import synthesize_score


class TestAudioSynthDSP(unittest.TestCase):
    def test_wav_roundtrip_subtypes(self) -> None:
        sr = 16000
        sig = [0.6 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(800)]
        buf = AudioBuffer(sr, (sig, [-v for v in sig]))
        with tempfile.TemporaryDirectory() as td:
            for subtype, tol in (("PCM_16", 1e-3), ("PCM_24", 1e-5), ("FLOAT", 1e-5)):
                p = Path(td) / f"test_{subtype}.wav"
                write_audio(p, buf, subtype=subtype)
                rec = read_audio(p)
                self.assertEqual(rec.sample_rate, sr)
                self.assertEqual(rec.num_channels, 2)
                self.assertEqual(rec.num_samples, len(sig))
                max_err = max(abs(rec.channels[0][i] - sig[i]) for i in range(len(sig)))
                self.assertLess(max_err, tol)

    def test_fft_and_f0_on_440hz_harmonic_tone(self) -> None:
        sr = 16000
        dur = 0.6
        n = int(sr * dur)
        sig = [
            0.5 * math.sin(2 * math.pi * 440.0 * i / sr)
            + 0.25 * math.sin(2 * math.pi * 880.0 * i / sr)
            + 0.12 * math.sin(2 * math.pi * 1320.0 * i / sr)
            for i in range(n)
        ]
        freqs, mags = compute_fft(sig, sr, n_fft=8192)
        pk = max(range(1, len(mags)), key=lambda i: mags[i])
        self.assertAlmostEqual(freqs[pk], 440.0, delta=3.0)

        rep = analyze_audio(AudioBuffer(sr, (sig,)))
        self.assertAlmostEqual(rep.fundamental_f0_hz, 440.0, delta=3.0)
        self.assertAlmostEqual(rep.harmonics_relative_db["h1"], 0.0, delta=0.5)
        self.assertAlmostEqual(rep.harmonics_relative_db["h2"], -6.02, delta=1.5)

    def test_bpm_and_key_detection(self) -> None:
        sr = 16000
        n = sr * 4
        # Metronomo exato a 120 BPM (cliques a cada 0.5 s).
        clicks = [0.0] * n
        for beat in range(8):
            s0 = int(beat * 0.5 * sr)
            for k in range(300):
                if s0 + k < n:
                    clicks[s0 + k] = math.exp(-k / 45.0) * math.sin(2 * math.pi * 1000.0 * k / sr)
        stft = compute_stft(clicks, sr, n_fft=512, hop_length=160)
        self.assertGreater(len(stft.times_s), 50)
        rep = analyze_audio(AudioBuffer(sr, (clicks,)))
        self.assertGreaterEqual(len(rep.onset_times_s), 6)
        self.assertAlmostEqual(rep.estimated_bpm, 120.0, delta=4.0)

        # Acorde de Do maior (C4-E4-G4) deve detectar C major.
        chord = [
            0.3 * (math.sin(2 * math.pi * f * i / sr))
            for i in range(sr * 2)
            for f in ()
        ]
        chord = [
            0.28 * (math.sin(2 * math.pi * 261.63 * i / sr)
                    + math.sin(2 * math.pi * 329.63 * i / sr)
                    + math.sin(2 * math.pi * 392.00 * i / sr))
            for i in range(sr * 2)
        ]
        rep_c = analyze_audio(AudioBuffer(sr, (chord,)))
        self.assertEqual(rep_c.estimated_key, "C major")

    def test_preset_synthesis_no_nan_no_clipping(self) -> None:
        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)
        res = synthesize_score(score, target_peak_dbfs=-1.0)
        self.assertEqual(len(res.stems), 6)
        self.assertEqual(res.mix.num_channels, 2)
        self.assertEqual(res.mix.num_samples, 79175)
        peak = max(max(abs(v) for v in ch) for ch in res.mix.channels)
        self.assertAlmostEqual(peak, 10.0 ** (-1.0 / 20.0), delta=0.02)
        self.assertTrue(all(math.isfinite(v) for v in res.mix.channels[0]))


if __name__ == "__main__":
    unittest.main()
