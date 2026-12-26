"""Testes de modelos VA/Fisicos/FDN, CQT/VQT, Synchrosqueezing, True Peak 4x, DTW e Oklab/BT.709/SSIM."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.dsp import analyze_audio
from music_graph.audio.io import AudioBuffer
from music_graph.audio.time_frequency import (
    blackman_harris_window,
    compute_cqt,
    compute_synchrosqueezed_stft,
    compute_true_peak_dbtp,
    compute_vqt,
    dtw_align_chroma,
    kaiser_window,
)
from music_graph.audio.va_models import (
    HouseholderFDNReverb,
    ZavalishinZDFSVF,
    bessel_jn,
    carson_fm_bandwidth_hz,
    circular_membrane_modes_hz,
    synthesize_fm_operator,
    synthesize_karplus_strong,
    synthesize_modal_drum,
)
from music_graph.viz.color_science import (
    blend_srgb_gamma_correct,
    compute_rgb_ssim,
    delta_e_oklab,
    oklab_to_srgb,
    rgb_to_ycbcr_bt709,
    srgb_to_oklab,
    ycbcr_to_rgb_bt709,
)


class TestVACQTSSTDTWAndColor(unittest.TestCase):
    def test_zdf_svf_stability_under_fast_sweep(self) -> None:
        sr = 24000
        svf = ZavalishinZDFSVF(sr, cutoff_hz=400.0, q=6.0, drive=1.4)
        outs = []
        for i in range(1200):
            # Modula frequencia de corte exponencialmente a cada amostra sem explodir!
            svf.set_params(200.0 + 8000.0 * (i / 1200.0), q=6.0)
            lp, bp, hp, notch = svf.process_multi(0.7 if (i % 40 < 20) else -0.7)
            self.assertTrue(all(math.isfinite(v) for v in (lp, bp, hp, notch)))
            outs.append(lp)
        self.assertGreater(max(abs(v) for v in outs), 0.05)

    def test_bessel_fm_modal_drum_karplus_and_fdn_reverb(self) -> None:
        # Identidade de Parseval para funcoes de Bessel: J_0(I)^2 + 2 * sum_{n>=1} J_n(I)^2 == 1.0!
        idx = 2.4
        energy = bessel_jn(0, idx) ** 2 + 2.0 * sum(bessel_jn(n, idx) ** 2 for n in range(1, 14))
        self.assertAlmostEqual(energy, 1.0, places=9)
        self.assertAlmostEqual(carson_fm_bandwidth_hz(200.0, 3.0), 1600.0, places=9)

        fm = synthesize_fm_operator(440.0, 220.0, 2.0, 0.1, sample_rate=16000)
        self.assertEqual(len(fm), 1600)

        modes = circular_membrane_modes_hz(100.0)
        self.assertAlmostEqual(modes["11"], 159.334, delta=0.02)
        drum = synthesize_modal_drum(80.0, duration_s=0.15, sample_rate=16000)
        self.assertGreater(max(abs(v) for v in drum), 0.5)

        ks = synthesize_karplus_strong(220.0, duration_s=0.45, sample_rate=16000)
        rep_ks = analyze_audio(AudioBuffer(16000, (ks,)))
        self.assertAlmostEqual(rep_ks.fundamental_f0_hz, 220.0, delta=4.5)

        # FDN Reverb deve criar cauda estereo finita apos um impulso curto
        imp = [0.8 if i < 20 else 0.0 for i in range(4000)]
        rev = HouseholderFDNReverb(sample_rate=16000, rt60_s=0.9).process_stereo(AudioBuffer(16000, (imp, imp)), wet_mix=0.5)
        tail_energy = sum(v * v for v in rev.channels[0][2000:])
        self.assertGreater(tail_energy, 1e-5)

    def test_cqt_vqt_synchrosqueezing_true_peak_and_dtw(self) -> None:
        self.assertEqual(len(blackman_harris_window(64)), 64)
        self.assertEqual(len(kaiser_window(64, 8.0)), 64)

        sr = 16000
        # Senoide pura em A4 = 440 Hz (MIDI 69 -> bin 33 quando f_min = C2 = 65.4064 Hz, 12 bins/oct: 69 - 36 = 33!)
        sig = [0.7 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(sr // 2)]
        cqt = compute_cqt(sig, sr, f_min_hz=65.4064, n_bins=48, bins_per_octave=12, hop_length=512)
        vqt = compute_vqt(sig, sr, f_min_hz=65.4064, n_bins=48, bins_per_octave=12, hop_length=512, gamma=8.0)
        best_bin = max(range(48), key=lambda b: sum(cqt.magnitude[b]))
        self.assertEqual(best_bin, 33)
        self.assertEqual(len(vqt.db), 48)

        sst = compute_synchrosqueezed_stft(sig, sr, n_fft=512, hop_length=256)
        df = sst.freqs_hz[1] - sst.freqs_hz[0]
        best_sst_bin = max(range(len(sst.squeezed_mag)), key=lambda k: sum(sst.squeezed_mag[k]))
        self.assertAlmostEqual(best_sst_bin * df, 440.0, delta=df * 1.2)

        # True peak >= sample peak para sinal com picos inter-amostrais (f = sr/4 com fase pi/4: amostras = cos(pi/4)=0.7071, pico real = 1.0!)
        inter = [math.cos(2.0 * math.pi * (sr / 4.0) * (i / sr) + math.pi / 4.0) * 0.9 for i in range(400)]
        sample_pk_db = 20.0 * math.log10(max(abs(v) for v in inter))
        tp_db = compute_true_peak_dbtp(AudioBuffer(sr, (inter,)), oversample=4)
        self.assertGreater(tp_db, sample_pk_db + 1.5)

        # DTW entre sequencia original e sequencia esticada 2x no tempo deve ter custo ~0!
        c1 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        c2 = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        seq_a = [c1, c1, c2, c2]
        seq_b = [c1, c1, c1, c1, c2, c2, c2, c2]
        cost, path = dtw_align_chroma(seq_a, seq_b, step_penalty=0.0)
        self.assertLess(cost, 1e-6)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (3, 7))

    def test_oklab_bt709_and_ssim(self) -> None:
        for rgb in ((0, 0, 0), (255, 255, 255), (240, 80, 110), (35, 195, 220)):
            rec = oklab_to_srgb(srgb_to_oklab(rgb))
            self.assertTrue(all(abs(rec[c] - rgb[c]) <= 1 for c in range(3)))
            rec_709 = ycbcr_to_rgb_bt709(rgb_to_ycbcr_bt709(rgb))
            self.assertTrue(all(abs(rec_709[c] - rgb[c]) <= 1 for c in range(3)))

        self.assertGreater(delta_e_oklab((0, 0, 0), (255, 255, 255)), 0.95)
        mid_lin = blend_srgb_gamma_correct((255, 255, 255), (0, 0, 0), 0.5)
        # 50% de luz linear equivale a ~188 em sRGB (nao 127!)
        self.assertTrue(184 <= mid_lin[0] <= 190)

        img_a = bytes([40, 120, 200] * 200)
        img_b = bytes([200, 30, 10] * 200)
        self.assertAlmostEqual(compute_rgb_ssim(img_a, img_a), 1.0, places=9)
        self.assertLess(compute_rgb_ssim(img_a, img_b), 0.5)
        stripe_a = bytes([20 if (i % 2 == 0) else 235 for i in range(600)])
        stripe_b = bytes([235 if (i % 2 == 0) else 20 for i in range(600)])
        self.assertLess(compute_rgb_ssim(stripe_a, stripe_b), 0.05)


if __name__ == "__main__":
    unittest.main()
