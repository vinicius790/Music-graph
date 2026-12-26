"""Testes completos dos novos blocos v2.0: Temperamentos historicos, BLIT/PolyBLEP4, VA-Pro, pYIN, SWIPE', SST Reconstruct, Telemetria WS/OSC e Receita A."""

from __future__ import annotations

import asyncio
import math
import socket
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from music_graph.audio.dsp import compute_fft
from music_graph.audio.io import AudioBuffer, write_audio
from music_graph.audio.pitch_advanced import pyin_pitch_contour, swipe_pitch_contour
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import synthesize_score
from music_graph.audio.time_frequency import compute_synchrosqueezed_stft, reconstruct_sst_mode
from music_graph.audio.va_models import blep4_saw, blit_impulse
from music_graph.cli import main
from music_graph.integrations.exporters import decode_osc_message
from music_graph.integrations.telemetry import (
    JupyterMusicGraphWidget,
    build_ws_accept_key,
    encode_ws_text_frame,
    export_jupyter_widget_html,
    start_websocket_telemetry_server,
    stream_score_telemetry,
)
from music_graph.math_core.psychoacoustics import (
    cents_between,
    cents_to_y_delta,
    iso226_equal_loudness_spl,
    iso226_spl_to_phon,
    just_intonation_7_limit_freq,
    meantone_quarter_comma_freq,
    pythagorean_freq,
    werckmeister_iii_freq,
)
from music_graph.viz.advanced_plots import render_psychoacoustics_and_va_dashboard


class TestAdvancedPitchVATelemetry(unittest.TestCase):
    def test_historical_temperaments_7limit_and_iso226_inverse(self) -> None:
        # 7-limit harmonic seventh (Bb sobre C4 = 7/4 = 968.826 cents)
        f_c4 = just_intonation_7_limit_freq(60, tonic_midi=60)
        f_bb4 = just_intonation_7_limit_freq(70, tonic_midi=60)
        self.assertAlmostEqual(f_bb4 / f_c4, 7.0 / 4.0, places=9)
        self.assertAlmostEqual(cents_between(f_c4, f_bb4), 968.8259, delta=0.01)

        # Pitagorica: quinta C->G exatamente 3/2
        self.assertAlmostEqual(pythagorean_freq(67, 60) / pythagorean_freq(60, 60), 1.5, places=9)

        # Meantone 1/4-comma: terca maior C->E exatamente 5/4!
        self.assertAlmostEqual(meantone_quarter_comma_freq(64, 60) / meantone_quarter_comma_freq(60, 60), 1.25, places=9)

        # Werckmeister III: C->E ~390.225 cents
        self.assertAlmostEqual(cents_between(werckmeister_iii_freq(60, 60), werckmeister_iii_freq(64, 60)), 390.225, delta=0.01)
        self.assertAlmostEqual(cents_to_y_delta(100.0), math.log(2.0) / (12.0 * 0.45), places=12)

        # Inversa exata ISO 226:2023 (SPL -> phon)
        for freq in (100.0, 1000.0, 3150.0):
            for phon in (20.0, 60.0, 80.0):
                spl = iso226_equal_loudness_spl(freq, phon)
                rec_phon = iso226_spl_to_phon(freq, spl)
                self.assertAlmostEqual(rec_phon, phon, delta=0.05)

    def test_blit_polyblep4_and_va_pro_synth_engine(self) -> None:
        # BLIT em fase 0 tem pico finito e decai fora de fase
        self.assertGreater(abs(blit_impulse(0.0, 440.0, 48000)), abs(blit_impulse(0.25, 440.0, 48000)))
        # PolyBLEP4 tem energia bem definida na fundamental
        sr = 16000
        dt = 440.0 / sr
        sig = [blep4_saw((k * dt) % 1.0, dt) for k in range(2048)]
        freqs, mags = compute_fft(sig, sr)
        peak_f = freqs[max(range(1, len(mags)), key=lambda i: mags[i])]
        self.assertAlmostEqual(peak_f, 440.0, delta=12.0)

        # Sintese integral com motor `va_pro` + Householder FDN Reverb 8x8
        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)
        res = synthesize_score(score, engine="va_pro", reverb_wet=0.18, reverb_t60_s=1.2)
        mono = res.mix.to_mono()
        self.assertEqual(len(mono), 79175)
        self.assertTrue(all(math.isfinite(x) for x in mono))
        self.assertGreater(max(abs(x) for x in mono), 0.7)

    def test_pyin_hmm_viterbi_swipe_and_sst_mode_reconstruction(self) -> None:
        sr = 16000
        n = sr  # 1.0 s de sinal harmonico em 330 Hz + 2o/3o harmonicos
        sig = [
            0.65 * math.sin(2.0 * math.pi * 330.0 * i / sr)
            + 0.30 * math.sin(2.0 * math.pi * 660.0 * i / sr)
            + 0.15 * math.sin(2.0 * math.pi * 990.0 * i / sr)
            for i in range(n)
        ]
        pyin_res = pyin_pitch_contour(sig, sr, fmin_hz=80.0, fmax_hz=800.0, frame_length=1024, hop_length=512)
        swipe_res = swipe_pitch_contour(sig, sr, fmin_hz=80.0, fmax_hz=800.0, n_fft=2048, hop_length=512)
        self.assertAlmostEqual(pyin_res.median_f0_hz, 330.0, delta=12.0)
        self.assertGreater(pyin_res.voiced_ratio, 0.80)
        self.assertAlmostEqual(swipe_res.median_f0_hz, 330.0, delta=12.0)
        self.assertGreater(swipe_res.voiced_ratio, 0.80)

        # Synchrosqueezing com reatribuicao t_hat/f_hat + reconstrucao cirurgica do modo de 330 Hz!
        sst = compute_synchrosqueezed_stft(sig, sr, n_fft=512, hop_length=128)
        self.assertEqual(len(sst.reassigned_time_s), len(sst.freqs_hz))
        mode = reconstruct_sst_mode(sst, f_min_hz=260.0, f_max_hz=400.0, sample_rate=sr, n_samples=4096)
        freqs, mags = compute_fft(mode, sr)
        peak_f = freqs[max(range(1, len(mags)), key=lambda i: mags[i])]
        self.assertAlmostEqual(peak_f, 330.0, delta=20.0)

        with tempfile.TemporaryDirectory() as td:
            wav_p = write_audio(Path(td) / "tone330.wav", AudioBuffer(sr, (sig,)), subtype="PCM_16")
            self.assertEqual(main(["pitch-compare", "--audio", str(wav_p)]), 0)

    def test_rfc6455_websocket_udp_osc_telemetry_jupyter_and_psy_dashboard(self) -> None:
        # Vetor de teste oficial da RFC 6455 Secao 1.3!
        self.assertEqual(build_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
        frame = encode_ws_text_frame("hello")
        self.assertEqual(frame, b"\x81\x05hello")

        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)

        # Teste real de loopback UDP OSC + servidor WebSocket RFC 6455
        async def _run_net_tests() -> tuple[list[bytes], bytes]:
            rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            rx.bind(("127.0.0.1", 0))
            rx.setblocking(False)
            udp_port = rx.getsockname()[1]

            await stream_score_telemetry(score, host="127.0.0.1", osc_port=udp_port, fps=20, duration_s=0.15, send_udp=True)
            received: list[bytes] = []
            while True:
                try:
                    data, _ = rx.recvfrom(4096)
                    received.append(data)
                except BlockingIOError:
                    break
            rx.close()

            srv = await start_websocket_telemetry_server(score, host="127.0.0.1", port=0, fps=30, max_frames_per_client=2)
            ws_port = srv.sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", ws_port)
            req = (
                "GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
            writer.write(req.encode("ascii"))
            await writer.drain()
            raw_reply = await asyncio.wait_for(reader.read(4096), timeout=3.0)
            writer.close()
            await writer.wait_closed()
            srv.close()
            await srv.wait_closed()
            return received, raw_reply

        osc_pkts, ws_raw = asyncio.run(_run_net_tests())
        self.assertGreater(len(osc_pkts), 0)
        addr, args = decode_osc_message(osc_pkts[0])
        self.assertTrue(addr.startswith("/music_graph/"))
        self.assertEqual(len(args), 4)
        self.assertIn(b"101 Switching Protocols", ws_raw)
        self.assertIn(b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", ws_raw)

        # Jupyter widget + CLI stream dry-run + Dashboard Psicoacustica/VA + Receita A
        w = JupyterMusicGraphWidget(score)
        self.assertIn("mgwCanvas", w._repr_html_())
        self.assertEqual(main(["stream", "--fps", "20", "--duration", "0.1", "--dry-run"]), 0)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            jh = export_jupyter_widget_html(score, d / "jup.html")
            self.assertIn("Jupyter Telemetry Widget", jh.read_text(encoding="utf-8"))
            ps_svg, ps_png = render_psychoacoustics_and_va_dashboard(d / "psy.svg", d / "psy.png")
            self.assertIn("ISO 226:2023", ps_svg.read_text(encoding="utf-8"))
            self.assertEqual(ps_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            import demo_compose_d_minor
            dm_res = demo_compose_d_minor.run_demo(d / "dm", sample_rate=16000)
            self.assertEqual(dm_res["key"], "D minor")
            self.assertTrue(Path(str(dm_res["wav"])).exists())


if __name__ == "__main__":
    unittest.main()
