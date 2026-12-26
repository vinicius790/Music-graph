"""Testes das 7 integracoes externas (Desmos API, MusicXML 4.0, Faust, Csound, SC, MIDI 2.0 UMP, OSC) e WebGPU."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from music_graph.audio.dsp import compute_stft
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import synthesize_score
from music_graph.cli import main
from music_graph.integrations.exporters import (
    decode_midi2_ump_packets,
    decode_osc_message,
    encode_midi2_ump_packets,
    encode_osc_message,
    export_all_integrations,
    load_musicxml_to_score,
)
from music_graph.viz.advanced_plots import (
    render_cqt_and_synchrosqueezed_png,
    render_tonal_geometry_artifacts,
)
from music_graph.math_core.theory import analyze_score
from music_graph.viz.webgpu_studio import generate_webgpu_worklet_studio_html


class TestIntegrationsAndWebGPU(unittest.TestCase):
    def test_osc_binary_roundtrip_and_midi2_ump(self) -> None:
        pkt = encode_osc_message("/music_graph/lead", [-2.5, 3.025, 77, "F5", True])
        self.assertEqual(len(pkt) % 4, 0)
        addr, args = decode_osc_message(pkt)
        self.assertEqual(addr, "/music_graph/lead")
        self.assertAlmostEqual(float(args[0]), -2.5, places=5)
        self.assertEqual(args[2], 77)
        self.assertEqual(args[3], "F5")
        self.assertIs(args[4], True)

        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)
        ump = encode_midi2_ump_packets(score)
        self.assertEqual(len(ump), 49 * 2 * 8)  # 49 Note On + 49 Note Off de 64 bits
        dec = decode_midi2_ump_packets(ump)
        self.assertEqual(sum(1 for d in dec if d["type"] == "note_on"), 49)

    def test_all_exporters_musicxml_roundtrip_and_webgpu_studio(self) -> None:
        score = build_sunline_math_groove(sample_rate=16000, loop_samples=79175)
        synth = synthesize_score(score)
        stft = compute_stft(synth.mix.to_mono(), 16000, n_fft=512, hop_length=512)
        sym = analyze_score(score)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            manifest = export_all_integrations(score, d / "integ")
            self.assertEqual(len(manifest), 7)
            for path_str in manifest.values():
                self.assertTrue(Path(path_str).exists())

            desmos_exprs = json.loads(Path(manifest["desmos_json"]).read_text(encoding="utf-8"))
            self.assertTrue(any("tone" in str(e.get("latex", "")) for e in desmos_exprs))
            self.assertIn("stdfaust.lib", Path(manifest["faust_dsp"]).read_text(encoding="utf-8"))
            self.assertIn("<CsoundSynthesizer>", Path(manifest["csound_csd"]).read_text(encoding="utf-8"))
            self.assertIn("SynthDef", Path(manifest["supercollider_scd"]).read_text(encoding="utf-8"))

            # Roundtrip MusicXML 4.0 -> ScoreProject -> CLI musicxml
            reloaded = load_musicxml_to_score(manifest["musicxml"], sample_rate=16000)
            self.assertAlmostEqual(reloaded.bpm, score.bpm, delta=0.05)
            self.assertEqual(sum(len(l.events) for l in reloaded.layers), 49)

            w_html = generate_webgpu_worklet_studio_html(score, stft, d / "webgpu.html")
            w_txt = w_html.read_text(encoding="utf-8")
            self.assertIn("@fragment", w_txt)
            self.assertIn("AudioWorkletProcessor", w_txt)
            self.assertIn("VideoEncoder", w_txt)

            cqt_png = render_cqt_and_synchrosqueezed_png(synth.mix, d / "cqt.png", width=480, height=320)
            t_svg, t_png = render_tonal_geometry_artifacts(score, sym, d / "tonal.svg", d / "tonal.png")
            self.assertEqual(cqt_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(t_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertIn("Spiral Array", t_svg.read_text(encoding="utf-8"))

            # Subcomandos novos da CLI
            self.assertEqual(main(["export-integrations", "--out", str(d / "cli_integ")]), 0)


if __name__ == "__main__":
    unittest.main()
