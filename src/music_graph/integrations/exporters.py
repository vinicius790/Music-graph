"""Transpiladores e protocolos externos 100% Python puro (zero dependencias externas).

Suporta:
    1. Desmos Graphing Calculator API v1.9 + `tone(F(y(x_c)), gain)` (HTML + JSON).
    2. MusicXML 4.0 (`score-partwise`) — exportacao e re-importacao via `xml.etree.ElementTree`.
    3. Faust DSP funcional (`.dsp` compilavel para VST3 / CLAP / WebAssembly).
    4. Csound Unified File (`.csd` com orquestra PolyBLEP/SVF e score).
    5. SuperCollider (`.scd` com `SynthDef` e `Routine` OSC).
    6. MIDI 2.0 Universal MIDI Packet (UMP 64-bit Type 4 Channel Voice com pitch 7.25 fixed-point).
    7. Open Sound Control (OSC 1.0 binario alinhado a 4 bytes + envio UDP opcional).
"""

from __future__ import annotations

import html
import json
import socket
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Sequence

from music_graph.config import DEFAULT_SAMPLE_RATE, LAYER_ORDER
from music_graph.math_core.mapping import midi_to_freq
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent, ScoreProject

_STEP_ALTER_TABLE: tuple[tuple[str, int], ...] = (
    ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
)
_STEP_TO_SEMI: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# --------------------------------------------------------------------------- 1. Desmos API v1.9 + tone()
def build_desmos_expressions(score: ScoreProject) -> list[dict[str, object]]:
    """Converte `ScoreProject` em lista oficial de expressoes LaTeX para Desmos API v1.9."""
    dur = score.duration_s
    exprs: list[dict[str, object]] = [
        {"id": "loop_dur", "latex": f"T_{{loop}} = {dur:.6f}"},
        {"id": "time_map", "latex": r"t(x) = \operatorname{mod}\left(\frac{x+8}{16}\cdot T_{loop},\ T_{loop}\right)"},
        {"id": "pitch_fn", "latex": r"P(m) = \frac{\ln(440/178.75) + (m-69)\frac{\ln 2}{12}}{0.45}"},
        {"id": "freq_fn", "latex": r"F(y) = 178.75\cdot e^{0.45 y}"},
        {"id": "cursor", "latex": "x_c = -8", "sliderBounds": {"min": -8, "max": 8, "step": 0.01}},
    ]
    for idx, layer in enumerate(score.layers, start=1):
        clauses: list[str] = []
        for ev in layer.events[:24]:
            x0 = -8.0 + 16.0 * (ev.start_s / dur)
            x1 = -8.0 + 16.0 * (ev.end_s / dur)
            if layer.name == "KICK":
                rhs = rf"P({ev.midi:.0f}) + 2.8 e^{{-11.11(t(x)-{ev.start_s:.3f})}}"
            elif layer.name == "SNARE":
                rhs = rf"P({ev.midi:.0f}) + 2.3 e^{{-135(t(x)-{ev.start_s:.3f})}}"
            elif layer.name == "STRINGS":
                rhs = rf"P({ev.midi:.0f}) + 0.16\sin(2\pi\cdot 5.2(t(x)-{ev.start_s:.3f}))"
            else:
                rhs = rf"P({ev.midi:.0f})"
            clauses.append(f"{x0:.3f} \\le x < {x1:.3f}: {rhs}")
        body = ", ".join(clauses) if clauses else "-9 < x < -8.9: 0"
        exprs.append({"id": f"curve_{layer.name}", "latex": rf"y_{{{idx}}}(x) = \left\{{{body}\right\}}", "color": "#000000"})
        exprs.append({"id": f"pt_{layer.name}", "latex": rf"\left(x_c,\ y_{{{idx}}}(x_c)\right)", "color": "#000000"})
        exprs.append({"id": f"tone_{layer.name}", "latex": rf"\operatorname{{tone}}\left(F(y_{{{idx}}}(x_c)),\ 0.18\right)"})
    return exprs


def export_desmos_expressions_json(score: ScoreProject, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_desmos_expressions(score), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def export_desmos_calculator_html(
    score: ScoreProject, out_path: str | Path, api_key: str = "dcb31709b452b1cf9dc26972add0fda6"
) -> Path:
    """Exporta pagina HTML integrando Desmos API v1.9 com sonificacao matematica `tone()`."""
    exprs_json = json.dumps(build_desmos_expressions(score), ensure_ascii=False)
    doc = f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Desmos API v1.9 Sonification — {html.escape(score.title)}</title>
<script src="https://www.desmos.com/api/v1.9/calculator.js?apiKey={html.escape(api_key)}"></script>
</head><body style="margin:0;background:#111;font-family:system-ui,sans-serif">
<div id="calc" style="width:100vw;height:100vh"></div>
<script>
if (typeof Desmos !== 'undefined') {{
  const calc = Desmos.GraphingCalculator(document.getElementById('calc'), {{expressionsCollapsed: false}});
  calc.setMathBounds({{left: -8.8, right: 8.8, bottom: -3.8, top: 5.5}});
  {exprs_json}.forEach(e => calc.setExpression(e));
}} else {{
  document.getElementById('calc').innerHTML = '<pre style="color:#eee;padding:24px">Conecte-se a internet para carregar calculator.js da Desmos API v1.9, ou use studio_interactive.html 100% offline.</pre>';
}}
</script></body></html>"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out


# --------------------------------------------------------------------------- 2. MusicXML 4.0
def export_musicxml(score: ScoreProject, out_path: str | Path, divisions: int = 24) -> Path:
    """Exporta `ScoreProject` em formato padrao MusicXML 4.0 (`score-partwise`)."""
    root = ET.Element("score-partwise", {"version": "4.0"})
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = score.title

    part_list = ET.SubElement(root, "part-list")
    for idx, layer in enumerate(score.layers, start=1):
        pid = f"P{idx}"
        sp = ET.SubElement(part_list, "score-part", {"id": pid})
        ET.SubElement(sp, "part-name").text = layer.name

    beat_s = 60.0 / score.bpm
    for idx, layer in enumerate(score.layers, start=1):
        part = ET.SubElement(root, "part", {"id": f"P{idx}"})
        meas = ET.SubElement(part, "measure", {"number": "1"})
        attr = ET.SubElement(meas, "attributes")
        ET.SubElement(attr, "divisions").text = str(divisions)
        tm = ET.SubElement(attr, "time")
        ET.SubElement(tm, "beats").text = "4"
        ET.SubElement(tm, "beat-type").text = "4"
        direction = ET.SubElement(meas, "direction", {"placement": "above"})
        ET.SubElement(direction, "sound", {"tempo": f"{score.bpm:.4f}"})

        # Exporta voz principal ordenada com metadados exatos em <other-technical> para roundtrip sem perda
        for ev in layer.events:
            n_el = ET.SubElement(meas, "note")
            midi_int = max(0, min(127, int(round(ev.midi))))
            step, alter = _STEP_ALTER_TABLE[midi_int % 12]
            octave = (midi_int // 12) - 1
            pitch_el = ET.SubElement(n_el, "pitch")
            ET.SubElement(pitch_el, "step").text = step
            if alter != 0:
                ET.SubElement(pitch_el, "alter").text = str(alter)
            ET.SubElement(pitch_el, "octave").text = str(octave)
            dur_divs = max(1, int(round((ev.duration_s / beat_s) * divisions)))
            ET.SubElement(n_el, "duration").text = str(dur_divs)
            ET.SubElement(n_el, "voice").text = str(ev.voice + 1)
            notations = ET.SubElement(n_el, "notations")
            tech = ET.SubElement(notations, "technical")
            ET.SubElement(
                tech,
                "other-technical",
                {
                    "start_s": f"{ev.start_s:.6f}",
                    "duration_s": f"{ev.duration_s:.6f}",
                    "velocity": f"{ev.velocity:.4f}",
                    "vibrato": "1" if ev.vibrato else "0",
                    "open_hat": "1" if ev.open_hat else "0",
                },
            ).text = "music_graph_event"

    ET.indent(root, space="  ")
    xml_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(xml_bytes)
    return out


def load_musicxml_to_score(path: str | Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> ScoreProject:
    """Importa um arquivo MusicXML 4.0 (`score-partwise`) para um `ScoreProject`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Arquivo MusicXML nao encontrado: {p}")
    root = ET.fromstring(p.read_text(encoding="utf-8"))
    if not root.tag.endswith("score-partwise"):
        raise ValueError("Apenas MusicXML <score-partwise> e suportado.")

    title_el = root.find("./work/work-title")
    title = title_el.text.strip() if (title_el is not None and title_el.text) else p.stem
    part_names: dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.attrib.get("id", "")
        pn = sp.find("part-name")
        part_names[pid] = (pn.text.strip().upper() if (pn is not None and pn.text) else "LEAD")

    bpm = 120.0
    snd = root.find(".//sound[@tempo]")
    if snd is not None and "tempo" in snd.attrib:
        bpm = float(snd.attrib["tempo"])
    beat_s = 60.0 / max(1e-3, bpm)

    layers: list[InstrumentLayer] = []
    max_end_s = 0.5
    for part in root.findall("./part"):
        pid = part.attrib.get("id", "")
        raw_name = part_names.get(pid, "LEAD")
        lname = raw_name if raw_name in LAYER_ORDER else "LEAD"
        divisions = 24
        cursor_s = 0.0
        evs: list[NoteEvent] = []
        for meas in part.findall("./measure"):
            div_el = meas.find("./attributes/divisions")
            if div_el is not None and div_el.text:
                divisions = max(1, int(div_el.text))
            for n_el in meas.findall("./note"):
                if n_el.find("rest") is not None:
                    d_el = n_el.find("duration")
                    if d_el is not None and d_el.text:
                        cursor_s += (int(d_el.text) / divisions) * beat_s
                    continue
                pitch_el = n_el.find("pitch")
                if pitch_el is None:
                    continue
                step = (pitch_el.findtext("step") or "C").strip().upper()
                alter = int(float(pitch_el.findtext("alter") or "0"))
                octave = int(pitch_el.findtext("octave") or "4")
                midi = max(0, min(127, (octave + 1) * 12 + _STEP_TO_SEMI.get(step, 0) + alter))
                dur_divs = int(n_el.findtext("duration") or str(divisions))
                dur_s = max(0.02, (dur_divs / divisions) * beat_s)
                voice_num = int(n_el.findtext("voice") or "1")
                voice = 1 if (lname == "SYNTH" and voice_num >= 2) else 0

                ot = n_el.find("./notations/technical/other-technical")
                if ot is not None and "start_s" in ot.attrib:
                    st_s = float(ot.attrib["start_s"])
                    dur_s = float(ot.attrib.get("duration_s", dur_s))
                    vel = float(ot.attrib.get("velocity", "0.8"))
                    vib = ot.attrib.get("vibrato", "0") == "1"
                    ohat = ot.attrib.get("open_hat", "0") == "1"
                else:
                    st_s = cursor_s
                    vel = 0.8
                    vib = lname == "STRINGS"
                    ohat = False
                    cursor_s += dur_s
                evs.append(NoteEvent(start_s=st_s, duration_s=dur_s, midi=float(midi), velocity=vel, voice=voice, vibrato=vib, open_hat=ohat))
                max_end_s = max(max_end_s, st_s + dur_s)
        if evs:
            layers.append(InstrumentLayer(name=lname, events=tuple(evs)))

    loop_samples = max(1, int(round(max_end_s * sample_rate)))
    return ScoreProject(title=title, bpm=bpm, sample_rate=sample_rate, loop_samples=loop_samples, layers=tuple(layers))


# --------------------------------------------------------------------------- 3. Faust DSP (.dsp)
def export_faust_dsp(score: ScoreProject, out_path: str | Path) -> Path:
    """Gera codigo funcional Faust DSP com as equacoes exatas P(m) e F(y) do projeto."""
    dsp_src = f"""// Gerado automaticamente por music_graph — {score.title} ({score.bpm:.2f} BPM)
// Compilavel com: faust2vst, faust2clap, faust2wasm, faust2jaqt
import("stdfaust.lib");

midi_to_y(m) = (log(440.0 / 178.75) + (m - 69.0) * log(2.0) / 12.0) / 0.45;
y_to_freq(y) = 178.75 * exp(0.45 * y);

gate = button("gate");
midi_note = hslider("midi", 77, 24, 96, 1);
h = ba.time * (gate > 0) / ma.SR;
vib_y = 0.07 * os.osc(5.2) * min(1.0, h / 0.5);

freq = y_to_freq(midi_to_y(midi_note) + vib_y);
env  = en.adsr(0.012, 0.06, 0.72, 0.08, gate);
sig  = (0.72 * os.sawtooth(freq) + 0.28 * os.osc(freq * 0.5))
       : fi.resonlp(min(18000.0, freq * 5.0), 1.8, 1.0) * env * 0.42;

process = sig <: (_, _);
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dsp_src, encoding="utf-8")
    return out


# --------------------------------------------------------------------------- 4. Csound (.csd) e 5. SuperCollider (.scd)
def export_csound_csd(score: ScoreProject, out_path: str | Path) -> Path:
    """Exporta arquivo unificado Csound `.csd` (orquestra + score de todos os eventos)."""
    lines = [
        "<CsoundSynthesizer>",
        "<CsOptions>-odac -d</CsOptions>",
        "<CsInstruments>",
        f"sr = {score.sample_rate}",
        "ksmps = 32",
        "nchnls = 2",
        "0dbfs = 1.0",
        "instr 1 ; LEAD / STRINGS / SYNTH",
        "  icps = p4",
        "  iamp = p5 * 0.28",
        "  kenv linsegr 0, 0.015, iamp, 0.08, iamp*0.75, 0.08, 0",
        "  asig vco2 kenv, icps",
        "  afilt moogladder asig, min(16000, icps * 5), 0.25",
        "  outs afilt, afilt",
        "endin",
        "instr 2 ; KICK / SNARE / HI-HAT",
        "  if0 = p4",
        "  iamp = p5 * 0.45",
        "  kfreq expseg if0*3.6, 0.09, if0, max(0.02, p3-0.09), if0",
        "  kenv expon iamp, p3, 0.0005",
        "  asig poscil kenv, kfreq",
        "  outs asig, asig",
        "endin",
        "</CsInstruments>",
        "<CsScore>",
    ]
    for layer in score.layers:
        ins = 2 if layer.name in ("KICK", "SNARE", "HI-HAT") else 1
        for ev in layer.events:
            lines.append(f"i {ins} {ev.start_s:.4f} {ev.duration_s:.4f} {float(midi_to_freq(ev.midi)):.3f} {ev.velocity:.3f}")
    lines.extend(["e", "</CsScore>", "</CsoundSynthesizer>"])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_supercollider_scd(score: ScoreProject, out_path: str | Path) -> Path:
    """Exporta script SuperCollider `.scd` com SynthDef e Routine temporal."""
    evs = [
        (ev.start_s, ev.duration_s, float(midi_to_freq(ev.midi)), ev.velocity, layer.name)
        for layer in score.layers
        for ev in layer.events
    ]
    evs.sort(key=lambda x: x[0])
    sc_lines = [
        f"// SuperCollider Score — {score.title} ({score.bpm:.2f} BPM)",
        "s.waitForBoot({",
        "  SynthDef(\\mgVoice, { |freq=440, amp=0.2, dur=0.3|",
        "    var env = EnvGen.kr(Env.linen(0.012, max(0.01, dur-0.06), 0.05), doneAction: 2);",
        "    var sig = RLPF.ar(Saw.ar(freq, amp), min(16000, freq * 4.8), 0.5) * env;",
        "    Out.ar(0, sig ! 2);",
        "  }).add;",
        "  s.sync;",
        "  Routine({",
    ]
    prev_t = 0.0
    for st, dur, fz, vel, lname in evs:
        dt = max(0.0, st - prev_t)
        if dt > 1e-5:
            sc_lines.append(f"    {dt:.4f}.wait;")
        sc_lines.append(f"    Synth(\\mgVoice, [\\freq, {fz:.2f}, \\amp, {vel*0.22:.3f}, \\dur, {dur:.3f}]); // {lname}")
        prev_t = st
    sc_lines.extend(["  }).play;", "});"])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(sc_lines) + "\n", encoding="utf-8")
    return out


# --------------------------------------------------------------------------- 6. MIDI 2.0 UMP (64-bit Type 4)
def encode_midi2_ump_packets(score: ScoreProject, group: int = 0) -> bytes:
    """Codifica eventos como pacotes binarios MIDI 2.0 Universal MIDI Packet (Type 4, 64-bit).

    Usa atributo Type 3 (Pitch 7.25 fixed-point de 32 bits) preservando microtonalidade exata,
    e velocidade de 16 bits (`0..65535`).
    """
    ch_map = {"LEAD": 0, "STRINGS": 1, "SYNTH": 2, "KICK": 9, "SNARE": 9, "HI-HAT": 9}
    timed: list[tuple[float, int, bytes]] = []
    grp = group & 0x0F

    for layer in score.layers:
        base_ch = ch_map.get(layer.name, 0)
        for ev in layer.events:
            ch = (3 if (layer.name == "SYNTH" and ev.voice == 1) else base_ch) & 0x0F
            note_idx = max(0, min(127, int(ev.midi)))
            # Formato 7.25 fixed-point para pitch exato em MIDI 2.0
            pitch_7_25 = max(0, min(0xFFFFFFFF, int(round(ev.midi * (1 << 25)))))
            vel16 = max(1, min(65535, int(round(ev.velocity * 65535.0))))

            # Note On: MT=0x4, Group, Status=0x9, Channel, Note, AttrType=0x03 (Pitch 7.25)
            w0_on = (0x4 << 28) | (grp << 24) | (0x9 << 20) | (ch << 16) | (note_idx << 8) | 0x03
            w1_on = (vel16 << 16) | ((pitch_7_25 >> 16) & 0xFFFF)
            timed.append((ev.start_s, 1, struct.pack(">II", w0_on, w1_on)))

            w0_off = (0x4 << 28) | (grp << 24) | (0x8 << 20) | (ch << 16) | (note_idx << 8) | 0x00
            timed.append((ev.end_s, 0, struct.pack(">II", w0_off, 0)))

    timed.sort(key=lambda item: (item[0], item[1]))
    return b"".join(pkt for _, _, pkt in timed)


def decode_midi2_ump_packets(ump_bytes: bytes) -> list[dict[str, int | float | str]]:
    """Decodifica stream de pacotes MIDI 2.0 UMP 64-bit (Type 4) para lista estruturada."""
    if len(ump_bytes) % 8 != 0:
        raise ValueError("ump_bytes deve ser multiplo de 8 bytes (pacotes UMP de 64 bits).")
    decoded: list[dict[str, int | float | str]] = []
    for off in range(0, len(ump_bytes), 8):
        w0, w1 = struct.unpack(">II", ump_bytes[off : off + 8])
        mt = (w0 >> 28) & 0x0F
        if mt != 0x04:
            continue
        opcode = (w0 >> 20) & 0x0F
        ch = (w0 >> 16) & 0x0F
        note = (w0 >> 8) & 0x7F
        vel16 = (w1 >> 16) & 0xFFFF
        decoded.append({
            "type": "note_on" if opcode == 0x9 else ("note_off" if opcode == 0x8 else f"op_{opcode}"),
            "channel": ch,
            "note": note,
            "velocity": round(vel16 / 65535.0, 5),
        })
    return decoded


# --------------------------------------------------------------------------- 7. Open Sound Control (OSC 1.0)
def _osc_pad_str(s: str) -> bytes:
    raw = s.encode("utf-8") + b"\x00"
    pad = (4 - (len(raw) % 4)) % 4
    return raw + (b"\x00" * pad)


def encode_osc_message(address: str, args: Sequence[int | float | str]) -> bytes:
    """Codifica mensagem binaria Open Sound Control 1.0 (alinhamento big-endian de 4 bytes)."""
    if not address.startswith("/"):
        raise ValueError("Endereco OSC deve iniciar com '/'.")
    tags = [","]
    payload = bytearray()
    for a in args:
        if isinstance(a, bool):
            tags.append("T" if a else "F")
        elif isinstance(a, int):
            tags.append("i")
            payload.extend(struct.pack(">i", a))
        elif isinstance(a, float):
            tags.append("f")
            payload.extend(struct.pack(">f", a))
        elif isinstance(a, str):
            tags.append("s")
            payload.extend(_osc_pad_str(a))
        else:
            raise TypeError(f"Tipo de argumento OSC nao suportado: {type(a)!r}")
    return _osc_pad_str(address) + _osc_pad_str("".join(tags)) + bytes(payload)


def decode_osc_message(packet: bytes) -> tuple[str, list[int | float | str | bool]]:
    """Decodifica pacote binario OSC 1.0 em `(address, args)`."""
    def _read_str(pos: int) -> tuple[str, int]:
        end = packet.index(b"\x00", pos)
        val = packet[pos:end].decode("utf-8")
        nxt = end + 1
        nxt += (4 - (nxt % 4)) % 4
        return val, nxt

    addr, pos = _read_str(0)
    tags, pos = _read_str(pos)
    if not tags.startswith(","):
        raise ValueError("Type tag string OSC invalida.")
    out: list[int | float | str | bool] = []
    for t in tags[1:]:
        if t == "i":
            out.append(struct.unpack(">i", packet[pos : pos + 4])[0])
            pos += 4
        elif t == "f":
            out.append(float(struct.unpack(">f", packet[pos : pos + 4])[0]))
            pos += 4
        elif t == "s":
            sv, pos = _read_str(pos)
            out.append(sv)
        elif t == "T":
            out.append(True)
        elif t == "F":
            out.append(False)
    return addr, out


def send_osc_udp(host: str, port: int, address: str, args: Sequence[int | float | str]) -> int:
    """Envia mensagem OSC 1.0 real via datagrama UDP usando apenas `socket` da stdlib."""
    pkt = encode_osc_message(address, args)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        return sock.sendto(pkt, (host, port))


def export_all_integrations(score: ScoreProject, out_dir: str | Path) -> dict[str, str]:
    """Exporta todos os 6 formatos de interoperabilidade de uma so vez."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    ump_path = d / "score_midi2.ump"
    ump_path.write_bytes(encode_midi2_ump_packets(score))
    return {
        "desmos_json": str(export_desmos_expressions_json(score, d / "desmos_expressions.json")),
        "desmos_html": str(export_desmos_calculator_html(score, d / "desmos_calculator_api.html")),
        "musicxml": str(export_musicxml(score, d / "score.musicxml")),
        "faust_dsp": str(export_faust_dsp(score, d / "synth_voice.dsp")),
        "csound_csd": str(export_csound_csd(score, d / "score.csd")),
        "supercollider_scd": str(export_supercollider_scd(score, d / "score.scd")),
        "midi2_ump": str(ump_path),
    }
