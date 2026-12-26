"""Parser e gravador nativo de arquivos MIDI SMF (Type 0 e Type 1) em Python puro."""

from __future__ import annotations

import struct
from pathlib import Path

from music_graph.config import DEFAULT_SAMPLE_RATE, LAYER_ORDER
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent, ScoreProject


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    """Le inteiro VLQ (Variable Length Quantity) do padrao MIDI."""
    val = 0
    while True:
        if pos >= len(data):
            raise ValueError("VLQ truncado no arquivo MIDI.")
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def _encode_vlq(val: int) -> bytes:
    """Codifica inteiro nao negativo como VLQ MIDI."""
    if val < 0:
        raise ValueError("VLQ nao aceita valores negativos.")
    out = [val & 0x7F]
    val >>= 7
    while val:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.reverse()
    return bytes(out)


def _classify_layer(channel: int, midi_note: int) -> tuple[str, int, bool]:
    """Mapeia canal/nota General MIDI para camada (`name`, `voice`, `open_hat`)."""
    if channel == 9:  # Canal 10 GM (percussao)
        if midi_note in (35, 36):
            return "KICK", 0, False
        if midi_note in (38, 40, 37, 39):
            return "SNARE", 0, False
        if midi_note in (42, 44):
            return "HI-HAT", 0, False
        if midi_note == 46:
            return "HI-HAT", 0, True
        return "SNARE", 0, False
    if channel == 0:
        return "LEAD", 0, False
    if channel == 1:
        return "STRINGS", 0, False
    if channel == 2:
        return "SYNTH", 0, False
    if channel == 3:
        return "SYNTH", 1, False
    # Fallback heuristico por registro.
    return ("LEAD" if midi_note >= 64 else "SYNTH"), (0 if midi_note < 55 else 1), False


def load_midi_to_score(
    path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    title: str | None = None,
) -> ScoreProject:
    """Carrega um arquivo `.mid` SMF (Type 0/1) para um `ScoreProject`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Arquivo MIDI nao encontrado: {p}")
    raw = p.read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError("Cabecalho MThd MIDI invalido.")
    hdr_len, fmt, n_tracks, division = struct.unpack(">IHHH", raw[4:14])
    if fmt not in (0, 1):
        raise ValueError(f"Formato MIDI SMF {fmt} nao suportado (use Type 0 ou 1).")
    if division & 0x8000:
        raise ValueError("Divisao SMPTE de ticks nao suportada; use PPQ.")
    tpq = max(1, division)

    pos = 8 + hdr_len
    tempo_events: list[tuple[int, int]] = [(0, 500_000)]  # (tick, us/beat) -> 120 BPM padrao
    raw_notes: list[tuple[int, int, int, int, int]] = []  # (start_tick, end_tick, ch, note, vel)

    for _ in range(n_tracks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        t_start = pos + 8
        t_end = min(len(raw), t_start + trk_len)
        pos = t_end

        cur_tick = 0
        running_status = 0
        active: dict[tuple[int, int], tuple[int, int]] = {}
        tp = t_start
        while tp < t_end:
            delta, tp = _read_vlq(raw, tp)
            cur_tick += delta
            if tp >= t_end:
                break
            status = raw[tp]
            if status & 0x80:
                tp += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:  # Meta event
                if tp >= t_end:
                    break
                meta_type = raw[tp]
                tp += 1
                mlen, tp = _read_vlq(raw, tp)
                mdata = raw[tp : tp + mlen]
                tp += mlen
                if meta_type == 0x51 and len(mdata) == 3:
                    us_per_beat = (mdata[0] << 16) | (mdata[1] << 8) | mdata[2]
                    if cur_tick == 0 and tempo_events and tempo_events[0] == (0, 500_000):
                        tempo_events[0] = (0, us_per_beat)
                    else:
                        tempo_events.append((cur_tick, us_per_beat))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):  # SysEx
                slen, tp = _read_vlq(raw, tp)
                tp += slen
            else:
                kind = status & 0xF0
                ch = status & 0x0F
                if kind in (0xC0, 0xD0):
                    tp += 1
                else:
                    if tp + 1 >= t_end:
                        break
                    d1 = raw[tp] & 0x7F
                    d2 = raw[tp + 1] & 0x7F
                    tp += 2
                    key = (ch, d1)
                    if kind == 0x90 and d2 > 0:
                        active[key] = (cur_tick, d2)
                    elif kind == 0x80 or (kind == 0x90 and d2 == 0):
                        prev = active.pop(key, None)
                        if prev is not None and cur_tick > prev[0]:
                            raw_notes.append((prev[0], cur_tick, ch, d1, prev[1]))

        # Fecha notas pendentes no final da trilha.
        for (ch, note), (s_tick, vel) in active.items():
            end_tick = max(s_tick + tpq // 4, cur_tick)
            raw_notes.append((s_tick, end_tick, ch, note, vel))

    tempo_events.sort(key=lambda x: x[0])

    def tick_to_s(tick: int) -> float:
        acc_s = 0.0
        prev_t = 0
        cur_us = tempo_events[0][1]
        for t_ev, us_ev in tempo_events:
            if t_ev >= tick:
                break
            acc_s += ((t_ev - prev_t) / tpq) * (cur_us / 1_000_000.0)
            prev_t = t_ev
            cur_us = us_ev
        acc_s += ((tick - prev_t) / tpq) * (cur_us / 1_000_000.0)
        return acc_s

    initial_bpm = 60_000_000.0 / max(1, tempo_events[0][1])
    buckets: dict[str, list[NoteEvent]] = {name: [] for name in LAYER_ORDER}
    max_end_s = 0.5
    for s_tick, e_tick, ch, note, vel in raw_notes:
        t0 = tick_to_s(s_tick)
        t1 = tick_to_s(e_tick)
        dur = max(0.02, t1 - t0)
        lname, voice, open_hat = _classify_layer(ch, note)
        buckets[lname].append(
            NoteEvent(
                start_s=t0,
                duration_s=dur,
                midi=float(note),
                velocity=max(0.05, min(1.0, vel / 127.0)),
                voice=voice,
                vibrato=(lname == "STRINGS"),
                open_hat=open_hat,
            )
        )
        max_end_s = max(max_end_s, t0 + dur)

    layers = tuple(
        InstrumentLayer(name=name, events=tuple(buckets[name]), y_offset=0.0)
        for name in LAYER_ORDER
        if buckets[name]
    )
    loop_samples = max(1, int(round((max_end_s + 0.1) * sample_rate)))
    return ScoreProject(
        title=title or p.stem,
        bpm=initial_bpm,
        sample_rate=sample_rate,
        loop_samples=loop_samples,
        key_signature="Unknown",
        layers=layers,
    )


def write_simple_midi(score: ScoreProject, path: str | Path, tpq: int = 480) -> Path:
    """Exporta um `ScoreProject` como arquivo MIDI SMF Type 0 valido (pure-Python)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    us_per_beat = int(round(60_000_000.0 / score.bpm))
    sec_to_tick = lambda s: int(round((s * 1_000_000.0 / us_per_beat) * tpq))

    ch_map = {"LEAD": 0, "STRINGS": 1, "SYNTH": 2, "KICK": 9, "SNARE": 9, "HI-HAT": 9}
    events: list[tuple[int, int, bytes]] = []
    # Meta Set Tempo
    t_bytes = struct.pack(">I", us_per_beat)[1:]
    events.append((0, 0, b"\xFF\x51\x03" + t_bytes))

    for layer in score.layers:
        base_ch = ch_map.get(layer.name, 0)
        for ev in layer.events:
            ch = 3 if (layer.name == "SYNTH" and ev.voice == 1) else base_ch
            note = int(round(ev.midi))
            if layer.name == "KICK":
                note = 36
            elif layer.name == "SNARE":
                note = 38
            elif layer.name == "HI-HAT":
                note = 46 if ev.open_hat else 42
            vel = max(1, min(127, int(round(ev.velocity * 127.0))))
            t0 = sec_to_tick(ev.start_s)
            t1 = max(t0 + 1, sec_to_tick(ev.end_s))
            events.append((t0, 2, bytes([0x90 | ch, note & 0x7F, vel])))
            events.append((t1, 1, bytes([0x80 | ch, note & 0x7F, 0])))

    events.sort(key=lambda x: (x[0], x[1]))
    trk = bytearray()
    prev_tick = 0
    for tick, _, payload in events:
        trk.extend(_encode_vlq(max(0, tick - prev_tick)))
        trk.extend(payload)
        prev_tick = tick
    trk.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    track_chunk = b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)
    out.write_bytes(header + track_chunk)
    return out
