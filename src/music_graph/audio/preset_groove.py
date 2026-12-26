"""Composicao original livre de direitos: 'Sunline Math Groove' (97 BPM, 237526 amostras, 48 kHz).

Preserva exatamente a arquitetura matematica de 6 camadas observada no video:
    LEAD, KICK, SNARE, HI-HAT, STRINGS, SYNTH (y e y2)
sem reproduzir nem redistribuir melodias protegidas por direitos autorais.
"""

from __future__ import annotations

from music_graph.config import DEFAULT_LOOP_SAMPLES, DEFAULT_SAMPLE_RATE
from music_graph.math_core.mapping import implied_bpm
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent, ScoreProject


def build_sunline_math_groove(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    loop_samples: int = DEFAULT_LOOP_SAMPLES,
) -> ScoreProject:
    """Cria o arranjo original em Fa menor (2 compassos 4/4, 97.00 BPM)."""
    dur = loop_samples / sample_rate
    beat = dur / 8.0  # 8 tempos no loop
    sixteenth = beat / 4.0

    # LEAD: melodia original West-Coast sintetica em Fa menor (F4, Ab4, Bb4, C5, Eb5, F5).
    lead_events = (
        NoteEvent(start_s=0.0 * beat, duration_s=0.68 * beat, midi=77, velocity=0.90, vibrato=True),
        NoteEvent(start_s=0.75 * beat, duration_s=0.45 * beat, midi=75, velocity=0.80, slide_from_midi=77),
        NoteEvent(start_s=1.50 * beat, duration_s=0.85 * beat, midi=72, velocity=0.86, vibrato=True),
        NoteEvent(start_s=2.50 * beat, duration_s=0.48 * beat, midi=70, velocity=0.78),
        NoteEvent(start_s=3.00 * beat, duration_s=0.78 * beat, midi=72, velocity=0.88, slide_from_midi=70, vibrato=True),
        NoteEvent(start_s=4.00 * beat, duration_s=0.68 * beat, midi=79, velocity=0.92, slide_from_midi=75, vibrato=True),
        NoteEvent(start_s=4.75 * beat, duration_s=0.45 * beat, midi=77, velocity=0.84),
        NoteEvent(start_s=5.50 * beat, duration_s=0.85 * beat, midi=75, velocity=0.86, vibrato=True),
        NoteEvent(start_s=6.50 * beat, duration_s=0.48 * beat, midi=72, velocity=0.80),
        NoteEvent(start_s=7.00 * beat, duration_s=0.82 * beat, midi=68, velocity=0.85, slide_from_midi=72, vibrato=True),
    )

    # KICK: padrao sincopado com varredura exponencial exp(-1000*h/90).
    kick_positions = (0.0, 1.5, 2.75, 4.0, 5.5, 6.25, 7.25)
    kick_events = tuple(
        NoteEvent(start_s=pos * beat, duration_s=0.22, midi=31, velocity=0.95 if pos in (0.0, 4.0) else 0.86)
        for pos in kick_positions
    )

    # SNARE: tempos 2, 4, 6 e 8 com queda em 'L' exp(-135*c).
    snare_positions = (1.0, 3.0, 5.0, 7.0)
    snare_events = tuple(
        NoteEvent(start_s=pos * beat, duration_s=0.16, midi=54, velocity=0.92)
        for pos in snare_positions
    )

    # HI-HAT: conducao em colcheias com variacao aberta e ghost-note em semicolcheia.
    hat_events_list: list[NoteEvent] = []
    for step in range(16):
        pos = step * 0.5
        is_open = step in (7, 15)
        vel = 0.72 if (step % 2 == 0) else 0.46
        hat_events_list.append(
            NoteEvent(
                start_s=pos * beat,
                duration_s=0.14 if is_open else 0.045,
                midi=86 if is_open else 89,
                velocity=0.78 if is_open else vel,
                open_hat=is_open,
            )
        )
    # Ghost ticks finais
    hat_events_list.append(NoteEvent(start_s=6.5 * beat + sixteenth, duration_s=0.04, midi=91, velocity=0.38))
    hat_events_list.append(NoteEvent(start_s=7.5 * beat + sixteenth, duration_s=0.04, midi=91, velocity=0.40))
    hihat_events = tuple(hat_events_list)

    # STRINGS: pedal tonico/dominante sustentado em Fa menor com vibrato 5.2 Hz.
    strings_events = (
        NoteEvent(start_s=0.0 * beat, duration_s=3.85 * beat, midi=53, velocity=0.72, vibrato=True),  # F3
        NoteEvent(start_s=4.0 * beat, duration_s=3.85 * beat, midi=56, velocity=0.70, vibrato=True),  # Ab3
    )

    # SYNTH: duas vozes paralelas `y` (voice=0, baixo i-bVI-iv-V) e `y2` (voice=1, triade Fm).
    synth_events = (
        # voice 0 (y) - linha de baixo em Fa menor (F2 -> Db2 -> Bb1 -> C2)
        NoteEvent(start_s=0.0 * beat, duration_s=1.85 * beat, midi=41, velocity=0.84, voice=0),  # F2
        NoteEvent(start_s=2.0 * beat, duration_s=1.85 * beat, midi=37, velocity=0.80, voice=0),  # Db2
        NoteEvent(start_s=4.0 * beat, duration_s=1.85 * beat, midi=41, velocity=0.82, voice=0),  # F2
        NoteEvent(start_s=6.0 * beat, duration_s=1.85 * beat, midi=36, velocity=0.82, voice=0),  # C2
        # voice 1 (y2) - contraponto harmonico em Fa menor (C4 -> Ab3 -> F4 -> E4/G3)
        NoteEvent(start_s=0.0 * beat, duration_s=1.90 * beat, midi=60, velocity=0.64, voice=1),  # C4
        NoteEvent(start_s=2.0 * beat, duration_s=1.90 * beat, midi=56, velocity=0.62, voice=1),  # Ab3
        NoteEvent(start_s=4.0 * beat, duration_s=1.90 * beat, midi=65, velocity=0.62, voice=1),  # F4
        NoteEvent(start_s=6.0 * beat, duration_s=1.90 * beat, midi=64, velocity=0.60, voice=1),  # E4 (sensivel de Fm)
    )

    layers = (
        InstrumentLayer("LEAD", lead_events, gain=0.85, pan=0.08, y_offset=0.0, description="Melodia principal original."),
        InstrumentLayer("KICK", kick_events, gain=1.0, pan=0.0, y_offset=0.0, description="Bumbo com sweep exponencial."),
        InstrumentLayer("SNARE", snare_events, gain=0.90, pan=-0.05, y_offset=0.0, description="Caixa em 'L' + ruido filtrado."),
        InstrumentLayer("HI-HAT", hihat_events, gain=0.72, pan=0.22, y_offset=0.8, description="Chimbal metalico rapido."),
        InstrumentLayer("STRINGS", strings_events, gain=0.68, pan=0.0, y_offset=0.0, description="Cordas com vibrato 5.2 Hz."),
        InstrumentLayer("SYNTH", synth_events, gain=0.78, pan=0.0, y_offset=0.0, description="Sintetizador duplo y e y2."),
    )

    return ScoreProject(
        title="Sunline Math Groove (Original)",
        bpm=round(implied_bpm(loop_samples, sample_rate, 8.0), 4),
        sample_rate=sample_rate,
        loop_samples=loop_samples,
        key_signature="F minor",
        layers=layers,
    )
