"""Avaliacao piecewise `y(x)` e geracao de equacoes estilo Desmos (zero-dependency)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from music_graph.config import (
    KICK_PITCH_DECAY_RATE,
    SNARE_PITCH_DECAY_RATE,
    VIBRATO_AMP_Y,
    VIBRATO_FREQ_HZ,
    VIBRATO_RAMP_S,
)
from music_graph.math_core.mapping import freq_to_y, midi_to_freq, midi_to_note_name, midi_to_y
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent

_NAN = float("nan")
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class CurveEvaluation:
    """Curva avaliada ao longo de `t` (`nan` representa lacunas `0/0` no Desmos)."""

    label: str
    t: list[float]
    y: list[float]
    active_event_index: list[int]  # -1 em silencios


@dataclass(frozen=True)
class EquationLine:
    """Linha de formula estilo Desmos/mathtext com destaque dinamico."""

    symbol: str
    expression: str
    active: bool
    note_summary: str = ""
    active_token: str = ""


def kick_pitch_envelope_hz(
    h: float,
    f_start: float = 175.0,
    f_end: float = 49.0,
    decay_rate: float = KICK_PITCH_DECAY_RATE,
) -> float:
    """Varredura exponencial de pitch do bumbo: `exp(-1000 * h / 90)`."""
    return f_end + (f_start - f_end) * math.exp(-decay_rate * max(0.0, h))


def snare_pitch_envelope_hz(
    c: float,
    f_start: float = 510.0,
    f_end: float = 185.0,
    decay_rate: float = SNARE_PITCH_DECAY_RATE,
) -> float:
    """Queda abrupta em 'L' da caixa: `exp(-135 * c)`."""
    return f_end + (f_start - f_end) * math.exp(-decay_rate * max(0.0, c))


def vibrato_offset_y(
    h: float,
    amp_y: float = VIBRATO_AMP_Y,
    freq_hz: float = VIBRATO_FREQ_HZ,
    ramp_s: float = VIBRATO_RAMP_S,
) -> float:
    """Vibrato observado no video: `0.16 * sin(2*pi*5.2*h) * min(1, h/0.5)`."""
    h_pos = max(0.0, h)
    ramp = min(1.0, h_pos / max(ramp_s, 1e-9))
    return amp_y * math.sin(_TWO_PI * freq_hz * h_pos) * ramp


def evaluate_event_y(layer_name: str, ev: NoteEvent, h: float) -> float:
    """Avalia `y(h)` para um unico evento em tempo local `h = t - ev.start_s`."""
    h_pos = max(0.0, h)
    base_y = float(midi_to_y(ev.midi))
    if layer_name == "KICK":
        f_end = max(36.0, float(midi_to_freq(ev.midi)))
        f_hz = kick_pitch_envelope_hz(h_pos, f_start=f_end * 3.6, f_end=f_end)
        return float(freq_to_y(f_hz))
    if layer_name == "SNARE":
        f_end = max(140.0, float(midi_to_freq(ev.midi)))
        f_hz = snare_pitch_envelope_hz(h_pos, f_start=f_end * 2.9, f_end=f_end)
        return float(freq_to_y(f_hz))
    if layer_name == "HI-HAT":
        top = base_y + (0.35 if ev.open_hat else 0.55)
        rate = 95.0 if ev.open_hat else 220.0
        return top - 1.15 * (1.0 - math.exp(-rate * h_pos))
    if layer_name == "STRINGS":
        return base_y + (vibrato_offset_y(h_pos) if ev.vibrato else 0.0)
    if layer_name == "LEAD":
        if ev.slide_from_midi is not None:
            start_y = float(midi_to_y(ev.slide_from_midi))
            glide_tau = max(1e-4, min(0.055, ev.duration_s * 0.35))
            val = base_y + (start_y - base_y) * math.exp(-h_pos / glide_tau)
        else:
            val = base_y
        if ev.vibrato:
            val += vibrato_offset_y(h_pos, amp_y=VIBRATO_AMP_Y * 0.45)
        return val
    # SYNTH (y e y2): patamares suaves com leve transiente de ataque.
    return base_y + 0.04 * math.exp(-18.0 * h_pos)


def evaluate_layer_curves(
    layer: InstrumentLayer,
    t: Sequence[float],
    apply_offset: bool = False,
) -> list[CurveEvaluation]:
    """Avalia uma camada musical sobre `t`, retornando `y` e `y2` para SYNTH."""
    t_list = [float(v) for v in t]
    n = len(t_list)
    has_v1 = layer.name == "SYNTH" and any(e.voice == 1 for e in layer.events)
    voices = (0, 1) if has_v1 else (0,)
    offset = layer.y_offset if apply_offset else 0.0
    results: list[CurveEvaluation] = []

    for voice in voices:
        y_vals = [_NAN] * n
        active_idx = [-1] * n
        ev_indices = [(i, ev) for i, ev in enumerate(layer.events) if ev.voice == voice]
        for j, tj in enumerate(t_list):
            for idx, ev in ev_indices:
                if ev.start_s <= tj < ev.end_s:
                    y_vals[j] = evaluate_event_y(layer.name, ev, tj - ev.start_s) + offset
                    active_idx[j] = idx
                    break
        label = "y2" if (layer.name == "SYNTH" and voice == 1) else "y"
        results.append(CurveEvaluation(label=label, t=t_list, y=y_vals, active_event_index=active_idx))
    return results


def active_events_at_time(layer: InstrumentLayer, t_s: float) -> list[NoteEvent]:
    """Retorna todos os eventos ativos de uma camada no instante `t_s`."""
    return [ev for ev in layer.events if ev.start_s <= t_s < ev.end_s]


def build_equation_lines(
    layer: InstrumentLayer,
    t_s: float,
    compact: bool = False,
) -> list[EquationLine]:
    """Gera linhas de equacoes no estilo Desmos com destaque do termo ativo em `t_s`."""
    active_evs = active_events_at_time(layer, t_s)
    is_active = bool(active_evs)
    note_txt = ", ".join(midi_to_note_name(ev.midi) for ev in active_evs[:2]) if active_evs else "-"

    if layer.name == "LEAD":
        m_val = int(round(active_evs[0].midi if active_evs else (layer.events[0].midi if layer.events else 60)))
        lines = [
            EquationLine(
                symbol="y",
                expression=f"P({m_val}) + 0.07 sin(2pi*5.2h) min(1, h/0.5)",
                active=is_active,
                note_summary=note_txt,
                active_token=f"P({m_val})" if is_active else "",
            )
        ]
        if not compact:
            lines.append(
                EquationLine(
                    symbol="P(m)",
                    expression="(ln(440/178.75) + (m-69) ln(2)/12) / 0.45",
                    active=False,
                )
            )
            lines.append(
                EquationLine(
                    symbol="t",
                    expression="mod(floor((x+8)*237526/16 + 0.5), 237526)",
                    active=False,
                )
            )
        return lines

    if layer.name == "KICK":
        return [
            EquationLine(
                symbol="y",
                expression="P(m(f0 + df * exp(-1000*h / 90)))",
                active=is_active,
                note_summary="hit" if is_active else "-",
                active_token="exp(-1000*h / 90)" if is_active else "",
            )
        ]

    if layer.name == "SNARE":
        return [
            EquationLine(
                symbol="y",
                expression="P(m(185 + 320 * exp(-135*c))) + noise_bp",
                active=is_active,
                note_summary="hit" if is_active else "-",
                active_token="exp(-135*c)" if is_active else "",
            )
        ]

    if layer.name == "HI-HAT":
        return [
            EquationLine(
                symbol="y",
                expression="y_top - 1.15 (1 - exp(-220*h))",
                active=is_active,
                note_summary="tick" if is_active else "-",
                active_token="exp(-220*h)" if is_active else "",
            )
        ]

    if layer.name == "STRINGS":
        m_val = int(round(active_evs[0].midi if active_evs else (layer.events[0].midi if layer.events else 53)))
        return [
            EquationLine(
                symbol="y",
                expression=f"P({m_val}) + 0.16 sin(2pi*5.2h) min(1, h/0.5)",
                active=is_active,
                note_summary=note_txt,
                active_token=f"P({m_val})" if is_active else "",
            )
        ]

    # SYNTH (y e y2)
    v0 = [e for e in active_evs if e.voice == 0]
    v1 = [e for e in active_evs if e.voice == 1]
    m0 = int(round(v0[0].midi)) if v0 else 41
    m1 = int(round(v1[0].midi)) if v1 else 56
    return [
        EquationLine(
            symbol="y",
            expression=f"P({m0}) + 0.04 * exp(-18*h)",
            active=bool(v0),
            note_summary=midi_to_note_name(m0) if v0 else "-",
            active_token=f"P({m0})" if v0 else "",
        ),
        EquationLine(
            symbol="y2",
            expression=f"P({m1}) + 0.04 * exp(-18*h)",
            active=bool(v1),
            note_summary=midi_to_note_name(m1) if v1 else "-",
            active_token=f"P({m1})" if v1 else "",
        ),
    ]


def format_desmos_piecewise_string(layer: InstrumentLayer, max_terms: int = 8) -> str:
    """Exporta representacao textual `piecewise` compativel com Desmos."""
    terms: list[str] = []
    for ev in layer.events[:max_terms]:
        t0, t1 = f"{ev.start_s:.3f}", f"{ev.end_s:.3f}"
        if layer.name == "KICK":
            expr = f"P(m({float(midi_to_freq(ev.midi)):.1f}*(1+2.6*exp(-1000*(t-{t0})/90))))"
        elif layer.name == "SNARE":
            expr = f"P(m({float(midi_to_freq(ev.midi)):.1f}*(1+1.9*exp(-135*(t-{t0})))))"
        elif layer.name == "STRINGS":
            expr = f"P({ev.midi:.0f})+0.16*sin(2*pi*5.2*(t-{t0}))*min(1,(t-{t0})/0.5)"
        else:
            expr = f"P({ev.midi:.0f})"
        terms.append(f"{t0}<=t<{t1}: {expr}")
    suffix = ", ..." if len(layer.events) > max_terms else ""
    return "y(t) = {" + ", ".join(terms) + suffix + ", 0/0}"
