"""Analise musical simbolica (pure-Python) sobre `ScoreProject`.

Inclui histograma de classes de altura ponderado por duracao x velocidade,
estimativa de tonalidade Krumhansl-Schmuckler, extensao (ambitus), densidade
de eventos e intervalos melodicos da camada LEAD.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from music_graph.math_core.mapping import midi_to_note_name
from music_graph.math_core.score_schema import ScoreProject

PITCH_CLASSES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KS_MAJOR: tuple[float, ...] = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KS_MINOR: tuple[float, ...] = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
TONAL_LAYERS: frozenset[str] = frozenset({"LEAD", "STRINGS", "SYNTH"})
_INTERVAL_NAMES = ("P1", "m2", "M2", "m3", "M3", "P4", "TT", "P5", "m6", "M6", "m7", "M7")


def pearson(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    den = math.sqrt(sum((v - ma) ** 2 for v in a) * sum((v - mb) ** 2 for v in b))
    return num / den if den > 1e-15 else 0.0


def rank_keys(chroma: list[float] | tuple[float, ...]) -> list[dict[str, Any]]:
    """Correlaciona um vetor de 12 classes com os 24 perfis KS (ordem decrescente)."""
    if len(chroma) != 12:
        raise ValueError("chroma deve ter 12 elementos.")
    out: list[dict[str, Any]] = []
    for root in range(12):
        for mode, prof in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            rotated = [prof[(i - root) % 12] for i in range(12)]
            out.append({"key": f"{PITCH_CLASSES[root]} {mode}", "r": round(pearson(chroma, rotated), 4)})
    out.sort(key=lambda d: d["r"], reverse=True)
    return out


@dataclass(frozen=True)
class SymbolicAnalysis:
    pitch_class_weights: dict[str, float]
    key: str
    key_correlation: float
    key_candidates: list[dict[str, Any]]
    ambitus: dict[str, Any]
    events_per_layer: dict[str, int]
    event_density_per_s: float
    lead_intervals: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_score(score: ScoreProject, bass_weight: float = 1.5) -> SymbolicAnalysis:
    """Analise simbolica completa (exata, independente de audio)."""
    hist = [0.0] * 12
    lo, hi = 128.0, -1.0
    for layer in score.layers:
        if layer.name not in TONAL_LAYERS:
            continue
        for ev in layer.events:
            w = ev.duration_s * ev.velocity * (bass_weight if ev.midi < 48 else 1.0)
            hist[int(round(ev.midi)) % 12] += w
            lo, hi = min(lo, ev.midi), max(hi, ev.midi)
    total = sum(hist) or 1.0
    norm = [h / total for h in hist]
    ranked = rank_keys(norm) if sum(hist) > 0 else [{"key": "Unknown", "r": 0.0}]

    intervals: dict[str, int] = {}
    try:
        lead = sorted(score.get_layer("LEAD").events, key=lambda e: e.start_s)
        for a, b in zip(lead, lead[1:]):
            semis = int(round(b.midi - a.midi))
            name = ("+" if semis > 0 else "-" if semis < 0 else "") + _INTERVAL_NAMES[abs(semis) % 12]
            intervals[name] = intervals.get(name, 0) + 1
    except KeyError:
        pass

    n_events = {layer.name: len(layer.events) for layer in score.layers}
    return SymbolicAnalysis(
        pitch_class_weights={PITCH_CLASSES[i]: round(norm[i], 4) for i in range(12)},
        key=str(ranked[0]["key"]),
        key_correlation=float(ranked[0]["r"]),
        key_candidates=ranked[:5],
        ambitus={
            "low": midi_to_note_name(lo) if hi >= 0 else "-",
            "high": midi_to_note_name(hi) if hi >= 0 else "-",
            "semitones": int(round(hi - lo)) if hi >= 0 else 0,
        },
        events_per_layer=n_events,
        event_density_per_s=round(sum(n_events.values()) / score.duration_s, 3),
        lead_intervals=dict(sorted(intervals.items())),
    )
