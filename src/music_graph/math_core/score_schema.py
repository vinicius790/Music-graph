"""Schema tipado e validado para projetos musicais e serializacao JSON."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from music_graph.config import (
    DEFAULT_LOOP_SAMPLES,
    DEFAULT_SAMPLE_RATE,
    LAYER_ORDER,
    VALID_LAYERS,
)


@dataclass(frozen=True)
class NoteEvent:
    """Evento sonoro individual associado a uma camada musical."""

    start_s: float
    duration_s: float
    midi: float
    velocity: float = 0.8
    voice: int = 0  # Usado por SYNTH (0 = y, 1 = y2)
    vibrato: bool = False
    slide_from_midi: float | None = None
    open_hat: bool = False

    def __post_init__(self) -> None:
        if self.start_s < 0:
            raise ValueError(f"start_s negativo invalido: {self.start_s}")
        if self.duration_s <= 0:
            raise ValueError(f"duration_s deve ser positivo: {self.duration_s}")
        if not (0.0 <= self.midi <= 127.0):
            raise ValueError(f"Nota MIDI fora de [0, 127]: {self.midi}")
        if not (0.0 <= self.velocity <= 1.0):
            raise ValueError(f"Velocidade fora de [0, 1]: {self.velocity}")
        if self.voice not in (0, 1):
            raise ValueError(f"voice deve ser 0 ou 1: {self.voice}")
        if self.slide_from_midi is not None and not (0.0 <= self.slide_from_midi <= 127.0):
            raise ValueError(f"slide_from_midi fora de [0, 127]: {self.slide_from_midi}")

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


@dataclass(frozen=True)
class InstrumentLayer:
    """Camada instrumental com parametros de renderizacao e eventos ordenados."""

    name: str
    events: tuple[NoteEvent, ...]
    gain: float = 1.0
    pan: float = 0.0  # -1.0 (L) a +1.0 (R)
    y_offset: float = 0.0  # Deslocamento visual no grafico combinado
    description: str = ""

    def __post_init__(self) -> None:
        upper = self.name.upper()
        if upper not in VALID_LAYERS:
            raise ValueError(f"Camada invalida '{self.name}'. Esperado uma de: {LAYER_ORDER}")
        object.__setattr__(self, "name", upper)
        if self.gain < 0:
            raise ValueError(f"gain nao pode ser negativo: {self.gain}")
        if not (-1.0 <= self.pan <= 1.0):
            raise ValueError(f"pan fora de [-1, 1]: {self.pan}")
        sorted_events = tuple(sorted(self.events, key=lambda e: (e.start_s, e.voice, e.midi)))
        object.__setattr__(self, "events", sorted_events)


@dataclass(frozen=True)
class ScoreProject:
    """Definicao completa de um arranjo matematico-musical."""

    title: str
    bpm: float
    sample_rate: int = DEFAULT_SAMPLE_RATE
    loop_samples: int = DEFAULT_LOOP_SAMPLES
    key_signature: str = "F minor"
    layers: tuple[InstrumentLayer, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.bpm <= 0:
            raise ValueError("bpm deve ser positivo.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate deve ser positivo.")
        if self.loop_samples <= 0:
            raise ValueError("loop_samples deve ser positivo.")
        seen: set[str] = set()
        for layer in self.layers:
            if layer.name in seen:
                raise ValueError(f"Camada duplicada no projeto: {layer.name}")
            seen.add(layer.name)

    @property
    def duration_s(self) -> float:
        return self.loop_samples / self.sample_rate

    def get_layer(self, name: str) -> InstrumentLayer:
        target = name.upper()
        for layer in self.layers:
            if layer.name == target:
                return layer
        raise KeyError(f"Camada '{target}' nao encontrada no projeto '{self.title}'.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoreProject":
        layers: list[InstrumentLayer] = []
        for raw_layer in data.get("layers", []):
            events = tuple(NoteEvent(**ev) for ev in raw_layer.get("events", []))
            layers.append(
                InstrumentLayer(
                    name=raw_layer["name"],
                    events=events,
                    gain=float(raw_layer.get("gain", 1.0)),
                    pan=float(raw_layer.get("pan", 0.0)),
                    y_offset=float(raw_layer.get("y_offset", 0.0)),
                    description=str(raw_layer.get("description", "")),
                )
            )
        return cls(
            title=str(data["title"]),
            bpm=float(data["bpm"]),
            sample_rate=int(data.get("sample_rate", DEFAULT_SAMPLE_RATE)),
            loop_samples=int(data.get("loop_samples", DEFAULT_LOOP_SAMPLES)),
            key_signature=str(data.get("key_signature", "C major")),
            layers=tuple(layers),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ScoreProject":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Arquivo de partitura nao encontrado: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)
