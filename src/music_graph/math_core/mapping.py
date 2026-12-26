"""Mapeamentos matematicos exatos entre eixo x, tempo, amostra, MIDI, y e Hz.

Pure-Python (stdlib `math`), com suporte transparente a listas, tuplas e arrays NumPy.

Formulas demonstradas no video de referencia:
    n(x) = mod(floor((x + 8) * N_loop / 16 + 0.5), N_loop)
    P(m) = (ln(440 / 178.75) + (m - 69) * ln(2) / 12) / 0.45

Propriedades deduzidas:
    P(m) = ln(f(m) / 178.75) / 0.45
    f(y) = 178.75 * exp(0.45 * y)
    m(y) = 69 + (12 / ln(2)) * (0.45 * y - ln(440 / 178.75))
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence, overload

from music_graph.config import (
    DEFAULT_LOOP_SAMPLES,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_X_MAX,
    DEFAULT_X_MIN,
    FREQ_A4,
    MIDI_A4,
    REF_FREQ_HZ,
    Y_SCALE,
)

_NOTE_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)
_LN_440_OVER_REF: float = math.log(FREQ_A4 / REF_FREQ_HZ)
_LN_2: float = math.log(2.0)

Number = int | float


def _is_scalar(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _try_numpy():
    try:
        import numpy as np  # type: ignore[import-not-found]
        return np
    except ImportError:
        return None


def _apply_num(value: Number | Sequence[float] | Iterable[float], fn: Callable[[float], float]):
    if _is_scalar(value):
        return fn(float(value))  # type: ignore[arg-type]
    np = _try_numpy()
    if np is not None and isinstance(value, np.ndarray):
        return np.vectorize(fn, otypes=[float])(value)
    return [fn(float(v)) for v in value]  # type: ignore[union-attr]


def x_to_sample(
    x: Number | Sequence[float],
    loop_samples: int = DEFAULT_LOOP_SAMPLES,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
) -> int | list[int]:
    """Mapeia coordenada horizontal `x` para indice de amostra modular do loop."""
    if loop_samples <= 0:
        raise ValueError("loop_samples deve ser positivo.")
    if x_max <= x_min:
        raise ValueError("x_max deve ser maior que x_min.")
    width = x_max - x_min

    def _one(val: float) -> int:
        return int(math.floor((val - x_min) * loop_samples / width + 0.5)) % loop_samples

    if _is_scalar(x):
        return _one(float(x))  # type: ignore[arg-type]
    return [_one(float(v)) for v in x]  # type: ignore[union-attr]


def sample_to_x(
    sample: Number | Sequence[float],
    loop_samples: int = DEFAULT_LOOP_SAMPLES,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
) -> float | list[float]:
    """Converte indice de amostra (modularizado) para coordenada `x`."""
    if loop_samples <= 0:
        raise ValueError("loop_samples deve ser positivo.")
    if x_max <= x_min:
        raise ValueError("x_max deve ser maior que x_min.")
    width = x_max - x_min
    return _apply_num(sample, lambda s: x_min + ((s % loop_samples) / loop_samples) * width)


def x_to_time(
    x: Number | Sequence[float],
    loop_samples: int = DEFAULT_LOOP_SAMPLES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
) -> float | list[float]:
    """Converte coordenada `x` para tempo em segundos dentro do loop."""
    if sample_rate <= 0:
        raise ValueError("sample_rate deve ser positivo.")
    if x_max <= x_min:
        raise ValueError("x_max deve ser maior que x_min.")
    duration = loop_samples / sample_rate
    width = x_max - x_min
    return _apply_num(x, lambda v: ((v - x_min) / width) * duration)


def time_to_x(
    t: Number | Sequence[float],
    duration_s: float,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
    wrap: bool = False,
) -> float | list[float]:
    """Converte tempo em segundos para coordenada `x` no plano cartesiano."""
    if duration_s <= 0:
        raise ValueError("duration_s deve ser positivo.")
    if x_max <= x_min:
        raise ValueError("x_max deve ser maior que x_min.")
    width = x_max - x_min

    def _one(v: float) -> float:
        t_eff = (v % duration_s) if wrap else v
        return x_min + (t_eff / duration_s) * width

    return _apply_num(t, _one)


def midi_to_freq(midi: Number | Sequence[float], a4_hz: float = FREQ_A4) -> float | list[float]:
    """Converte nota MIDI (pode ser fracionaria) para frequencia em Hz."""
    if a4_hz <= 0:
        raise ValueError("a4_hz deve ser positivo.")
    return _apply_num(midi, lambda m: a4_hz * (2.0 ** ((m - MIDI_A4) / 12.0)))


def freq_to_midi(freq_hz: Number | Sequence[float], a4_hz: float = FREQ_A4) -> float | list[float]:
    """Converte frequencia estritamente positiva em Hz para nota MIDI continua."""
    if a4_hz <= 0:
        raise ValueError("a4_hz deve ser positivo.")

    def _one(f: float) -> float:
        if f <= 0.0:
            raise ValueError(f"freq_hz deve ser estritamente positivo: {f}")
        return MIDI_A4 + 12.0 * math.log2(f / a4_hz)

    return _apply_num(freq_hz, _one)


def midi_to_y(
    midi: Number | Sequence[float],
    ref_freq_hz: float = REF_FREQ_HZ,
    y_scale: float = Y_SCALE,
    a4_hz: float = FREQ_A4,
) -> float | list[float]:
    """Projecao vertical `P(m)` exata do video de referencia."""
    if ref_freq_hz <= 0 or a4_hz <= 0 or y_scale <= 0:
        raise ValueError("ref_freq_hz, a4_hz e y_scale devem ser positivos.")
    base_ln = _LN_440_OVER_REF if (ref_freq_hz == REF_FREQ_HZ and a4_hz == FREQ_A4) else math.log(a4_hz / ref_freq_hz)
    return _apply_num(midi, lambda m: (base_ln + (m - MIDI_A4) * (_LN_2 / 12.0)) / y_scale)


def y_to_midi(
    y: Number | Sequence[float],
    ref_freq_hz: float = REF_FREQ_HZ,
    y_scale: float = Y_SCALE,
    a4_hz: float = FREQ_A4,
) -> float | list[float]:
    """Inversa analitica `P^{-1}(y)`: retorna a nota MIDI correspondente a `y`."""
    if ref_freq_hz <= 0 or a4_hz <= 0 or y_scale <= 0:
        raise ValueError("ref_freq_hz, a4_hz e y_scale devem ser positivos.")
    base_ln = math.log(a4_hz / ref_freq_hz)
    return _apply_num(y, lambda v: MIDI_A4 + (12.0 / _LN_2) * (y_scale * v - base_ln))


def freq_to_y(
    freq_hz: Number | Sequence[float],
    ref_freq_hz: float = REF_FREQ_HZ,
    y_scale: float = Y_SCALE,
) -> float | list[float]:
    """Mapeia diretamente frequencia (Hz) para `y = ln(f / f_ref) / y_scale`."""
    if ref_freq_hz <= 0 or y_scale <= 0:
        raise ValueError("ref_freq_hz e y_scale devem ser positivos.")

    def _one(f: float) -> float:
        if f <= 0.0:
            raise ValueError(f"freq_hz deve ser estritamente positivo: {f}")
        return math.log(f / ref_freq_hz) / y_scale

    return _apply_num(freq_hz, _one)


def y_to_freq(
    y: Number | Sequence[float],
    ref_freq_hz: float = REF_FREQ_HZ,
    y_scale: float = Y_SCALE,
) -> float | list[float]:
    """Inversa direta `f(y) = f_ref * exp(y_scale * y)`."""
    if ref_freq_hz <= 0 or y_scale <= 0:
        raise ValueError("ref_freq_hz e y_scale devem ser positivos.")
    return _apply_num(y, lambda v: ref_freq_hz * math.exp(y_scale * v))


def implied_bpm(
    loop_samples: int = DEFAULT_LOOP_SAMPLES,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    beats_per_loop: float = 8.0,
) -> float:
    """BPM implicito de um loop de `loop_samples` amostras a `sample_rate` Hz."""
    if loop_samples <= 0 or sample_rate <= 0 or beats_per_loop <= 0:
        raise ValueError("Todos os parametros devem ser positivos.")
    return float(beats_per_loop * 60.0 / (loop_samples / sample_rate))


def midi_to_note_name(midi: float) -> str:
    """Converte numero MIDI para notacao cientifica (ex.: 69 -> 'A4')."""
    rounded = int(round(midi))
    return f"{_NOTE_NAMES[rounded % 12]}{(rounded // 12) - 1}"


def note_name_to_midi(name: str) -> int:
    """Converte notacao cientifica (ex.: 'F4', 'C#3', 'Bb2') para numero MIDI."""
    s = name.strip()
    if len(s) < 2:
        raise ValueError(f"Nome de nota invalido: {name!r}")
    letter = s[0].upper()
    rest = s[1:]
    acc = 0
    if rest and rest[0] in ("#", "b"):
        acc = 1 if rest[0] == "#" else -1
        rest = rest[1:]
    semis = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    if letter not in semis:
        raise ValueError(f"Nota invalida: {name!r}")
    octave = int(rest)
    midi = (octave + 1) * 12 + semis[letter] + acc
    if not (0 <= midi <= 127):
        raise ValueError(f"Nota fora do intervalo MIDI [0, 127]: {name!r} -> {midi}")
    return midi
