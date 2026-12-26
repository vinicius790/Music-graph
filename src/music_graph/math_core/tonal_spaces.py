"""Espacos tonais algebricos e geometricos: DFT em Z_12 (Lewin/Quinn), Tonnetz 6-D (Harte) e Spiral Array 3-D (Chew)."""

from __future__ import annotations

import cmath
import math
from dataclasses import asdict, dataclass
from typing import Sequence

from music_graph.math_core.theory import PITCH_CLASSES

# Mapa classe cromatica (C=0..B=11) -> posicao na linha das quintas centrada em C=0 (F=-1, C=0, G=1, D=2, ...)
_PC_TO_FIFTHS_INDEX: tuple[int, ...] = (0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5)


@dataclass(frozen=True)
class PitchClassDFTResult:
    """Coeficientes de Fourier k=1..6 sobre Z_12 (invariantes em magnitude por transposicao)."""

    magnitudes: dict[str, float]  # f1..f6 normalizados por f0
    phases_rad: dict[str, float]
    qualities: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def pitch_class_dft(chroma: Sequence[float]) -> PitchClassDFTResult:
    """Calcula a DFT de 12 pontos de um perfil de classes de altura (Quinn, 2006; Amiot, 2016)."""
    if len(chroma) != 12:
        raise ValueError("chroma deve conter exatamente 12 valores.")
    total = sum(max(0.0, float(v)) for v in chroma)
    norm = [max(0.0, float(v)) / total for v in chroma] if total > 1e-15 else [0.0] * 12

    mags: dict[str, float] = {}
    phases: dict[str, float] = {}
    for k in range(1, 7):
        acc = 0j
        for x in range(12):
            acc += norm[x] * cmath.exp(-1j * (2.0 * math.pi * k * x / 12.0))
        mags[f"f{k}"] = round(abs(acc), 5)
        phases[f"f{k}"] = round(cmath.phase(acc), 5)

    qualities = {
        "chromaticity_f1": mags["f1"],
        "dyadicity_f2": mags["f2"],
        "augmented_triadicity_f3": mags["f3"],
        "octatonicity_dim_f4": mags["f4"],
        "diatonicity_fifths_f5": mags["f5"],
        "whole_tone_f6": mags["f6"],
    }
    return PitchClassDFTResult(magnitudes=mags, phases_rad=phases, qualities=qualities)


def tonnetz_centroid_6d(chroma: Sequence[float], r1: float = 1.0, r2: float = 1.0, r3: float = 0.5) -> tuple[float, ...]:
    """Projeca um cromagrama de 12 classes no centroide tonal 6-D de Harte, Sandler & Gasser (2006)."""
    if len(chroma) != 12:
        raise ValueError("chroma deve conter exatamente 12 valores.")
    s = sum(max(0.0, float(v)) for v in chroma)
    if s <= 1e-15:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    w = [max(0.0, float(v)) / s for v in chroma]
    z0 = sum(w[x] * r1 * math.sin(7.0 * math.pi * x / 6.0) for x in range(12))
    z1 = sum(w[x] * r1 * math.cos(7.0 * math.pi * x / 6.0) for x in range(12))
    z2 = sum(w[x] * r2 * math.sin(3.0 * math.pi * x / 2.0) for x in range(12))
    z3 = sum(w[x] * r2 * math.cos(3.0 * math.pi * x / 2.0) for x in range(12))
    z4 = sum(w[x] * r3 * math.sin(2.0 * math.pi * x / 3.0) for x in range(12))
    z5 = sum(w[x] * r3 * math.cos(2.0 * math.pi * x / 3.0) for x in range(12))
    return tuple(round(v, 5) for v in (z0, z1, z2, z3, z4, z5))


def harmonic_change_detection_function(chroma_frames: Sequence[Sequence[float]]) -> list[float]:
    """Funcao de mudanca harmonica HCDF: distancia euclidiana entre centroides Tonnetz consecutivos."""
    if len(chroma_frames) < 2:
        return [0.0] * len(chroma_frames)
    centroids = [tonnetz_centroid_6d(fr) for fr in chroma_frames]
    out = [0.0]
    for a, b in zip(centroids, centroids[1:]):
        dist = math.sqrt(sum((b[i] - a[i]) ** 2 for i in range(6)))
        out.append(round(dist, 5))
    return out


def apply_neo_riemannian_plr(root_pc: int, mode: str, operations: str) -> tuple[int, str, str]:
    """Aplica sequencia de involucoes Neo-Riemannianas P, L, R sobre uma triade maior/menor.

    Retorna `(novo_root_pc, novo_mode, nome_formatado)`.
    """
    r = root_pc % 12
    m = mode.strip().lower()
    if m not in ("major", "minor"):
        raise ValueError("mode deve ser 'major' ou 'minor'.")

    for op in operations.upper():
        if op == "P":
            # Parallel: preserva fundamental, inverte modo (C major <-> C minor)
            m = "minor" if m == "major" else "major"
        elif op == "L":
            # Leittonwechsel: C major <-> E minor (+4 / -4); F minor <-> Db major (-4 / +4)
            if m == "major":
                r = (r + 4) % 12
                m = "minor"
            else:
                r = (r - 4) % 12
                m = "major"
        elif op == "R":
            # Relative: C major <-> A minor (-3 / +3); F minor <-> Ab major (+3 / -3)
            if m == "major":
                r = (r - 3) % 12
                m = "minor"
            else:
                r = (r + 3) % 12
                m = "major"
        else:
            raise ValueError(f"Operacao Neo-Riemanniana desconhecida: {op!r} (use P, L, R).")
    return r, m, f"{PITCH_CLASSES[r]} {m}"


def spiral_array_pitch_3d(fifths_k: int, radius: float = 1.0) -> tuple[float, float, float]:
    """Posicao helicoidal 3-D de Elaine Chew (2000) com calibracao R^2 / h^2 = 15 / 2."""
    h = radius * math.sqrt(2.0 / 15.0)
    ang = fifths_k * (math.pi * 0.5)
    return (radius * math.sin(ang), radius * math.cos(ang), fifths_k * h)


def spiral_array_center_of_effect(chroma: Sequence[float], radius: float = 1.0) -> tuple[float, float, float]:
    """Calcula o Centro de Efeito (C.E.) 3-D no Spiral Array para um vetor de 12 classes de altura."""
    if len(chroma) != 12:
        raise ValueError("chroma deve conter exatamente 12 valores.")
    tot = sum(max(0.0, float(v)) for v in chroma)
    if tot <= 1e-15:
        return (0.0, 0.0, 0.0)
    cx = cy = cz = 0.0
    for pc in range(12):
        w = max(0.0, float(chroma[pc])) / tot
        px, py, pz = spiral_array_pitch_3d(_PC_TO_FIFTHS_INDEX[pc], radius=radius)
        cx += w * px
        cy += w * py
        cz += w * pz
    return (round(cx, 5), round(cy, 5), round(cz, 5))
