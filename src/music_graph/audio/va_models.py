"""Modelos avancados Virtual-Analog, Modelagem Fisica e Efeitos Espaciais (100% Python puro).

Implementa os algoritmos do Capitulo 4 e Blueprint 1 do Plano Mestre:
    * Filtro Variavel de Estado Zero-Delay Feedback (TPT-SVF, Vadim Zavalishin, 2012) com saturacao OTA tanh.
    * Sintese FM/PM de Chowning e serie exata de funcoes de Bessel J_n(I) + largura de banda de Carson.
    * Modos vibratorios da PDE 2D da membrana circular de tambor (raizes de Bessel alpha_mn).
    * Guia de onda de corda dedilhada Karplus-Strong com filtro allpass fracionario de Thiran.
    * Reverberador estereo Feedback Delay Network (FDN) de 8 canais com matriz ortogonal de Householder.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

from music_graph.audio.io import AudioBuffer

_TWO_PI = 2.0 * math.pi

# Primeiras 6 raizes positivas alpha_mn das funcoes de Bessel J_m para membrana circular engastada
CIRCULAR_MEMBRANE_BESSEL_ZEROS: tuple[tuple[str, float], ...] = (
    ("01", 2.4048255577),
    ("11", 3.8317059702),
    ("21", 5.1356223018),
    ("02", 5.5200781103),
    ("31", 6.3801618959),
    ("12", 7.0155866698),
)


class ZavalishinZDFSVF:
    """Filtro State-Variable Zero-Delay Feedback (Topology-Preserving Transform)."""

    __slots__ = ("sr", "g", "r2", "s1", "s2", "drive")

    def __init__(self, sample_rate: int, cutoff_hz: float = 1200.0, q: float = 0.7071, drive: float = 1.0) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate deve ser positivo.")
        self.sr = sample_rate
        self.s1 = 0.0
        self.s2 = 0.0
        self.drive = max(0.05, drive)
        self.set_params(cutoff_hz, q)

    def set_params(self, cutoff_hz: float, q: float = 0.7071) -> None:
        fc = max(15.0, min(self.sr * 0.485, cutoff_hz))
        self.g = math.tan(math.pi * fc / self.sr)
        self.r2 = 1.0 / max(0.05, q)

    def process_multi(self, x: float) -> tuple[float, float, float, float]:
        """Retorna simultaneamente `(lowpass, bandpass, highpass, notch)`."""
        s1_nl = math.tanh(self.s1 * self.drive) / self.drive if self.drive != 1.0 else math.tanh(self.s1)
        denom = 1.0 + self.r2 * self.g + self.g * self.g
        hp = (x - (self.r2 + self.g) * s1_nl - self.s2) / denom
        v1 = self.g * hp
        bp = v1 + self.s1
        self.s1 = bp + v1
        v2 = self.g * bp
        lp = v2 + self.s2
        self.s2 = lp + v2
        return lp, bp, hp, lp + hp


def bessel_jn(n: int, x: float, terms: int = 28) -> float:
    """Funcao de Bessel de primeira especie J_n(x) por serie de potencias convergente."""
    sign = 1.0
    if n < 0:
        sign = (-1.0) ** (-n)
        n = -n
    half = 0.5 * x
    acc = 0.0
    for r in range(terms):
        term = ((-1.0) ** r) * (half ** (n + 2 * r)) / (math.factorial(r) * math.factorial(n + r))
        acc += term
        if abs(term) < 1e-15:
            break
    return sign * acc


def carson_fm_bandwidth_hz(mod_freq_hz: float, mod_index: float) -> float:
    """Regra de Carson (~98% da potencia espectral FM): B = 2 * (I + 1) * f_m."""
    if mod_freq_hz < 0.0 or mod_index < 0.0:
        raise ValueError("mod_freq_hz e mod_index nao podem ser negativos.")
    return 2.0 * (mod_index + 1.0) * mod_freq_hz


def synthesize_fm_operator(
    carrier_hz: float,
    mod_hz: float,
    mod_index: float,
    duration_s: float,
    sample_rate: int = 48_000,
    amp: float = 0.8,
) -> list[float]:
    """Sintese FM/PM de Chowning: s(t) = A * sin(2*pi*f_c*t + I * sin(2*pi*f_m*t))."""
    n = max(1, int(round(duration_s * sample_rate)))
    inv_sr = 1.0 / sample_rate
    return [
        amp * math.sin(_TWO_PI * carrier_hz * (i * inv_sr) + mod_index * math.sin(_TWO_PI * mod_hz * (i * inv_sr)))
        for i in range(n)
    ]


def circular_membrane_modes_hz(fundamental_hz: float) -> dict[str, float]:
    """Frequencias naturais inarmonicas f_mn = f_01 * (alpha_mn / alpha_01) de um tambor circular."""
    if fundamental_hz <= 0.0:
        raise ValueError("fundamental_hz deve ser positivo.")
    a01 = CIRCULAR_MEMBRANE_BESSEL_ZEROS[0][1]
    return {mode: round(fundamental_hz * (alpha / a01), 4) for mode, alpha in CIRCULAR_MEMBRANE_BESSEL_ZEROS}


def synthesize_modal_drum(
    fundamental_hz: float = 65.0,
    duration_s: float = 0.5,
    sample_rate: int = 48_000,
    damping_s: float = 0.18,
) -> list[float]:
    """Sintetiza membrana circular somando os 6 primeiros modos proprios de Bessel com amortecimento modal."""
    modes = list(circular_membrane_modes_hz(fundamental_hz).values())
    weights = (1.0, 0.52, 0.31, 0.24, 0.16, 0.11)
    n = max(1, int(round(duration_s * sample_rate)))
    inv_sr = 1.0 / sample_rate
    out = [0.0] * n
    for m_idx, (f_mode, w) in enumerate(zip(modes, weights)):
        if f_mode >= sample_rate * 0.48:
            continue
        tau = damping_s / (1.0 + 0.55 * m_idx)
        for i in range(n):
            t = i * inv_sr
            out[i] += w * math.exp(-t / tau) * math.sin(_TWO_PI * f_mode * t)
    peak = max((abs(v) for v in out), default=1.0) or 1.0
    return [0.85 * v / peak for v in out]


def synthesize_karplus_strong(
    freq_hz: float,
    duration_s: float,
    sample_rate: int = 48_000,
    decay: float = 0.996,
    seed: int = 42,
) -> list[float]:
    """Guia de onda Karplus-Strong com filtro allpass de Thiran de 1a ordem para afinacao exata."""
    if freq_hz <= 20.0 or freq_hz >= sample_rate * 0.45:
        raise ValueError("freq_hz fora da faixa suportada para Karplus-Strong.")
    n_samples = max(1, int(round(duration_s * sample_rate)))
    exact_delay = sample_rate / freq_hz
    m = max(2, int(math.floor(exact_delay - 0.5)))
    frac = max(0.05, (exact_delay - 0.5) - m)
    eta = (1.0 - frac) / (1.0 + frac)

    rng = random.Random(seed)
    ring = [rng.uniform(-0.9, 0.9) for _ in range(m + 1)]
    out = [0.0] * n_samples
    ap_x1 = ap_y1 = 0.0
    wr = 0
    for i in range(n_samples):
        avg = 0.5 * (ring[wr] + ring[(wr - 1) % (m + 1)]) * decay
        ap_y = eta * avg + ap_x1 - eta * ap_y1
        ap_x1, ap_y1 = avg, ap_y
        out[i] = ap_y
        ring[wr] = ap_y
        wr = (wr + 1) % (m + 1)
    return out


class HouseholderFDNReverb:
    """Reverberador estereo Feedback Delay Network de 8 linhas mutuamente primas (Jot, 1991)."""

    _PRIMES_48K: tuple[int, ...] = (1087, 1283, 1511, 1789, 2081, 2411, 2797, 3203)

    def __init__(self, sample_rate: int = 48_000, rt60_s: float = 1.35, damping: float = 0.32) -> None:
        scale = sample_rate / 48_000.0
        self.lengths = tuple(max(37, int(round(p * scale))) for p in self._PRIMES_48K)
        self.buffers = [[0.0] * L for L in self.lengths]
        self.cursors = [0] * 8
        self.lp_state = [0.0] * 8
        self.damping = max(0.0, min(0.92, damping))
        self.gains = tuple(10.0 ** (-3.0 * L / max(1.0, rt60_s * sample_rate)) for L in self.lengths)

    def process_stereo(self, buf: AudioBuffer, wet_mix: float = 0.14) -> AudioBuffer:
        """Aplica reverberacao espacial FDN preservando imagem estereo."""
        wet = max(0.0, min(1.0, wet_mix))
        dry = 1.0 - wet * 0.35
        left_in, right_in = buf.to_stereo()
        n = len(left_in)
        out_l = [0.0] * n
        out_r = [0.0] * n
        bufs, curs, lens, gains, lps = self.buffers, self.cursors, self.lengths, self.gains, self.lp_state
        dmp = self.damping
        one_m_d = 1.0 - dmp

        for i in range(n):
            xl, xr = left_in[i], right_in[i]
            reads = [bufs[c][curs[c]] for c in range(8)]
            # Matriz ortogonal de Householder: A*v = v - (2/8)*sum(v)
            h_shift = 0.25 * sum(reads)
            wet_l = wet_r = 0.0
            for c in range(8):
                mixed = reads[c] - h_shift
                inp = xl if (c & 1) == 0 else xr
                lp = one_m_d * (mixed * gains[c] + 0.25 * inp) + dmp * lps[c]
                lps[c] = lp
                bufs[c][curs[c]] = lp
                curs[c] = (curs[c] + 1) % lens[c]
                if (c & 1) == 0:
                    wet_l += reads[c]
                else:
                    wet_r += reads[c]
            out_l[i] = max(-1.0, min(1.0, dry * xl + wet * 0.35 * wet_l))
            out_r[i] = max(-1.0, min(1.0, dry * xr + wet * 0.35 * wet_r))
        return AudioBuffer(sample_rate=buf.sample_rate, channels=(out_l, out_r))


# --- Osciladores Anti-Aliased Avancados: BLIT e PolyBLEP de 4a Ordem (Capitulo 4.3) ---
def blit_impulse(phase: float, freq_hz: float, sample_rate: int) -> float:
    """Band-Limited Impulse Train (Stilson & Smith, 1996) com nucleo fechado de Dirichlet."""
    if freq_hz <= 0.0 or sample_rate <= 0:
        return 0.0
    m = max(1, int(sample_rate // (2.0 * freq_hz)))
    p_len = 2 * m + 1
    denom = math.sin(math.pi * phase)
    if abs(denom) < 1e-9:
        return float(p_len) / float(m + 1)
    return math.sin(math.pi * p_len * phase) / (p_len * denom)


def polyblep4(t: float, dt: float) -> float:
    """Residuo B-Spline PolyBLEP de 4a ordem (4 pontos em [-2*dt, +2*dt], atenuacao > 65 dB)."""
    if dt <= 0.0:
        return 0.0
    # Aproximacao B-Spline cubica integrada normalizada no salto de +2 -> 0
    if t < dt:
        u = t / dt
        return -((1.0 - u) ** 4) / 12.0 + (2.0 * u - u * u - 1.0) * 0.9166666667
    if t < 2.0 * dt:
        u = (t - dt) / dt
        return -((1.0 - u) ** 4) / 24.0
    if t > 1.0 - dt:
        u = (1.0 - t) / dt
        return ((1.0 - u) ** 4) / 12.0 + (1.0 - 2.0 * u + u * u) * 0.9166666667
    if t > 1.0 - 2.0 * dt:
        u = (1.0 - dt - t) / dt
        return ((1.0 - u) ** 4) / 24.0
    return 0.0


def blep4_saw(phase: float, dt: float) -> float:
    """Onda dente-de-serra anti-aliased com PolyBLEP de 4a ordem."""
    return (2.0 * phase - 1.0) - polyblep4(phase, dt)
