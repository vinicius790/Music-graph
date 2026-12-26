"""Sistemas de afinacao (Just Intonation, N-EDO, cents) e escalas psicoacusticas (Mel, Bark, ERB, ISO 226:2023).

100% Python puro (stdlib `math`), suportando escalares e sequencias.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

Number = int | float

# Comas classicas em cents: 1200 * log2(razao)
PYTHAGOREAN_COMMA_CENTS: float = 1200.0 * math.log2((1.5 ** 12) / (2.0 ** 7))  # ~23.460010 cents
SYNTONIC_COMMA_CENTS: float = 1200.0 * math.log2(81.0 / 80.0)                   # ~21.506290 cents

# Reticulado Just Intonation simetrico 5-limit (12 graus cromaticos relativos a tonica)
JUST_5_LIMIT_RATIOS: tuple[tuple[int, int], ...] = (
    (1, 1),    # P1  (0.00 c)
    (16, 15),  # m2  (111.73 c)
    (9, 8),    # M2  (203.91 c)
    (6, 5),    # m3  (315.64 c)
    (5, 4),    # M3  (386.31 c)
    (4, 3),    # P4  (498.04 c)
    (45, 32),  # d5  (590.22 c)
    (3, 2),    # P5  (701.96 c)
    (8, 5),    # m6  (813.69 c)
    (5, 3),    # M6  (884.36 c)
    (9, 5),    # m7  (1017.60 c)
    (15, 8),   # M7  (1088.27 c)
)

# Tabela oficial ISO 226:2023 (29 bandas de 1/3 de oitava: 20 Hz .. 12500 Hz)
# Tuplas: (freq_hz, alpha_f, L_U_db, T_f_db)
_ISO226_TABLE: tuple[tuple[float, float, float, float], ...] = (
    (20.0, 0.635, -31.5, 78.1),
    (25.0, 0.602, -27.2, 68.7),
    (31.5, 0.569, -23.1, 59.5),
    (40.0, 0.537, -19.3, 51.1),
    (50.0, 0.509, -16.1, 44.0),
    (63.0, 0.482, -13.1, 37.5),
    (80.0, 0.456, -10.4, 31.5),
    (100.0, 0.433, -8.2, 26.5),
    (125.0, 0.412, -6.3, 22.1),
    (160.0, 0.391, -4.6, 17.9),
    (200.0, 0.373, -3.2, 14.4),
    (250.0, 0.357, -2.1, 11.4),
    (315.0, 0.343, -1.2, 8.6),
    (400.0, 0.330, -0.5, 6.2),
    (500.0, 0.320, 0.0, 4.4),
    (630.0, 0.311, 0.4, 3.0),
    (800.0, 0.303, 0.5, 2.2),
    (1000.0, 0.300, 0.0, 2.4),
    (1250.0, 0.295, -2.7, 3.5),
    (1600.0, 0.292, -4.2, 1.7),
    (2000.0, 0.290, -1.2, -1.3),
    (2500.0, 0.290, 1.4, -4.2),
    (3150.0, 0.289, 2.3, -6.0),
    (4000.0, 0.289, 1.0, -5.4),
    (5000.0, 0.289, -2.3, -1.5),
    (6300.0, 0.293, -7.2, 6.0),
    (8000.0, 0.303, -11.2, 12.6),
    (10000.0, 0.323, -10.9, 13.9),
    (12500.0, 0.354, -3.5, 12.3),
)


def _apply(val: Number | Sequence[float], fn: Callable[[float], float]) -> float | list[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return fn(float(val))
    return [fn(float(v)) for v in val]  # type: ignore[union-attr]


def cents_between(f1_hz: float, f2_hz: float) -> float:
    """Diferenca logaritmica em cents entre duas frequencias positivas."""
    if f1_hz <= 0.0 or f2_hz <= 0.0:
        raise ValueError("As frequencias devem ser estritamente positivas.")
    return 1200.0 * math.log2(f2_hz / f1_hz)


def shift_by_cents(freq_hz: float, cents: float) -> float:
    """Desloca uma frequencia positiva por `cents` (100 cents = 1 semitom 12-TET)."""
    if freq_hz <= 0.0:
        raise ValueError("freq_hz deve ser positivo.")
    return freq_hz * (2.0 ** (cents / 1200.0))


def edo_step_to_freq(step: float, divisions: int = 12, ref_step: float = 69.0, ref_hz: float = 440.0) -> float:
    """Frequencia em qualquer temperamento igual de `divisions` divisoes por oitava (N-EDO)."""
    if divisions <= 0 or ref_hz <= 0.0:
        raise ValueError("divisions e ref_hz devem ser positivos.")
    return ref_hz * (2.0 ** ((step - ref_step) / divisions))


def just_intonation_freq(midi: int, tonic_midi: int = 60, a4_hz: float = 440.0) -> float:
    """Frequencia em Entonacao Justa 5-limit ancorada na frequencia 12-TET de `tonic_midi`."""
    tonic_hz = a4_hz * (2.0 ** ((tonic_midi - 69.0) / 12.0))
    diff = midi - tonic_midi
    octaves, degree = divmod(diff, 12)
    num, den = JUST_5_LIMIT_RATIOS[degree]
    return tonic_hz * (2.0 ** octaves) * (num / den)


# --- Escala Mel (HTK e Slaney) ---
def hz_to_mel_htk(freq_hz: Number | Sequence[float]) -> float | list[float]:
    def _one(f: float) -> float:
        if f < 0.0:
            raise ValueError("freq_hz nao pode ser negativa.")
        return 2595.0 * math.log10(1.0 + f / 700.0)
    return _apply(freq_hz, _one)


def mel_htk_to_hz(mel: Number | Sequence[float]) -> float | list[float]:
    def _one(m: float) -> float:
        if m < 0.0:
            raise ValueError("mel nao pode ser negativo.")
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    return _apply(mel, _one)


def hz_to_mel_slaney(freq_hz: Number | Sequence[float]) -> float | list[float]:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp  # 15.0
    logstep = math.log(6.4) / 27.0

    def _one(f: float) -> float:
        if f < 0.0:
            raise ValueError("freq_hz nao pode ser negativa.")
        return (f / f_sp) if f < min_log_hz else (min_log_mel + math.log(f / min_log_hz) / logstep)
    return _apply(freq_hz, _one)


def mel_slaney_to_hz(mel: Number | Sequence[float]) -> float | list[float]:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = 15.0
    logstep = math.log(6.4) / 27.0

    def _one(m: float) -> float:
        if m < 0.0:
            raise ValueError("mel nao pode ser negativo.")
        return (f_sp * m) if m < min_log_mel else (min_log_hz * math.exp(logstep * (m - min_log_mel)))
    return _apply(mel, _one)


# --- Escala Bark (Traunmuller, 1990) ---
def hz_to_bark(freq_hz: Number | Sequence[float]) -> float | list[float]:
    def _one(f: float) -> float:
        if f < 0.0:
            raise ValueError("freq_hz nao pode ser negativa.")
        z = (26.81 * f) / (1960.0 + f) - 0.53
        if z < 2.0:
            z += 0.15 * (2.0 - z)
        elif z > 20.1:
            z += 0.22 * (z - 20.1)
        return z
    return _apply(freq_hz, _one)


def bark_to_hz(bark: Number | Sequence[float]) -> float | list[float]:
    def _one(z_in: float) -> float:
        z = z_in
        if z < 2.0:
            z = (z - 0.3) / 0.85
        elif z > 20.1:
            z = (z + 0.22 * 20.1) / 1.22
        if z >= 26.28 or z < -0.53:
            raise ValueError(f"Valor Bark fora do dominio fisico: {z_in}")
        return max(0.0, 1960.0 * (z + 0.53) / (26.28 - z))
    return _apply(bark, _one)


# --- Escala ERB (Glasberg & Moore, 1990) ---
def erb_bandwidth_hz(freq_hz: float) -> float:
    if freq_hz < 0.0:
        raise ValueError("freq_hz nao pode ser negativa.")
    return 24.7 * (4.37 * (freq_hz / 1000.0) + 1.0)


def hz_to_erb_rate(freq_hz: Number | Sequence[float]) -> float | list[float]:
    def _one(f: float) -> float:
        if f < 0.0:
            raise ValueError("freq_hz nao pode ser negativa.")
        return 21.4 * math.log10(1.0 + 0.00437 * f)
    return _apply(freq_hz, _one)


def erb_rate_to_hz(erb: Number | Sequence[float]) -> float | list[float]:
    def _one(e: float) -> float:
        if e < 0.0:
            raise ValueError("erb nao pode ser negativo.")
        return (10.0 ** (e / 21.4) - 1.0) / 0.00437
    return _apply(erb, _one)


# --- Contornos de Igual Loudness ISO 226:2023 ---
def iso226_equal_loudness_spl(freq_hz: float, phon: float = 60.0) -> float:
    """Retorna o nivel SPL (dB re 20 uPa) para sonoridade `phon` segundo ISO 226:2023."""
    if not (20.0 <= freq_hz <= 12500.0):
        raise ValueError("ISO 226:2023 definida para freq_hz em [20, 12500] Hz.")
    if not (0.0 <= phon <= 100.0):
        raise ValueError("phon deve estar em [0, 100].")

    # Interpolacao linear em log-frequencia entre bandas adjacentes da norma
    lf = math.log(freq_hz)
    alpha_f, lu, tf = _ISO226_TABLE[-1][1:]
    for i in range(len(_ISO226_TABLE) - 1):
        f0, a0, u0, t0 = _ISO226_TABLE[i]
        f1, a1, u1, t1 = _ISO226_TABLE[i + 1]
        if f0 <= freq_hz <= f1:
            w = 0.0 if f1 == f0 else (lf - math.log(f0)) / (math.log(f1) - math.log(f0))
            alpha_f = a0 + w * (a1 - a0)
            lu = u0 + w * (u1 - u0)
            tf = t0 + w * (t1 - t0)
            break

    term_growth = ((4.0e-10) ** (0.3 - alpha_f)) * ((10.0 ** (0.03 * phon)) - (10.0 ** 0.072))
    bf = term_growth + (10.0 ** (alpha_f * (tf + lu) / 10.0))
    if bf <= 0.0:
        raise ValueError("Combinacao (freq_hz, phon) abaixo do limiar modelavel.")
    return (10.0 / alpha_f) * math.log10(bf) - lu


# --- Extensoes de Temperamentos Historicos e 7-limit (Capitulo 3.3) ---
JUST_7_LIMIT_RATIOS: tuple[tuple[int, int], ...] = (
    (1, 1),    # P1  (0.00 c)
    (16, 15),  # m2  (111.73 c)
    (8, 7),    # septimal M2 (231.17 c)
    (7, 6),    # septimal m3 (266.87 c)
    (5, 4),    # M3  (386.31 c)
    (4, 3),    # P4  (498.04 c)
    (7, 5),    # septimal tritone (582.51 c)
    (3, 2),    # P5  (701.96 c)
    (8, 5),    # m6  (813.69 c)
    (5, 3),    # M6  (884.36 c)
    (7, 4),    # harmonic 7th (968.83 c)
    (15, 8),   # M7  (1088.27 c)
)

# Desvios em cents relativos a tonica para Werckmeister III (1691)
_WERCKMEISTER_III_CENTS: tuple[float, ...] = (
    0.0, 90.225, 192.18, 294.135, 390.225, 498.045,
    588.27, 696.09, 792.18, 888.27, 996.09, 1092.18,
)


def cents_to_y_delta(cents: float) -> float:
    """Converte intervalo em cents para deslocamento vertical Delta-y no plano Desmos (ln(2)/540 por cent)."""
    return cents * (math.log(2.0) / 540.0)


def just_intonation_7_limit_freq(midi: int, tonic_midi: int = 60, a4_hz: float = 440.0) -> float:
    """Frequencia em Entonacao Justa 7-limit (reticulado primo 2^p 3^q 5^r 7^s, incluindo 7/4)."""
    tonic_hz = a4_hz * (2.0 ** ((tonic_midi - 69.0) / 12.0))
    octaves, degree = divmod(midi - tonic_midi, 12)
    num, den = JUST_7_LIMIT_RATIOS[degree]
    return tonic_hz * (2.0 ** octaves) * (num / den)


def pythagorean_freq(midi: int, tonic_midi: int = 60, a4_hz: float = 440.0) -> float:
    """Afinacao Pitagorica por empilhamento de quintas puras 3/2 (graus -5..+6 no ciclo de quintas)."""
    # Ordem de expoentes de quintas para cada semitom 0..11: C, Db, D, Eb, E, F, F#, G, Ab, A, Bb, B
    fifth_steps = (0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5)
    tonic_hz = a4_hz * (2.0 ** ((tonic_midi - 69.0) / 12.0))
    octaves, degree = divmod(midi - tonic_midi, 12)
    k = fifth_steps[degree]
    ratio = (1.5 ** k)
    while ratio >= 2.0:
        ratio *= 0.5
    while ratio < 1.0:
        ratio *= 2.0
    return tonic_hz * (2.0 ** octaves) * ratio


def meantone_quarter_comma_freq(midi: int, tonic_midi: int = 60, a4_hz: float = 440.0) -> float:
    """Temperamento Mesotonico de 1/4 de Coma (quinta temperada = 5^(1/4), terca maior pura 5/4)."""
    fifth_steps = (0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5)
    fifth_ratio = 5.0 ** 0.25  # ~1.49534878 (696.578 cents)
    tonic_hz = a4_hz * (2.0 ** ((tonic_midi - 69.0) / 12.0))
    octaves, degree = divmod(midi - tonic_midi, 12)
    ratio = fifth_ratio ** fifth_steps[degree]
    while ratio >= 2.0:
        ratio *= 0.5
    while ratio < 1.0:
        ratio *= 2.0
    return tonic_hz * (2.0 ** octaves) * ratio


def werckmeister_iii_freq(midi: int, tonic_midi: int = 60, a4_hz: float = 440.0) -> float:
    """Temperamento Historico Bem-Temperado Werckmeister III (1691)."""
    tonic_hz = a4_hz * (2.0 ** ((tonic_midi - 69.0) / 12.0))
    octaves, degree = divmod(midi - tonic_midi, 12)
    return tonic_hz * (2.0 ** octaves) * (2.0 ** (_WERCKMEISTER_III_CENTS[degree] / 1200.0))


def iso226_spl_to_phon(freq_hz: float, spl_db: float) -> float:
    """Inversa exata de ISO 226:2023 (dB SPL -> nivel de sonoridade em phons) por bissecao monotonica."""
    if not (20.0 <= freq_hz <= 12500.0):
        raise ValueError("ISO 226:2023 definida para freq_hz em [20, 12500] Hz.")
    lo, hi = 2.4, 100.0
    spl_lo = iso226_equal_loudness_spl(freq_hz, lo)
    if spl_db <= spl_lo:
        return lo
    spl_hi = iso226_equal_loudness_spl(freq_hz, hi)
    if spl_db >= spl_hi:
        return hi
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if iso226_equal_loudness_spl(freq_hz, mid) < spl_db:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
