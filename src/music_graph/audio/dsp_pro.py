"""Backend DSP profissional vetorizado (NumPy/SciPy).

Implementa, com referencias academicas:
    * STFT com janela de Hann periodica e padding centralizado.
    * HPSS por filtragem mediana (Fitzgerald, 2010) com mascaras de Wiener.
    * Cromagrama com atribuicao suave por desvio de semitom.
    * Tonalidade Krumhansl-Schmuckler (1990) sobre o componente harmonico.
    * Pitch tracking YIN (de Cheveigne & Kawahara, 2002) totalmente vetorizado.
    * Loudness integrada ITU-R BS.1770-4 / EBU R128 (K-weighting + gating) e True Peak (4x).
    * Forca de onset (fluxo espectral log) + tempo com prior log-gaussiano
      + rastreamento de batidas por programacao dinamica (Ellis, 2007).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, signal

from music_graph.audio.io import AudioBuffer
from music_graph.math_core.theory import PITCH_CLASSES, rank_keys

FloatArray = NDArray[np.float64]


def to_numpy(buf: AudioBuffer) -> FloatArray:
    """Converte `AudioBuffer` em matriz `(canais, amostras)` float64."""
    return np.asarray(buf.channels, dtype=np.float64)


def from_numpy(data: FloatArray, sample_rate: int) -> AudioBuffer:
    arr = np.atleast_2d(np.asarray(data, dtype=np.float64))
    return AudioBuffer(sample_rate=sample_rate, channels=tuple(ch.tolist() for ch in arr))


# --------------------------------------------------------------------------- STFT
@dataclass(frozen=True)
class Spectrogram:
    times_s: FloatArray
    freqs_hz: FloatArray
    magnitude: FloatArray  # (n_freqs, n_frames)
    sample_rate: int
    n_fft: int
    hop: int

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop

    def to_db(self, top_db: float = 80.0, ref: float | None = None) -> FloatArray:
        r = float(np.max(self.magnitude)) if ref is None else ref
        db = 20.0 * np.log10(np.maximum(self.magnitude, 1e-10) / max(r, 1e-10))
        return np.maximum(db, -abs(top_db))


def stft(x: FloatArray, sr: int, n_fft: int = 2048, hop: int = 512, center: bool = True) -> Spectrogram:
    if n_fft < 16 or hop < 1:
        raise ValueError("n_fft >= 16 e hop >= 1 sao obrigatorios.")
    y = np.asarray(x, dtype=np.float64).ravel()
    if center:
        pad = n_fft // 2
        y = np.pad(y, pad, mode="reflect" if y.size > pad else "constant")
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size))
    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[::hop]
    win = signal.windows.hann(n_fft, sym=False)
    mag = np.abs(np.fft.rfft(frames * win, axis=1)).T * (2.0 / win.sum())
    return Spectrogram(
        times_s=np.arange(mag.shape[1]) * hop / sr,
        freqs_hz=np.fft.rfftfreq(n_fft, 1.0 / sr),
        magnitude=mag,
        sample_rate=sr,
        n_fft=n_fft,
        hop=hop,
    )


# --------------------------------------------------------------------------- HPSS / Chroma / Key
def hpss(mag: FloatArray, kernel: int = 17, power: float = 2.0) -> tuple[FloatArray, FloatArray]:
    """Separa magnitude em componentes harmonico e percussivo (mascaras soft, soma exata)."""
    h = ndimage.median_filter(mag, size=(1, kernel), mode="reflect")
    p = ndimage.median_filter(mag, size=(kernel, 1), mode="reflect")
    hp, pp = h**power, p**power
    tot = hp + pp
    tot[tot <= 0] = 1.0
    mask_h = np.where(hp + pp > 0, hp / tot, 0.5)
    return mag * mask_h, mag * (1.0 - mask_h)


def chroma(mag: FloatArray, freqs: FloatArray, fmin: float = 55.0, fmax: float = 4200.0) -> FloatArray:
    """Cromagrama (12 x T) com peso gaussiano pelo desvio ao semitom mais proximo."""
    valid = (freqs >= fmin) & (freqs <= fmax)
    midi = 69.0 + 12.0 * np.log2(freqs[valid] / 440.0)
    nearest = np.rint(midi)
    weight = np.exp(-0.5 * ((midi - nearest) / 0.25) ** 2)
    out = np.zeros((12, mag.shape[1]))
    np.add.at(out, np.mod(nearest, 12).astype(int), mag[valid] * weight[:, None])
    return out / np.maximum(out.max(axis=0, keepdims=True), 1e-12)


# --------------------------------------------------------------------------- YIN
def yin(
    x: FloatArray,
    sr: int,
    fmin: float = 55.0,
    fmax: float = 1200.0,
    frame: int = 2048,
    hop: int = 512,
    threshold: float = 0.12,
    silence_db: float = -50.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Retorna `(times_s, f0_hz, aperiodicidade)` (f0 = NaN quando nao vozeado)."""
    y = np.asarray(x, dtype=np.float64).ravel()
    if y.size < frame:
        y = np.pad(y, (0, frame - y.size))
    tau_max = min(frame // 2, int(sr / fmin))
    tau_min = max(2, int(sr / fmax))
    w = frame - tau_max
    frames = np.lib.stride_tricks.sliding_window_view(y, frame)[::hop]
    n = 1 << int(math.ceil(math.log2(frame * 2)))
    a = np.fft.rfft(frames[:, :w], n=n, axis=1)
    b = np.fft.rfft(frames, n=n, axis=1)
    cross = np.fft.irfft(b * np.conj(a), n=n, axis=1)[:, : tau_max + 1]
    sq = np.concatenate([np.zeros((frames.shape[0], 1)), np.cumsum(frames**2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    e0 = sq[:, w][:, None]
    e_tau = sq[:, taus + w] - sq[:, taus]
    d = np.maximum(e0 + e_tau - 2.0 * cross, 0.0)
    cmnd = np.ones_like(d)
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cum, 1e-12)

    rms_db = 10.0 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-20))
    f0 = np.full(frames.shape[0], np.nan)
    aper = np.ones(frames.shape[0])
    for i in range(frames.shape[0]):
        row = cmnd[i]
        seg = row[tau_min : tau_max + 1]
        below = np.flatnonzero(seg < threshold)
        if below.size:
            t = below[0] + tau_min
            while t + 1 <= tau_max and row[t + 1] < row[t]:
                t += 1
        else:
            t = int(np.argmin(seg)) + tau_min
        aper[i] = row[t]
        if rms_db[i] < silence_db or row[t] > 0.35:
            continue
        shift = 0.0
        if tau_min < t < tau_max:
            den = row[t - 1] - 2 * row[t] + row[t + 1]
            if abs(den) > 1e-12:
                shift = float(np.clip(0.5 * (row[t - 1] - row[t + 1]) / den, -0.5, 0.5))
        f0[i] = sr / (t + shift)
    times = (np.arange(frames.shape[0]) * hop + frame / 2) / sr
    return times, f0, aper


# --------------------------------------------------------------------------- Loudness (BS.1770-4)
def _k_weighting(sr: int) -> tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]:
    f0, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (gain / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = (
        [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
    )
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    den = 1.0 + k / q + k * k
    hpf = ([1.0, -2.0, 1.0], [1.0, 2.0 * (k * k - 1.0) / den, (1.0 - k / q + k * k) / den])
    return shelf, hpf


def loudness(data: FloatArray, sr: int) -> tuple[float, FloatArray, FloatArray]:
    """Retorna `(LUFS integrado, tempos_s, loudness momentanea LUFS)`."""
    x = np.atleast_2d(np.asarray(data, dtype=np.float64))
    (b1, a1), (b2, a2) = _k_weighting(sr)
    y = signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=1), axis=1)
    block, step = int(round(0.4 * sr)), int(round(0.1 * sr))
    if y.shape[1] < block:
        y = np.pad(y, ((0, 0), (0, block - y.shape[1])))
    cs = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y**2, axis=1)], axis=1)
    starts = np.arange(0, y.shape[1] - block + 1, step)
    z = (cs[:, starts + block] - cs[:, starts]) / block  # (C, blocks)
    zsum = z.sum(axis=0)
    lk = -0.691 + 10.0 * np.log10(np.maximum(zsum, 1e-20))
    gate = lk > -70.0
    if not np.any(gate):
        return float("-inf"), starts / sr, lk
    rel = -0.691 + 10.0 * np.log10(np.mean(zsum[gate])) - 10.0
    gate &= lk > rel
    integrated = -0.691 + 10.0 * np.log10(np.mean(zsum[gate])) if np.any(gate) else float("-inf")
    return float(integrated), (starts + block / 2) / sr, lk


def true_peak_dbtp(data: FloatArray, oversample: int = 4) -> float:
    up = signal.resample_poly(np.atleast_2d(data), oversample, 1, axis=1)
    return float(20.0 * np.log10(max(float(np.max(np.abs(up))), 1e-12)))


# --------------------------------------------------------------------------- Ritmo
def onset_strength(mag: FloatArray) -> FloatArray:
    logm = np.log1p(1000.0 * mag / max(float(mag.max()), 1e-12))
    flux = np.maximum(0.0, np.diff(logm, axis=1)).mean(axis=0)
    env = np.concatenate([[0.0], flux])
    env -= ndimage.uniform_filter1d(env, size=9)
    env = np.maximum(env, 0.0)
    return env / max(float(env.max()), 1e-12)


def estimate_tempo(env: FloatArray, frame_rate: float, bpm_range: tuple[float, float] = (60.0, 200.0), prior_bpm: float = 110.0) -> float:
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[e.size - 1 :]
    lags = np.arange(ac.size)
    with np.errstate(divide="ignore"):
        bpms = 60.0 * frame_rate / np.where(lags > 0, lags, np.inf)
    valid = (bpms >= bpm_range[0]) & (bpms <= bpm_range[1])
    if not np.any(valid):
        return 0.0
    prior = np.exp(-0.5 * (np.log2(np.where(valid, bpms, 1.0) / prior_bpm) / 1.0) ** 2)
    score = np.where(valid, ac * prior, -np.inf)
    k = int(np.argmax(score))
    shift = 0.0
    if 1 <= k < ac.size - 1 and np.isfinite(score[k - 1]) and np.isfinite(score[k + 1]):
        den = ac[k - 1] - 2 * ac[k] + ac[k + 1]
        if abs(den) > 1e-12:
            shift = float(np.clip(0.5 * (ac[k - 1] - ac[k + 1]) / den, -0.5, 0.5))
    return float(60.0 * frame_rate / (k + shift))


def track_beats(env: FloatArray, frame_rate: float, bpm: float, tightness: float = 100.0) -> FloatArray:
    """Rastreamento de batidas por programacao dinamica (Ellis, 2007)."""
    if bpm <= 0 or env.size < 4:
        return np.array([])
    period = 60.0 * frame_rate / bpm
    win = np.exp(-0.5 * (np.arange(-int(period), int(period) + 1) * 32.0 / period) ** 2)
    local = np.convolve(env, win, mode="same")
    n = env.size
    cum = local.copy()
    back = np.full(n, -1)
    lo_off, hi_off = int(round(2 * period)), max(1, int(round(period / 2)))
    for i in range(n):
        lo, hi = max(0, i - lo_off), i - hi_off
        if hi <= lo:
            continue
        prev = np.arange(lo, hi)
        cost = -tightness * np.log((i - prev) / period) ** 2
        cand = cum[prev] + cost
        j = int(np.argmax(cand))
        cum[i] = local[i] + cand[j]
        back[i] = prev[j]
    tail = np.arange(max(0, n - int(round(period))), n)
    i = int(tail[np.argmax(cum[tail])])
    beats = []
    while i >= 0:
        beats.append(i)
        i = int(back[i])
    return np.array(beats[::-1]) / frame_rate


# --------------------------------------------------------------------------- Analise completa
@dataclass(frozen=True)
class ProAnalysis:
    backend: str
    integrated_lufs: float
    true_peak_dbtp: float
    loudness_times_s: list[float]
    momentary_lufs: list[float]
    harmonic_energy_ratio: float
    tempo_bpm: float
    beat_times_s: list[float]
    onset_envelope: list[float]
    onset_times_s: list[float]
    f0_median_hz: float
    f0_voiced_ratio: float
    pitch_times_s: list[float]
    pitch_hz: list[float | None]
    chroma_mean: dict[str, float]
    key: str
    key_correlation: float
    key_candidates: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_pro(buf: AudioBuffer, n_fft: int = 4096, hop: int = 512) -> ProAnalysis:
    data = to_numpy(buf)
    sr = buf.sample_rate
    mono = data.mean(axis=0)
    spec = stft(mono, sr, n_fft=n_fft, hop=hop)
    harm, perc = hpss(spec.magnitude)
    e_h, e_p = float(np.sum(harm**2)), float(np.sum(perc**2))
    ch = chroma(harm, spec.freqs_hz)
    ch_mean = ch.mean(axis=1)
    ranked = rank_keys([float(v) for v in ch_mean])

    lufs, lt, lm = loudness(data, sr)
    tp = true_peak_dbtp(data)

    env = onset_strength(perc + 0.25 * harm)
    tempo = estimate_tempo(env, spec.frame_rate)
    beats = track_beats(env, spec.frame_rate, tempo)
    peaks, _ = signal.find_peaks(env, height=0.15, distance=max(1, int(0.07 * spec.frame_rate)))

    pt, f0, _ = yin(mono, sr, hop=hop)
    voiced = f0[np.isfinite(f0)]
    return ProAnalysis(
        backend=f"numpy {np.__version__} / scipy",
        integrated_lufs=round(lufs, 2),
        true_peak_dbtp=round(tp, 2),
        loudness_times_s=[round(float(v), 3) for v in lt],
        momentary_lufs=[round(float(v), 2) for v in np.maximum(lm, -90.0)],
        harmonic_energy_ratio=round(e_h / max(e_h + e_p, 1e-20), 4),
        tempo_bpm=round(tempo, 2),
        beat_times_s=[round(float(v), 4) for v in beats],
        onset_envelope=[round(float(v), 4) for v in env],
        onset_times_s=[round(float(v), 4) for v in spec.times_s[peaks]],
        f0_median_hz=round(float(np.median(voiced)), 2) if voiced.size else 0.0,
        f0_voiced_ratio=round(voiced.size / max(1, f0.size), 4),
        pitch_times_s=[round(float(v), 4) for v in pt],
        pitch_hz=[None if not np.isfinite(v) else round(float(v), 2) for v in f0],
        chroma_mean={PITCH_CLASSES[i]: round(float(ch_mean[i]), 4) for i in range(12)},
        key=str(ranked[0]["key"]),
        key_correlation=float(ranked[0]["r"]),
        key_candidates=ranked[:5],
    )


def reassigned_instantaneous_frequency(
    x: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blueprint 7 (Capitulo 9.7): frequencia instantanea reatribuida f_hat[k, m] em NumPy/SciPy."""
    win = signal.windows.hann(n_fft, sym=False)
    n = np.arange(n_fft)
    dwin = (np.pi * sr / n_fft) * np.sin(2.0 * np.pi * n / n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, n_fft // 2), n_fft)[::hop]
    sh = np.fft.rfft(frames * win, axis=1).T
    sdh = np.fft.rfft(frames * dwin, axis=1).T
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        correction_hz = np.imag(sdh / np.where(np.abs(sh) > 1e-10, sh, np.nan)) / (2.0 * np.pi)
    f_hat = np.clip(freqs - np.nan_to_num(correction_hz, nan=0.0), 0.0, sr * 0.5)
    times = np.arange(sh.shape[1]) * hop / sr
    return times, np.abs(sh), f_hat


def dtw_chroma_align(
    chroma_audio: np.ndarray,
    chroma_score: np.ndarray,
    step_penalty: float = 0.08,
) -> list[tuple[int, int]]:
    """Blueprint 7 (Capitulo 9.7): DTW de cromagramas `(12, T1)` e `(12, T2)` vetorizado em NumPy."""
    a = chroma_audio / np.maximum(np.linalg.norm(chroma_audio, axis=0, keepdims=True), 1e-12)
    b = chroma_score / np.maximum(np.linalg.norm(chroma_score, axis=0, keepdims=True), 1e-12)
    cost = 1.0 - (a.T @ b)
    t1, t2 = cost.shape
    acc = np.full((t1, t2), np.inf)
    back = np.zeros((t1, t2, 2), dtype=np.int32)
    acc[0, 0] = cost[0, 0]
    for i in range(t1):
        for j in range(t2):
            if i == 0 and j == 0:
                continue
            cands = []
            if i > 0 and j > 0:
                cands.append((acc[i - 1, j - 1], i - 1, j - 1))
            if i > 0:
                cands.append((acc[i - 1, j] + step_penalty, i - 1, j))
            if j > 0:
                cands.append((acc[i, j - 1] + step_penalty, i, j - 1))
            best_c, pi, pj = min(cands, key=lambda item: item[0])
            acc[i, j] = cost[i, j] + best_c
            back[i, j] = (pi, pj)
    path: list[tuple[int, int]] = []
    ci, cj = t1 - 1, t2 - 1
    while True:
        path.append((ci, cj))
        if ci == 0 and cj == 0:
            break
        ci, cj = int(back[ci, cj, 0]), int(back[ci, cj, 1])
    path.reverse()
    return path
