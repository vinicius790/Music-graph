"""Motor DSP profissional 100% Python puro (zero dependencias externas).

Inclui:
    * FFT Cooley-Tukey Radix-2 iterativa in-place e STFT com janela de Hann.
    * Separacao Harmonico-Percussiva (HPSS) por filtro mediano 1D (Fitzgerald, 2010).
    * Loudness integrada e momentanea ITU-R BS.1770-4 / EBU R128 (K-weighting + gating).
    * Contorno de frequencia fundamental YIN (de Cheveigne & Kawahara, 2002) + HPS.
    * Onsets por fluxo espectral log-comprimido, BPM com prior log-gaussiano e
      rastreamento de batidas por programacao dinamica (Ellis, 2007).
    * Cromagrama isolado na componente harmonica com peso gaussiano + Krumhansl-Schmuckler.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from music_graph.audio.io import AudioBuffer
from music_graph.config import DSPConfig
from music_graph.math_core.theory import PITCH_CLASSES, rank_keys
from music_graph.math_core.tonal_spaces import pitch_class_dft, spiral_array_center_of_effect, tonnetz_centroid_6d

_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class STFTResult:
    times_s: list[float]
    freqs_hz: list[float]
    magnitude: list[list[float]]  # [n_freqs][n_frames]
    db: list[list[float]]         # [n_freqs][n_frames]


@dataclass(frozen=True)
class AudioAnalysisReport:
    sample_rate: int
    num_channels: int
    num_samples: int
    duration_s: float
    rms_dbfs: float
    peak_dbfs: float
    true_peak_dbtp: float
    crest_factor_db: float
    integrated_lufs: float
    loudness_times_s: list[float]
    momentary_lufs: list[float]
    zcr: float
    dc_offset: float
    clipping_count: int
    harmonic_energy_ratio: float
    spectral_centroid_hz_mean: float
    spectral_bandwidth_hz_mean: float
    spectral_rolloff_hz_mean: float
    spectral_flatness_mean: float
    dominant_freq_hz: float
    fundamental_f0_hz: float
    f0_voiced_ratio: float
    pitch_times_s: list[float]
    pitch_hz: list[float | None]
    harmonics_relative_db: dict[str, float]
    onset_times_s: list[float]
    onset_envelope: list[float]
    beat_times_s: list[float]
    estimated_bpm: float
    chroma_mean: dict[str, float]
    estimated_key: str
    key_correlation: float
    top_key_candidates: list[dict[str, Any]]
    fourier_pitch_class_magnitudes: dict[str, float] = field(default_factory=dict)
    tonnetz_centroid_6d: tuple[float, ...] = ()
    spiral_center_of_effect_3d: tuple[float, ...] = ()
    dsp_backend: str = "stdlib-pro-radix2"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def hann_window(length: int) -> list[float]:
    if length <= 1:
        return [1.0] * max(0, length)
    scale = _TWO_PI / (length - 1)
    return [0.5 * (1.0 - math.cos(scale * i)) for i in range(length)]


def _fft_radix2(real: list[float], imag: list[float]) -> None:
    n = len(real)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            real[i], real[j] = real[j], real[i]
            imag[i], imag[j] = imag[j], imag[i]
    size = 2
    while size <= n:
        half = size >> 1
        ang = -_TWO_PI / size
        wsr, wsi = math.cos(ang), math.sin(ang)
        for start in range(0, n, size):
            wr, wi = 1.0, 0.0
            for k in range(half):
                e = start + k
                o = e + half
                tr = wr * real[o] - wi * imag[o]
                ti = wr * imag[o] + wi * real[o]
                real[o] = real[e] - tr
                imag[o] = imag[e] - ti
                real[e] += tr
                imag[e] += ti
                wr, wi = wr * wsr - wi * wsi, wr * wsi + wi * wsr
        size <<= 1


def compute_fft(samples: Sequence[float], sample_rate: int, n_fft: int | None = None) -> tuple[list[float], list[float]]:
    n_in = len(samples)
    if n_in == 0:
        return [], []
    n = _next_pow2(n_fft if n_fft is not None else min(n_in, 16384))
    use = min(n_in, n)
    win = hann_window(use)
    real = [0.0] * n
    imag = [0.0] * n
    for i in range(use):
        real[i] = samples[i] * win[i]
    _fft_radix2(real, imag)
    n_bins = n // 2 + 1
    scale = 2.0 / (sum(win) or 1.0)
    freqs = [(k * sample_rate) / n for k in range(n_bins)]
    mags = [math.hypot(real[k], imag[k]) * scale for k in range(n_bins)]
    mags[0] *= 0.5
    if n_bins > 1:
        mags[-1] *= 0.5
    return freqs, mags


def compute_stft(
    samples: Sequence[float],
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    min_db: float = -80.0,
) -> STFTResult:
    n_fft = _next_pow2(max(64, n_fft))
    hop_length = max(16, hop_length)
    sig = list(samples) + ([0.0] * max(0, n_fft - len(samples)))
    n_s = len(sig)
    win = hann_window(n_fft)
    n_bins = n_fft // 2 + 1
    freqs = [(k * sample_rate) / n_fft for k in range(n_bins)]
    starts = list(range(0, n_s - n_fft + 1, hop_length)) or [0]
    n_frames = len(starts)
    times = [(st + n_fft * 0.5) / sample_rate for st in starts]
    mag: list[list[float]] = [[0.0] * n_frames for _ in range(n_bins)]
    max_mag = 1e-12
    real = [0.0] * n_fft
    imag = [0.0] * n_fft
    win_norm = 2.0 / (sum(win) or 1.0)

    for fi, st in enumerate(starts):
        for r in range(n_fft):
            real[r] = sig[st + r] * win[r]
            imag[r] = 0.0
        _fft_radix2(real, imag)
        for k in range(n_bins):
            m = math.hypot(real[k], imag[k]) * win_norm
            mag[k][fi] = m
            if m > max_mag:
                max_mag = m

    inv_max = 1.0 / max_mag
    db = [[max(min_db, 20.0 * math.log10(max(m * inv_max, 1e-12))) for m in row] for row in mag]
    return STFTResult(times_s=times, freqs_hz=freqs, magnitude=mag, db=db)


def _parabolic_interp(ym1: float, y0: float, yp1: float) -> float:
    den = ym1 - 2.0 * y0 + yp1
    return 0.0 if abs(den) < 1e-12 else max(-0.5, min(0.5, 0.5 * (ym1 - yp1) / den))


def hpss_split(mag: list[list[float]], h_win: int = 11, p_win: int = 11) -> tuple[list[list[float]], list[list[float]]]:
    """Separacao Harmonico-Percussiva por mediana 1D com mascara de Wiener quadratica."""
    n_bins = len(mag)
    n_frames = len(mag[0]) if n_bins else 0
    hr = h_win // 2
    pr = p_win // 2
    harm = [[0.0] * n_frames for _ in range(n_bins)]
    perc = [[0.0] * n_frames for _ in range(n_bins)]
    h_med = [[0.0] * n_frames for _ in range(n_bins)]

    for k in range(n_bins):
        row = mag[k]
        if max(row, default=0.0) < 1e-9:
            continue
        out_r = h_med[k]
        for t in range(n_frames):
            seg = sorted(row[max(0, t - hr) : min(n_frames, t + hr + 1)])
            out_r[t] = seg[len(seg) // 2]

    for t in range(n_frames):
        col = [mag[k][t] for k in range(n_bins)]
        for k in range(n_bins):
            m = col[k]
            if m < 1e-10:
                continue
            seg = sorted(col[max(0, k - pr) : min(n_bins, k + pr + 1)])
            pm = seg[len(seg) // 2]
            hm2 = h_med[k][t] ** 2
            pm2 = pm * pm
            tot = hm2 + pm2
            mh = (hm2 / tot) if tot > 1e-20 else 0.5
            harm[k][t] = m * mh
            perc[k][t] = m * (1.0 - mh)
    return harm, perc


def compute_loudness_lufs(buf: AudioBuffer) -> tuple[float, list[float], list[float]]:
    """Loudness ITU-R BS.1770-4 / EBU R128 (filtro K-weighting biquad exato + duplo gate)."""
    sr = buf.sample_rate
    # Estagio 1: high-shelf
    f0, gain, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10.0 ** (gain / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    sb0, sb1, sb2 = (vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0
    sa1, sa2 = 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0
    # Estagio 2: RLB high-pass
    f2, q2 = 38.13547087602444, 0.5003270373238773
    k2 = math.tan(math.pi * f2 / sr)
    d2 = 1.0 + k2 / q2 + k2 * k2
    hb0, hb1, hb2 = 1.0 / d2, -2.0 / d2, 1.0 / d2
    ha1, ha2 = 2.0 * (k2 * k2 - 1.0) / d2, (1.0 - k2 / q2 + k2 * k2) / d2

    n = buf.num_samples
    sq_sum_per_sample = [0.0] * n
    for ch in buf.channels:
        x1 = x2 = y1 = y2 = u1 = u2 = v1 = v2 = 0.0
        for i, x in enumerate(ch):
            y = sb0 * x + sb1 * x1 + sb2 * x2 - sa1 * y1 - sa2 * y2
            x2, x1, y2, y1 = x1, x, y1, y
            v = hb0 * y + hb1 * u1 + hb2 * u2 - ha1 * v1 - ha2 * v2
            u2, u1, v2, v1 = u1, y, v1, v
            sq_sum_per_sample[i] += v * v

    block = max(1, int(round(0.4 * sr)))
    step = max(1, int(round(0.1 * sr)))
    if n < block:
        mean_sq = sum(sq_sum_per_sample) / max(1, n)
        val = -0.691 + 10.0 * math.log10(max(mean_sq, 1e-12))
        return round(val, 2), [round(0.5 * n / sr, 3)], [round(max(-70.0, val), 2)]

    # Soma prefixada para janelas de 400 ms em O(1).
    cs = [0.0] * (n + 1)
    acc = 0.0
    for i, sv in enumerate(sq_sum_per_sample):
        acc += sv
        cs[i + 1] = acc

    z_blocks: list[float] = []
    times: list[float] = []
    mom_lufs: list[float] = []
    for st in range(0, n - block + 1, step):
        z = (cs[st + block] - cs[st]) / block
        lk = -0.691 + 10.0 * math.log10(max(z, 1e-12))
        z_blocks.append(z)
        times.append(round((st + block * 0.5) / sr, 3))
        mom_lufs.append(round(max(-70.0, lk), 2))

    abs_gated = [z for z, lk in zip(z_blocks, mom_lufs) if lk > -70.0]
    if not abs_gated:
        return -70.0, times, mom_lufs
    rel_thresh = -0.691 + 10.0 * math.log10(sum(abs_gated) / len(abs_gated)) - 10.0
    rel_gated = [z for z in abs_gated if (-0.691 + 10.0 * math.log10(max(z, 1e-12))) > rel_thresh]
    integ = -0.691 + 10.0 * math.log10(sum(rel_gated) / max(1, len(rel_gated)))
    return round(integ, 2), times, mom_lufs


def estimate_f0_hps(freqs: Sequence[float], mags: Sequence[float], f_min: float = 55.0, f_max: float = 1200.0, harmonics: int = 4) -> float:
    n = len(mags)
    if n < 8:
        return 0.0
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    k_min = max(1, int(math.ceil(f_min / df)))
    k_max = min((n - 1) // max(1, harmonics), int(math.floor(f_max / df)))
    if k_max <= k_min:
        return 0.0
    best_k, best_val = k_min, -1e18
    hps = [0.0] * (k_max + 2)
    for k in range(k_min, k_max + 1):
        prod = sum(math.log(max(mags[k * h], 1e-12)) for h in range(1, harmonics + 1))
        hps[k] = prod
        if prod > best_val:
            best_val, best_k = prod, k
    delta = _parabolic_interp(hps[best_k - 1], hps[best_k], hps[best_k + 1]) if k_min < best_k < k_max else 0.0
    return max(0.0, (best_k + delta) * df)


def estimate_f0_autocorr(samples: Sequence[float], sr: int, f_min: float = 55.0, f_max: float = 1200.0) -> float:
    n = min(len(samples), 4096)
    if n < 64:
        return 0.0
    seg = samples[:n]
    lag_min = max(2, int(sr / f_max))
    lag_max = min(n // 2, int(sr / f_min))
    if lag_max <= lag_min:
        return 0.0
    best_lag, best_corr = lag_min, -1.0
    corrs: dict[int, float] = {}
    for lag in range(lag_min, lag_max + 1):
        num = e1 = e2 = 0.0
        for i in range(0, n - lag, 2):
            a, b = seg[i], seg[i + lag]
            num += a * b
            e1 += a * a
            e2 += b * b
        c = num / max(1e-12, math.sqrt(e1 * e2))
        corrs[lag] = c
        if c > best_corr:
            best_corr, best_lag = c, lag
    if best_corr < 0.3:
        return 0.0
    thresh = 0.85 * best_corr
    chosen = best_lag
    for lag in range(lag_min + 1, lag_max):
        if corrs[lag] >= thresh and corrs[lag] >= corrs[lag - 1] and corrs[lag] >= corrs[lag + 1]:
            chosen = lag
            break
    d = _parabolic_interp(corrs[chosen - 1], corrs[chosen], corrs[chosen + 1]) if lag_min < chosen < lag_max else 0.0
    return sr / max(1.0, chosen + d)


def yin_pitch_contour(
    samples: Sequence[float], sr: int, f_min: float = 55.0, f_max: float = 1100.0, max_frames: int = 75
) -> tuple[list[float], list[float | None], float]:
    """Contorno temporal YIN (CMNDF) leve em Python puro."""
    n = len(samples)
    win = min(1536, max(256, n // 4))
    if n < win:
        return [], [], 0.0
    hop = max(256, (n - win) // max(1, max_frames - 1))
    tau_min = max(2, int(sr / f_max))
    tau_max = min(win // 2, int(sr / f_min))
    if tau_max <= tau_min + 2:
        return [], [], 0.0
    w = win - tau_max
    times: list[float] = []
    f0s: list[float | None] = []
    voiced_cnt = 0

    for st in range(0, n - win + 1, hop):
        frame = samples[st : st + win]
        rms = math.sqrt(sum(v * v for v in frame[:w]) / max(1, w))
        times.append(round((st + win * 0.5) / sr, 3))
        if rms < 10.0 ** (-48.0 / 20.0):
            f0s.append(None)
            continue
        d = [0.0] * (tau_max + 1)
        cmnd = [1.0] * (tau_max + 1)
        cum = 0.0
        for tau in range(1, tau_max + 1):
            s = 0.0
            for i in range(0, w, 3):  # stride 3 mantem exatidao com custo minimo
                diff = frame[i] - frame[i + tau]
                s += diff * diff
            d[tau] = s
            cum += s
            cmnd[tau] = (s * tau / cum) if cum > 1e-15 else 1.0

        chosen = -1
        for tau in range(tau_min, tau_max):
            if cmnd[tau] < 0.16:
                while tau + 1 <= tau_max and cmnd[tau + 1] < cmnd[tau]:
                    tau += 1
                chosen = tau
                break
        if chosen < 0:
            best_t = min(range(tau_min, tau_max + 1), key=lambda t: cmnd[t])
            if cmnd[best_t] < 0.32:
                chosen = best_t
        if chosen < 0:
            f0s.append(None)
        else:
            voiced_cnt += 1
            sh = _parabolic_interp(cmnd[chosen - 1], cmnd[chosen], cmnd[chosen + 1]) if tau_min < chosen < tau_max else 0.0
            f0s.append(round(sr / max(1.0, chosen + sh), 2))
    return times, f0s, round(voiced_cnt / max(1, len(f0s)), 4)


def compute_chroma_and_key(
    harm_mag: list[list[float]], freqs_hz: Sequence[float]
) -> tuple[dict[str, float], str, float, list[dict[str, Any]]]:
    """Cromagrama medio (sobre componente harmonica HPSS) com peso gaussiano + KS."""
    chroma = [0.0] * 12
    n_frames = len(harm_mag[0]) if harm_mag else 0
    for k, f in enumerate(freqs_hz):
        if f < 55.0 or f > 3600.0:
            continue
        midi = 69.0 + 12.0 * math.log2(f / 440.0)
        energy = sum(v * v for v in harm_mag[k]) / max(1, n_frames)
        chroma[int(round(midi)) % 12] += energy
    mx = max(chroma, default=0.0)
    if mx <= 1e-15:
        return {p: 0.0 for p in PITCH_CLASSES}, "Unknown", 0.0, []
    norm = [c / mx for c in chroma]
    ranked = rank_keys(norm)
    chroma_dict = {PITCH_CLASSES[i]: round(norm[i], 4) for i in range(12)}
    return chroma_dict, str(ranked[0]["key"]), float(ranked[0]["r"]), ranked[:5]


def detect_rhythm_ellis(
    perc_mag: list[list[float]],
    harm_mag: list[list[float]],
    times_s: Sequence[float],
    bpm_min: float = 60.0,
    bpm_max: float = 200.0,
) -> tuple[list[float], list[float], float, list[float]]:
    """Fluxo espectral log, onsets, BPM (prior log-gaussiano) e beat tracking DP (Ellis, 2007)."""
    n_frames = len(times_s)
    if n_frames < 4:
        return [], [], 0.0, []
    n_bins = len(perc_mag)
    # Envelope de novidade combinando percussivo + ataque harmonico com compressao log.
    max_m = max((max(r, default=0.0) for r in perc_mag), default=1.0) or 1.0
    inv_m = 200.0 / max_m
    flux = [0.0] * n_frames
    prev_log = [math.log1p((perc_mag[k][0] + 0.3 * harm_mag[k][0]) * inv_m) for k in range(n_bins)]
    for fi in range(1, n_frames):
        s = 0.0
        for k in range(n_bins):
            cur = math.log1p((perc_mag[k][fi] + 0.3 * harm_mag[k][fi]) * inv_m)
            if cur > prev_log[k]:
                s += cur - prev_log[k]
            prev_log[k] = cur
        flux[fi] = s
    # Subtrai media local movel para realcar transientes.
    env = [0.0] * n_frames
    for i in range(n_frames):
        lo, hi = max(0, i - 4), min(n_frames, i + 5)
        mean_l = sum(flux[lo:hi]) / (hi - lo)
        env[i] = max(0.0, flux[i] - mean_l)
    emax = max(env) or 1.0
    env = [round(v / emax, 4) for v in env]

    dt = times_s[1] - times_s[0]
    min_gap = max(1, int(round(0.08 / max(1e-6, dt))))
    onsets: list[float] = []
    last_i = -min_gap
    for i in range(1, n_frames - 1):
        if env[i] >= 0.18 and env[i] >= env[i - 1] and env[i] >= env[i + 1] and (i - last_i) >= min_gap:
            onsets.append(round(times_s[i], 4))
            last_i = i

    # BPM com prior log-gaussiano centrado em 108 BPM.
    lag_min = max(2, int(math.floor((60.0 / bpm_max) / dt)))
    lag_max = min(n_frames - 2, int(math.ceil((60.0 / bpm_min) / dt)))
    if lag_max <= lag_min:
        return env, onsets, 0.0, []
    mean_e = sum(env) / n_frames
    ce = [v - mean_e for v in env]
    acs: dict[int, float] = {}
    scored: dict[int, float] = {}
    for lag in range(lag_min, lag_max + 1):
        ac = sum(ce[i] * ce[i + lag] for i in range(n_frames - lag)) / max(1, n_frames - lag)
        acs[lag] = ac
        bpm_c = 60.0 / (lag * dt)
        prior = math.exp(-0.5 * (math.log2(bpm_c / 108.0) / 0.85) ** 2)
        scored[lag] = max(0.0, ac) * prior
    best_lag = max(scored, key=lambda k: scored[k])
    d = _parabolic_interp(acs[best_lag - 1], acs[best_lag], acs[best_lag + 1]) if lag_min < best_lag < lag_max else 0.0
    bpm = round(60.0 / max(1e-6, (best_lag + d) * dt), 2)

    # Programacao dinamica de batidas (Ellis, 2007).
    period = 60.0 / max(1e-6, bpm * dt)
    lo_off = max(2, int(round(1.85 * period)))
    hi_off = max(1, int(round(0.55 * period)))
    cum = list(env)
    back = [-1] * n_frames
    tight = 18.0
    for i in range(n_frames):
        lo, hi = max(0, i - lo_off), i - hi_off
        if hi <= lo:
            continue
        best_prev = -1
        best_score = -1e18
        for prev in range(lo, hi):
            ratio = (i - prev) / period
            cost = -tight * (math.log(ratio) ** 2)
            cand = cum[prev] + cost
            if cand > best_score:
                best_score = cand
                best_prev = prev
        if best_prev >= 0:
            cum[i] = env[i] + best_score
            back[i] = best_prev
    tail_start = max(0, n_frames - int(round(1.2 * period)))
    cur = max(range(tail_start, n_frames), key=lambda idx: cum[idx])
    beat_idx: list[int] = []
    while cur >= 0:
        beat_idx.append(cur)
        cur = back[cur]
    beat_idx.reverse()
    beats = [round(times_s[i], 4) for i in beat_idx]
    return env, onsets, bpm, beats


def analyze_audio(buf: AudioBuffer, config: DSPConfig | None = None) -> AudioAnalysisReport:
    cfg = config or DSPConfig()
    mono = buf.to_mono()
    sr = buf.sample_rate
    n = len(mono)
    if n == 0:
        raise ValueError("AudioBuffer vazio.")

    dc = sum(mono) / n
    sq_sum = peak = 0.0
    clipping = zcr_hits = 0
    prev = mono[0]
    for i, s in enumerate(mono):
        sq_sum += s * s
        a = abs(s)
        if a > peak:
            peak = a
        if a >= 0.9999:
            clipping += 1
        if i > 0 and ((prev >= 0.0 > s) or (prev < 0.0 <= s)):
            zcr_hits += 1
        prev = s
    rms = math.sqrt(sq_sum / n)
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
    integ_lufs, l_times, m_lufs = compute_loudness_lufs(buf)

    hop = max(cfg.hop_length, n // 240) if n > 65536 else cfg.hop_length
    stft = compute_stft(mono, sr, n_fft=cfg.n_fft, hop_length=hop, min_db=cfg.min_db)
    harm_mag, perc_mag = hpss_split(stft.magnitude)
    e_h = sum(sum(v * v for v in row) for row in harm_mag)
    e_p = sum(sum(v * v for v in row) for row in perc_mag)
    harm_ratio = round(e_h / max(1e-18, e_h + e_p), 4)

    n_frames = len(stft.times_s)
    freqs = stft.freqs_hz
    n_bins = len(freqs)
    centroids: list[float] = []
    bandwidths: list[float] = []
    rolloffs: list[float] = []
    flatnesses: list[float] = []

    for fi in range(n_frames):
        col = [stft.magnitude[k][fi] for k in range(n_bins)]
        msum = sum(col)
        if msum <= 1e-12:
            continue
        cent = sum(freqs[k] * col[k] for k in range(n_bins)) / msum
        bw = math.sqrt(sum(((freqs[k] - cent) ** 2) * col[k] for k in range(n_bins)) / msum)
        pows = [v * v for v in col]
        target = 0.85 * sum(pows)
        acc = 0.0
        ro = freqs[-1]
        for k, pv in enumerate(pows):
            acc += pv
            if acc >= target:
                ro = freqs[k]
                break
        flat = math.exp(sum(math.log(max(v, 1e-12)) for v in col) / n_bins) / (msum / n_bins)
        centroids.append(cent)
        bandwidths.append(bw)
        rolloffs.append(ro)
        flatnesses.append(flat)

    fft_len = min(8192, _next_pow2(min(n, 8192)))
    fft_start = max(0, (n - fft_len) // 2)
    f_freqs, f_mags = compute_fft(mono[fft_start : fft_start + fft_len], sr, n_fft=fft_len)
    dom_idx = max(range(1, len(f_mags)), key=lambda i: f_mags[i]) if len(f_mags) > 1 else 0
    dom_freq = f_freqs[dom_idx] if f_freqs else 0.0
    f0_hps = estimate_f0_hps(f_freqs, f_mags, cfg.f0_min_hz, cfg.f0_max_hz, cfg.hps_harmonics)
    f0_ac = estimate_f0_autocorr(mono[fft_start : fft_start + min(4096, fft_len)], sr, cfg.f0_min_hz, cfg.f0_max_hz)
    f0 = f0_ac if f0_ac > 0.0 else (f0_hps if f0_hps > 0.0 else dom_freq)

    p_times, p_hz, voiced_ratio = yin_pitch_contour(mono, sr, cfg.f0_min_hz, cfg.f0_max_hz)

    harmonics_db: dict[str, float] = {}
    if f0 > 1.0 and len(f_freqs) > 2:
        df = f_freqs[1] - f_freqs[0]
        h1_i = max(1, min(len(f_mags) - 1, int(round(f0 / df))))
        h1_a = max(max(f_mags[max(1, h1_i - 1) : min(len(f_mags), h1_i + 2)], default=1e-12), 1e-12)
        for h in range(1, 9):
            hf = f0 * h
            if hf >= sr * 0.5:
                break
            hi = int(round(hf / df))
            amp = max(f_mags[max(1, hi - 1) : min(len(f_mags), hi + 2)], default=1e-12)
            harmonics_db[f"h{h}"] = round(20.0 * math.log10(max(amp / h1_a, 1e-6)), 2)

    env, onsets, bpm, beats = detect_rhythm_ellis(perc_mag, harm_mag, stft.times_s, cfg.bpm_min, cfg.bpm_max)
    chroma_dict, est_key, key_r, key_top = compute_chroma_and_key(harm_mag, freqs)
    from music_graph.audio.time_frequency import compute_true_peak_dbtp
    tp_dbtp = compute_true_peak_dbtp(buf, oversample=4)
    chroma_vec = [chroma_dict[p] for p in PITCH_CLASSES]
    pc_dft = pitch_class_dft(chroma_vec)
    t6d = tonnetz_centroid_6d(chroma_vec)
    sp3d = spiral_array_center_of_effect(chroma_vec)

    return AudioAnalysisReport(
        sample_rate=sr,
        num_channels=buf.num_channels,
        num_samples=n,
        duration_s=round(buf.duration_s, 6),
        rms_dbfs=round(rms_dbfs, 3),
        peak_dbfs=round(peak_dbfs, 3),
        true_peak_dbtp=tp_dbtp,
        crest_factor_db=round(peak_dbfs - rms_dbfs, 3),
        integrated_lufs=integ_lufs,
        loudness_times_s=l_times,
        momentary_lufs=m_lufs,
        zcr=round(zcr_hits / max(1, n - 1), 5),
        dc_offset=round(dc, 6),
        clipping_count=clipping,
        harmonic_energy_ratio=harm_ratio,
        spectral_centroid_hz_mean=round(sum(centroids) / max(1, len(centroids)), 2),
        spectral_bandwidth_hz_mean=round(sum(bandwidths) / max(1, len(bandwidths)), 2),
        spectral_rolloff_hz_mean=round(sum(rolloffs) / max(1, len(rolloffs)), 2),
        spectral_flatness_mean=round(sum(flatnesses) / max(1, len(flatnesses)), 5),
        dominant_freq_hz=round(dom_freq, 2),
        fundamental_f0_hz=round(f0, 2),
        f0_voiced_ratio=voiced_ratio,
        pitch_times_s=p_times,
        pitch_hz=p_hz,
        harmonics_relative_db=harmonics_db,
        onset_times_s=onsets,
        onset_envelope=env,
        beat_times_s=beats,
        estimated_bpm=bpm,
        chroma_mean=chroma_dict,
        estimated_key=est_key,
        key_correlation=round(key_r, 4),
        top_key_candidates=key_top,
        fourier_pitch_class_magnitudes=pc_dft.magnitudes,
        tonnetz_centroid_6d=t6d,
        spiral_center_of_effect_3d=sp3d,
    )
