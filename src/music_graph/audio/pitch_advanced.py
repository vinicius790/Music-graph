"""Rastreadores avancados de frequencia fundamental f0 (Capitulo 5.5): pYIN (HMM/Viterbi) e SWIPE'."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from music_graph.audio.dsp import _fft_radix2, _next_pow2, hann_window

_PRIMES = (1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)


@dataclass(frozen=True)
class PitchTrackResult:
    """Contorno temporal de frequencia fundamental com probabilidade de vozeamento."""

    times_s: list[float]
    f0_hz: list[float]          # 0.0 quando nao-vozeado
    voiced_prob: list[float]    # [0.0, 1.0]
    median_f0_hz: float
    voiced_ratio: float
    algorithm: str


def _beta_pdf(x: float, alpha: float = 2.0, beta: float = 18.0) -> float:
    """Densidade Beta(alpha, beta) nao normalizada para amostragem de limiares pYIN."""
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return (x ** (alpha - 1.0)) * ((1.0 - x) ** (beta - 1.0))


def pyin_pitch_contour(
    samples: Sequence[float],
    sample_rate: int,
    fmin_hz: float = 60.0,
    fmax_hz: float = 1000.0,
    frame_length: int = 2048,
    hop_length: int = 512,
    bins_per_semitone: int = 2,
) -> PitchTrackResult:
    """pYIN probabilistico (Mauch & Dixon, 2014): limiares Beta + decodificacao global HMM/Viterbi."""
    n_s = len(samples)
    if n_s < 64:
        return PitchTrackResult([], [], [], 0.0, 0.0, "pYIN")

    w_len = min(frame_length, n_s)
    half_w = w_len // 2
    tau_min = max(2, int(sample_rate / max(1.0, fmax_hz)))
    tau_max = min(half_w - 2, int(sample_rate / max(1.0, fmin_hz)))
    if tau_max <= tau_min + 2:
        return PitchTrackResult([], [], [], 0.0, 0.0, "pYIN")

    # Grade logaritmica de estados de altura vozeados + 1 estado final nao-vozeado
    m_min = 69.0 + 12.0 * math.log2(fmin_hz / 440.0)
    m_max = 69.0 + 12.0 * math.log2(fmax_hz / 440.0)
    n_pitch_states = max(12, int(round((m_max - m_min) * bins_per_semitone)) + 1)
    state_freqs = [440.0 * (2.0 ** ((m_min + i / bins_per_semitone - 69.0) / 12.0)) for i in range(n_pitch_states)]
    unvoiced_state = n_pitch_states
    n_states = n_pitch_states + 1

    # Distribuicao discreta de limiares Beta(2, 18) em [0.01, 0.50]
    thresholds = [0.01 + 0.01 * k for k in range(50)]
    th_w = [_beta_pdf(t, 2.0, 18.0) for t in thresholds]
    th_sum = sum(th_w) or 1.0
    th_w = [w / th_sum for w in th_w]

    starts = list(range(0, max(1, n_s - w_len + 1), max(64, hop_length)))
    times = [(st + 0.5 * w_len) / sample_rate for st in starts]
    n_frames = len(starts)

    # 1. Emissoes probabilisticas por quadro a partir dos vales da CMNDF
    obs_log_probs: list[list[float]] = []
    frame_vp: list[float] = []
    stride = 2 if half_w >= 512 else 1

    for st in starts:
        frame = samples[st : st + w_len]
        rms = math.sqrt(sum(v * v for v in frame) / max(1, len(frame)))
        if rms < 1e-4:
            lp = [-18.0] * n_pitch_states + [0.0]
            obs_log_probs.append(lp)
            frame_vp.append(0.0)
            continue

        # CMNDF YIN
        d_vals = [0.0] * (tau_max + 1)
        cmndf = [1.0] * (tau_max + 1)
        run_sum = 0.0
        for tau in range(1, tau_max + 1):
            acc = 0.0
            for j in range(0, half_w, stride):
                diff = frame[j] - frame[j + tau]
                acc += diff * diff
            d_vals[tau] = acc
            run_sum += acc
            cmndf[tau] = (acc * tau / run_sum) if run_sum > 1e-18 else 1.0

        # Encontra todos os minimos locais de CMNDF e integra probabilidade sob Beta(2,18)
        state_prob = [1e-6] * n_pitch_states
        total_voiced = 0.0
        for tau in range(tau_min + 1, tau_max):
            v = cmndf[tau]
            if v <= cmndf[tau - 1] and v < cmndf[tau + 1] and v < 0.50:
                # Peso Beta de todos os limiares theta > v onde este vale e aceito
                p_mass = sum(w for th, w in zip(thresholds, th_w) if th >= v)
                # Penaliza ligeiramente lags muito grandes se ja houver um vale profundo anterior
                if p_mass > 1e-5:
                    denom = cmndf[tau - 1] - 2.0 * v + cmndf[tau + 1]
                    delta = 0.5 * (cmndf[tau - 1] - cmndf[tau + 1]) / denom if abs(denom) > 1e-12 else 0.0
                    f_cand = sample_rate / max(1.0, tau + max(-0.5, min(0.5, delta)))
                    if fmin_hz <= f_cand <= fmax_hz:
                        m_cand = 69.0 + 12.0 * math.log2(f_cand / 440.0)
                        idx = max(0, min(n_pitch_states - 1, int(round((m_cand - m_min) * bins_per_semitone))))
                        # Aplica peso favorecendo o primeiro minimo forte (evita sub-harmonicos)
                        bonus = 1.0 if total_voiced < 0.25 else 0.35
                        contrib = p_mass * bonus
                        state_prob[idx] += contrib
                        total_voiced += contrib

        v_prob = min(0.98, total_voiced / (total_voiced + 0.15)) if total_voiced > 0.0 else 0.02
        p_norm = sum(state_prob)
        probs = [(p / p_norm) * v_prob for p in state_prob] + [max(0.02, 1.0 - v_prob)]
        obs_log_probs.append([math.log(max(p, 1e-12)) for p in probs])
        frame_vp.append(round(v_prob, 4))

    # 2. Decodificacao global Viterbi HMM (transicoes suaves em semitons + mudanca vozeado/nao-vozeado)
    dp = [[-1e18] * n_states for _ in range(n_frames)]
    back = [[0] * n_states for _ in range(n_frames)]
    for s in range(n_states):
        dp[0][s] = obs_log_probs[0][s]

    max_jump = max(3, 5 * bins_per_semitone)
    log_switch_vu = math.log(0.05)
    log_stay_u = math.log(0.92)
    log_switch_uv = math.log(0.08 / n_pitch_states)

    for fi in range(1, n_frames):
        prev = dp[fi - 1]
        cur = dp[fi]
        obs = obs_log_probs[fi]
        # Melhor transicao para cada estado de altura vozeado
        for s in range(n_pitch_states):
            best_val = prev[unvoiced_state] + log_switch_uv
            best_p = unvoiced_state
            lo_p = max(0, s - max_jump)
            hi_p = min(n_pitch_states - 1, s + max_jump)
            for p in range(lo_p, hi_p + 1):
                dist = abs(s - p)
                trans = -0.35 * dist - 0.05  # Prior exponencial favorecendo continuidade melodica
                cand = prev[p] + trans
                if cand > best_val:
                    best_val = cand
                    best_p = p
            cur[s] = best_val + obs[s]
            back[fi][s] = best_p
        # Estado nao-vozeado
        best_u = prev[unvoiced_state] + log_stay_u
        best_up = unvoiced_state
        for p in range(n_pitch_states):
            cand = prev[p] + log_switch_vu
            if cand > best_u:
                best_u = cand
                best_up = p
        cur[unvoiced_state] = best_u + obs[unvoiced_state]
        back[fi][unvoiced_state] = best_up

    # Backtracking
    states = [0] * n_frames
    states[-1] = max(range(n_states), key=lambda s: dp[-1][s])
    for fi in range(n_frames - 1, 0, -1):
        states[fi - 1] = back[fi][states[fi]]

    f0_out = [round(state_freqs[s], 2) if s < n_pitch_states else 0.0 for s in states]
    voiced_vals = sorted(f for f in f0_out if f > 0.0)
    med = voiced_vals[len(voiced_vals) // 2] if voiced_vals else 0.0
    v_ratio = len(voiced_vals) / max(1, n_frames)
    return PitchTrackResult(times, f0_out, frame_vp, round(med, 2), round(v_ratio, 4), "pYIN")


def swipe_pitch_contour(
    samples: Sequence[float],
    sample_rate: int,
    fmin_hz: float = 65.0,
    fmax_hz: float = 1000.0,
    n_fft: int = 2048,
    hop_length: int = 512,
    strength_threshold: float = 0.22,
) -> PitchTrackResult:
    """SWIPE' (Camacho & Harris, 2008): nucleo cossenoidal de harmonicos primos sobre sqrt(|X(f)|)."""
    n_fft = _next_pow2(max(512, n_fft))
    sig = list(samples) + ([0.0] * max(0, n_fft - len(samples)))
    n_s = len(sig)
    win = hann_window(n_fft)
    starts = list(range(0, n_s - n_fft + 1, max(64, hop_length))) or [0]
    times = [(st + 0.5 * n_fft) / sample_rate for st in starts]
    n_bins = n_fft // 2 + 1
    df = sample_rate / n_fft

    # Grade de candidatos f0 em passos de 1/4 de semitom (48/oitava)
    m_min = 69.0 + 12.0 * math.log2(fmin_hz / 440.0)
    m_max = 69.0 + 12.0 * math.log2(fmax_hz / 440.0)
    n_cands = max(24, int(round((m_max - m_min) * 4)) + 1)
    cand_freqs = [440.0 * (2.0 ** ((m_min + i * 0.25 - 69.0) / 12.0)) for i in range(n_cands)]

    # Pre-computa nucleos esparsos psi_{f0}(f) nos harmonicos primos {1, 2, 3, 5, 7, ...}
    max_f = min(sample_rate * 0.45, 5000.0)
    kernels: list[list[tuple[int, float]]] = []
    for f0 in cand_freqs:
        pts: list[tuple[int, float]] = []
        norm_pos = 0.0
        for p in _PRIMES:
            fp = p * f0
            if fp > max_f:
                break
            k_lo = max(1, int(math.floor((fp - 0.5 * f0) / df)))
            k_hi = min(n_bins - 1, int(math.ceil((fp + 0.5 * f0) / df)))
            w_env = 1.0 / math.sqrt(fp)
            for k in range(k_lo, k_hi + 1):
                q = (k * df) / f0
                dist = abs(q - p)
                if dist < 0.25:
                    val = math.cos(2.0 * math.pi * (q - p)) * w_env
                    pts.append((k, val))
                    norm_pos += val * val
                elif dist < 0.75:
                    val = 0.5 * math.cos(2.0 * math.pi * (q - p)) * w_env
                    pts.append((k, val))
        scale = 1.0 / math.sqrt(max(norm_pos, 1e-12))
        kernels.append([(k, v * scale) for k, v in pts])

    f0_out: list[float] = []
    strengths: list[float] = []
    re = [0.0] * n_fft
    im = [0.0] * n_fft

    for st in starts:
        for r in range(n_fft):
            re[r] = sig[st + r] * win[r]
            im[r] = 0.0
        _fft_radix2(re, im)
        sqrt_mag = [math.sqrt(math.hypot(re[k], im[k])) for k in range(n_bins)]
        spec_norm = math.sqrt(sum(m * m for m in sqrt_mag[1:])) or 1.0
        inv_sn = 1.0 / spec_norm

        best_s = -1e9
        best_f = 0.0
        for f0, kern in zip(cand_freqs, kernels):
            sc = sum(sqrt_mag[k] * w for k, w in kern) * inv_sn
            if sc > best_s:
                best_s = sc
                best_f = f0
        clamped = max(0.0, min(1.0, best_s))
        strengths.append(round(clamped, 4))
        f0_out.append(round(best_f, 2) if clamped >= strength_threshold else 0.0)

    voiced_vals = sorted(f for f in f0_out if f > 0.0)
    med = voiced_vals[len(voiced_vals) // 2] if voiced_vals else 0.0
    v_ratio = len(voiced_vals) / max(1, len(f0_out))
    return PitchTrackResult(times, f0_out, strengths, round(med, 2), round(v_ratio, 4), "SWIPE'")
