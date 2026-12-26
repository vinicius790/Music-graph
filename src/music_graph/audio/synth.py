"""Sintetizador DSP multicamadas (Classic PolyBLEP/RBJ + VA-Pro ZDF-SVF/PolyBLEP4/FM/Modal/FDN) em Python puro."""

from __future__ import annotations

import array
import math
import random
from dataclasses import dataclass

from music_graph.audio.io import AudioBuffer, normalize_buffer
from music_graph.audio.va_models import (
    HouseholderFDNReverb,
    ZavalishinZDFSVF,
    blep4_saw,
    circular_membrane_modes_hz,
    synthesize_karplus_strong,
)
from music_graph.math_core.mapping import midi_to_freq
from music_graph.math_core.piecewise_model import (
    kick_pitch_envelope_hz,
    snare_pitch_envelope_hz,
    vibrato_offset_y,
)
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent, ScoreProject

_TWO_PI = 2.0 * math.pi
_SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class SynthesisResult:
    """Saida da sintese: mix master estereo e stems individuais por camada."""

    mix: AudioBuffer
    stems: dict[str, AudioBuffer]


class _Biquad:
    """Filtro biquad Direct Form I (Audio EQ Cookbook - RBJ)."""

    __slots__ = ("b0", "b1", "b2", "a1", "a2", "x1", "x2", "y1", "y2")

    def __init__(self, b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> None:
        inv = 1.0 / a0
        self.b0 = b0 * inv
        self.b1 = b1 * inv
        self.b2 = b2 * inv
        self.a1 = a1 * inv
        self.a2 = a2 * inv
        self.x1 = self.x2 = self.y1 = self.y2 = 0.0

    @classmethod
    def lowpass(cls, sr: int, cutoff_hz: float, q: float = 0.7071) -> "_Biquad":
        fc = max(20.0, min(sr * 0.45, cutoff_hz))
        w0 = _TWO_PI * fc / sr
        cw, sw = math.cos(w0), math.sin(w0)
        alpha = sw / (2.0 * max(0.1, q))
        return cls((1.0 - cw) * 0.5, 1.0 - cw, (1.0 - cw) * 0.5, 1.0 + alpha, -2.0 * cw, 1.0 - alpha)

    @classmethod
    def highpass(cls, sr: int, cutoff_hz: float, q: float = 0.7071) -> "_Biquad":
        fc = max(20.0, min(sr * 0.45, cutoff_hz))
        w0 = _TWO_PI * fc / sr
        cw, sw = math.cos(w0), math.sin(w0)
        alpha = sw / (2.0 * max(0.1, q))
        return cls((1.0 + cw) * 0.5, -(1.0 + cw), (1.0 + cw) * 0.5, 1.0 + alpha, -2.0 * cw, 1.0 - alpha)

    @classmethod
    def bandpass(cls, sr: int, center_hz: float, q: float = 1.2) -> "_Biquad":
        fc = max(40.0, min(sr * 0.45, center_hz))
        w0 = _TWO_PI * fc / sr
        cw, sw = math.cos(w0), math.sin(w0)
        alpha = sw / (2.0 * max(0.1, q))
        return cls(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cw, 1.0 - alpha)

    def process(self, x: float) -> float:
        y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2
        self.x2, self.x1 = self.x1, x
        self.y2, self.y1 = self.y1, y
        return y


def _polyblep(t: float, dt: float) -> float:
    """Correcao anti-aliasing PolyBLEP de 2a ordem (Valimaki & Huovilainen, 2006)."""
    if t < dt:
        u = t / dt
        return u + u - u * u - 1.0
    if t > 1.0 - dt:
        u = (t - 1.0) / dt
        return u * u + u + u + 1.0
    return 0.0


def _blep_saw(phase: float, dt: float) -> float:
    return (2.0 * phase - 1.0) - _polyblep(phase, dt)


def _triangle(phase: float) -> float:
    return 2.0 * abs(2.0 * phase - 1.0) - 1.0


def _adsr(h: float, dur: float, attack: float, decay: float, sustain: float, release: float) -> float:
    if h < 0.0:
        return 0.0
    if h < attack:
        return h / max(1e-5, attack)
    if h < attack + decay:
        return 1.0 - (1.0 - sustain) * ((h - attack) / max(1e-5, decay))
    if h < dur:
        return sustain
    rel_t = h - dur
    if rel_t >= release:
        return 0.0
    return sustain * (1.0 - rel_t / max(1e-5, release))


def _pan_gains(pan: float) -> tuple[float, float]:
    """Lei de panning de potencia constante."""
    angle = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
    return math.cos(angle), math.sin(angle)


def _render_kick(ev: NoteEvent, sr: int, left: array.array, right: array.array, g_l: float, g_r: float, va_pro: bool = False) -> None:
    n_total = len(left)
    start_i = int(round(ev.start_s * sr))
    length_i = int(round(max(ev.duration_s, 0.34) * sr))
    f_end = max(36.0, float(midi_to_freq(ev.midi)))
    f_start = f_end * 3.8
    modes = list(circular_membrane_modes_hz(f_end).values())[1:4] if va_pro else ()
    phase = 0.0
    inv_sr = 1.0 / sr
    amp_base = ev.velocity * 0.92
    for k in range(length_i):
        idx = start_i + k
        if idx >= n_total:
            break
        h = k * inv_sr
        freq = kick_pitch_envelope_hz(h, f_start=f_start, f_end=f_end)
        phase += _TWO_PI * freq * inv_sr
        env = (1.0 - math.exp(-h / 0.002)) * math.exp(-h / 0.16)
        click = 0.28 * math.exp(-h / 0.004) * math.sin(_TWO_PI * 1600.0 * h)
        body = math.sin(phase) * 1.35 + click
        if va_pro:
            # Adiciona modos inarmonicos reais de membrana circular (Bessel J_m) no transiente inicial
            for mi, mf in enumerate(modes):
                body += (0.14 / (mi + 1)) * math.exp(-h / (0.045 / (mi + 1))) * math.sin(_TWO_PI * mf * h)
        s = math.tanh(body * env) * amp_base
        left[idx] += s * g_l
        right[idx] += s * g_r


def _render_snare(
    ev: NoteEvent, sr: int, left: array.array, right: array.array, g_l: float, g_r: float, rng: random.Random, va_pro: bool = False
) -> None:
    n_total = len(left)
    start_i = int(round(ev.start_s * sr))
    length_i = int(round(max(ev.duration_s, 0.24) * sr))
    f_end = max(150.0, float(midi_to_freq(ev.midi)))
    bp = _Biquad.bandpass(sr, center_hz=2600.0, q=0.9)
    svf = ZavalishinZDFSVF(sr, cutoff_hz=2600.0, q=1.1, drive=1.15) if va_pro else None
    modes = list(circular_membrane_modes_hz(f_end).values())[1:4] if va_pro else ()
    phase = 0.0
    inv_sr = 1.0 / sr
    amp_base = ev.velocity * 0.62
    for k in range(length_i):
        idx = start_i + k
        if idx >= n_total:
            break
        c = k * inv_sr
        freq = snare_pitch_envelope_hz(c, f_start=f_end * 2.9, f_end=f_end)
        phase += _TWO_PI * freq * inv_sr
        tone = math.sin(phase) * math.exp(-c / 0.048) * 0.65
        if va_pro:
            for mi, mf in enumerate(modes):
                tone += (0.16 / (mi + 1)) * math.exp(-c / (0.032 / (mi + 1))) * math.sin(_TWO_PI * mf * c)
            _, bp_out, _, _ = svf.process_multi(rng.uniform(-1.0, 1.0))  # type: ignore[union-attr]
            noise = bp_out * math.exp(-c / 0.085) * 1.25
        else:
            noise = bp.process(rng.uniform(-1.0, 1.0)) * math.exp(-c / 0.085) * 1.25
        s = math.tanh((tone + noise) * 1.1) * amp_base
        left[idx] += s * g_l
        right[idx] += s * g_r


def _render_hihat(
    ev: NoteEvent, sr: int, left: array.array, right: array.array, g_l: float, g_r: float, rng: random.Random, va_pro: bool = False
) -> None:
    n_total = len(left)
    start_i = int(round(ev.start_s * sr))
    tau = 0.12 if ev.open_hat else 0.026
    length_i = int(round(max(ev.duration_s, tau * 4.5) * sr))
    hp = _Biquad.highpass(sr, cutoff_hz=7200.0, q=0.8)
    svf = ZavalishinZDFSVF(sr, cutoff_hz=7400.0, q=0.95, drive=1.05) if va_pro else None
    freqs = (298.0, 412.0, 563.0, 748.0, 1082.0, 1465.0)
    phases = [0.0] * len(freqs)
    inv_sr = 1.0 / sr
    amp_base = ev.velocity * 0.34
    for k in range(length_i):
        idx = start_i + k
        if idx >= n_total:
            break
        h = k * inv_sr
        if va_pro:
            # Sintese FM inarmonica de Chowning (razao 1 : sqrt(2)) + ruido filtrado por ZDF-SVF HP
            fm_metal = math.sin(_TWO_PI * 3140.0 * h + 4.2 * math.sin(_TWO_PI * (3140.0 * _SQRT2) * h))
            raw = 0.42 * fm_metal + 0.65 * rng.uniform(-1.0, 1.0)
            _, _, hp_out, _ = svf.process_multi(raw)  # type: ignore[union-attr]
            s = hp_out * math.exp(-h / tau) * amp_base
        else:
            metal = 0.0
            for fi, ff in enumerate(freqs):
                p = phases[fi] + ff * inv_sr
                if p >= 1.0:
                    p -= 1.0
                phases[fi] = p
                metal += 1.0 if p < 0.5 else -1.0
            raw = metal * (0.35 / len(freqs)) + rng.uniform(-1.0, 1.0) * 0.72
            s = hp.process(raw) * math.exp(-h / tau) * amp_base
        left[idx] += s * g_l
        right[idx] += s * g_r


def _render_lead(ev: NoteEvent, sr: int, left: array.array, right: array.array, g_l: float, g_r: float, va_pro: bool = False) -> None:
    n_total = len(left)
    start_i = int(round(ev.start_s * sr))
    rel = 0.08
    length_i = int(round((ev.duration_s + rel) * sr))
    f_target = float(midi_to_freq(ev.midi))
    f_start = float(midi_to_freq(ev.slide_from_midi)) if ev.slide_from_midi is not None else f_target
    base_fc = min(4800.0, f_target * 5.2)
    lp = _Biquad.lowpass(sr, cutoff_hz=base_fc, q=1.8)
    svf = ZavalishinZDFSVF(sr, cutoff_hz=base_fc, q=2.1, drive=1.25) if va_pro else None
    phase = 0.0
    sub_phase = 0.0
    inv_sr = 1.0 / sr
    glide_tau = max(1e-4, min(0.055, ev.duration_s * 0.35))
    amp_base = ev.velocity * 0.42
    for k in range(length_i):
        idx = start_i + k
        if idx >= n_total:
            break
        h = k * inv_sr
        freq = f_target + (f_start - f_target) * math.exp(-h / glide_tau)
        if ev.vibrato:
            vib_semi = vibrato_offset_y(h, amp_y=0.25)
            freq *= 2.0 ** (vib_semi / 12.0)
        dt = freq * inv_sr
        phase += dt
        if phase >= 1.0:
            phase -= 1.0
        sub_phase += 0.5 * dt
        if sub_phase >= 1.0:
            sub_phase -= 1.0
        saw = blep4_saw(phase, dt) if va_pro else _blep_saw(phase, dt)
        osc = 0.72 * saw + 0.28 * math.sin(_TWO_PI * sub_phase)
        env = _adsr(h, ev.duration_s, attack=0.012, decay=0.06, sustain=0.72, release=rel)
        if va_pro:
            # Envelope dinamico de corte no ZDF-SVF (estavel sob varredura rapida!)
            if (k & 7) == 0:
                svf.set_params(base_fc * (0.65 + 0.85 * math.exp(-h / 0.14)), q=2.1)  # type: ignore[union-attr]
            lp_out, _, _, _ = svf.process_multi(osc)  # type: ignore[union-attr]
            s = lp_out * env * amp_base
        else:
            s = lp.process(osc) * env * amp_base
        left[idx] += s * g_l
        right[idx] += s * g_r


def _render_strings(ev: NoteEvent, sr: int, left: array.array, right: array.array, g_l: float, g_r: float, va_pro: bool = False) -> None:
    n_total = len(left)
    start_i = int(round(ev.start_s * sr))
    rel = 0.22
    length_i = int(round((ev.duration_s + rel) * sr))
    f_base = float(midi_to_freq(ev.midi))
    detunes = (-7.0, 0.0, 7.0)
    phases = [0.0, 0.33, 0.67]
    lp_l = _Biquad.lowpass(sr, cutoff_hz=2300.0, q=0.7)
    lp_r = _Biquad.lowpass(sr, cutoff_hz=2300.0, q=0.7)
    svf_l = ZavalishinZDFSVF(sr, cutoff_hz=2400.0, q=0.85, drive=1.08) if va_pro else None
    svf_r = ZavalishinZDFSVF(sr, cutoff_hz=2400.0, q=0.85, drive=1.08) if va_pro else None
    ks_pluck = (
        synthesize_karplus_strong(f_base, min(0.45, ev.duration_s), sr, decay=0.994, seed=int(ev.midi) + 17)
        if va_pro
        else ()
    )
    inv_sr = 1.0 / sr
    amp_base = ev.velocity * 0.24
    for k in range(length_i):
        idx = start_i + k
        if idx >= n_total:
            break
        h = k * inv_sr
        vib_ratio = 2.0 ** (vibrato_offset_y(h, amp_y=0.18) / 12.0) if ev.vibrato else 1.0
        o_l = 0.0
        o_r = 0.0
        for vi, cents in enumerate(detunes):
            freq = f_base * (2.0 ** (cents / 1200.0)) * vib_ratio
            dt = freq * inv_sr
            p = phases[vi] + dt
            if p >= 1.0:
                p -= 1.0
            phases[vi] = p
            val = blep4_saw(p, dt) if va_pro else _blep_saw(p, dt)
            o_l += val * (0.45 if vi == 0 else (0.33 if vi == 1 else 0.22))
            o_r += val * (0.22 if vi == 0 else (0.33 if vi == 1 else 0.45))
        if va_pro and k < len(ks_pluck):
            o_l += 0.14 * ks_pluck[k]
            o_r += 0.14 * ks_pluck[k]
        env = _adsr(h, ev.duration_s, attack=0.11, decay=0.15, sustain=0.80, release=rel)
        if va_pro:
            yl, _, _, _ = svf_l.process_multi(o_l)  # type: ignore[union-attr]
            yr, _, _, _ = svf_r.process_multi(o_r)  # type: ignore[union-attr]
            left[idx] += yl * env * amp_base * g_l
            right[idx] += yr * env * amp_base * g_r
        else:
            left[idx] += lp_l.process(o_l) * env * amp_base * g_l
            right[idx] += lp_r.process(o_r) * env * amp_base * g_r


def _render_synth(ev: NoteEvent, sr: int, left: array.array, right: array.array, g_l: float, g_r: float, va_pro: bool = False) -> None:
    n_total = len(left)
    start_i = int(round(ev.start_s * sr))
    rel = 0.12
    length_i = int(round((ev.duration_s + rel) * sr))
    f0 = float(midi_to_freq(ev.midi))
    fc = min(3200.0, f0 * (3.8 if ev.voice == 0 else 4.5))
    lp = _Biquad.lowpass(sr, cutoff_hz=fc, q=1.0)
    svf = ZavalishinZDFSVF(sr, cutoff_hz=fc, q=1.2, drive=1.12) if va_pro else None
    pan_v = -0.22 if ev.voice == 0 else 0.22
    pl, pr = _pan_gains(pan_v)
    phase = 0.0
    inv_sr = 1.0 / sr
    amp_base = ev.velocity * (0.36 if ev.voice == 0 else 0.26)
    for k in range(length_i):
        idx = start_i + k
        if idx >= n_total:
            break
        h = k * inv_sr
        dt = f0 * inv_sr
        phase += dt
        if phase >= 1.0:
            phase -= 1.0
        saw = blep4_saw(phase, dt) if va_pro else _blep_saw(phase, dt)
        osc = 0.58 * _triangle(phase) + 0.42 * saw
        env = _adsr(h, ev.duration_s, attack=0.025, decay=0.08, sustain=0.75, release=rel)
        if va_pro:
            ylp, _, _, _ = svf.process_multi(osc)  # type: ignore[union-attr]
            s = ylp * env * amp_base
        else:
            s = lp.process(osc) * env * amp_base
        left[idx] += s * g_l * pl
        right[idx] += s * g_r * pr


def _render_layer(layer: InstrumentLayer, sr: int, n_samples: int, seed: int, va_pro: bool = False) -> AudioBuffer:
    left = array.array("d", [0.0]) * n_samples
    right = array.array("d", [0.0]) * n_samples
    g_l, g_r = _pan_gains(layer.pan)
    g_l *= layer.gain
    g_r *= layer.gain
    rng = random.Random(seed)
    for ev in layer.events:
        if layer.name == "KICK":
            _render_kick(ev, sr, left, right, g_l, g_r, va_pro=va_pro)
        elif layer.name == "SNARE":
            _render_snare(ev, sr, left, right, g_l, g_r, rng, va_pro=va_pro)
        elif layer.name == "HI-HAT":
            _render_hihat(ev, sr, left, right, g_l, g_r, rng, va_pro=va_pro)
        elif layer.name == "LEAD":
            _render_lead(ev, sr, left, right, g_l, g_r, va_pro=va_pro)
        elif layer.name == "STRINGS":
            _render_strings(ev, sr, left, right, g_l, g_r, va_pro=va_pro)
        else:
            _render_synth(ev, sr, left, right, g_l, g_r, va_pro=va_pro)
    return AudioBuffer(sample_rate=sr, channels=(list(left), list(right)))


def synthesize_score(
    score: ScoreProject,
    target_peak_dbfs: float = -1.0,
    seed: int = 2026,
    engine: str = "classic",
    reverb_wet: float = 0.0,
    reverb_t60_s: float = 1.35,
) -> SynthesisResult:
    """Sintetiza todas as camadas de `score` em stems estereo e mix master normalizado.

    `engine`: `"classic"` (PolyBLEP2 + RBJ Biquad) ou `"va_pro"` (PolyBLEP4 + ZDF-SVF + FM + Modal + Karplus-Strong).
    `reverb_wet`: mistura (0..1) do reverberador estereo Householder FDN de 8 canais no barramento master.
    """
    if engine not in ("classic", "va_pro"):
        raise ValueError("engine deve ser 'classic' ou 'va_pro'.")
    va_pro = engine == "va_pro"
    sr = score.sample_rate
    n = score.loop_samples
    mix_l = array.array("d", [0.0]) * n
    mix_r = array.array("d", [0.0]) * n
    stems: dict[str, AudioBuffer] = {}

    for idx, layer in enumerate(score.layers):
        stem = _render_layer(layer, sr, n, seed + idx * 97, va_pro=va_pro)
        stems[layer.name] = stem
        sl, sr_ch = stem.channels[0], stem.channels[1]
        for i in range(n):
            mix_l[i] += sl[i]
            mix_r[i] += sr_ch[i]

    raw_mix = AudioBuffer(sample_rate=sr, channels=(list(mix_l), list(mix_r)))
    if reverb_wet > 0.0:
        fdn = HouseholderFDNReverb(sample_rate=sr, rt60_s=reverb_t60_s)
        raw_mix = fdn.process_stereo(raw_mix, wet_mix=min(1.0, reverb_wet))

    mix = normalize_buffer(raw_mix, target_peak_dbfs=target_peak_dbfs)
    return SynthesisResult(mix=mix, stems=stems)
