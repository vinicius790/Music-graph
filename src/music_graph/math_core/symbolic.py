"""Verificacao matematica (numerica exata + SymPy opcional) e formulas LaTeX."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from music_graph.config import (
    DEFAULT_LOOP_SAMPLES,
    DEFAULT_SAMPLE_RATE,
    FREQ_A4,
    MIDI_A4,
    REF_FREQ_HZ,
    Y_SCALE,
)
from music_graph.math_core.mapping import (
    implied_bpm,
    midi_to_y,
    sample_to_x,
    x_to_sample,
    y_to_freq,
    y_to_midi,
)


@dataclass(frozen=True)
class SymbolicAuditReport:
    """Resultado consolidado da auditoria matematica."""

    sympy_available: bool
    inverse_residual_ok: bool
    freq_equivalence_ok: bool
    sample_wrap_ok: bool
    kick_tau_s: float
    snare_tau_s: float
    implied_bpm_value: float
    semitone_step_y: float
    octave_step_y: float
    latex_formulas: dict[str, str]
    details: dict[str, Any]


def run_math_audit() -> SymbolicAuditReport:
    """Executa auditoria numerica de alta precisao e verificacao simbolica (se SymPy estiver disponivel)."""
    semitone_step_y = math.log(2.0) / (12.0 * Y_SCALE)
    octave_step_y = math.log(2.0) / Y_SCALE
    kick_tau_s = 90.0 / 1000.0
    snare_tau_s = 1.0 / 135.0
    bpm_val = implied_bpm(DEFAULT_LOOP_SAMPLES, DEFAULT_SAMPLE_RATE, 8.0)

    # Checagem numerica em grade densa [0, 127].
    max_midi_err = 0.0
    max_freq_rel_err = 0.0
    for i in range(255):
        m = (i / 254.0) * 127.0
        yv = float(midi_to_y(m))
        m_rec = float(y_to_midi(yv))
        max_midi_err = max(max_midi_err, abs(m_rec - m))
        f_dir = FREQ_A4 * (2.0 ** ((m - MIDI_A4) / 12.0))
        f_y = float(y_to_freq(yv))
        max_freq_rel_err = max(max_freq_rel_err, abs(f_y - f_dir) / f_dir)

    wrap_ok = (
        x_to_sample(-8.0) == 0
        and x_to_sample(8.0) == 0
        and abs(float(sample_to_x(0)) - (-8.0)) < 1e-12
    )

    latex_formulas = {
        "sample_map": r"n(x) = \left\lfloor \frac{(x+8)\cdot 237526}{16} + 0.5 \right\rfloor \bmod 237526",
        "pitch_map": r"P(m) = \frac{\ln(440/178.75) + (m-69)\frac{\ln 2}{12}}{0.45}",
        "pitch_inverse": r"m(y) = 69 + \frac{12}{\ln 2}\left(0.45y - \ln\!\frac{440}{178.75}\right)",
        "freq_from_y": r"f(y) = 178.75\,e^{0.45y}",
        "kick_env": r"e^{-1000 h / 90}",
        "snare_env": r"e^{-135 c}",
        "vibrato": r"v(h) = 0.16\sin(2\pi \cdot 5.2 h)\min\!\left(1, \frac{h}{0.5}\right)",
    }

    details: dict[str, Any] = {
        "max_midi_roundtrip_error": max_midi_err,
        "max_freq_relative_error": max_freq_rel_err,
        "y_at_a4_69": float(midi_to_y(69.0)),
        "freq_at_y0_hz": float(y_to_freq(0.0)),
        "loop_duration_s": DEFAULT_LOOP_SAMPLES / DEFAULT_SAMPLE_RATE,
        "ref_freq_hz": REF_FREQ_HZ,
        "analytic_dP_dm": semitone_step_y,
        "analytic_kick_deriv_at_0": -1000.0 / 90.0,
        "analytic_snare_deriv_at_0": -135.0,
    }

    sympy_ok = False
    inv_ok = max_midi_err < 1e-12
    freq_ok = max_freq_rel_err < 1e-12

    try:
        import sympy as sp  # type: ignore[import-not-found]

        m, y, h, c = sp.symbols("m y h c", real=True)
        a4 = sp.Rational(440, 1)
        fref = sp.Rational(17875, 100)
        yscale = sp.Rational(45, 100)
        p_expr = (sp.log(a4 / fref) + (m - 69) * sp.log(2) / 12) / yscale
        p_inv = 69 + (12 / sp.log(2)) * (yscale * y - sp.log(a4 / fref))
        f_from_m = a4 * 2 ** ((m - 69) / 12)
        f_from_p = fref * sp.exp(yscale * p_expr)

        inv_res = sp.simplify(p_inv.subs(y, p_expr) - m)
        freq_ratio = sp.simplify(f_from_p / f_from_m)
        sympy_ok = True
        inv_ok = inv_ok and (inv_res == 0)
        freq_ok = freq_ok and (freq_ratio == 1)
        details.update(
            {
                "sympy_inverse_residual": str(inv_res),
                "sympy_freq_ratio": str(freq_ratio),
                "sympy_dP_dm": str(sp.simplify(sp.diff(p_expr, m))),
                "sympy_kick_deriv": str(sp.simplify(sp.diff(sp.exp(-sp.Rational(1000, 90) * h), h))),
                "sympy_snare_deriv": str(sp.simplify(sp.diff(sp.exp(-135 * c), c))),
            }
        )
    except ImportError:
        details["sympy_note"] = "SymPy opcional nao instalado; auditoria numerica exata executada."

    return SymbolicAuditReport(
        sympy_available=sympy_ok,
        inverse_residual_ok=inv_ok,
        freq_equivalence_ok=freq_ok,
        sample_wrap_ok=wrap_ok,
        kick_tau_s=kick_tau_s,
        snare_tau_s=snare_tau_s,
        implied_bpm_value=bpm_val,
        semitone_step_y=semitone_step_y,
        octave_step_y=octave_step_y,
        latex_formulas=latex_formulas,
        details=details,
    )
