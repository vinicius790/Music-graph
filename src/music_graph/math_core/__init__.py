"""Subpacote matematico, psicoacustico, musicologico e tonal do `music_graph` v2.0."""

from music_graph.math_core.mapping import (
    freq_to_midi,
    freq_to_y,
    implied_bpm,
    midi_to_freq,
    midi_to_note_name,
    midi_to_y,
    note_name_to_midi,
    sample_to_x,
    time_to_x,
    x_to_sample,
    x_to_time,
    y_to_freq,
    y_to_midi,
)
from music_graph.math_core.piecewise_model import (
    CurveEvaluation,
    EquationLine,
    active_events_at_time,
    build_equation_lines,
    evaluate_event_y,
    evaluate_layer_curves,
    format_desmos_piecewise_string,
    kick_pitch_envelope_hz,
    snare_pitch_envelope_hz,
    vibrato_offset_y,
)
from music_graph.math_core.psychoacoustics import (
    JUST_5_LIMIT_RATIOS,
    JUST_7_LIMIT_RATIOS,
    PYTHAGOREAN_COMMA_CENTS,
    SYNTONIC_COMMA_CENTS,
    bark_to_hz,
    cents_between,
    cents_to_y_delta,
    edo_step_to_freq,
    erb_bandwidth_hz,
    erb_rate_to_hz,
    hz_to_bark,
    hz_to_erb_rate,
    hz_to_mel_htk,
    hz_to_mel_slaney,
    iso226_equal_loudness_spl,
    iso226_spl_to_phon,
    just_intonation_7_limit_freq,
    just_intonation_freq,
    meantone_quarter_comma_freq,
    mel_htk_to_hz,
    mel_slaney_to_hz,
    pythagorean_freq,
    shift_by_cents,
    werckmeister_iii_freq,
)
from music_graph.math_core.score_schema import InstrumentLayer, NoteEvent, ScoreProject
from music_graph.math_core.symbolic import SymbolicAuditReport, run_math_audit
from music_graph.math_core.theory import PITCH_CLASSES, SymbolicAnalysis, analyze_score, rank_keys
from music_graph.math_core.tonal_spaces import (
    PitchClassDFTResult,
    apply_neo_riemannian_plr,
    harmonic_change_detection_function,
    pitch_class_dft,
    spiral_array_center_of_effect,
    spiral_array_pitch_3d,
    tonnetz_centroid_6d,
)
