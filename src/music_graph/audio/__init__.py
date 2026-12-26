"""Subpacote de audio, sintese VA/fisica, MIDI SMF e analise DSP/MIR v2.0."""

from music_graph.audio.dsp import (
    AudioAnalysisReport,
    STFTResult,
    analyze_audio,
    compute_chroma_and_key,
    compute_fft,
    compute_loudness_lufs,
    compute_stft,
    detect_rhythm_ellis,
    estimate_f0_autocorr,
    estimate_f0_hps,
    hann_window,
    hpss_split,
    yin_pitch_contour,
)
from music_graph.audio.io import AudioBuffer, normalize_buffer, read_audio, write_audio
from music_graph.audio.midi_loader import load_midi_to_score, write_simple_midi
from music_graph.audio.pitch_advanced import PitchTrackResult, pyin_pitch_contour, swipe_pitch_contour
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import SynthesisResult, synthesize_score
from music_graph.audio.time_frequency import (
    CQTResult,
    SynchrosqueezedResult,
    blackman_harris_window,
    compute_cqt,
    compute_synchrosqueezed_stft,
    compute_true_peak_dbtp,
    compute_vqt,
    dtw_align_chroma,
    kaiser_window,
    reconstruct_sst_mode,
)
from music_graph.audio.va_models import (
    HouseholderFDNReverb,
    ZavalishinZDFSVF,
    bessel_jn,
    blep4_saw,
    blit_impulse,
    carson_fm_bandwidth_hz,
    circular_membrane_modes_hz,
    polyblep4,
    synthesize_fm_operator,
    synthesize_karplus_strong,
    synthesize_modal_drum,
)
