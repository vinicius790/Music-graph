"""Music Graph v2.0: modelagem matematica musical, sintese VA/fisica, MIR/DSP e visualizacao cientifica."""

from music_graph.config import (
    DEFAULT_LOOP_SAMPLES,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_X_MAX,
    DEFAULT_X_MIN,
    DSPConfig,
    FREQ_A4,
    LAYER_ORDER,
    MIDI_A4,
    REF_FREQ_HZ,
    Y_SCALE,
    VisualConfig,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_LOOP_SAMPLES",
    "DEFAULT_X_MIN",
    "DEFAULT_X_MAX",
    "MIDI_A4",
    "FREQ_A4",
    "REF_FREQ_HZ",
    "Y_SCALE",
    "LAYER_ORDER",
    "VisualConfig",
    "DSPConfig",
]
