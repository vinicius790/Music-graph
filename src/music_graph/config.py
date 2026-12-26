"""Constantes oficiais, paletas e configuracoes imutaveis do projeto."""

from __future__ import annotations

from dataclasses import dataclass

# Constantes matematicas e temporais demonstradas no video de referencia.
DEFAULT_SAMPLE_RATE: int = 48_000
DEFAULT_LOOP_SAMPLES: int = 237_526  # ~4.9484583 s (2 compassos 4/4 a ~97.00 BPM)
DEFAULT_X_MIN: float = -8.0
DEFAULT_X_MAX: float = 8.0
MIDI_A4: float = 69.0
FREQ_A4: float = 440.0
REF_FREQ_HZ: float = 178.75
Y_SCALE: float = 0.45

# Constantes dos envelopes demonstrados.
KICK_PITCH_DECAY_RATE: float = 1000.0 / 90.0  # exp(-1000 * h / 90) => tau = 90 ms
SNARE_PITCH_DECAY_RATE: float = 135.0  # exp(-135 * c) => tau ~ 7.41 ms
VIBRATO_AMP_Y: float = 0.16  # 0.16 * sin(2*pi*5.2*h) * min(1, h/0.5)
VIBRATO_FREQ_HZ: float = 5.2
VIBRATO_RAMP_S: float = 0.5

# Ordem canonica das camadas musicais do video.
LAYER_ORDER: tuple[str, ...] = (
    "LEAD",
    "KICK",
    "SNARE",
    "HI-HAT",
    "STRINGS",
    "SYNTH",
)
VALID_LAYERS: frozenset[str] = frozenset(LAYER_ORDER)

# Ticks logaritmicos da Imagem 1 (espectrograma magma).
SPECTROGRAM_HZ_TICKS: tuple[int, ...] = (0, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
STEREO_DB_TICKS: tuple[tuple[float, str], ...] = (
    (10.0 ** (-3.0 / 20.0), "-3"),
    (10.0 ** (-6.0 / 20.0), "-6"),
    (10.0 ** (-15.0 / 20.0), "-15"),
    (10.0 ** (-30.0 / 20.0), "-30"),
    (0.0, "-inf"),
    (-10.0 ** (-30.0 / 20.0), "-30"),
    (-10.0 ** (-15.0 / 20.0), "-15"),
    (-10.0 ** (-6.0 / 20.0), "-6"),
    (-10.0 ** (-3.0 / 20.0), "-3"),
)

# Paletas fieis as referencias.
DESMOS_BG: str = "#FFFFFF"
DESMOS_INK: str = "#000000"
DESMOS_HALO: str = "#808080"
DESMOS_WATERMARK: str = "#9A9A9A"

STEREO_WAVE_MINT: str = "#87E8BC"
OSCILLOSCOPE_BG: str = "#000000"
OSCILLOSCOPE_GRID: str = "#0F3D1E"
OSCILLOSCOPE_CYAN: str = "#00F5FF"
OSCILLOSCOPE_BLUE: str = "#2B6CFF"
OSCILLOSCOPE_PLAYHEAD: str = "#FF2A2A"


@dataclass(frozen=True)
class VisualConfig:
    """Parametros de renderizacao compartilhados pelos modulos `viz`."""

    title: str = "math functions you can hear"
    watermark: str = "music-graph"
    social_tag: str = ""
    width_px: int = 720
    height_px: int = 1280
    dpi: int = 100
    spectrogram_min_db: float = -80.0
    spectrogram_max_db: float = 0.0
    animation_fps: int = 12
    animation_frames_per_section: int = 18
    curve_resolution: int = 1200


@dataclass(frozen=True)
class DSPConfig:
    """Parametros padrao para STFT, FFT e extracao de descritores musicais."""

    n_fft: int = 2048
    hop_length: int = 256
    window: str = "hann"
    min_db: float = -80.0
    hps_harmonics: int = 4
    f0_min_hz: float = 55.0
    f0_max_hz: float = 1200.0
    bpm_min: float = 60.0
    bpm_max: float = 200.0
