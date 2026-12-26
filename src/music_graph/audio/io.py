"""Leitura e escrita de audio WAV (PCM 16/24-bit e float32) em Python puro + SoundFile opcional."""

from __future__ import annotations

import array
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class AudioBuffer:
    """Sinal de audio normalizado em [-1.0, 1.0] como canais float (`left`, `right`, ...)."""

    sample_rate: int
    channels: tuple[list[float], ...]

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate deve ser positivo.")
        if not self.channels:
            raise ValueError("AudioBuffer precisa de ao menos 1 canal.")
        length = len(self.channels[0])
        if any(len(ch) != length for ch in self.channels):
            raise ValueError("Todos os canais devem ter o mesmo numero de amostras.")

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    @property
    def num_samples(self) -> int:
        return len(self.channels[0])

    @property
    def duration_s(self) -> float:
        return self.num_samples / self.sample_rate

    def to_mono(self) -> list[float]:
        """Retorna soma media de todos os canais."""
        if self.num_channels == 1:
            return list(self.channels[0])
        inv = 1.0 / self.num_channels
        n = self.num_samples
        return [sum(ch[i] for ch in self.channels) * inv for i in range(n)]

    def to_stereo(self) -> tuple[list[float], list[float]]:
        """Retorna par (L, R), duplicando mono quando necessario."""
        if self.num_channels == 1:
            return list(self.channels[0]), list(self.channels[0])
        return list(self.channels[0]), list(self.channels[1])


def normalize_stereo(
    left: Sequence[float],
    right: Sequence[float],
    target_peak_dbfs: float = -1.0,
) -> AudioBuffer:
    """Normaliza um par estereo para o pico desejado em dBFS sem clipping."""
    raise ValueError("Use AudioBuffer(sample_rate, (left, right)) e normalize_buffer().")


def normalize_buffer(buf: AudioBuffer, target_peak_dbfs: float = -1.0) -> AudioBuffer:
    """Normaliza todos os canais pelo pico global em dBFS."""
    peak = 0.0
    for ch in buf.channels:
        for v in ch:
            av = abs(v)
            if av > peak:
                peak = av
    if peak <= 1e-12:
        return buf
    target_lin = 10.0 ** (target_peak_dbfs / 20.0)
    gain = target_lin / peak
    new_channels = tuple([max(-1.0, min(1.0, v * gain)) for v in ch] for ch in buf.channels)
    return AudioBuffer(sample_rate=buf.sample_rate, channels=new_channels)


def _clamp(x: float) -> float:
    return -1.0 if x < -1.0 else (1.0 if x > 1.0 else x)


def _write_wav_float32(path: Path, buf: AudioBuffer) -> None:
    """Grava WAV IEEE Float 32-bit (format tag = 3) sem dependencias externas."""
    n_ch = buf.num_channels
    n_s = buf.num_samples
    sr = buf.sample_rate
    block_align = n_ch * 4
    byte_rate = sr * block_align
    data_size = n_s * block_align

    interleaved = array.array("f")
    chs = buf.channels
    for i in range(n_s):
        for c in range(n_ch):
            interleaved.append(_clamp(chs[c][i]))
    raw = interleaved.tobytes()

    with path.open("wb") as fh:
        fh.write(b"RIFF")
        fh.write(struct.pack("<I", 36 + data_size))
        fh.write(b"WAVE")
        fh.write(b"fmt ")
        fh.write(struct.pack("<IHHIIHH", 16, 3, n_ch, sr, byte_rate, block_align, 32))
        fh.write(b"data")
        fh.write(struct.pack("<I", data_size))
        fh.write(raw)


def _read_wav_float32(data: bytes, n_ch: int, sr: int) -> AudioBuffer:
    arr = array.array("f")
    arr.frombytes(data)
    n_s = len(arr) // n_ch
    channels = tuple([float(arr[i * n_ch + c]) for i in range(n_s)] for c in range(n_ch))
    return AudioBuffer(sample_rate=sr, channels=channels)


def write_audio(path: str | Path, buf: AudioBuffer, subtype: str = "PCM_16") -> Path:
    """Escreve audio WAV (PCM_16, PCM_24, FLOAT) nativamente; usa soundfile para outros formatos."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    st = subtype.upper()

    if ext != ".wav":
        try:
            import numpy as np  # type: ignore[import-not-found]
            import soundfile as sf  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Formato '{ext}' requer o extra opcional `[audio]` (soundfile). Use '.wav' ou instale `soundfile`."
            ) from exc
        mat = np.column_stack([np.asarray(ch, dtype=np.float32) for ch in buf.channels])
        sf.write(str(out), mat, buf.sample_rate, subtype=st)
        return out

    if st in ("FLOAT", "FLOAT32", "PCM_32F"):
        _write_wav_float32(out, buf)
        return out

    n_ch = buf.num_channels
    n_s = buf.num_samples
    chs = buf.channels
    if st == "PCM_16":
        sampwidth = 2
        frames = array.array("h")
        for i in range(n_s):
            for c in range(n_ch):
                frames.append(int(round(_clamp(chs[c][i]) * 32767.0)))
        raw = frames.tobytes()
    elif st == "PCM_24":
        sampwidth = 3
        raw_buf = bytearray(n_s * n_ch * 3)
        pos = 0
        for i in range(n_s):
            for c in range(n_ch):
                val = int(round(_clamp(chs[c][i]) * 8388607.0))
                if val < 0:
                    val += 1 << 24
                raw_buf[pos] = val & 0xFF
                raw_buf[pos + 1] = (val >> 8) & 0xFF
                raw_buf[pos + 2] = (val >> 16) & 0xFF
                pos += 3
        raw = bytes(raw_buf)
    else:
        raise ValueError(f"Subtype WAV nao suportado: {subtype!r}. Use PCM_16, PCM_24 ou FLOAT.")

    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(sampwidth)
        wf.setframerate(buf.sample_rate)
        wf.writeframes(raw)
    return out


def _read_wav_native(path: Path) -> AudioBuffer:
    raw_file = path.read_bytes()
    if len(raw_file) < 44 or raw_file[:4] != b"RIFF" or raw_file[8:12] != b"WAVE":
        raise ValueError(f"Arquivo WAV invalido: {path}")

    # Parse chunks para suportar tanto PCM quanto IEEE Float32.
    pos = 12
    fmt_tag = 1
    n_ch = 0
    sr = 0
    bits = 16
    pcm_data = b""
    while pos + 8 <= len(raw_file):
        cid = raw_file[pos : pos + 4]
        csz = struct.unpack("<I", raw_file[pos + 4 : pos + 8])[0]
        cstart = pos + 8
        cend = cstart + csz
        if cid == b"fmt " and csz >= 16:
            fmt_tag, n_ch, sr, _, _, bits = struct.unpack("<HHIIHH", raw_file[cstart : cstart + 16])
        elif cid == b"data":
            pcm_data = raw_file[cstart : min(cend, len(raw_file))]
        pos = cend + (csz & 1)

    if n_ch <= 0 or sr <= 0:
        raise ValueError(f"Cabecalho fmt invalido no WAV: {path}")

    if fmt_tag == 3 and bits == 32:
        return _read_wav_float32(pcm_data, n_ch, sr)
    if fmt_tag != 1:
        raise ValueError(f"Formato WAV nao-PCM ({fmt_tag}/{bits} bits) requer `soundfile`.")

    if bits == 8:
        n_s = len(pcm_data) // n_ch
        channels = tuple([(pcm_data[i * n_ch + c] - 128) / 128.0 for i in range(n_s)] for c in range(n_ch))
    elif bits == 16:
        arr = array.array("h")
        arr.frombytes(pcm_data)
        n_s = len(arr) // n_ch
        inv = 1.0 / 32768.0
        channels = tuple([arr[i * n_ch + c] * inv for i in range(n_s)] for c in range(n_ch))
    elif bits == 24:
        frame_bytes = n_ch * 3
        n_s = len(pcm_data) // frame_bytes
        inv = 1.0 / 8388608.0
        ch_lists: list[list[float]] = [[] for _ in range(n_ch)]
        for i in range(n_s):
            base = i * frame_bytes
            for c in range(n_ch):
                p = base + c * 3
                val = pcm_data[p] | (pcm_data[p + 1] << 8) | (pcm_data[p + 2] << 16)
                if val & 0x800000:
                    val -= 0x1000000
                ch_lists[c].append(val * inv)
        channels = tuple(ch_lists)
    elif bits == 32:
        arr_i = array.array("i")
        arr_i.frombytes(pcm_data)
        n_s = len(arr_i) // n_ch
        inv = 1.0 / 2147483648.0
        channels = tuple([arr_i[i * n_ch + c] * inv for i in range(n_s)] for c in range(n_ch))
    else:
        raise ValueError(f"Profundidade de bits WAV nao suportada: {bits}")

    return AudioBuffer(sample_rate=sr, channels=channels)


def read_audio(path: str | Path) -> AudioBuffer:
    """Le WAV nativamente; para FLAC/OGG/AIFF usa `soundfile` se instalado."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Arquivo de audio nao encontrado: {p}")
    if p.suffix.lower() == ".wav":
        return _read_wav_native(p)
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Leitura de '{p.suffix}' requer o extra opcional `[audio]` (soundfile)."
        ) from exc
    data, sr = sf.read(str(p), always_2d=True, dtype="float64")
    channels = tuple(data[:, c].tolist() for c in range(data.shape[1]))
    return AudioBuffer(sample_rate=int(sr), channels=channels)
