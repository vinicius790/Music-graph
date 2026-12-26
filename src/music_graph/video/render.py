"""Video 9:16 fiel ao material de referencia (LEAD -> ... -> SYNTH -> ALL TOGETHER -> OUTRO).

Cada secao toca exclusivamente o stem correspondente enquanto o cursor percorre
`x in [-8, 8]` em sincronia exata com o loop de `N_loop` amostras. Os quadros sao
enviados como RGBA cru via pipe ao `ffmpeg` (PATH ou `imageio-ffmpeg`), sem
arquivos intermediarios de imagem.
"""

from __future__ import annotations

import bisect
import logging
import math
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from music_graph.audio.dsp_pro import to_numpy
from music_graph.audio.synth import synthesize_score
from music_graph.config import LAYER_ORDER, VisualConfig
from music_graph.math_core.score_schema import ScoreProject
from music_graph.optional_deps import ffmpeg_executable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Segment:
    label: str
    layers: tuple[str, ...]
    loops: float
    outro: bool = False

    def __post_init__(self) -> None:
        if self.loops <= 0:
            raise ValueError("loops deve ser positivo.")


def default_timeline(score: ScoreProject, all_loops: float = 2.0, outro_loops: float = 0.6) -> tuple[Segment, ...]:
    present = {layer.name for layer in score.layers}
    names = tuple(n for n in LAYER_ORDER if n in present)
    return (
        *(Segment(n, (n,), 1.0) for n in names),
        Segment("ALL TOGETHER", names, all_loops),
        Segment("ALL TOGETHER", names, outro_loops, outro=True),
    )


def arrange_audio(
    score: ScoreProject, stems: dict[str, np.ndarray], timeline: tuple[Segment, ...], peak_dbfs: float = -1.0
) -> tuple[np.ndarray, list[tuple[float, float, Segment]]]:
    """Concatena stems por secao (com micro-fades anti-clique) e normaliza o pico."""
    sr, loop_n = score.sample_rate, score.loop_samples
    fade = max(2, int(0.004 * sr))
    ramp = np.linspace(0.0, 1.0, fade)
    parts, spans, cursor = [], [], 0
    for seg in timeline:
        missing = [n for n in seg.layers if n not in stems]
        if missing:
            raise KeyError(f"Stems ausentes: {missing}")
        n = max(fade * 2, int(round(seg.loops * loop_n)))
        src = np.sum([stems[name] for name in seg.layers], axis=0)
        block = np.tile(src, (1, math.ceil(n / loop_n)))[:, :n].copy()
        block[:, :fade] *= ramp
        block[:, -fade:] *= ramp[::-1]
        if seg.outro:
            block *= np.linspace(1.0, 0.0, n) ** 1.5
        parts.append(block)
        spans.append((cursor / sr, (cursor + n) / sr, seg))
        cursor += n
    audio = np.concatenate(parts, axis=1)
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio *= 10 ** (peak_dbfs / 20.0) / peak
    return audio, spans


def _write_wav16(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).round().astype("<i2").T.copy()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(audio.shape[0])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def render_video(
    score: ScoreProject,
    out_path: str | Path,
    fps: int = 30,
    crf: int = 18,
    preset: str = "medium",
    timeline: tuple[Segment, ...] | None = None,
    cfg: VisualConfig | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Renderiza o video completo e retorna metadados (caminho, duracao, quadros, tempo)."""
    from music_graph.viz.mpl_render import DesmosScene

    ffmpeg = ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg indisponivel: instale `imageio-ffmpeg` (extra [pro]) ou adicione ffmpeg ao PATH.")
    if fps < 1 or not (0 <= crf <= 51):
        raise ValueError("fps >= 1 e 0 <= crf <= 51 sao obrigatorios.")
    t_start = time.perf_counter()
    vc = cfg or VisualConfig()
    tl = timeline or default_timeline(score)
    synth = synthesize_score(score)
    audio, spans = arrange_audio(score, {k: to_numpy(v) for k, v in synth.stems.items()}, tl)
    total_s = spans[-1][1]
    n_frames = int(math.ceil(total_s * fps))
    loop_s = score.loop_samples / score.sample_rate
    starts = [s[0] for s in spans]
    scene = DesmosScene(score, vc)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="music_graph_") as td:
        wav = Path(td) / "timeline.wav"
        _write_wav16(wav, audio, score.sample_rate)
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{vc.width_px}x{vc.height_px}", "-r", str(fps), "-i", "-",
            "-i", str(wav), "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(n_frames):
                t = i / fps
                s0, _, seg = spans[max(0, bisect.bisect_right(starts, t) - 1)]
                frac = 1.0 if seg.outro else ((t - s0) % loop_s) / loop_s
                scene.update(seg.label, frac, outro=seg.outro)
                proc.stdin.write(scene.render_rgba().tobytes())
                if progress is not None:
                    progress(i + 1, n_frames)
        finally:
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg falhou (rc={rc}): {err.strip()[-800:]}")
    elapsed = time.perf_counter() - t_start
    log.info("Video %s: %d quadros em %.1f s", out, n_frames, elapsed)
    return {
        "path": str(out),
        "duration_s": round(total_s, 3),
        "frames": n_frames,
        "fps": fps,
        "size": f"{vc.width_px}x{vc.height_px}",
        "sections": [{"label": s.label + (" (outro)" if s.outro else ""), "start_s": round(a, 3), "end_s": round(b, 3)} for a, b, s in spans],
        "render_seconds": round(elapsed, 2),
    }
