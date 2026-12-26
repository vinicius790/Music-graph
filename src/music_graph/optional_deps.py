"""Deteccao centralizada de dependencias opcionais e backends disponiveis."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sys
from functools import lru_cache


@lru_cache(maxsize=None)
def has(module: str) -> bool:
    """Retorna `True` se o modulo puder ser importado (sem importa-lo)."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def pro_backend_available() -> bool:
    """Backend profissional = NumPy + SciPy + Matplotlib."""
    return has("numpy") and has("scipy") and has("matplotlib")


@lru_cache(maxsize=1)
def ffmpeg_executable() -> str | None:
    """Localiza `ffmpeg` no PATH ou o binario embarcado em `imageio-ffmpeg`."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    if has("imageio_ffmpeg"):
        try:
            import imageio_ffmpeg  # type: ignore[import-not-found]

            return str(imageio_ffmpeg.get_ffmpeg_exe())
        except Exception:  # noqa: BLE001 - qualquer falha = indisponivel
            return None
    return None


def backend_report() -> dict[str, object]:
    """Diagnostico completo do ambiente (usado por `music-graph doctor`)."""
    mods = ("numpy", "scipy", "matplotlib", "sympy", "soundfile", "librosa", "mido", "plotly", "PySide6", "pyqtgraph")
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pro_backend": pro_backend_available(),
        "ffmpeg": ffmpeg_executable(),
        "modules": {m: has(m) for m in mods},
    }
