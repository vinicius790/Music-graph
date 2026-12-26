"""Adaptador opcional Plotly (3D WebGL Surface + Heatmap espectrograma + Waveform)."""

from __future__ import annotations

import math
from pathlib import Path

from music_graph.audio.dsp import STFTResult
from music_graph.audio.io import AudioBuffer


def export_plotly_dashboard(
    buf: AudioBuffer,
    stft: STFTResult,
    out_path: str | Path,
    title: str = "Music Graph — Plotly Interactive Dashboard",
) -> Path:
    """Exporta dashboard interativo Plotly se o pacote `plotly` estiver instalado."""
    try:
        import plotly.graph_objects as go  # type: ignore[import-not-found]
        from plotly.subplots import make_subplots  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Exportacao Plotly requer o extra opcional `[interactive]`: pip install \".[interactive]\""
        ) from exc

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Espectrograma (dB)", "Superficie de Onda 3D"),
        specs=[[{"type": "xy"}], [{"type": "scene"}]],
    )
    fig.add_trace(
        go.Heatmap(x=stft.times_s, y=stft.freqs_hz, z=stft.db, colorscale="Magma", zmin=-80, zmax=0),
        row=1, col=1,
    )
    fig.update_yaxes(type="log", title_text="Hz", row=1, col=1)

    mono = buf.to_mono()
    n = len(mono)
    n_t, n_x = 20, 48
    z_grid = []
    for j in range(n_t):
        tf = j / max(1, n_t - 1)
        idx = min(n - 1, int(tf * max(0, n - 1)))
        amp = 0.4 + 0.6 * abs(mono[idx])
        z_grid.append([amp * math.cos(2.0 * math.pi * 1.45 * (i / (n_x - 1)) - tf * 2.2) for i in range(n_x)])
    fig.add_trace(go.Surface(z=z_grid, colorscale="Turbo", opacity=0.88), row=2, col=1)
    fig.update_layout(title=title, template="plotly_dark", height=860)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out
