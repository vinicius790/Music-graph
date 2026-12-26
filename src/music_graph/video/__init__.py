"""Renderizacao de video 9:16: player HTML5 60fps zero-install + encoder MP4 opcional via ffmpeg."""

from __future__ import annotations

__all__ = ["render_html5_timeline_video"]


def render_html5_timeline_video(*args, **kwargs):
    from music_graph.viz.svg_pro import generate_timeline_video_html
    return generate_timeline_video_html(*args, **kwargs)
