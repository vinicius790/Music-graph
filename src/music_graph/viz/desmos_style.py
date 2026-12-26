"""Visualizacao vertical 9:16 (720x1280) fiel ao video Desmos/SoundFunc."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from music_graph.config import LAYER_ORDER, VisualConfig
from music_graph.math_core.piecewise_model import build_equation_lines, evaluate_layer_curves
from music_graph.math_core.score_schema import ScoreProject
from music_graph.viz.png_canvas import Canvas, save_animated_gif

_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_GRAY_HALO = (130, 130, 130)
_WATERMARK = (155, 155, 155)


def _compute_y_bounds(score: ScoreProject, layers: list[str], t_grid: list[float], apply_offset: bool) -> tuple[float, float]:
    vals: list[float] = []
    for name in layers:
        layer = score.get_layer(name)
        for curve in evaluate_layer_curves(layer, t_grid, apply_offset=apply_offset):
            vals.extend(v for v in curve.y if not math.isnan(v))
    if not vals:
        return -3.0, 4.0
    lo, hi = min(vals), max(vals)
    pad = max(0.8, (hi - lo) * 0.16)
    return min(-0.8, lo - pad), max(1.2, hi + pad)


def render_desmos_frame(
    score: ScoreProject,
    section: str,
    progress: float = 1.0,
    cfg: VisualConfig | None = None,
    outro: bool = False,
) -> Canvas:
    vc = cfg or VisualConfig()
    w, h = vc.width_px, vc.height_px
    c = Canvas(w, h, bg=_WHITE)
    progress = max(0.02, min(1.0, progress))
    dur = score.duration_s
    t_now = progress * dur * 0.999
    sec = section.upper()

    c.draw_text(w // 2, int(h * 0.055), vc.title, color=_BLACK, scale=3, align="center", bold=True)
    badge_txt = "ALL TOGETHER" if sec == "ALL TOGETHER" else sec
    bw, bh = c.measure_text(badge_txt, scale=3)
    by0 = int(h * 0.105)
    c.fill_round_rect((w - bw) // 2 - 26, by0, (w + bw) // 2 + 26, by0 + bh + 28, radius=18, color=_BLACK)
    c.draw_text(w // 2, by0 + 14, badge_txt, color=_WHITE, scale=3, align="center", bold=True)

    plot_x0, plot_x1 = int(w * 0.09), int(w * 0.91)
    plot_y0, plot_y1 = int(h * 0.21), int(h * 0.65)
    available = {l.name for l in score.layers}
    active_names = [n for n in LAYER_ORDER if n in available] if sec == "ALL TOGETHER" else [sec]
    is_all = sec == "ALL TOGETHER"

    n_pts = 480
    t_grid = [i / (n_pts - 1) * dur for i in range(n_pts)]
    y_min, y_max = _compute_y_bounds(score, active_names, t_grid, apply_offset=is_all)
    x_min, x_max = -8.0, 8.0

    def to_px(xv: float, yv: float) -> tuple[float, float]:
        return (
            plot_x0 + ((xv - x_min) / (x_max - x_min)) * (plot_x1 - plot_x0),
            plot_y1 - ((yv - y_min) / (y_max - y_min)) * (plot_y1 - plot_y0),
        )

    axis_x, axis_y = to_px(0.0, 0.0)
    axis_y = max(plot_y0 + 18, min(plot_y1 - 18, axis_y))
    c.draw_arrow(plot_x0 - 12, axis_y, plot_x1 + 16, axis_y, _BLACK, width=2.4, head=12.0)
    c.draw_arrow(axis_x, plot_y1 + 12, axis_x, plot_y0 - 18, _BLACK, width=2.4, head=12.0)
    c.draw_text(plot_x1 + 18, int(axis_y) - 24, "x", color=_BLACK, scale=3, italic=True)
    c.draw_text(int(axis_x) + 14, plot_y0 - 20, "y", color=_BLACK, scale=3, italic=True)
    for xt in (-6, -4, -2, 2, 4, 6):
        tx, _ = to_px(float(xt), 0.0)
        c.draw_line(tx, axis_y - 4, tx, axis_y + 4, _BLACK, width=1.4)
    if vc.watermark:
        c.draw_text(plot_x1 - 4, int(axis_y) - 24, vc.watermark, color=_WATERMARK, scale=2, align="right")

    lim = max(1, int(round(progress * (n_pts - 1))))
    for name in active_names:
        layer = score.get_layer(name)
        lw = 2.6 if not is_all else 2.0
        for curve in evaluate_layer_curves(layer, t_grid, apply_offset=is_all):
            pts: list[tuple[float, float] | None] = []
            last_valid: tuple[float, float] | None = None
            for i in range(lim + 1):
                yv = curve.y[i]
                if math.isnan(yv):
                    pts.append(None)
                else:
                    pt = to_px(x_min + (i / (n_pts - 1)) * (x_max - x_min), yv)
                    pts.append(pt)
                    last_valid = pt
            c.draw_polyline(pts, _BLACK, width=lw)
            cur_y = curve.y[lim]
            if not math.isnan(cur_y):
                cp = to_px(x_min + (lim / (n_pts - 1)) * (x_max - x_min), cur_y)
                c.fill_circle(cp[0], cp[1], 14.0, _GRAY_HALO, alpha=0.35)
                c.fill_circle(cp[0], cp[1], 5.5, _BLACK, alpha=1.0)
            elif last_valid is not None and progress >= 0.99:
                c.fill_circle(last_valid[0], last_valid[1], 11.0, _GRAY_HALO, alpha=0.22)
                c.fill_circle(last_valid[0], last_valid[1], 4.5, _BLACK, alpha=0.8)

    eq_y = int(h * 0.70)
    c.draw_line(int(w * 0.08), eq_y - 16, int(w * 0.92), eq_y - 16, (220, 220, 220), width=1.2)
    row_step = 44 if not is_all else 38
    if not is_all:
        for line in build_equation_lines(score.get_layer(sec), t_now, compact=False):
            full = f"{line.symbol} = {line.expression}"
            tw, th = c.measure_text(full, scale=2)
            tx = (w - tw) // 2
            if line.active:
                c.fill_round_rect(tx - 10, eq_y - 7, tx + tw + 10, eq_y + th + 7, radius=6, color=_BLACK)
                c.draw_text(w // 2, eq_y, full, color=_WHITE, scale=2, align="center")
            else:
                c.draw_text(w // 2, eq_y, full, color=_BLACK, scale=2, align="center")
            eq_y += row_step
        c.draw_text(
            w // 2, eq_y + 18,
            f"t = {t_now:.2f}s / {dur:.2f}s | BPM = {score.bpm:.2f} | {score.key_signature}",
            color=_WATERMARK, scale=2, align="center",
        )
    else:
        for name in active_names:
            for line in build_equation_lines(score.get_layer(name), t_now, compact=True)[:1]:
                full = f"{name[:3]}: {line.symbol}={line.expression[:34]}"
                tw, th = c.measure_text(full, scale=2)
                tx = (w - tw) // 2
                if line.active:
                    c.fill_round_rect(tx - 8, eq_y - 5, tx + tw + 8, eq_y + th + 5, radius=5, color=_BLACK)
                    c.draw_text(w // 2, eq_y, full, color=_WHITE, scale=2, align="center")
                else:
                    c.draw_text(w // 2, eq_y, full, color=_BLACK, scale=2, align="center")
                eq_y += row_step

    if outro:
        c.fill_rect(0, 0, w, h, (25, 25, 25), alpha=0.72)
        c.draw_text(w // 2, h // 2 - 22, vc.social_tag or "@MUSIC-GRAPH", color=_WHITE, scale=4, align="center", bold=True)
        c.draw_text(w // 2, h // 2 + 28, "MATH FUNCTIONS YOU CAN HEAR", color=(220, 220, 220), scale=2, align="center")
    return c


def render_desmos_storyboard(score: ScoreProject, out_path: str | Path, cfg: VisualConfig | None = None) -> Path:
    vc = cfg or VisualConfig()
    sections = [n for n in LAYER_ORDER if n in {l.name for l in score.layers}] + ["ALL TOGETHER", "OUTRO"]
    tw, th, cols, rows, gap = 270, 480, 4, 2, 12
    board = Canvas(cols * tw + (cols + 1) * gap, rows * th + (rows + 1) * gap, bg=(235, 235, 235))
    for idx, sec in enumerate(sections[:8]):
        is_outro = sec == "OUTRO"
        frame = render_desmos_frame(
            score, "ALL TOGETHER" if is_outro else sec,
            progress=0.78 if sec == "LEAD" else (0.95 if not is_outro else 1.0),
            cfg=VisualConfig(title=vc.title, watermark=vc.watermark, social_tag=vc.social_tag, width_px=720, height_px=1280),
            outro=is_outro,
        )
        ox = gap + (idx % cols) * (tw + gap)
        oy = gap + (idx // cols) * (th + gap)
        fw, fh, src = frame.width, frame.height, frame.buf
        for py in range(th):
            sy = min(fh - 1, int(py * fh / th))
            for px in range(tw):
                sx = min(fw - 1, int(px * fw / tw))
                si, di = (sy * fw + sx) * 3, ((oy + py) * board.width + (ox + px)) * 3
                board.buf[di : di + 3] = src[si : si + 3]
    return board.save_png(out_path)


def render_desmos_animation(
    score: ScoreProject,
    gif_path: str | Path,
    audio_wav_path: str | Path | None = None,
    mp4_path: str | Path | None = None,
    cfg: VisualConfig | None = None,
) -> dict[str, str]:
    vc = cfg or VisualConfig()
    anim_cfg = VisualConfig(title=vc.title, watermark=vc.watermark, social_tag=vc.social_tag, width_px=720, height_px=1280)
    sections = [n for n in LAYER_ORDER if n in {l.name for l in score.layers}] + ["ALL TOGETHER"]
    frames: list[Canvas] = []
    for sec in sections:
        for step in range(4):
            frames.append(render_desmos_frame(score, sec, progress=(step + 1) / 4.0, cfg=anim_cfg))
    frames.append(render_desmos_frame(score, "ALL TOGETHER", progress=1.0, cfg=anim_cfg, outro=True))
    gif_out = save_animated_gif(frames, gif_path, fps=5, scale_down=3)
    outputs = {"gif": str(gif_out)}
    if mp4_path is not None and shutil.which("ffmpeg") is not None:
        mp4_out = Path(mp4_path)
        mp4_out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            for i, fr in enumerate(frames):
                fr.save_png(Path(td) / f"frame_{i:04d}.png")
            cmd = ["ffmpeg", "-y", "-framerate", "5", "-i", str(Path(td) / "frame_%04d.png")]
            if audio_wav_path and Path(audio_wav_path).exists():
                cmd.extend(["-i", str(audio_wav_path), "-shortest", "-c:a", "aac"])
            cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4_out)])
            if subprocess.run(cmd, capture_output=True).returncode == 0:
                outputs["mp4"] = str(mp4_out)
    else:
        outputs["mp4_note"] = "ffmpeg nao encontrado no PATH; GIF animado gerado nativamente."
    return outputs
