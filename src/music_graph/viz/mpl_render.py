"""Renderizadores profissionais em Matplotlib (API orientada a objetos, sem pyplot).

Fidelidade tipografica (mathtext Computer Modern, estilo LaTeX/Desmos) e cromatica
as cinco referencias: video Desmos/SoundFunc 9:16, espectrograma `magma`,
dashboard estereo, superficie de onda 3D e osciloscopio. Inclui ainda o
relatorio analitico (`analysis_report.png`), storyboard e GIF de alta qualidade.

`DesmosScene` constroi a figura uma unica vez e atualiza apenas os dados dos
artistas a cada quadro, permitindo renderizacao de video em tempo viavel.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from music_graph.audio.dsp_pro import ProAnalysis, stft, to_numpy
from music_graph.audio.io import AudioBuffer
from music_graph.config import LAYER_ORDER, VisualConfig
from music_graph.math_core.mapping import midi_to_note_name
from music_graph.math_core.piecewise_model import active_events_at_time, build_equation_lines, evaluate_layer_curves
from music_graph.math_core.score_schema import ScoreProject
from music_graph.math_core.theory import SymbolicAnalysis

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "none"

THERMAL = LinearSegmentedColormap.from_list(
    "mg_thermal", ["#040206", "#300816", "#8c1610", "#dc5212", "#fab234", "#fff4a8"]
)
WAVE3D = LinearSegmentedColormap.from_list("mg_wave3d", ["#46d4f2", "#6ee0b2", "#eeee58", "#fa9c30", "#eb3e22"])
OSC = LinearSegmentedColormap.from_list("mg_osc", ["#00f5ff", "#1cbaff", "#3868ff"])
MINT = "#86e7b8"

_TEMPLATES: dict[str, list[str]] = {
    "LEAD": [
        r"$y = P(@M@) + 0.07\,\sin(2\pi\cdot 5.2\,h)\,\min\left(1,\frac{h}{0.5}\right)$",
        r"$P(m) = \frac{\ln(440/178.75) + (m-69)\,\frac{\ln 2}{12}}{0.45}$",
        r"$t = \mathrm{mod}\left(\lfloor\frac{(x+8)\cdot 237526}{16} + 0.5\rfloor,\ 237526\right)$",
    ],
    "KICK": [r"$y = P\left(m\left(f_0 + \Delta f\,e^{-1000h/90}\right)\right)$"],
    "SNARE": [r"$y = P\left(m\left(185 + 320\,e^{-135c}\right)\right) + \eta_{bp}(c)$"],
    "HI-HAT": [r"$y = y_{top} - 1.15\left(1 - e^{-220h}\right)$"],
    "STRINGS": [r"$y = P(@M@) + 0.16\,\sin(2\pi\cdot 5.2\,h)\,\min\left(1,\frac{h}{0.5}\right)$"],
    "SYNTH": [r"$y = P(@M@) + 0.04\,e^{-18h}$", r"$y_2 = P(@M@) + 0.04\,e^{-18h}$"],
}
_BAND_ORDER = ("KICK", "SNARE", "SYNTH", "STRINGS", "LEAD", "HI-HAT")  # de baixo para cima


def _new_figure(w_in: float, h_in: float, dpi: int, face: str) -> Figure:
    fig = Figure(figsize=(w_in, h_in), dpi=dpi, facecolor=face)
    FigureCanvasAgg(fig)
    return fig


def _save(fig: Figure, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    return out


# =============================================================================== Desmos 9:16
class DesmosScene:
    """Cena 9:16 persistente fiel ao video Desmos/SoundFunc (atualizacao incremental)."""

    def __init__(self, score: ScoreProject, cfg: VisualConfig | None = None, n_points: int = 1400) -> None:
        self.score = score
        self.vc = cfg or VisualConfig()
        vc = self.vc
        self.fig = _new_figure(vc.width_px / vc.dpi, vc.height_px / vc.dpi, vc.dpi, "white")
        self.canvas: FigureCanvasAgg = self.fig.canvas  # type: ignore[assignment]
        self.dur = score.duration_s
        t = np.linspace(0.0, self.dur, n_points, endpoint=False)
        self.x = -8.0 + 16.0 * t / self.dur
        present = {layer.name for layer in score.layers}
        self.names = [n for n in LAYER_ORDER if n in present]
        self.curves: dict[str, list[tuple[str, np.ndarray]]] = {
            n: [(c.label, np.asarray(c.y, dtype=float)) for c in evaluate_layer_curves(score.get_layer(n), t.tolist())]
            for n in self.names
        }
        self.offsets = self._stack_offsets()

        self.ax = self.fig.add_axes((0.065, 0.35, 0.87, 0.475))
        self.ax.set_axis_off()
        self.ax.set_xlim(-8.9, 9.35)
        self.artists: dict[tuple[str, int], tuple[Any, Any, Any]] = {}
        for n in self.names:
            for i, _ in enumerate(self.curves[n]):
                (line,) = self.ax.plot([], [], color="black", lw=2.6, solid_capstyle="round", zorder=3)
                (halo,) = self.ax.plot([], [], "o", ms=24, mfc="#8a8a8a", mec="none", alpha=0.33, zorder=4)
                (dot,) = self.ax.plot([], [], "o", ms=8, color="black", zorder=5)
                self.artists[(n, i)] = (line, halo, dot)
        self.axis_artists: list[Any] = []

        f = self.fig
        f.text(0.5, 0.935, vc.title, ha="center", va="center", fontsize=25, weight="bold", family="DejaVu Sans")
        self.badge = f.text(
            0.5, 0.872, "", ha="center", va="center", fontsize=19, weight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.55,rounding_size=0.95", "fc": "black", "ec": "none"},
        )
        f.add_artist(Rectangle((0.06, 0.322), 0.88, 0.0012, transform=f.transFigure, color="#dddddd"))
        self.eq_slots = [f.text(0.5, 0.0, "", ha="center", va="center", fontsize=19) for _ in range(6)]
        self.status = f.text(0.5, 0.06, "", ha="center", va="center", fontsize=12.5, color="#8d8d8d", family="DejaVu Sans Mono")
        self.overlay = f.add_artist(Rectangle((0, 0), 1, 1, transform=f.transFigure, color="#191919", alpha=0.74, zorder=50, visible=False))
        self.outro_tag = f.text(0.5, 0.53, vc.social_tag or "@MUSIC-GRAPH", ha="center", va="center", fontsize=38, weight="bold", color="white", zorder=51, visible=False)
        self.outro_sub = f.text(0.5, 0.48, vc.title.upper(), ha="center", va="center", fontsize=15, color="#dcdcdc", zorder=51, visible=False)
        self._section: tuple[str, bool] | None = None
        self._visible: list[tuple[str, int, np.ndarray]] = []

    # ------------------------------------------------------------------ layout
    def _stack_offsets(self) -> dict[str, float]:
        offs: dict[str, float] = {}
        cur = 0.45
        for n in [b for b in _BAND_ORDER if b in self.names] + [n for n in self.names if n not in _BAND_ORDER]:
            vals = np.concatenate([y[np.isfinite(y)] for _, y in self.curves[n]] or [np.zeros(1)])
            lo, hi = (float(vals.min()), float(vals.max())) if vals.size else (0.0, 1.0)
            offs[n] = cur - lo
            cur += (hi - lo) + 0.5
        return offs

    def _configure(self, section: str, outro: bool) -> None:
        is_all = section == "ALL TOGETHER"
        layers = self.names if is_all else [section]
        if not is_all and section not in self.names:
            raise KeyError(f"Camada '{section}' ausente no projeto.")
        for art in self.artists.values():
            for a in art:
                a.set_visible(False)
        self._visible = []
        allv: list[np.ndarray] = []
        for n in layers:
            for i, (_, y) in enumerate(self.curves[n]):
                yy = y + (self.offsets[n] if is_all else 0.0)
                self._visible.append((n, i, yy))
                self.artists[(n, i)][0].set_visible(True)
                self.artists[(n, i)][0].set_linewidth(2.0 if is_all else 2.6)
                allv.append(yy[np.isfinite(yy)])
        vals = np.concatenate(allv) if allv else np.array([0.0, 1.0])
        lo, hi = float(vals.min()), float(vals.max())
        pad = max(0.6, 0.14 * (hi - lo))
        ymin, ymax = min(-0.7, lo - pad), max(1.0, hi + pad)
        self.ax.set_ylim(ymin, ymax)

        for a in self.axis_artists:
            a.remove()
        ax = self.ax
        arrow = {"arrowstyle": "-|>,head_length=0.9,head_width=0.38", "lw": 2.2, "color": "black", "shrinkA": 0, "shrinkB": 0}
        self.axis_artists = [
            ax.annotate("", xy=(9.05, 0), xytext=(-8.85, 0), arrowprops=arrow, zorder=2),
            ax.annotate("", xy=(0, ymax), xytext=(0, ymin), arrowprops=arrow, zorder=2),
            ax.plot([-6, -4, -2, 2, 4, 6], [0] * 6, ls="none", marker="|", ms=10, mew=1.6, color="black", zorder=2)[0],
            ax.text(9.2, 0, "x", fontsize=25, style="italic", family="serif", va="center", ha="left"),
            ax.text(0.28, ymax, "y", fontsize=25, style="italic", family="serif", va="top", ha="left"),
        ]
        if self.vc.watermark:
            self.axis_artists.append(
                ax.annotate(self.vc.watermark, xy=(8.9, 0), xytext=(0, 9), textcoords="offset points",
                            ha="right", va="bottom", color="#9b9b9b", fontsize=12.5)
            )
        self.badge.set_text(section)
        n_slots = len(layers) if is_all else len(_TEMPLATES[section])
        for k, slot in enumerate(self.eq_slots):
            slot.set_visible(k < n_slots)
            slot.set_fontsize(12.8 if is_all else 19)
            slot.set_y((0.292 - 0.040 * k) if is_all else (0.282 - 0.058 * k))
            slot.set_text("")
        for a in (self.overlay, self.outro_tag, self.outro_sub):
            a.set_visible(outro)
        self._section = (section, outro)

    # ------------------------------------------------------------------ update
    def _equations(self, section: str, t_now: float) -> list[tuple[str, bool]]:
        is_all = section == "ALL TOGETHER"
        rows: list[tuple[str, bool]] = []
        for n in self.names if is_all else [section]:
            lines = build_equation_lines(self.score.get_layer(n), t_now, compact=is_all)
            for i, line in enumerate(lines[: 1 if is_all else None]):
                tpl = _TEMPLATES[n][min(i, len(_TEMPLATES[n]) - 1)]
                m = re.search(r"P\((\d+)\)", line.expression)
                txt = tpl.replace("@M@", m.group(1) if m else "m")
                rows.append((f"{n}:  {txt}" if is_all else txt, line.active))
        return rows

    def update(self, section: str, frac: float, outro: bool = False) -> None:
        section = section.upper()
        if self._section != (section, outro):
            self._configure(section, outro)
        frac = float(np.clip(frac, 0.0, 1.0))
        n = self.x.size
        k = min(n - 1, int(frac * (n - 1)))
        for name, i, yy in self._visible:
            line, halo, dot = self.artists[(name, i)]
            yd = yy.copy()
            yd[k + 1 :] = np.nan
            line.set_data(self.x, yd)
            idx = k
            if not np.isfinite(yy[k]) and frac >= 0.999:
                finite = np.flatnonzero(np.isfinite(yy))
                idx = int(finite[-1]) if finite.size else k
            show = bool(np.isfinite(yy[idx]))
            for a in (halo, dot):
                a.set_visible(show)
                if show:
                    a.set_data([self.x[idx]], [yy[idx]])
        t_now = frac * self.dur * 0.9999
        for slot, (txt, active) in zip(self.eq_slots, self._equations(section, t_now)):
            if slot.get_text() != txt:
                slot.set_text(txt)
            slot.set_color("white" if active else "black")
            slot.set_bbox({"boxstyle": "round,pad=0.32", "fc": "black", "ec": "none"} if active else None)
        notes = []
        for name in (self.names if section == "ALL TOGETHER" else [section]):
            notes += [midi_to_note_name(e.midi) for e in active_events_at_time(self.score.get_layer(name), t_now)
                      if name in ("LEAD", "STRINGS", "SYNTH")]
        self.status.set_text(
            f"t = {t_now:5.2f} s / {self.dur:.2f} s   |   {self.score.bpm:.2f} BPM   |   {self.score.key_signature}"
            + (f"   |   {' '.join(dict.fromkeys(notes))}" if notes else "")
        )

    def render_rgba(self) -> np.ndarray:
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())

    def save_png(self, path: str | Path, section: str, frac: float = 1.0, outro: bool = False) -> Path:
        self.update(section, frac, outro)
        return _save(self.fig, path)


def render_storyboard(scene: DesmosScene, path: str | Path) -> Path:
    """Folha-contato 4x2 com todas as secoes + ALL TOGETHER + OUTRO."""
    specs = [(n, 0.8 if n == "LEAD" else 0.96, False) for n in scene.names] + [("ALL TOGETHER", 0.92, False), ("ALL TOGETHER", 1.0, True)]
    tiles = [scene.save_png and _frame(scene, s, f, o) for s, f, o in specs[:8]]
    h, w = tiles[0].shape[:2]
    gap, cols = 16, 4
    rows = (len(tiles) + cols - 1) // cols
    board = np.full((rows * h + (rows + 1) * gap, cols * w + (cols + 1) * gap, 3), 232, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        y0, x0 = gap + r * (h + gap), gap + c * (w + gap)
        board[y0 : y0 + h, x0 : x0 + w] = tile
    from PIL import Image

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(board).save(out, optimize=True)
    return out


def _frame(scene: DesmosScene, section: str, frac: float, outro: bool, step: int = 2) -> np.ndarray:
    scene.update(section, frac, outro)
    return scene.render_rgba()[::step, ::step, :3].copy()


def render_gif(scene: DesmosScene, path: str | Path, frames_per_section: int = 14, fps: int = 12) -> Path:
    """GIF 360x640 com paleta adaptativa (Pillow), loop infinito."""
    from PIL import Image

    seq: list[Image.Image] = []
    for sec in [*scene.names, "ALL TOGETHER"]:
        for k in range(1, frames_per_section + 1):
            seq.append(Image.fromarray(_frame(scene, sec, k / frames_per_section, False)).quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    for _ in range(fps):
        seq.append(Image.fromarray(_frame(scene, "ALL TOGETHER", 1.0, True)).quantize(colors=64))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    seq[0].save(out, save_all=True, append_images=seq[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    return out


# =============================================================================== Imagem 1
def render_spectrogram(buf: AudioBuffer, path: str | Path, title: str = "Spectrogram", fmax: float = 12000.0) -> Path:
    data = to_numpy(buf)
    spec = stft(data.mean(axis=0), buf.sample_rate, n_fft=2048, hop=256)
    db = spec.to_db(80.0)
    sel = spec.freqs_hz <= min(fmax, buf.sample_rate / 2)
    fig = _new_figure(10.0, 6.2, 130, "white")
    ax = fig.add_subplot()
    mesh = ax.pcolormesh(spec.times_s, spec.freqs_hz[sel], db[sel], cmap="magma", vmin=-80, vmax=0, shading="auto", rasterized=True)
    ax.set_yscale("symlog", base=2, linthresh=64, linscale=0.6)
    ax.set_ylim(0, float(spec.freqs_hz[sel][-1]))
    ax.yaxis.set_major_locator(FixedLocator([0, 64, 128, 256, 512, 1024, 2048, 4096, 8192]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Hz", fontsize=12)
    ax.set_title(title, fontsize=15)
    fig.colorbar(mesh, ax=ax, format="%+2.0f dB", pad=0.03)
    fig.tight_layout()
    return _save(fig, path)


# =============================================================================== Imagem 2
def _envelope(x: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    bins = max(1, min(bins, x.size))
    usable = x[: (x.size // bins) * bins].reshape(bins, -1)
    return usable.min(axis=1), usable.max(axis=1)


def _style_dark(ax: Any, face: str = "black", tick: str = "#b8bcc6") -> None:
    ax.set_facecolor(face)
    ax.tick_params(colors=tick, labelsize=8.5, length=3)
    for s in ax.spines.values():
        s.set_color("#33373e")


def render_stereo_dashboard(buf: AudioBuffer, path: str | Path, title: str = "music-graph master_mix.wav") -> Path:
    data = to_numpy(buf)
    if data.shape[0] == 1:
        data = np.vstack([data, data])
    sr = buf.sample_rate
    dur = data.shape[1] / sr
    fig = _new_figure(14.0, 7.6, 110, "#1c1c20")
    gs = fig.add_gridspec(4, 1, hspace=0.07, left=0.025, right=0.948, top=0.885, bottom=0.07)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]
    for a in axes[1:]:
        a.sharex(axes[0])
    fig.text(0.025, 0.955, f"Editor: {title}", color="#e2e5ec", fontsize=12.5, weight="bold")
    fig.text(0.948, 0.955, f"{sr} Hz  |  {data.shape[0]} ch  |  {dur:.3f} s", color=MINT, fontsize=11, ha="right")
    amp_ticks = [10 ** (-3 / 20), 10 ** (-6 / 20), 10 ** (-15 / 20), 0.0, -(10 ** (-15 / 20)), -(10 ** (-6 / 20)), -(10 ** (-3 / 20))]
    amp_labels = ["-3", "-6", "-15", "-∞", "-15", "-6", "-3"]
    for i, ch in enumerate(data):
        ax = axes[i]
        _style_dark(ax)
        lo, hi = _envelope(ch, 2400)
        tb = np.linspace(0, dur, lo.size)
        ax.fill_between(tb, lo, hi, color=MINT, lw=0)
        ax.axhline(0, color="#4c6e5f", lw=0.6)
        for v in amp_ticks:
            ax.axhline(v, color="#272b31", lw=0.6, zorder=0)
        ax.set_ylim(-1.05, 1.05)
        ax.yaxis.tick_right()
        ax.set_yticks(amp_ticks, amp_labels)
        ax.text(0.006, 0.9, f"{'LR'[i]}  dB", transform=ax.transAxes, color=MINT, fontsize=9, weight="bold", va="top")
    for i, ch in enumerate(data):
        ax = axes[2 + i]
        _style_dark(ax)
        spec = stft(ch, sr, n_fft=2048, hop=512)
        sel = spec.freqs_hz <= min(11000.0, sr / 2)
        ax.pcolormesh(spec.times_s, spec.freqs_hz[sel], spec.to_db(80)[sel], cmap=THERMAL, vmin=-80, vmax=0, shading="auto", rasterized=True)
        ax.yaxis.tick_right()
        ax.set_yticks([1000, 2000, 4000, 6000, 10000], ["1k", "2k", "4k", "6k", "10k"])
        ax.text(0.006, 0.9, f"{'LR'[i]}  Hz", transform=ax.transAxes, color="#ffd978", fontsize=9, weight="bold", va="top")
    hms = FuncFormatter(lambda v, _: f"{int(v // 60)}:{v % 60:04.1f}")
    axes[0].xaxis.tick_top()
    axes[0].xaxis.set_major_formatter(hms)
    for a in axes[1:3]:
        a.tick_params(labelbottom=False)
    axes[3].xaxis.set_major_formatter(hms)
    axes[0].set_xlim(0, dur)
    return _save(fig, path)


# =============================================================================== Imagem 3
def render_wave_surface(buf: AudioBuffer, path: str | Path, n_slices: int = 26, n_x: int = 180) -> Path:
    mono = to_numpy(buf).mean(axis=0)
    peak = max(float(np.max(np.abs(mono))), 1e-12)
    seg = np.array_split(mono / peak, n_slices)
    rms = np.array([np.sqrt(np.mean(s**2)) if s.size else 0.0 for s in seg])
    amp = 0.45 + 0.55 * np.clip(rms / max(float(rms.max()), 1e-12), 0, 1)
    u = np.linspace(0, 1, n_x)
    tf = np.linspace(0, 1, n_slices)
    phase = tf[:, None] * 2.15
    z = amp[:, None] * (0.78 * np.cos(2 * np.pi * 1.45 * u - phase) + 0.22 * np.cos(2 * np.pi * 2.9 * u - 1.3 * phase)) * (1 - 0.16 * tf[:, None])
    X, T = np.meshgrid(u * 10, tf * 10)

    fig = _new_figure(10.0, 6.2, 130, "black")
    ax = fig.add_subplot(projection="3d", facecolor="black")
    ax.set_axis_off()
    ax.plot_surface(X, T, z, color="#6b7078", alpha=0.2, linewidth=0.25, edgecolor="#9aa1aa", rstride=1, cstride=6, shade=False, antialiased=True)
    norm = Normalize(-1, 1)
    for j in list(range(n_slices - 1, 0, -3)) + [0]:
        pts = np.column_stack([u * 10, np.full(n_x, tf[j] * 10), z[j]])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        zm = 0.5 * (z[j, :-1] + z[j, 1:])
        front = j == 0
        ax.add_collection3d(Line3DCollection(segs, colors=WAVE3D(norm(zm)), linewidths=4.2 if front else 1.4, alpha=1.0 if front else 0.75 - 0.4 * tf[j]))
    white = "#f2f4f8"
    ax.quiver(0, 0, -1.2, 0, 0, 2.55, color=white, arrow_length_ratio=0.05, lw=1.6)
    ax.quiver(0, 0, 0, 10.9, 0, 0, color=white, arrow_length_ratio=0.03, lw=1.6)
    ax.quiver(0, 0, 0, 0, 11.0, 0, color=white, arrow_length_ratio=0.03, lw=1.4)
    for k in range(1, 10):
        ax.plot([k, k], [0, 0], [-0.05, 0.05], color=white, lw=1)
        ax.plot([0, 0], [k, k], [-0.04, 0.04], color=white, lw=0.9)
    for zt in (-0.8, -0.4, 0.4, 0.8):
        ax.plot([-0.12, 0.12], [0, 0], [zt, zt], color=white, lw=1)
    ax.text(11.3, 0, 0, "x", color=white, fontsize=20, style="italic", family="serif")
    ax.text(0, 11.4, 0.05, "Time", color=white, fontsize=13, style="italic", family="serif")
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect((1.65, 1.25, 0.72))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 11)
    ax.set_zlim(-1.25, 1.35)
    fig.subplots_adjust(0, 0, 1, 1)
    return _save(fig, path)


# =============================================================================== Imagem 4
def render_oscilloscope(buf: AudioBuffer, path: str | Path, playhead_frac: float = 0.5, bars: int = 320) -> Path:
    mono = to_numpy(buf).mean(axis=0)
    mono = mono / max(float(np.max(np.abs(mono))), 1e-12)
    lo, hi = _envelope(mono, bars)
    xs = np.arange(lo.size)
    segs = np.stack([np.column_stack([xs, lo]), np.column_stack([xs, hi])], axis=1)
    colors = OSC(xs / max(1, xs.size - 1))
    fig = _new_figure(11.0, 5.8, 120, "#000204")
    ax = fig.add_axes((0, 0, 1, 1), facecolor="#000204")
    for gx in np.linspace(0, lo.size, 16):
        ax.axvline(gx, color="#0e3a1e", lw=0.8, zorder=0)
    for gy in np.linspace(-1.08, 1.08, 9):
        ax.axhline(gy, color="#0e3a1e", lw=0.8, zorder=0)
    ax.axhline(0, color="#1b5e31", lw=1.0, zorder=0)
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=5.5, alpha=0.16, capstyle="butt"))
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=1.9, capstyle="butt"))
    ph = playhead_frac * lo.size
    ax.axvline(ph, color="#ff2a2a", lw=6, alpha=0.22)
    ax.axvline(ph, color="#ff2a2a", lw=1.5)
    ax.text(0.985, 0.955, f"t = {playhead_frac * buf.duration_s:.2f} s / {buf.duration_s:.2f} s", transform=ax.transAxes,
            ha="right", va="top", color="#96e1d2", fontsize=11, family="DejaVu Sans Mono")
    ax.set_xlim(-2, lo.size + 2)
    ax.set_ylim(-1.1, 1.1)
    ax.set_axis_off()
    return _save(fig, path)


# =============================================================================== Relatorio
def render_analysis_report(
    buf: AudioBuffer, pro: ProAnalysis, path: str | Path, symbolic: SymbolicAnalysis | None = None, title: str = ""
) -> Path:
    fg, bg, acc = "#e6e9f0", "#0f1117", "#00e5ff"
    fig = _new_figure(15.0, 9.2, 110, bg)
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.28, left=0.05, right=0.975, top=0.9, bottom=0.07)
    fig.text(0.05, 0.955, f"Music Graph — Relatório Analítico  {('· ' + title) if title else ''}", color=fg, fontsize=16, weight="bold")

    def styled(ax: Any, ttl: str) -> Any:
        _style_dark(ax, face="#161a23", tick="#9aa4b8")
        ax.set_title(ttl, color=fg, fontsize=11, loc="left")
        ax.grid(color="#252c3b", lw=0.6)
        return ax

    ax = styled(fig.add_subplot(gs[0, :2]), "Loudness momentânea (EBU R128, janela 400 ms)")
    ax.plot(pro.loudness_times_s, pro.momentary_lufs, color=acc, lw=1.6)
    ax.axhline(pro.integrated_lufs, color="#ff9f43", lw=1.2, ls="--", label=f"Integrada {pro.integrated_lufs:.2f} LUFS")
    ax.set_ylabel("LUFS", color="#9aa4b8")
    ax.legend(facecolor="#161a23", edgecolor="#252c3b", labelcolor=fg, fontsize=9, loc="lower right")

    ax = styled(fig.add_subplot(gs[1, :2]), "Contorno de altura (YIN) sobre espectrograma 50–1500 Hz")
    spec = stft(to_numpy(buf).mean(axis=0), buf.sample_rate, n_fft=4096, hop=512)
    sel = (spec.freqs_hz >= 50) & (spec.freqs_hz <= 1500)
    ax.pcolormesh(spec.times_s, spec.freqs_hz[sel], spec.to_db(80)[sel], cmap="magma", vmin=-80, vmax=0, shading="auto", rasterized=True)
    pt = np.asarray(pro.pitch_times_s)
    ph = np.asarray([np.nan if v is None else v for v in pro.pitch_hz], dtype=float)
    ax.plot(pt, ph, ".", color=acc, ms=3.2)
    ax.set_yscale("log")
    ax.set_ylabel("Hz", color="#9aa4b8")

    ax = styled(fig.add_subplot(gs[2, :2]), f"Força de onset + batidas (DP Ellis) — {pro.tempo_bpm:.2f} BPM")
    env = np.asarray(pro.onset_envelope)
    te = np.arange(env.size) * (512 / buf.sample_rate)
    ax.fill_between(te, 0, env, color="#7c5cff", alpha=0.55, lw=0)
    for b in pro.beat_times_s:
        ax.axvline(b, color="#ff4d6d", lw=0.9, alpha=0.85)
    ax.set_xlabel("Tempo (s)", color="#9aa4b8")

    ax = styled(fig.add_subplot(gs[0:2, 2]), f"Cromagrama médio (HPSS) — {pro.key}")
    names = list(pro.chroma_mean.keys())
    vals = list(pro.chroma_mean.values())
    tonic = pro.key.split()[0]
    ax.barh(names[::-1], vals[::-1], color=[acc if n == tonic else "#3b4a66" for n in names[::-1]])
    ax.set_xlim(0, 1.05)

    ax = fig.add_subplot(gs[2, 2])
    ax.set_facecolor("#161a23")
    ax.set_axis_off()
    rows = [
        ("LUFS integrada", f"{pro.integrated_lufs:.2f}"),
        ("True peak", f"{pro.true_peak_dbtp:.2f} dBTP"),
        ("Tempo", f"{pro.tempo_bpm:.2f} BPM"),
        ("Batidas", str(len(pro.beat_times_s))),
        ("f0 mediana", f"{pro.f0_median_hz:.2f} Hz"),
        ("Vozeado", f"{100 * pro.f0_voiced_ratio:.1f} %"),
        ("Energia harmônica", f"{100 * pro.harmonic_energy_ratio:.1f} %"),
        ("Tonalidade (áudio)", f"{pro.key} (r={pro.key_correlation:.2f})"),
    ]
    if symbolic is not None:
        rows.append(("Tonalidade (partitura)", f"{symbolic.key} (r={symbolic.key_correlation:.2f})"))
    for k, (name, val) in enumerate(rows):
        y = 0.95 - k * 0.105
        ax.text(0.03, y, name, color="#9aa4b8", fontsize=10, transform=ax.transAxes, va="top")
        ax.text(0.97, y, val, color=fg, fontsize=10, weight="bold", ha="right", transform=ax.transAxes, va="top")
    return _save(fig, path)
