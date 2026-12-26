"""Receita B (Capitulo 16.2): Cena Manim Community 4K consumindo ScoreProject e AudioBuffer de `music_graph`.

Execucao opcional quando `manim` estiver instalado:
    manim -pqh examples/manim_wave_scene.py SoundFuncSurface3D
"""

from __future__ import annotations

try:
    import numpy as np  # type: ignore[import-not-found]
    from manim import BLACK, DEGREES, Surface, ThreeDAxes, ThreeDScene  # type: ignore[import-not-found]
    from music_graph.audio.preset_groove import build_sunline_math_groove
    from music_graph.audio.synth import synthesize_score

    class SoundFuncSurface3D(ThreeDScene):
        """Superficie 3D temporal sincronizada com o envelope RMS real de Sunline Math Groove."""

        def construct(self) -> None:
            self.camera.background_color = BLACK
            score = build_sunline_math_groove()
            mix = synthesize_score(score, engine="va_pro").mix
            mono = np.asarray(mix.to_mono(), dtype=float)
            mono /= max(float(np.max(np.abs(mono))), 1e-9)

            axes = ThreeDAxes(x_range=[0, 10, 1], y_range=[0, 10, 1], z_range=[-1.2, 1.2, 0.4])
            self.set_camera_orientation(phi=66 * DEGREES, theta=-58 * DEGREES)

            def wave_fn(u: float, v: float) -> np.ndarray:
                tf = v / 10.0
                uf = u / 10.0
                idx = min(len(mono) - 1, max(0, int(tf * (len(mono) - 1))))
                amp = 0.5 + 0.5 * abs(float(mono[idx]))
                z = amp * (0.78 * np.cos(2 * np.pi * 1.45 * uf - 2.15 * tf) + 0.22 * np.cos(2 * np.pi * 2.9 * uf - 2.8 * tf)) * (1 - 0.16 * tf)
                return axes.c2p(u, v, z)

            surf = Surface(wave_fn, u_range=[0, 10], v_range=[0, 10], resolution=(32, 64), fill_opacity=0.25)
            self.add(axes, surf)
except ImportError:
    SoundFuncSurface3D = None  # type: ignore[assignment]
