"""Interface desktop opcional em PySide6 + PyQtGraph (extra `[gui]`)."""

from __future__ import annotations

import json
import sys

from music_graph.audio.dsp import analyze_audio, compute_stft
from music_graph.audio.io import read_audio
from music_graph.audio.preset_groove import build_sunline_math_groove
from music_graph.audio.synth import synthesize_score
from music_graph.math_core.piecewise_model import evaluate_layer_curves


def launch_desktop_app() -> int:
    """Inicia janela desktop PySide6 + PyQtGraph se o extra `[gui]` estiver instalado."""
    try:
        import pyqtgraph as pg  # type: ignore[import-not-found]
        from PySide6.QtWidgets import (  # type: ignore[import-not-found]
            QApplication, QFileDialog, QHBoxLayout, QMainWindow,
            QPushButton, QTabWidget, QTextEdit, QVBoxLayout, QWidget,
        )
    except ImportError:
        print(
            "GUI desktop requer o extra opcional `[gui]`: pip install \".[gui]\"\n"
            "Alternativa zero-install: abra `output/studio_interactive.html` no navegador.",
            file=sys.stderr,
        )
        return 2

    app = QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle("Music Graph Desktop Studio")
    win.resize(1100, 720)
    root = QWidget()
    layout = QVBoxLayout(root)
    bar = QHBoxLayout()
    btn_preset, btn_open = QPushButton("Gerar Preset Original"), QPushButton("Abrir WAV")
    bar.addWidget(btn_preset)
    bar.addWidget(btn_open)
    layout.addLayout(bar)
    tabs = QTabWidget()
    desmos_plot = pg.PlotWidget(title="Curvas Desmos y(x)")
    desmos_plot.setBackground("w")
    wave_plot = pg.PlotWidget(title="Osciloscopio")
    wave_plot.setBackground("k")
    report_view = QTextEdit()
    report_view.setReadOnly(True)
    tabs.addTab(desmos_plot, "Desmos")
    tabs.addTab(wave_plot, "Osciloscopio")
    tabs.addTab(report_view, "Relatorio DSP")
    layout.addWidget(tabs)

    def load_preset() -> None:
        score = build_sunline_math_groove()
        res = synthesize_score(score)
        report = analyze_audio(res.mix)
        desmos_plot.clear()
        t_grid = [i / 299.0 * score.duration_s for i in range(300)]
        for layer in score.layers:
            for curve in evaluate_layer_curves(layer, t_grid, apply_offset=True):
                desmos_plot.plot([-8.0 + (i / 299.0) * 16.0 for i in range(300)], curve.y, pen=pg.mkPen("k", width=2))
        wave_plot.clear()
        wave_plot.plot(res.mix.to_mono()[::8], pen=pg.mkPen("#00F5FF", width=1))
        report_view.setPlainText(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))

    def open_wav() -> None:
        path, _ = QFileDialog.getOpenFileName(win, "Selecionar WAV", "", "Audio (*.wav)")
        if not path:
            return
        buf = read_audio(path)
        report = analyze_audio(buf)
        _ = compute_stft(buf.to_mono(), buf.sample_rate, n_fft=1024, hop_length=512)
        wave_plot.clear()
        wave_plot.plot(buf.to_mono()[::8], pen=pg.mkPen("#00F5FF", width=1))
        report_view.setPlainText(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))

    btn_preset.clicked.connect(load_preset)
    btn_open.clicked.connect(open_wav)
    win.setCentralWidget(root)
    load_preset()
    win.show()
    return int(app.exec())
