"""Exemplo reproduzivel: gera o preset original e todas as visualizacoes em `output/`."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from music_graph.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["generate-all", "--out", str(ROOT / "output")]))
