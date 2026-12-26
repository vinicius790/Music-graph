# Music Graph v2.0 — Plataforma Integral de Modelagem Matemática Musical, Síntese Virtual-Analog, MIR/DSP e Visualização Científica em Python

Implementação completa do tratado [PLANO_DE_DESENVOLVIMENTO_GRAFICO_MUSICAL.md](../PLANO_DE_DESENVOLVIMENTO_GRAFICO_MUSICAL.md) com arquitetura **Dual-Backend 100% Zero-Install** (opera integralmente apenas com a biblioteca padrão do Python `>= 3.11`, sem instalar nem baixar nenhum pacote externo no PC, ativando aceleradores científicos automaticamente quando presentes).

## Capacidades Implementadas em `src/music_graph/` (v2.0.0 Integral)

- **Matemática, Psicoacústica e Espaços Tonais Algébricos (`math_core/`):**
  - Mapeamentos exatos do vídeo Desmos (`n(x)`, `P(m)`, $P^{-1}(y)$, $f(y)$, `NaN` em silêncios, envelopes `exp(-1000h/90)` e `exp(-135c)`, vibrato `5,2 Hz`, auditoria simbólica).
  - Sistemas de afinação: `12-TET`, *Just Intonation* `5-limit` e **`7-limit`** (`7/4`), **Pitagórica**, **Mesotônica `1/4-coma`**, **Werckmeister III**, `$N$-EDO`, comas Pitagórica e Sintônica; escalas perceptuais **`Mel` (HTK e Slaney)**, **`Bark` (Traunmüller)**, **`ERB` (Glasberg & Moore)** e contornos de igual sonoridade **`ISO 226:2023`** (direta e inversa `SPL → phon`).
  - Espaços tonais: **DFT de conjuntos de classes de altura em $\mathbb{Z}_{12}$** (Lewin / Quinn / Amiot $|\hat{c}_1|\dots|\hat{c}_6|$), **Tonnetz Neo-Riemanniano 6-D** ($P, L, R$ + HCDF de Harte) e **Spiral Array Helicoidal 3-D** de Elaine Chew (*Center of Effect*).
- **Síntese Virtual-Analog, Modelagem Física e DSP/MIR Broadcast (`audio/`):**
  - Sintetizador estéreo `48 kHz` de 6 camadas (`LEAD`, `KICK`, `SNARE`, `HI-HAT`, `STRINGS`, `SYNTH` `y`/`y2`) com motor duplo **`--engine classic`** (`PolyBLEP2 + RBJ Biquad`) e **`--engine va_pro`** (**`PolyBLEP4` B-Spline `> 65 dB`**, **`BLIT`**, filtros **ZDF/TPT State Variable** de Vadim Zavalishin com saturação `tanh`, síntese **FM de Chowning** + funções de Bessel $J_n(I)$, modos próprios de Bessel de **membrana circular 2D**, corda **Karplus-Strong** com *allpass* fracionário de Thiran e reverberador estéreo **Householder FDN `8×8`**).
  - Análise DSP/MIR: FFT Radix-2, STFT, **CQT & VQT**, **Reatribuição Tempo-Frequência ($\hat{t}, \hat{\omega}$) & Synchrosqueezing Complexo com reconstrução cirúrgica de modos (`reconstruct_sst_mode`)**, **HPSS**, Loudness **ITU-R BS.1770-4 / EBU R128 (`LUFS`) + True Peak Polifásico `4×` (`dBTP`)**, rastreadores **`YIN`**, **`pYIN` (HMM/Viterbi)** e **`SWIPE'`**, **Ellis DP Beat Tracking**, **Krumhansl-Schmuckler** e alinhamento áudio-partitura por **Dynamic Time Warping (`DTW`)**.
- **Visualizações PNG, SVG, GIF89a, Ciência da Cor Oklab/SSIM e Estúdios WebGPU/HTML5 (`viz/`):**
  - Todas as 5 referências visuais (`Desmos 9:16 720×1280` PNG/SVG/Storyboard/GIF, `Spectrogram magma`, `Stereo 4-Panel Dashboard`, `3D Wave Surface`, `Digital Oscilloscope`), além de **`cqt_synchrosqueezed.png`**, **`tonal_geometry.svg/.png`**, **`psychoacoustics_and_va.svg/.png`**, **`analysis_report.svg/.png`**, **`studio_interactive.html`**, **`desmos_timeline_video.html`** (`33,6 s @ 60 FPS`) e **`webgpu_worklet_studio.html`** (Shader `WGSL` WebGPU + `AudioWorklet` ZDF-SVF + `WebCodecs` H.264).
  - Conversões exatas `sRGB ↔ Linear ↔ Oklab`, `ITU-R BT.709 Y'CbCr` e métrica perceptual **`SSIM`** multicanal RGB.
- **Interoperabilidade, Telemetria em Tempo Real, Receitas e CI/CD (`integrations/`, `examples/`, `.github/workflows/ci.yml`):**
  - Exportadores/parsers nativos para **Desmos API v1.9 + `tone()`**, **MusicXML 4.0** (ida e volta), **Faust DSP (`.dsp`)**, **Csound (`.csd`)**, **SuperCollider (`.scd`)**, **MIDI 1.0 SMF (`Type 0/1`)**, **MIDI 2.0 Universal MIDI Packets (`UMP 64-bit`)**, **Open Sound Control (`OSC 1.0` UDP)**, **Servidor WebSocket RFC 6455 em Python puro** e **Widget Jupyter Interativo**.
  - Receitas prontas: `examples/demo_compose_d_minor.py` (composição algorítmica em Ré menor + VA-Pro + 24-bit WAV), `examples/manim_wave_scene.py` (cena Manim 4K) e pipeline CI multiplataforma `.github/workflows/ci.yml`.

## Execução Rápida (Zero Instalações)

```powershell
cd "H:\Meu Drive\Repositórios pro meu GitHub\Gráfico musical em pyhton\Projeto"
$env:PYTHONPATH = "src"

py -3.15 -m music_graph doctor
py -3.15 -m music_graph verify-math
py -3.15 -m music_graph generate-all --out output --engine va_pro --reverb-wet 0.12
py -3.15 -m music_graph pitch-compare --audio output/stems/lead.wav
py -3.15 -m music_graph align-dtw --audio output/master_mix.wav
py -3.15 -m music_graph stream --fps 60 --duration 2.0 --dry-run
py -3.15 -W error::SyntaxWarning -m unittest discover -s tests -v
```
