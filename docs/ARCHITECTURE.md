# Arquitetura Técnica v2.0 — `music_graph`

```mermaid
flowchart TB
    subgraph IN["Entradas & Interoperabilidade"]
        A1["Preset Original Sunline Math Groove (97 BPM, F minor)"]
        A2["JSON ScoreProject / SMF MIDI Type 0-1 / MusicXML 4.0"]
        A3["WAV PCM 8/16/24/32 / IEEE Float32"]
    end

    subgraph MATH["math_core/ — Matemática, Psicoacústica & Espaços Tonais"]
        M1["mapping.py + piecewise_model.py + symbolic.py"]
        M2["psychoacoustics.py (12-TET, JI 5-limit, N-EDO, Mel, Bark, ERB, ISO 226:2023)"]
        M3["tonal_spaces.py (DFT Z_12, Tonnetz 6-D P/L/R + HCDF, Spiral Array 3-D)"]
        M4["theory.py (Harmonia Romana, Voice-Leading, Entropia de Shannon)"]
    end

    subgraph AUDIO["audio/ — Síntese Virtual-Analog, Física & DSP/MIR"]
        S1["synth.py (6 Camadas PolyBLEP + RBJ Biquad Estéreo 48 kHz)"]
        S2["va_models.py (Zavalishin ZDF-SVF tanh, Chowning FM + Bessel, Membrana 2D, Karplus-Strong Thiran, Householder FDN 8x8)"]
        S3["dsp.py (FFT Radix-2, STFT, HPSS, ITU-R BS.1770-4 LUFS, YIN f0, Ellis DP Beat, Krumhansl-Schmuckler)"]
        S4["time_frequency.py (True Peak 4x FIR dBTP, CQT/VQT, Synchrosqueezed STFT, Chroma DTW)"]
    end

    subgraph VIZ["viz/ & integrations/ — Visualização Científica, WebGPU & Exportação"]
        V1["palettes.py + color_science.py (sRGB <-> Linear <-> Oklab, BT.709, SSIM) + png_canvas.py (SDF + GIF89a LZW)"]
        V2["5 Referências: desmos_style, spectrogram, stereo_dashboard, wave_surface_3d, oscilloscope"]
        V3["svg_pro.py + advanced_plots.py (CQT + SST PNG, Tonal Geometry SVG/PNG, Analysis Report 5-Panel)"]
        V4["interactive_html.py + webgpu_studio.py (WGSL Shader + AudioWorklet ZDF + WebCodecs H.264)"]
        V5["integrations/exporters.py (Desmos API v1.9 + tone, MusicXML 4.0, Faust .dsp, Csound .csd, SuperCollider .scd, MIDI 2.0 UMP, OSC 1.0)"]
    end

    IN --> MATH --> AUDIO --> VIZ
```

## Princípios de Engenharia Dual-Backend (Zero-Install)
1. **Núcleo 100% Biblioteca Padrão (`Python >= 3.11`):** executa integralmente sem instalar nem baixar pacotes externos (`numpy`, `scipy`, `matplotlib`, `librosa`, `ffmpeg` etc. permanecem estritamente opcionais em `optional_deps.py`).
2. **Rigor Matemático e Psicoacústico:** validação algébrica exata de $P(P^{-1}(y)) = y$, ortogonalidade de Bessel/Fourier, conservação unitária na matriz de Householder $H_8 = I - \frac{2}{8}\mathbf{1}\mathbf{1}^T$ e métrica perceptual `Oklab`/`SSIM`.
3. **Interoperabilidade Multi-Ecossistema:** geração e leitura nativa de `WAV`, `MIDI 1.0 SMF`, `MIDI 2.0 UMP 64-bit`, `MusicXML 4.0`, `Desmos API v1.9`, `Faust`, `Csound`, `SuperCollider` e `OSC 1.0` binário alinhado a 4 bytes.
4. **Reprodutibilidade Determinística:** síntese de percussão e testes estatísticos controlados por sementes explícitas (`random.Random(seed)`), garantindo `bit-exactness` entre execuções.
