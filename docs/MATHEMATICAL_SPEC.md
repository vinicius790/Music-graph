# Especificação Matemática v2.0 — `music_graph`

## 1. Mapeamento Espaço–Tempo [DEMONSTRADO]

$$n(x) = \left\lfloor \frac{(x + 8)\cdot 237526}{16} + 0.5 \right\rfloor \bmod 237526$$

- Domínio horizontal: `x ∈ [-8, +8]` (largura `16`), `fs = 48000 Hz`, `N_loop = 237526` amostras.
- **[DEDUÇÃO]** Duração `T_loop = 237526 / 48000 ≈ 4.9484583 s`; em 2 compassos `4/4` (`8` tempos): `BPM = 8 * 60 / T_loop ≈ 97.000 BPM`.

## 2. Projeção MIDI ↔ `y` ↔ Frequência [DEMONSTRADO + DEDUÇÃO]

$$P(m) = \frac{\ln(440 / 178.75) + (m - 69)\frac{\ln 2}{12}}{0.45} = \frac{1}{0.45}\ln\!\left(\frac{f(m)}{178.75}\right)$$

$$m(y) = 69 + \frac{12}{\ln 2}\left(0.45 y - \ln\frac{440}{178.75}\right), \qquad f(y) = 178.75\,e^{0.45 y}$$

- `1 semitom`: `Δy = ln(2) / (12 * 0.45) ≈ 0.128361`; `1 oitava`: `Δy = ln(2) / 0.45 ≈ 1.540327`; `y = 0 ⇔ f = 178.75 Hz`.

## 3. Envelopes Temporais e Descontinuidades [DEMONSTRADO]

- **Kick:** `exp(-1000 * h / 90)` (`τ = 90 ms`).
- **Snare:** `exp(-135 * c)` (`τ ≈ 7.41 ms`, curva curta em `"L"`).
- **Vibrato:** `0.16 * sin(2π * 5.2 * h) * min(1, h / 0.5)`.
- **Silêncios:** `0/0 → NaN` (quebra topológica exata da polilinha sem segmentos espúrios).

## 4. Psicoacústica e Sistemas de Afinação (`math_core/psychoacoustics.py`)

- **Temperamentos:** `12-TET`, *Just Intonation* `5-limit`, `$N$-EDO` ($f = f_{\text{ref}} 2^{k/N}$), coma Pitagórica ($3^{12}/2^{19} \approx 23.46\text{ cents}$) e coma Sintônica ($81/80 \approx 21.51\text{ cents}$).
- **Escalas Auditivas:** Mel HTK e Slaney/Librosa, Bark de Traunmüller (1990), $\text{ERB}_N$ de Glasberg & Moore (1990) e contornos de igual sonoridade **ISO 226:2023** (`20..12500 Hz`, `phon ↔ dB SPL`).

## 5. Espaços Tonais Algébricos e Geométricos (`math_core/tonal_spaces.py`)

- **DFT em $\mathbb{Z}_{12}$ (Lewin / Quinn / Amiot):** $\hat{c}_k = \sum_{p=0}^{11} c_p e^{-i 2\pi k p / 12}$ ($k=1\dots 6$: cromaticidade, tritonicidade, triadicidade aumentada, octatonicidade, diatonicidade, escala de tons inteiros).
- **Tonnetz 6-D & HCDF (Harte et al. 2006):** imersão em $\mathbb{R}^6$ por quintas ($r_1=1$), terças menores ($r_2=1$) e terças maiores ($r_3=0.5$), mais involuções Neo-Riemannianas $P, L, R$.
- **Spiral Array 3-D (Elaine Chew 2000):** $\mathbf{P}(k) = [r\sin(k\pi/2),\, r\cos(k\pi/2),\, k h]^T$ na linha das quintas e *Center of Effect* ponderado.

## 6. Síntese Virtual-Analog e Física (`audio/va_models.py`)

- **Zavalishin ZDF/TPT SVF:** integrador trapezoidal $g = \tan(\pi f_c / f_s)$ com realimentação instantânea sem atraso unitário e não linearidade `tanh`.
- **FM de Chowning & Série de Bessel:** $s(t) = \sin(\omega_c t + I\sin(\omega_m t)) = \sum_{n=-\infty}^{\infty} J_n(I)\sin((\omega_c + n\omega_m)t)$, largura de banda de Carson $B \approx 2(I+1)f_m$.
- **Membrana Circular 2D, Karplus-Strong + Thiran & Householder FDN:** raízes $\alpha_{mn}$ de $J_m$ para modos inarmônicos de tambor; filtro *allpass* fracionário de Thiran $a_1 = (1-\Delta)/(1+\Delta)$; matriz ortogonal $H_8 = I - \frac{2}{8}\mathbf{1}\mathbf{1}^T$ com linhas de atraso primas entre si.

## 7. Tempo-Frequência de Alta Resolução, Loudness e Cor (`audio/time_frequency.py`, `viz/color_science.py`)

- **CQT / VQT & Synchrosqueezed STFT (Daubechies et al. 2011):** frequência instantânea $\hat{\omega}(t,\omega) = \frac{\partial_t V_x(t,\omega)}{2\pi i V_x(t,\omega)}$ e concentração vertical de energia espectral.
- **Loudness Broadcast & True Peak:** `ITU-R BS.1770-4` (*K-weighting* + gating `-70 LUFS` / `-10 LU`) e `True Peak` polifásico `4×` (`sinc-Kaiser`, `dBTP`).
- **DTW & Ciência da Cor:** alinhamento ótimo cosseno `Chroma DTW`; espaço perceptual **Oklab** (Ottosson 2020), `ITU-R BT.709` e índice estrutural **`SSIM`** (Wang et al. 2004).
