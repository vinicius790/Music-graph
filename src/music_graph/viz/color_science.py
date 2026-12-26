"""Ciencia da Cor Perceptual (IEC 61966-2-1 sRGB, Oklab, ITU-R BT.709 YCbCr) e Metricas Visuais SSIM/PSNR."""

from __future__ import annotations

import math

RGB = tuple[int, int, int]
RGBFloat = tuple[float, float, float]
Oklab = tuple[float, float, float]


def srgb_channel_to_linear(c_0_1: float) -> float:
    c = max(0.0, min(1.0, c_0_1))
    return (c / 12.92) if c <= 0.04045 else (((c + 0.055) / 1.055) ** 2.4)


def linear_channel_to_srgb(c_lin: float) -> float:
    c = max(0.0, min(1.0, c_lin))
    return (12.92 * c) if c <= 0.0031308 else (1.055 * (c ** (1.0 / 2.4)) - 0.055)


def srgb_to_oklab(rgb: RGB) -> Oklab:
    """Converte byte RGB `(0..255)` para coordenadas perceptuais `(L, a, b)` Oklab (Ottosson, 2020)."""
    r = srgb_channel_to_linear(rgb[0] / 255.0)
    g = srgb_channel_to_linear(rgb[1] / 255.0)
    b = srgb_channel_to_linear(rgb[2] / 255.0)

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = math.cbrt(l)
    m_ = math.cbrt(m)
    s_ = math.cbrt(s)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ok = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return (L, a, b_ok)


def oklab_to_srgb(lab: Oklab) -> RGB:
    """Inversa exata Oklab `(L, a, b)` -> byte RGB `(0..255)` com clamping de gamut."""
    L, a, b_ok = lab
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_ok
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_ok
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_ok

    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    return (
        int(round(linear_channel_to_srgb(r_lin) * 255.0)),
        int(round(linear_channel_to_srgb(g_lin) * 255.0)),
        int(round(linear_channel_to_srgb(b_lin) * 255.0)),
    )


def delta_e_oklab(c1: RGB, c2: RGB) -> float:
    """Distancia perceptual euclidiana Delta-E no espaco Oklab."""
    l1, a1, b1 = srgb_to_oklab(c1)
    l2, a2, b2 = srgb_to_oklab(c2)
    return math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2)


def blend_srgb_gamma_correct(fg: RGB, bg: RGB, alpha: float) -> RGB:
    """Mistura alfa fisicamente correta em luz linear (elimina halos escuros de mistura sRGB direta)."""
    a = max(0.0, min(1.0, alpha))
    inv = 1.0 - a
    out = [
        int(round(linear_channel_to_srgb(a * srgb_channel_to_linear(fg[i] / 255.0) + inv * srgb_channel_to_linear(bg[i] / 255.0)) * 255.0))
        for i in range(3)
    ]
    return (out[0], out[1], out[2])


def rgb_to_ycbcr_bt709(rgb: RGB) -> tuple[float, float, float]:
    """Conversao HDTV ITU-R BT.709 R'G'B' (0..255) -> Y'CbCr full-range."""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556 + 128.0
    cr = (r - y) / 1.5748 + 128.0
    return (y, cb, cr)


def ycbcr_to_rgb_bt709(ycbcr: tuple[float, float, float]) -> RGB:
    """Inversa HDTV ITU-R BT.709 Y'CbCr -> R'G'B' (0..255)."""
    y, cb, cr = ycbcr
    r = y + 1.5748 * (cr - 128.0)
    b = y + 1.8556 * (cb - 128.0)
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    return (
        max(0, min(255, int(round(r)))),
        max(0, min(255, int(round(g)))),
        max(0, min(255, int(round(b)))),
    )


def compute_rgb_ssim(buf_a: bytes | bytearray, buf_b: bytes | bytearray) -> float:
    """Calcula Structural Similarity Index multi-canal RGB (SSIM — Wang et al., 2004)."""
    if len(buf_a) != len(buf_b) or len(buf_a) < 3:
        raise ValueError("Buffers RGB devem ter o mesmo comprimento (>= 3 bytes).")
    n = len(buf_a) // 3
    denom_n = max(1, n - 1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim_sum = 0.0
    for ch in range(3):
        ca = [float(buf_a[3 * i + ch]) for i in range(n)]
        cb = [float(buf_b[3 * i + ch]) for i in range(n)]
        ma, mb = sum(ca) / n, sum(cb) / n
        va = sum((x - ma) ** 2 for x in ca) / denom_n
        vb = sum((y - mb) ** 2 for y in cb) / denom_n
        cov = sum((ca[i] - ma) * (cb[i] - mb) for i in range(n)) / denom_n
        ssim_sum += ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return ssim_sum / 3.0
