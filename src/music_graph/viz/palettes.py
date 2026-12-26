"""Colormaps calibrados (256 entradas RGB) fieis as quatro imagens de referencia."""

from __future__ import annotations

RGB = tuple[int, int, int]


def _build_lut(stops: list[tuple[float, RGB]]) -> list[RGB]:
    lut: list[RGB] = []
    for i in range(256):
        t = i / 255.0
        for j in range(len(stops) - 1):
            t0, c0 = stops[j]
            t1, c1 = stops[j + 1]
            if t <= t1 or j == len(stops) - 2:
                u = 0.0 if t1 == t0 else max(0.0, min(1.0, (t - t0) / (t1 - t0)))
                lut.append((
                    int(round(c0[0] + (c1[0] - c0[0]) * u)),
                    int(round(c0[1] + (c1[1] - c0[1]) * u)),
                    int(round(c0[2] + (c1[2] - c0[2]) * u)),
                ))
                break
    return lut


MAGMA_LUT: list[RGB] = _build_lut([
    (0.00, (0, 0, 4)), (0.14, (24, 15, 61)), (0.28, (68, 15, 118)),
    (0.42, (114, 31, 129)), (0.56, (163, 48, 126)), (0.70, (216, 69, 108)),
    (0.84, (249, 137, 94)), (0.94, (254, 199, 139)), (1.00, (252, 253, 191)),
])

THERMAL_LUT: list[RGB] = _build_lut([
    (0.00, (4, 2, 6)), (0.22, (48, 8, 22)), (0.45, (140, 22, 16)),
    (0.68, (220, 82, 18)), (0.86, (250, 178, 52)), (1.00, (255, 244, 168)),
])

WAVE3D_LUT: list[RGB] = _build_lut([
    (0.00, (70, 212, 242)), (0.28, (110, 224, 178)), (0.52, (238, 238, 88)),
    (0.76, (250, 156, 48)), (1.00, (235, 62, 34)),
])

OSC_LUT: list[RGB] = _build_lut([
    (0.00, (0, 245, 255)), (0.45, (28, 186, 255)), (1.00, (56, 104, 255)),
])


def sample_lut(lut: list[RGB], value_0_1: float) -> RGB:
    """Retorna cor RGB da tabela para valor normalizado em [0, 1]."""
    return lut[int(round(max(0.0, min(1.0, value_0_1)) * 255.0))]
