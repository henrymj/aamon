"""CIELAB angle-to-RGB conversions used by the unified task."""

from collections.abc import Callable
from typing import Any

import numpy as np
import psychopy.tools.colorspacetools as cst


AngleToRgb = Callable[[Any], np.ndarray]
NeutralRgb = Callable[[float], np.ndarray]


class ColorConverter:
    def __init__(
        self,
        angle_to_rgb: AngleToRgb,
        CIELAB_L: float,
        CIELAB_A: float,
        CIELAB_B: float,
        CIELAB_RADIUS: float,
    ) -> None:

        self.CIELAB_L = CIELAB_L
        self.CIELAB_A = CIELAB_A
        self.CIELAB_B = CIELAB_B
        self.CIELAB_RADIUS = CIELAB_RADIUS
        self.angle_to_rgb = lambda angle_vec: angle_to_rgb(
            angle_vec,
            CIELAB_L=self.CIELAB_L,
            CIELAB_A=self.CIELAB_A,
            CIELAB_B=self.CIELAB_B,
            CIELAB_RADIUS=self.CIELAB_RADIUS,
        )
        self.get_neutral_rgb = lambda lightness: angle_to_rgb(
            [0],
            CIELAB_L=lightness,
            CIELAB_A=0,
            CIELAB_B=0,
            CIELAB_RADIUS=0,
        )
        self.neutral_rgb = self.get_neutral_rgb(self.CIELAB_L)

    def __call__(self, angle_vec: Any) -> np.ndarray:
        return self.angle_to_rgb(angle_vec)


def schurgin_angle_to_rgb(
    angle_vec: Any,
    CIELAB_L: float,
    CIELAB_A: float,
    CIELAB_B: float,
    CIELAB_RADIUS: float,
) -> np.ndarray:
    angle_vec = np.asarray(angle_vec, dtype=float)
    scalar_input = angle_vec.ndim == 0
    angle_vec = np.atleast_1d(angle_vec)
    curr_CIE_a = CIELAB_A + (CIELAB_RADIUS * np.cos(np.radians(angle_vec)))
    curr_CIE_b = CIELAB_B + (CIELAB_RADIUS * np.sin(np.radians(angle_vec)))
    # convert CIELAB to XYZ
    var_Y1 = (CIELAB_L) / 116
    var_X1 = (curr_CIE_a / 500) + var_Y1
    var_Z1 = var_Y1 - (curr_CIE_b / 200)

    # corrections
    if var_Y1**3 > 0.008856:
        var_Y1 = var_Y1**3
    else:
        var_Y1 = (var_Y1 - 16 / 116) / 7.787

    var_X1_cube_idx = var_X1**3 > 0.008856
    var_X1[var_X1_cube_idx] = var_X1[var_X1_cube_idx] ** 3
    var_X1[~var_X1_cube_idx] = (var_X1[~var_X1_cube_idx] - 16 / 116) / 7.787

    var_Z1_cube_idx = var_Z1**3 > 0.008856
    var_Z1[var_Z1_cube_idx] = var_Z1[var_Z1_cube_idx] ** 3
    var_Z1[~var_Z1_cube_idx] = (var_Z1[~var_Z1_cube_idx] - 16 / 116) / 7.787

    ref_X = 95.047
    ref_Y = 100.000
    ref_Z = 108.883

    X = ref_X * var_X1
    Y = ref_Y * var_Y1
    Z = ref_Z * var_Z1

    # Convert XYZ to RGB

    var_X = X / 100
    var_Y = Y / 100
    var_Z = Z / 100

    var_R = (3.2406 * var_X) + (-1.5372 * var_Y) + (-0.4986 * var_Z)
    var_G = (-0.9689 * var_X) + (1.8758 * var_Y) + (0.0415 * var_Z)
    var_B = (0.0557 * var_X) + (-0.2040 * var_Y) + (1.0570 * var_Z)

    # corrections
    var_R_thresh_idx = var_R > 0.0031308
    var_R[var_R_thresh_idx] = 1.055 * (var_R[var_R_thresh_idx] ** (1 / 2.4)) - 0.055
    var_R[~var_R_thresh_idx] = 12.92 * var_R[~var_R_thresh_idx]

    var_G_thresh_idx = var_G > 0.0031308
    var_G[var_G_thresh_idx] = 1.055 * (var_G[var_G_thresh_idx] ** (1 / 2.4)) - 0.055
    var_G[~var_G_thresh_idx] = 12.92 * var_G[~var_G_thresh_idx]

    var_B_thresh_idx = var_B > 0.0031308
    var_B[var_B_thresh_idx] = 1.055 * (var_B[var_B_thresh_idx] ** (1 / 2.4)) - 0.055
    var_B[~var_B_thresh_idx] = 12.92 * var_B[~var_B_thresh_idx]

    rgb = np.stack((var_R, var_G, var_B), axis=-1)

    rgb = np.clip(2 * rgb - 1, -1, 1)
    return rgb[0] if scalar_input else rgb


def _psychopy_angle_to_rgb(
    angle_vec: Any,
    transfer_func: Any,
    CIELAB_L: float,
    CIELAB_A: float,
    CIELAB_B: float,
    CIELAB_RADIUS: float,
) -> np.ndarray:
    angle_vec = np.asarray(angle_vec, dtype=float)
    current_a = CIELAB_A + CIELAB_RADIUS * np.cos(np.radians(angle_vec))
    current_b = CIELAB_B + CIELAB_RADIUS * np.sin(np.radians(angle_vec))
    current_l = np.full_like(current_a, CIELAB_L)
    lab = np.stack((current_l, current_a, current_b), axis=-1)
    return cst.cielab2rgb(lab, clip=True, transferFunc=transfer_func)


def psychopy_srgb_angle_to_rgb(
    angle_vec: Any,
    CIELAB_L: float,
    CIELAB_A: float,
    CIELAB_B: float,
    CIELAB_RADIUS: float,
) -> np.ndarray:
    return _psychopy_angle_to_rgb(
        angle_vec, cst.srgbTF, CIELAB_L, CIELAB_A, CIELAB_B, CIELAB_RADIUS
    )


def psychopy_rec709_angle_to_rgb(
    angle_vec: Any,
    CIELAB_L: float,
    CIELAB_A: float,
    CIELAB_B: float,
    CIELAB_RADIUS: float,
) -> np.ndarray:
    return _psychopy_angle_to_rgb(
        angle_vec, cst.rec709TF, CIELAB_L, CIELAB_A, CIELAB_B, CIELAB_RADIUS
    )


def psychopy_linear_angle_to_rgb(
    angle_vec: Any,
    CIELAB_L: float,
    CIELAB_A: float,
    CIELAB_B: float,
    CIELAB_RADIUS: float,
) -> np.ndarray:
    return _psychopy_angle_to_rgb(
        angle_vec, None, CIELAB_L, CIELAB_A, CIELAB_B, CIELAB_RADIUS
    )


COLOR_ANGLE_CONVERTERS: dict[str, AngleToRgb] = {
    "Schurgin": schurgin_angle_to_rgb,
    "Psychopy_sRGB": psychopy_srgb_angle_to_rgb,
    "Psychopy_rec709": psychopy_rec709_angle_to_rgb,
    "Psychopy_Linear": psychopy_linear_angle_to_rgb,
}
