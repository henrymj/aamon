"""Nested radial-ring stimulus implementation."""

from typing import Any

import numpy as np
from psychopy import visual
from psychopy.tools.arraytools import createLumPattern

from aamon.color_utils import CIELAB_L, ColorConverter
from ._common import fixation_stimuli, show_change_examples, show_preview

ORI_VALUES = (45, 135)
GRATING_SF = 1.5
GRATING_PATTERN = "sqr"
RADIAL_PHASE_CYCLES = 0.25
COLOR_VALUES = (30, 170)
COLOR_CHANGE = 20
STIMULUS_SIZE_DEGREES = 6.0
RADIAL_GRATING_CYCLES = GRATING_SF * STIMULUS_SIZE_DEGREES / 2
FIXATION_OUTER = (
    STIMULUS_SIZE_DEGREES / 2 * abs(RADIAL_PHASE_CYCLES) / RADIAL_GRATING_CYCLES
)
FIXATION_INNER = 0.1
FIXATION_INNER_DOT = 0.05
CUSTOM_TEXTURE_RESOLUTION_PIXELS = 512


def make_black_to_color_tex(color_rgb: np.ndarray) -> np.ndarray:
    carrier = createLumPattern(GRATING_PATTERN, CUSTOM_TEXTURE_RESOLUTION_PIXELS)
    color_weight = (carrier + 1.0) / 2.0
    return -1.0 + color_weight[..., None] * (color_rgb + 1.0)


def make_black_to_color_radial_tex(color_rgb: np.ndarray) -> np.ndarray:
    coordinates = (
        (np.arange(CUSTOM_TEXTURE_RESOLUTION_PIXELS) + 0.5)
        / CUSTOM_TEXTURE_RESOLUTION_PIXELS
    ) * 2.0 - 1.0
    x, y = np.meshgrid(coordinates, coordinates)
    radius = np.sqrt(x**2 + y**2)
    phase = 2 * np.pi * (RADIAL_GRATING_CYCLES * radius + RADIAL_PHASE_CYCLES)
    if GRATING_PATTERN == "sin":
        carrier = -np.sin(phase)
    elif GRATING_PATTERN == "sqr":
        carrier = np.where(np.sin(phase) < 0, 1.0, -1.0)
    else:
        raise ValueError(f"Unsupported grating pattern: {GRATING_PATTERN}")
    color_weight = (carrier + 1.0) / 2.0
    return -1.0 + color_weight[..., None] * (color_rgb + 1.0)


def make_symmetric_circle_mask() -> np.ndarray:
    coordinates = (
        (np.arange(CUSTOM_TEXTURE_RESOLUTION_PIXELS) + 0.5)
        / CUSTOM_TEXTURE_RESOLUTION_PIXELS
    ) * 2.0 - 1.0
    x, y = np.meshgrid(coordinates, coordinates)
    return np.where(x**2 + y**2 <= 1.0, 1.0, -1.0)


def set_stimulus(
    stimulus: Any,
    orientation: float = 0.0,
    color: np.ndarray | None = None,
    texture: np.ndarray | None = None,
) -> None:
    stimulus.ori = orientation
    if texture is not None:
        stimulus.color = (1.0, 1.0, 1.0)
        stimulus.tex = texture
        stimulus._needTextureUpdate = True
        stimulus._needUpdate = True
    elif color is not None:
        stimulus.color = color


class NestedRingsStimulus:
    fixation_outer = FIXATION_OUTER

    def __init__(self, converter: ColorConverter) -> None:
        self.converter = converter
        self.win: Any | None = None
        self.mask: np.ndarray | None = None

    def init_stimuli(self, win: Any) -> dict[str, Any]:
        self.win = win
        stimuli = fixation_stimuli(
            win, FIXATION_OUTER, FIXATION_INNER, FIXATION_INNER_DOT
        )
        gray = self.converter.neutral_rgb(CIELAB_L)
        mask = make_symmetric_circle_mask()
        self.mask = mask
        gabor_kwargs = {
            "win": win,
            "tex": GRATING_PATTERN,
            "mask": mask,
            "sf": GRATING_SF,
            "size": STIMULUS_SIZE_DEGREES,
            "texRes": CUSTOM_TEXTURE_RESOLUTION_PIXELS,
            "units": "deg",
            "colorSpace": "rgb",
            "interpolate": True,
            "autoLog": False,
        }
        conjunction_kwargs = {
            **gabor_kwargs,
            "tex": np.zeros(
                (CUSTOM_TEXTURE_RESOLUTION_PIXELS, CUSTOM_TEXTURE_RESOLUTION_PIXELS, 3),
                dtype=float,
            ),
        }
        stimuli.update(
            {
                "orientation": visual.GratingStim(
                    **conjunction_kwargs, color=(1.0, 1.0, 1.0)
                ),
                "color": visual.GratingStim(
                    win=win,
                    tex=np.zeros(
                        (
                            CUSTOM_TEXTURE_RESOLUTION_PIXELS,
                            CUSTOM_TEXTURE_RESOLUTION_PIXELS,
                            3,
                        ),
                        dtype=float,
                    ),
                    mask=mask,
                    sf=1.0 / STIMULUS_SIZE_DEGREES,
                    size=STIMULUS_SIZE_DEGREES,
                    units="deg",
                    colorSpace="rgb",
                    color=(1.0, 1.0, 1.0),
                    autoLog=False,
                ),
                "placeholder": visual.GratingStim(
                    win=win,
                    tex=np.zeros(
                        (
                            CUSTOM_TEXTURE_RESOLUTION_PIXELS,
                            CUSTOM_TEXTURE_RESOLUTION_PIXELS,
                            3,
                        ),
                        dtype=float,
                    ),
                    mask=mask,
                    sf=1.0 / STIMULUS_SIZE_DEGREES,
                    size=STIMULUS_SIZE_DEGREES,
                    units="deg",
                    colorSpace="rgb",
                    color=(1.0, 1.0, 1.0),
                    autoLog=False,
                ),
                "conjunction": visual.GratingStim(
                    **conjunction_kwargs, color=(1.0, 1.0, 1.0)
                ),
                "ph_gray": gray,
                "grating_gray": gray,
            }
        )
        return stimuli

    def preview_stimuli(self, win: Any, shrinkage: float = 3) -> None:
        preview_size = STIMULUS_SIZE_DEGREES / shrinkage
        offset = preview_size / 2 + 1
        positions = [
            (-offset, offset),
            (offset, offset),
            (-offset, -offset),
            (offset, -offset),
        ]
        color, conjunction_color = self.converter(COLOR_VALUES)
        gray = self.converter.neutral_rgb(CIELAB_L)
        orientation, conjunction_orientation = ORI_VALUES
        specs = [
            (make_black_to_color_radial_tex(gray), 0.0),
            (make_black_to_color_radial_tex(color), 0.0),
            (make_black_to_color_tex(gray), orientation),
            (make_black_to_color_tex(conjunction_color), conjunction_orientation),
        ]
        mask = make_symmetric_circle_mask()
        previews = []
        for (texture, angle), position in zip(specs, positions, strict=True):
            preview = visual.GratingStim(
                win=win,
                tex=texture,
                mask=mask,
                sf=GRATING_SF * shrinkage if angle else 1.0 / preview_size,
                size=preview_size,
                units="deg",
                colorSpace="rgb",
                color=(1.0, 1.0, 1.0),
                pos=position,
                ori=angle,
                autoLog=False,
            )
            fixation = (
                visual.Circle(
                    win,
                    radius=FIXATION_OUTER / shrinkage,
                    fillColor="black",
                    lineColor="black",
                    units="deg",
                    edges=64,
                    pos=position,
                    autoLog=False,
                ),
                visual.Circle(
                    win,
                    radius=FIXATION_INNER / shrinkage,
                    fillColor="white",
                    lineColor="white",
                    units="deg",
                    edges=64,
                    pos=position,
                    autoLog=False,
                ),
                visual.Circle(
                    win,
                    radius=FIXATION_INNER_DOT / shrinkage,
                    fillColor="black",
                    lineColor="black",
                    units="deg",
                    edges=64,
                    pos=position,
                    autoLog=False,
                ),
            )
            previews.append((preview, fixation))
        show_preview(win, previews)

    def display_change_examples(self, win: Any, shrinkage: float = 4) -> bool:
        card_positions = [(-4.5, 2.5), (4.5, 2.5), (-4.5, -3.5), (4.5, -3.5)]
        gray = self.converter.neutral_rgb(CIELAB_L)
        before_color = self.converter([COLOR_VALUES[0]])[0]
        after_color = self.converter([COLOR_VALUES[0] + COLOR_CHANGE])[0]
        cards: list[tuple[str, list[Any], list[Any]]] = []
        examples = (
            ("Orientation", gray, (ORI_VALUES[0], ORI_VALUES[0] + 20)),
            ("Color", before_color, (COLOR_VALUES[0], COLOR_VALUES[0] + 20)),
            (
                "Conjunction: orientation",
                before_color,
                (ORI_VALUES[0], ORI_VALUES[0] + 20),
            ),
            (
                "Conjunction: color",
                before_color,
                (COLOR_VALUES[0], COLOR_VALUES[0] + 20),
            ),
        )

        for index, ((title, example_color, angles), (card_x, card_y)) in enumerate(
            zip(examples, card_positions, strict=True)
        ):
            before_x, after_x = card_x - 0.85, card_x + 0.85
            before_color = gray if index == 0 else example_color
            after_example_color = gray if index in (0, 2) else after_color
            before = []
            after = []
            example_size = STIMULUS_SIZE_DEGREES / shrinkage

            if index in (0, 2):
                before_tex = make_black_to_color_tex(before_color)
                after_tex = make_black_to_color_tex(gray)
                before_orientation = angles[0]
                after_orientation = angles[1]
            elif index == 1:
                before_tex = make_black_to_color_radial_tex(before_color)
                after_tex = make_black_to_color_radial_tex(after_example_color)
                before_orientation = 0
                after_orientation = 0
            else:
                before_tex = make_black_to_color_tex(before_color)
                after_tex = make_black_to_color_radial_tex(after_example_color)
                before_orientation = angles[0]
                after_orientation = 0

            before.append(
                visual.GratingStim(
                    win,
                    tex=before_tex,
                    mask=make_symmetric_circle_mask(),
                    sf=GRATING_SF * shrinkage
                    if before_orientation
                    else 1.0 / example_size,
                    size=example_size,
                    units="deg",
                    pos=(before_x, card_y),
                    ori=before_orientation,
                    color=(1.0, 1.0, 1.0),
                    autoLog=False,
                )
            )
            after.append(
                visual.GratingStim(
                    win,
                    tex=after_tex,
                    mask=make_symmetric_circle_mask(),
                    sf=GRATING_SF * shrinkage
                    if after_orientation
                    else 1.0 / example_size,
                    size=example_size,
                    units="deg",
                    pos=(after_x, card_y),
                    ori=after_orientation,
                    color=(1.0, 1.0, 1.0),
                    autoLog=False,
                )
            )
            cards.append((title, before, after))

        return show_change_examples(win, cards)

    def prepare(
        self, stimuli: dict[str, Any], feature: str, color: Any, orientation: float
    ) -> None:
        texture = (
            make_black_to_color_radial_tex(color)
            if feature in {"color", "placeholder"}
            else make_black_to_color_tex(color)
        )
        if feature in {"color", "placeholder"}:
            stimulus = visual.GratingStim(
                win=self.win,
                tex=texture,
                mask=self.mask,
                sf=1.0 / STIMULUS_SIZE_DEGREES,
                size=STIMULUS_SIZE_DEGREES,
                units="deg",
                colorSpace="rgb",
                color=(1.0, 1.0, 1.0),
                ori=0.0,
                interpolate=True,
                autoLog=False,
            )
        else:
            stimulus = visual.GratingStim(
                win=self.win,
                tex=texture,
                mask=self.mask,
                sf=GRATING_SF,
                size=STIMULUS_SIZE_DEGREES,
                texRes=CUSTOM_TEXTURE_RESOLUTION_PIXELS,
                units="deg",
                colorSpace="rgb",
                color=(1.0, 1.0, 1.0),
                ori=orientation,
                interpolate=True,
                autoLog=False,
            )
        stimuli[feature] = stimulus
        stimuli["_prepared"] = stimulus

    def draw(self, stimuli: dict[str, Any]) -> None:
        stimuli["_prepared"].draw()
