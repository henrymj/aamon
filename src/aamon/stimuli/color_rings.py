"""Color-ring stimulus implementation."""

from typing import Any

import numpy as np
from psychopy import visual
from psychopy.tools.arraytools import createLumPattern

from aamon.color_utils import CIELAB_L, ColorConverter
from ._common import fixation_stimuli, show_change_examples, show_preview

ORI_VALUES = (25, 115)
COLOR_VALUES = (30, 170)
COLOR_CHANGE = 20
GRATING_PATTERN = "sqr"
GRATING_SF = 1.5
STIMULUS_SIZE_DEGREES = 6.0
COLOR_EDGE_WIDTH_DEGREES = 2.0
ORIENTATION_SIZE_DEGREES = STIMULUS_SIZE_DEGREES - COLOR_EDGE_WIDTH_DEGREES
CUSTOM_TEXTURE_RESOLUTION_PIXELS = 512
FIXATION_OUTER = 0.2
FIXATION_INNER = 0.1
FIXATION_INNER_DOT = 0.05


def make_symmetric_circle_mask() -> np.ndarray:
    coordinates = (
        (np.arange(CUSTOM_TEXTURE_RESOLUTION_PIXELS) + 0.5)
        / CUSTOM_TEXTURE_RESOLUTION_PIXELS
    ) * 2.0 - 1.0
    x, y = np.meshgrid(coordinates, coordinates)
    return np.where(x**2 + y**2 <= 1.0, 1.0, -1.0)


class ColorRingsStimulus:
    fixation_outer = FIXATION_OUTER

    def __init__(self, converter: ColorConverter) -> None:
        self.converter = converter

    def init_stimuli(self, win: Any) -> dict[str, Any]:
        stimuli = fixation_stimuli(
            win, FIXATION_OUTER, FIXATION_INNER, FIXATION_INNER_DOT
        )
        gray = self.converter.neutral_rgb(CIELAB_L)
        mask = make_symmetric_circle_mask()
        stimuli.update(
            {
                "orientation": visual.GratingStim(
                    win=win,
                    tex=GRATING_PATTERN,
                    mask=mask,
                    sf=GRATING_SF,
                    size=ORIENTATION_SIZE_DEGREES,
                    texRes=CUSTOM_TEXTURE_RESOLUTION_PIXELS,
                    units="deg",
                    colorSpace="rgb",
                    color=(1.0, 1.0, 1.0),
                    interpolate=True,
                    autoLog=False,
                ),
                "outer_ring": visual.Circle(
                    win,
                    radius=STIMULUS_SIZE_DEGREES / 2,
                    fillColor=tuple(gray),
                    lineColor=None,
                    units="deg",
                    edges=256,
                    autoLog=False,
                ),
                "inner_ring": visual.Circle(
                    win,
                    radius=ORIENTATION_SIZE_DEGREES / 2,
                    fillColor=win.color,
                    lineColor=None,
                    units="deg",
                    edges=256,
                    autoLog=False,
                ),
                "current_color": gray,
                "ph_gray": gray,
                "grating_gray": gray,
            }
        )
        return stimuli

    def preview_stimuli(self, win: Any, shrinkage: float = 3) -> None:
        preview_size = STIMULUS_SIZE_DEGREES / shrinkage
        preview_edge = ORIENTATION_SIZE_DEGREES / shrinkage
        offset = preview_size / 2 + 1
        positions = [
            (-offset, offset),
            (offset, offset),
            (-offset, -offset),
            (offset, -offset),
        ]
        gray = self.converter.neutral_rgb(CIELAB_L)
        color, conjunction_color = self.converter(COLOR_VALUES)
        orientation, conjunction_orientation = ORI_VALUES
        specs = [
            (gray, 0.0),
            (color, 0.0),
            (gray, orientation),
            (conjunction_color, conjunction_orientation),
        ]
        previews = []
        mask = make_symmetric_circle_mask()
        for (ring_color, angle), position in zip(specs, positions, strict=True):
            outer = visual.Circle(
                win,
                radius=preview_size / 2,
                fillColor=tuple(ring_color),
                lineColor=None,
                units="deg",
                pos=position,
                autoLog=False,
            )
            inner = visual.Circle(
                win,
                radius=preview_edge / 2,
                fillColor=win.color,
                lineColor=None,
                units="deg",
                pos=position,
                autoLog=False,
            )
            stimulus = _PreviewGroup([outer, inner])
            if angle:
                stimulus.stimuli.append(
                    visual.GratingStim(
                        win=win,
                        tex=GRATING_PATTERN,
                        mask=mask,
                        sf=GRATING_SF * shrinkage,
                        size=preview_edge,
                        units="deg",
                        colorSpace="rgb",
                        color=(1.0, 1.0, 1.0),
                        pos=position,
                        ori=angle,
                        autoLog=False,
                    )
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
            previews.append((stimulus, fixation))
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
            example_radius = STIMULUS_SIZE_DEGREES / 2 / shrinkage
            orienation_radius = ORIENTATION_SIZE_DEGREES / 2 / shrinkage
            before = [
                visual.Circle(
                    win,
                    radius=example_radius,
                    fillColor=tuple(before_color),
                    lineColor=None,
                    units="deg",
                    pos=(before_x, card_y),
                    edges=128,
                    autoLog=False,
                )
            ]
            after = [
                visual.Circle(
                    win,
                    radius=example_radius,
                    fillColor=tuple(after_example_color),
                    lineColor=None,
                    units="deg",
                    pos=(after_x, card_y),
                    edges=128,
                    autoLog=False,
                )
            ]
            if index in (0, 2, 3):
                before.append(
                    visual.GratingStim(
                        win,
                        tex=GRATING_PATTERN,
                        mask=make_symmetric_circle_mask(),
                        sf=GRATING_SF * shrinkage,
                        size=orienation_radius * 2,
                        units="deg",
                        pos=(before_x, card_y),
                        ori=angles[0],
                        color=(1.0, 1.0, 1.0),
                        autoLog=False,
                    )
                )
            if index in (0, 2):
                after.append(
                    visual.GratingStim(
                        win,
                        tex=GRATING_PATTERN,
                        mask=make_symmetric_circle_mask(),
                        sf=GRATING_SF * shrinkage,
                        size=orienation_radius * 2,
                        units="deg",
                        pos=(after_x, card_y),
                        ori=angles[1],
                        color=(1.0, 1.0, 1.0),
                        autoLog=False,
                    )
                )
            if index == 1:
                before.append(
                    visual.Circle(
                        win,
                        radius=orienation_radius,
                        fillColor=win.color,
                        lineColor=None,
                        units="deg",
                        pos=(before_x, card_y),
                        edges=128,
                        autoLog=False,
                    )
                )
            if index in (1, 3):
                after.append(
                    visual.Circle(
                        win,
                        radius=orienation_radius,
                        fillColor=win.color,
                        lineColor=None,
                        units="deg",
                        pos=(after_x, card_y),
                        edges=128,
                        autoLog=False,
                    )
                )
            cards.append((title, before, after))

        return show_change_examples(win, cards)

    def prepare(
        self, stimuli: dict[str, Any], feature: str, color: Any, orientation: float
    ) -> None:
        stimuli["_feature"] = feature
        stimuli["current_color"] = (
            stimuli["ph_gray"] if feature in {"placeholder", "orientation"} else color
        )
        stimuli["orientation"].ori = (
            orientation if feature in {"orientation", "conjunction"} else 0.0
        )

    def draw(self, stimuli: dict[str, Any]) -> None:
        stimuli["outer_ring"].setFillColor(stimuli["current_color"], colorSpace="rgb")
        stimuli["outer_ring"].draw()
        stimuli["inner_ring"].draw()
        if stimuli["_feature"] in {"orientation", "conjunction"}:
            stimuli["orientation"].draw()


class _PreviewGroup:
    def __init__(self, stimuli: list[Any]) -> None:
        self.stimuli = stimuli

    def draw(self) -> None:
        for stimulus in self.stimuli:
            stimulus.draw()
