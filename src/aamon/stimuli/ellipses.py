"""Ellipse stimulus implementation."""

from typing import Any

import numpy as np
from psychopy import visual

from aamon.color_utils import CIELAB_L, ColorConverter
from ._common import fixation_stimuli, show_change_examples, show_preview

ORI_VALUES = (45, 135)
COLOR_VALUES = (30, 170)
COLOR_CHANGE = 20
STIMULUS_SIZE_DEGREES = 6.0
ELLIPSE_ASPECT_RATIO = 3.0
ELLIPSE_MAJOR_DIAMETER = STIMULUS_SIZE_DEGREES
ELLIPSE_MINOR_DIAMETER = ELLIPSE_MAJOR_DIAMETER / ELLIPSE_ASPECT_RATIO
CIRLCE_RADIUS = np.sqrt(ELLIPSE_MAJOR_DIAMETER * ELLIPSE_MINOR_DIAMETER / 4)
CIRCLE_DIAMETER = 2 * CIRLCE_RADIUS

FIXATION_RADIUS = 0.05


def ellipse_vertices(edges: int = 128) -> list[tuple[float, float]]:
    angles = np.linspace(0, 2 * np.pi, edges, endpoint=False)
    return [
        (float(0.5 * np.cos(angle)), float(0.5 * np.sin(angle))) for angle in angles
    ]


class EllipsesStimulus:
    def __init__(self, converter: ColorConverter) -> None:
        self.converter = converter

    def init_stimuli(self, win: Any) -> dict[str, Any]:
        stimuli = fixation_stimuli(win, FIXATION_RADIUS)
        gray = self.converter.neutral_rgb(CIELAB_L)
        shape_kwargs = {"win": win, "units": "deg", "autoLog": False}
        stimuli.update(
            {
                "orientation": visual.ShapeStim(
                    **shape_kwargs,
                    vertices=ellipse_vertices(),
                    size=(ELLIPSE_MAJOR_DIAMETER, ELLIPSE_MINOR_DIAMETER),
                    lineWidth=0,
                ),
                "color": visual.Circle(
                    **shape_kwargs,
                    radius=CIRCLE_DIAMETER / 2,
                ),
                "placeholder": visual.Circle(
                    **shape_kwargs,
                    radius=CIRCLE_DIAMETER / 2,
                ),
                "conjunction": visual.ShapeStim(
                    **shape_kwargs,
                    vertices=ellipse_vertices(),
                    size=(ELLIPSE_MAJOR_DIAMETER, ELLIPSE_MINOR_DIAMETER),
                    lineWidth=0,
                ),
                "ph_gray": gray,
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
            (gray, 0.0, False),
            (color, 0.0, False),
            (gray, orientation, True),
            (conjunction_color, conjunction_orientation, True),
        ]
        previews = []
        for (color, angle, is_ellipse), position in zip(specs, positions, strict=True):
            if is_ellipse:
                shape = visual.ShapeStim(
                    win,
                    vertices=ellipse_vertices(),
                    size=(
                        ELLIPSE_MAJOR_DIAMETER / shrinkage,
                        ELLIPSE_MINOR_DIAMETER / shrinkage,
                    ),
                    fillColor=color,
                    lineColor=color,
                    colorSpace="rgb",
                    units="deg",
                    ori=angle,
                    pos=position,
                    lineWidth=0,
                    autoLog=False,
                )
            else:
                shape = visual.Circle(
                    win,
                    radius=CIRCLE_DIAMETER / shrinkage / 2,
                    fillColor=color,
                    lineColor=color,
                    colorSpace="rgb",
                    units="deg",
                    edges=128,
                    pos=position,
                    autoLog=False,
                )
            fixation = (
                visual.Circle(
                    win,
                    radius=FIXATION_RADIUS / shrinkage,
                    fillColor="black",
                    lineColor="black",
                    units="deg",
                    edges=64,
                    pos=position,
                    autoLog=False,
                ),
            )
            previews.append((_PreviewGroup([shape]), fixation))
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
            example_major = ELLIPSE_MAJOR_DIAMETER / shrinkage
            example_minor = ELLIPSE_MINOR_DIAMETER / shrinkage
            example_circle_radius = CIRCLE_DIAMETER / shrinkage / 2
            before = [
                (
                    visual.Circle(
                        win,
                        radius=example_circle_radius,
                        fillColor=before_color,
                        lineColor=before_color,
                        units="deg",
                        pos=(before_x, card_y),
                        edges=128,
                        autoLog=False,
                    )
                    if index == 1
                    else visual.ShapeStim(
                        win,
                        vertices=ellipse_vertices(),
                        size=(example_major, example_minor),
                        fillColor=before_color,
                        lineColor=before_color,
                        units="deg",
                        pos=(before_x, card_y),
                        ori=angles[0],
                        lineWidth=0,
                        autoLog=False,
                    )
                ),
            ]
            after = [
                (
                    visual.Circle(
                        win,
                        radius=example_circle_radius,
                        fillColor=after_example_color,
                        lineColor=after_example_color,
                        units="deg",
                        pos=(after_x, card_y),
                        edges=128,
                        autoLog=False,
                    )
                    if index in (1, 3)
                    else visual.ShapeStim(
                        win,
                        vertices=ellipse_vertices(),
                        size=(example_major, example_minor),
                        fillColor=after_example_color,
                        lineColor=after_example_color,
                        units="deg",
                        pos=(after_x, card_y),
                        ori=angles[1] if index in (0, 2) else 0,
                        lineWidth=0,
                        autoLog=False,
                    )
                ),
            ]
            cards.append((title, before, after))

        return show_change_examples(win, cards)

    def prepare(
        self, stimuli: dict[str, Any], feature: str, color: Any, orientation: float
    ) -> None:
        stimuli["_feature"] = feature
        stimuli["_color"] = color
        stimuli["_orientation"] = (
            orientation if feature in {"orientation", "conjunction"} else 0.0
        )

    def draw(self, stimuli: dict[str, Any]) -> None:
        stimulus = stimuli[stimuli["_feature"]]
        stimulus.ori = stimuli["_orientation"]
        stimulus.setFillColor(stimuli["_color"], colorSpace="rgb")
        stimulus.setLineColor(stimuli["_color"], colorSpace="rgb")
        stimulus.draw()


class _PreviewGroup:
    def __init__(self, stimuli: list[Any]) -> None:
        self.stimuli = stimuli

    def draw(self) -> None:
        for stimulus in self.stimuli:
            stimulus.draw()
