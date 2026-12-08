"""Ellipse stimulus implementation."""

from typing import Any

import numpy as np
from psychopy import visual

from aamon.color_utils import CIELAB_L, ColorConverter
from ._common import fixation_stimuli, show_change_examples, show_preview

ELLIPSE_ASPECT_RATIO = 3.0


def ellipse_vertices(edges: int = 128) -> list[tuple[float, float]]:
    angles = np.linspace(0, 2 * np.pi, edges, endpoint=False)
    return [
        (float(0.5 * np.cos(angle)), float(0.5 * np.sin(angle))) for angle in angles
    ]


class EllipsesStimulus:
    def __init__(
        self,
        converter: ColorConverter,
        *,
        ori_values: tuple[int, int],
        color_values: tuple[int, int],
        ori_change: float,
        color_change: float,
        stimulus_size_degrees: float,
        fixation_radius: float,
    ) -> None:
        self.converter = converter
        self.ori_values = ori_values
        self.color_values = color_values
        self.ori_change = ori_change
        self.color_change = color_change
        self.stimulus_size_degrees = stimulus_size_degrees
        self.fixation_radius = fixation_radius
        self.ellipse_major_diameter = stimulus_size_degrees
        self.ellipse_minor_diameter = self.ellipse_major_diameter / ELLIPSE_ASPECT_RATIO
        self.circle_radius = np.sqrt(
            self.ellipse_major_diameter * self.ellipse_minor_diameter / 4
        )
        self.circle_diameter = 2 * self.circle_radius

    def init_stimuli(self, win: Any) -> dict[str, Any]:
        stimuli = fixation_stimuli(win, self.fixation_radius)
        gray = self.converter.neutral_rgb(CIELAB_L)
        shape_kwargs = {"win": win, "units": "deg", "autoLog": False}
        stimuli.update(
            {
                "orientation": visual.ShapeStim(
                    **shape_kwargs,
                    vertices=ellipse_vertices(),
                    size=(self.ellipse_major_diameter, self.ellipse_minor_diameter),
                    lineWidth=5,
                    lineColor="black",
                ),
                "color": visual.Circle(
                    **shape_kwargs,
                    radius=self.circle_diameter / 2,
                    lineWidth=5,
                    lineColor="black",
                ),
                "placeholder": visual.Circle(
                    **shape_kwargs,
                    radius=self.circle_diameter / 2,
                    lineWidth=5,
                    lineColor="black",
                ),
                "conjunction": visual.ShapeStim(
                    **shape_kwargs,
                    vertices=ellipse_vertices(),
                    size=(self.ellipse_major_diameter, self.ellipse_minor_diameter),
                    lineWidth=5,
                    lineColor="black",
                ),
                "gray": gray,
            }
        )
        return stimuli

    def preview_stimuli(self, win: Any, shrinkage: float = 3) -> None:
        preview_size = self.stimulus_size_degrees / shrinkage
        offset = preview_size / 2 + 1
        positions = [
            (-offset, offset),
            (offset, offset),
            (-offset, -offset),
            (offset, -offset),
        ]
        color, conjunction_color = self.converter(self.color_values)
        gray = self.converter.neutral_rgb(CIELAB_L)
        orientation, conjunction_orientation = self.ori_values
        specs = [
            (win.color, 0.0, False),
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
                        self.ellipse_major_diameter / shrinkage,
                        self.ellipse_minor_diameter / shrinkage,
                    ),
                    fillColor=color,
                    colorSpace="rgb",
                    units="deg",
                    ori=angle,
                    pos=position,
                    lineWidth=5,
                    lineColor="black",
                    autoLog=False,
                )
            else:
                shape = visual.Circle(
                    win,
                    radius=self.circle_diameter / shrinkage / 2,
                    fillColor=color,
                    colorSpace="rgb",
                    units="deg",
                    edges=128,
                    pos=position,
                    lineWidth=5,
                    lineColor="black",
                    autoLog=False,
                )
            fixation = (
                visual.Circle(
                    win,
                    radius=self.fixation_radius / shrinkage,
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
        before_color = self.converter([self.color_values[0]])[0]
        after_color = self.converter([self.color_values[0] + self.color_change])[0]
        cards: list[tuple[str, list[Any], list[Any]]] = []
        examples = (
            (
                "Orientation",
                gray,
                (self.ori_values[0], self.ori_values[0] + self.ori_change),
            ),
            (
                "Color",
                before_color,
                (self.color_values[0], self.color_values[0] + self.color_change),
            ),
            (
                "Conjunction: orientation",
                before_color,
                (self.ori_values[0], self.ori_values[0] - self.ori_change),
            ),
            (
                "Conjunction: color",
                before_color,
                (self.color_values[0], self.color_values[0] + self.color_change),
            ),
        )

        for index, ((title, example_color, angles), (card_x, card_y)) in enumerate(
            zip(examples, card_positions, strict=True)
        ):
            before_x, after_x = card_x - 0.85, card_x + 0.85
            before_color = gray if index == 0 else example_color
            after_example_color = gray if index in (0, 2) else after_color
            example_major = self.ellipse_major_diameter / shrinkage
            example_minor = self.ellipse_minor_diameter / shrinkage
            example_circle_radius = self.circle_diameter / shrinkage / 2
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
        # stimulus.setLineColor(stimuli["_color"], colorSpace="rgb")
        stimulus.draw()


class _PreviewGroup:
    def __init__(self, stimuli: list[Any]) -> None:
        self.stimuli = stimuli

    def draw(self) -> None:
        for stimulus in self.stimuli:
            stimulus.draw()
