"""Circle-and-line stimulus implementation."""

from typing import Any

import numpy as np
from psychopy import visual

from aamon.color_utils import CIELAB_L, ColorConverter
from ._common import fixation_stimuli, show_change_examples, show_preview

ORI_VALUES = (45, 135)
COLOR_VALUES = (30, 170)
COLOR_CHANGE = 20
STIMULUS_SIZE_DEGREES = 6.0
OVERLAY_THICKNESS_DEGREES = 0.1
FIXATION_OUTER = 0.2
FIXATION_INNER = 0.1
FIXATION_INNER_DOT = 0.05
EXPOSED_LINE_LENGTH_DEGREES = STIMULUS_SIZE_DEGREES - 2 * FIXATION_OUTER


def line_vertices() -> list[tuple[float, float]]:
    return [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]


class CircleLinesStimulus:
    fixation_outer = FIXATION_OUTER

    def __init__(self, converter: ColorConverter) -> None:
        self.converter = converter

    def init_stimuli(self, win: Any) -> dict[str, Any]:
        stimuli = fixation_stimuli(
            win, FIXATION_OUTER, FIXATION_INNER, FIXATION_INNER_DOT
        )
        shape_kwargs = {"win": win, "units": "deg", "autoLog": False}
        stimuli.update(
            {
                "circle": visual.Circle(
                    **shape_kwargs,
                    radius=STIMULUS_SIZE_DEGREES / 2,
                ),
                "line": visual.ShapeStim(
                    **shape_kwargs,
                    vertices=line_vertices(),
                    size=(STIMULUS_SIZE_DEGREES, OVERLAY_THICKNESS_DEGREES),
                    fillColor="black",
                    lineColor="black",
                    lineWidth=0,
                ),
                "ring_outer": visual.Circle(
                    **shape_kwargs,
                    radius=(
                        EXPOSED_LINE_LENGTH_DEGREES / (2 * np.pi)
                        + OVERLAY_THICKNESS_DEGREES / 2
                    ),
                    fillColor="black",
                    lineColor="black",
                    edges=128,
                ),
                "ring_inner": visual.Circle(
                    **shape_kwargs,
                    radius=(
                        EXPOSED_LINE_LENGTH_DEGREES / (2 * np.pi)
                        - OVERLAY_THICKNESS_DEGREES / 2
                    ),
                    lineColor="black",
                    edges=128,
                ),
                "ph_gray": self.converter.neutral_rgb(CIELAB_L),
            }
        )
        return stimuli

    def preview_stimuli(self, win: Any, shrinkage: float = 3) -> None:
        preview_size = STIMULUS_SIZE_DEGREES / shrinkage
        position_offset = preview_size / 2 + 1
        positions = [
            (-position_offset, position_offset),
            (position_offset, position_offset),
            (-position_offset, -position_offset),
            (position_offset, -position_offset),
        ]
        color_angle, conjunction_color_angle = COLOR_VALUES
        orientation_angle, conjunction_orientation_angle = ORI_VALUES
        gray_rgb = self.converter.neutral_rgb(CIELAB_L)
        preview_specs = [
            ("placeholder", gray_rgb, 0.0),
            ("color", self.converter([color_angle])[0], 0.0),
            ("orientation", gray_rgb, orientation_angle),
            (
                "conjunction",
                self.converter([conjunction_color_angle])[0],
                conjunction_orientation_angle,
            ),
        ]
        previews = []
        for (name, color, orientation), position in zip(
            preview_specs, positions, strict=True
        ):
            circle = visual.Circle(
                win,
                radius=preview_size / 2,
                fillColor=color,
                lineColor=color,
                colorSpace="rgb",
                units="deg",
                edges=128,
                pos=position,
                autoLog=False,
            )
            if name in {"orientation", "conjunction"}:
                overlay = visual.ShapeStim(
                    win,
                    vertices=line_vertices(),
                    size=(preview_size, OVERLAY_THICKNESS_DEGREES / shrinkage),
                    fillColor="black",
                    lineColor="black",
                    colorSpace="rgb",
                    units="deg",
                    ori=orientation,
                    pos=position,
                    lineWidth=0,
                    autoLog=False,
                )
                stimulus = [circle, overlay]
            else:
                preview_exposed_length = EXPOSED_LINE_LENGTH_DEGREES / shrinkage
                centerline_radius = preview_exposed_length / (2 * np.pi)
                ring_outer = visual.Circle(
                    win,
                    radius=centerline_radius
                    + OVERLAY_THICKNESS_DEGREES / (2 * shrinkage),
                    fillColor="black",
                    lineColor="black",
                    colorSpace="rgb",
                    units="deg",
                    edges=128,
                    pos=position,
                    autoLog=False,
                )
                ring_inner = visual.Circle(
                    win,
                    radius=centerline_radius
                    - OVERLAY_THICKNESS_DEGREES / (2 * shrinkage),
                    lineColor="black",
                    colorSpace="rgb",
                    units="deg",
                    edges=128,
                    pos=position,
                    autoLog=False,
                )
                ring_inner.setFillColor(color, colorSpace="rgb")
                stimulus = [circle, ring_outer, ring_inner]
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
            previews.append((_PreviewGroup(stimulus), fixation))
        show_preview(win, previews)

    def display_change_examples(self, win: Any, shrinkage: float = 4) -> bool:
        card_positions = [
            (-4.5, 2.5),
            (4.5, 2.5),
            (-4.5, -3.5),
            (4.5, -3.5),
        ]
        example_circle_diameter = STIMULUS_SIZE_DEGREES / shrinkage
        example_circle_radius = example_circle_diameter / 2
        example_line_thickness = OVERLAY_THICKNESS_DEGREES / shrinkage
        example_exposed_length = EXPOSED_LINE_LENGTH_DEGREES / shrinkage
        example_ring_centerline_radius = example_exposed_length / (2 * np.pi)
        example_ring_outer_radius = (
            example_ring_centerline_radius + example_line_thickness / 2
        )
        example_ring_inner_radius = (
            example_ring_centerline_radius - example_line_thickness / 2
        )
        gray = self.converter.neutral_rgb(CIELAB_L)
        color_before = self.converter([COLOR_VALUES[0]])[0]
        color_after = self.converter([COLOR_VALUES[0] + COLOR_CHANGE])[0]
        cards: list[tuple[str, list[Any], list[Any]]] = []

        examples = (
            ("Orientation", "orientation", gray, (ORI_VALUES[0], ORI_VALUES[0] + 20)),
            ("Color", "color", color_before, (COLOR_VALUES[0], COLOR_VALUES[0] + 20)),
            (
                "Conjunction: orientation",
                "conjunction_orientation",
                color_before,
                (ORI_VALUES[0], ORI_VALUES[0] + 20),
            ),
            (
                "Conjunction: color",
                "conjunction_color",
                color_before,
                (COLOR_VALUES[0], COLOR_VALUES[0] + 20),
            ),
        )

        for (title, kind, base_color, angles), card_position in zip(
            examples, card_positions, strict=True
        ):
            before_x = card_position[0] - 0.85
            after_x = card_position[0] + 0.85
            before_y = card_position[1]
            after_y = card_position[1]

            if kind == "orientation":
                before_rgb = gray
                after_rgb = gray
            elif kind == "color":
                before_rgb = color_before
                after_rgb = color_after
            elif kind == "conjunction_orientation":
                before_rgb = base_color
                after_rgb = gray
            else:
                before_rgb = color_before
                after_rgb = color_after

            before: list[Any] = []
            after: list[Any] = []

            for objects, position, rgb in (
                (before, (before_x, before_y), before_rgb),
                (after, (after_x, after_y), after_rgb),
            ):
                objects.append(
                    visual.Circle(
                        win,
                        radius=example_circle_radius,
                        fillColor=tuple(rgb),
                        lineColor=tuple(rgb),
                        colorSpace="rgb",
                        units="deg",
                        pos=position,
                        edges=128,
                        autoLog=False,
                    )
                )

            if kind in {"color", "conjunction_color"}:
                for objects, position, rgb in (
                    (before, (before_x, before_y), before_rgb),
                    (after, (after_x, after_y), after_rgb),
                ):
                    if kind == "conjunction_color" and objects is before:
                        continue
                    outer = visual.Circle(
                        win,
                        radius=example_ring_outer_radius,
                        fillColor="black",
                        lineColor="black",
                        colorSpace="rgb",
                        units="deg",
                        pos=position,
                        edges=128,
                        autoLog=False,
                    )
                    inner = visual.Circle(
                        win,
                        radius=example_ring_inner_radius,
                        fillColor=tuple(rgb),
                        lineColor=tuple(rgb),
                        colorSpace="rgb",
                        units="deg",
                        pos=position,
                        edges=128,
                        autoLog=False,
                    )
                    objects.extend((outer, inner))
            if kind in {"orientation", "conjunction_orientation"}:
                before.append(
                    visual.ShapeStim(
                        win,
                        vertices=line_vertices(),
                        size=(example_circle_diameter, example_line_thickness),
                        fillColor="black",
                        lineColor="black",
                        units="deg",
                        ori=angles[0],
                        pos=(before_x, before_y),
                        lineWidth=0,
                        autoLog=False,
                    )
                )
                if kind == "orientation":
                    after.append(
                        visual.ShapeStim(
                            win,
                            vertices=line_vertices(),
                            size=(example_circle_diameter, example_line_thickness),
                            fillColor="black",
                            lineColor="black",
                            units="deg",
                            ori=angles[1],
                            pos=(after_x, after_y),
                            lineWidth=0,
                            autoLog=False,
                        )
                    )
                else:
                    after.append(
                        visual.ShapeStim(
                            win,
                            vertices=line_vertices(),
                            size=(example_circle_diameter, example_line_thickness),
                            fillColor="black",
                            lineColor="black",
                            units="deg",
                            ori=angles[1],
                            pos=(after_x, after_y),
                            lineWidth=0,
                            autoLog=False,
                        )
                    )
            if kind == "conjunction_color":
                before.append(
                    visual.ShapeStim(
                        win,
                        vertices=line_vertices(),
                        size=(example_circle_diameter, example_line_thickness),
                        fillColor="black",
                        lineColor="black",
                        units="deg",
                        ori=angles[0],
                        pos=(before_x, before_y),
                        lineWidth=0,
                        autoLog=False,
                    )
                )

            cards.append((title, before, after))

        return show_change_examples(win, cards)

    def prepare(
        self, stimuli: dict[str, Any], feature: str, color: Any, orientation: float
    ) -> None:
        stimuli["_feature"] = feature
        stimuli["_color"] = color
        stimuli["_orientation"] = orientation

    def draw(self, stimuli: dict[str, Any]) -> None:
        color = stimuli["_color"]
        feature = stimuli["_feature"]
        orientation = stimuli["_orientation"]
        stimuli["circle"].setFillColor(color, colorSpace="rgb")
        stimuli["circle"].draw()
        if feature in {"orientation", "conjunction"}:
            stimuli["line"].ori = orientation
            stimuli["line"].draw()
        else:
            stimuli["ring_outer"].draw()
            stimuli["ring_inner"].setFillColor(color, colorSpace="rgb")
            stimuli["ring_inner"].draw()


class _PreviewGroup:
    def __init__(self, stimuli: list[Any]) -> None:
        self.stimuli = stimuli

    def draw(self) -> None:
        for stimulus in self.stimuli:
            stimulus.draw()
