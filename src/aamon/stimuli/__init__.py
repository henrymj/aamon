"""Stimulus implementations for the unified working-memory task."""

from .circle_lines import CircleLinesStimulus
from .color_rings import ColorRingsStimulus
from .ellipses import EllipsesStimulus
from .nested_rings import NestedRingsStimulus

STIMULUS_IMPLEMENTATIONS = {
    "Ellipses": EllipsesStimulus,
    "CircleLines": CircleLinesStimulus,
    "ColorRings": ColorRingsStimulus,
    "NestedRings": NestedRingsStimulus,
}
