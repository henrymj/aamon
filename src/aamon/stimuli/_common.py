"""Shared PsychoPy helpers for stimulus implementations."""

from typing import Any

from psychopy import core, visual
from psychopy.hardware import keyboard


def fixation_stimuli(
    win: Any,
    radius: float,
    size_units: str = "pix",
) -> dict[str, Any]:
    return {
        "fixation_hollow": visual.Circle(
            win,
            radius=radius,
            fillColor=None,
            lineColor="black",
            lineWidth=5,
            units=size_units,
            edges=128,
            autoLog=False,
        ),
        "fixation_solid": visual.Circle(
            win,
            radius=radius,
            fillColor="black",
            lineColor="black",
            units=size_units,
            edges=128,
            autoLog=False,
        ),
    }


def show_preview(
    win: Any,
    previews: list[tuple[Any, tuple[Any, ...]]],
) -> None:
    preview_kb = keyboard.Keyboard(device=-1, deviceName="stimulus_preview")
    title = visual.TextStim(
        win,
        text="Types of Stimuli",
        height=50,
        wrapWidth=900,
        units="pix",
        pos=(0, 0),
        alignText="center",
        anchorHoriz="center",
        anchorVert="center",
    )
    preview_kb.clearEvents()
    while not preview_kb.getKeys(["space"], waitRelease=False):
        if preview_kb.getKeys(["escape"], waitRelease=False):
            core.quit()
        title.draw()
        for stimulus, fixation in previews:
            stimulus.draw()
            for fixation_layer in fixation:
                fixation_layer.draw()
        win.flip()


def show_change_examples(
    win: Any,
    cards: list[tuple[str, list[Any], list[Any]]],
) -> bool:
    """Display before/after stimulus cards and wait for an advance or skip key."""
    preview_kb = keyboard.Keyboard(device=-1, deviceName="change_examples")
    preview_kb.clearEvents()
    title = visual.TextStim(
        win,
        text="Example Changes",
        height=50,
        wrapWidth=900,
        units="pix",
        pos=(0, 0),
        alignText="center",
        anchorHoriz="center",
        anchorVert="center",
    )
    labels = [
        visual.TextStim(
            win,
            text=title,
            height=50,
            wrapWidth=900,
            units="pix",
            pos=position,
            alignText="center",
            anchorHoriz="center",
            anchorVert="center",
        )
        for title, position in zip(
            [card[0] for card in cards],
            [
                (-400, 400),
                (400, 400),
                (-400, -100),
                (400, -100),
            ],
            strict=True,
        )
    ]

    while not preview_kb.getKeys(["space"], waitRelease=False):
        if preview_kb.getKeys(["escape"], waitRelease=False):
            core.quit()
        title.draw()
        for label, (_, before, after) in zip(labels, cards, strict=True):
            label.draw()
            for stimulus in before:
                stimulus.draw()
            for stimulus in after:
                stimulus.draw()
        win.flip()
