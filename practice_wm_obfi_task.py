#!/usr/bin/env python3
"""Unified working-memory task with selectable stimulus implementations."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from psychopy import core, gui, visual
from psychopy.hardware import keyboard

from aamon.color_utils import COLOR_ANGLE_CONVERTERS, AngleToRgb, ColorConverter
from aamon.schedule_utils import generate_runs
from aamon.stimuli import STIMULUS_IMPLEMENTATIONS
from wm_obfi_task import (
    COLOR_CHANGE,
    COLOR_VALUES,
    FIXATION_RADIUS,
    ORI_CHANGE,
    ORI_VALUES,
    OUTPUT_DIR,
    SCREEN_SIZE_PIXELS,
    STIM_SIZE,
    STIM_SIZE_UNITS,
    masterClock,
    expand_schedule,
    run_trial,
    set_kb,
    shutdown,
)

# PRACTICE PARAMETERS
PRACTICE_DELAY = 5.0
PRACTICE_ITI = 1.6
PRACTICE_RNG_SHIFT = (
    100  # making sure we get a different randomization for practice than the main task
)

CIELAB_L = 55
CIELAB_A = 15
CIELAB_B = -15
CIELAB_RADIUS = 40
WINDOW_BACKGROUND_RGB = (-0.6, -0.6, -0.6)

PRACTICE_INSTRUCTIONS_1 = """Remember the orientations and/or colors.
Ignore items with neither color nor orientation.
At test, judge whether the presented orientation or color is the same (left) or different (right).
"""

PRACTICE_INSTRUCTIONS_2 = "For this next part of practice, each trial with have either color(s) or orientation(s)."

PRACTICE_OUTPUT_SUFFIX = "working_memory.csv"


def make_practice_run(
    rng: np.random.Generator,
    run_number: int,
    angle_to_rgb: AngleToRgb,
) -> pd.DataFrame:
    schedule = generate_runs(rng)
    practice_schedule = schedule.loc[schedule["run"] == run_number].copy()
    if practice_schedule.empty:
        raise ValueError(f"Generated schedule has no run {run_number}.")
    return expand_schedule(practice_schedule, rng, angle_to_rgb)


def show_practice_instructions(
    win: Any,
    kb: keyboard.Keyboard,
    text: str,
) -> bool:
    instruction = visual.TextStim(
        win,
        text=f"{text}\n\nPress 'c' to continue.",
        height=50,
        wrapWidth=900,
        units="pix",
        alignText="center",
        anchorVert="center",
    )
    kb.clearEvents()
    while True:
        if kb.getKeys(["c"], waitRelease=False):
            return True
        instruction.draw()
        win.flip()


def run_practice_block(
    stim_impl: Any,
    win: Any,
    clock: core.Clock,
    kb: keyboard.Keyboard,
    stimuli: dict[str, Any],
    table: pd.DataFrame,
    attempt: int = 1,
    practice_part: str = "key",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for _, row in table.sort_values("trial").iterrows():
        trial = row.to_dict()
        trial["iti"] = PRACTICE_ITI
        result = run_trial(
            stim_impl,
            win,
            clock,
            kb,
            stimuli,
            trial,
            delay_duration=PRACTICE_DELAY,
        )
        result["practice_attempt"] = attempt
        result["practice_part"] = practice_part
        results.append(result)
    return results


def practice_accuracy(results: list[dict[str, Any]]) -> float:
    correct = [
        result["correct"] for result in results if not pd.isna(result["correct"])
    ]
    return float(np.sum(correct)) / len(results) if correct else 0


def save_practice_results(
    subject: str, results: list[dict[str, Any]], date: str, run_time: str
) -> None:
    if not results:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [{"Subject": subject, "Run": 0, **result} for result in results]
    ).to_csv(
        OUTPUT_DIR
        / f"sub-{subject}_run-0_date-{date}_time-{run_time}_{PRACTICE_OUTPUT_SUFFIX}",
        index=False,
    )


def show_practice_2_instructions(win: Any, kb: keyboard.Keyboard) -> bool:
    return show_practice_instructions(win, kb, PRACTICE_INSTRUCTIONS_2)


def show_practice_options(
    win: Any,
    kb: keyboard.Keyboard,
    accuracy: float | None = None,
    accuracy_label: str | None = None,
) -> str:
    accuracy_text = (
        f"{accuracy_label} accuracy: {accuracy:.2%}\n\n"
        if accuracy is not None and accuracy_label is not None
        else ""
    )
    text = visual.TextStim(
        win,
        text=(
            f"{accuracy_text}"
            "Press 1 to start practice from the beginning.\n"
            "Press 2 to run practice part 2.\n"
            "Press 's' to skip the rest of practice."
        ),
        height=50,
        wrapWidth=900,
        units="pix",
        alignText="center",
        anchorVert="center",
    )
    kb.clearEvents()
    while True:
        if kb.getKeys(["1"], waitRelease=False):
            return "whole"
        if kb.getKeys(["2"], waitRelease=False):
            return "second"
        if kb.getKeys(["s"], waitRelease=False):
            return "skip"
        text.draw()
        win.flip()


def main() -> None:
    fields = {
        "Subject": "",
        "Date": datetime.now().strftime("%Y%m%d"),
        "Stimulus": ["Ellipses", "CircleLines", "ColorRings", "NestedRings"],
        "Color conversion": list(COLOR_ANGLE_CONVERTERS),
    }
    dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)
    if not dialog.OK:
        core.quit()
    subject = fields["Subject"].strip()
    if not subject:
        raise ValueError("Subject ID is required.")

    seed = int(subject) if subject.isdigit() else PRACTICE_RNG_SHIFT
    rng = np.random.default_rng(seed + PRACTICE_RNG_SHIFT)

    date = fields["Date"].strip()

    angle_to_rgb = COLOR_ANGLE_CONVERTERS[fields["Color conversion"]]
    converter = ColorConverter(
        angle_to_rgb,
        CIELAB_L=CIELAB_L,
        CIELAB_A=CIELAB_A,
        CIELAB_B=CIELAB_B,
        CIELAB_RADIUS=CIELAB_RADIUS,
    )
    stim_impl = STIMULUS_IMPLEMENTATIONS[fields["Stimulus"]](
        converter,
        ori_values=ORI_VALUES,
        color_values=COLOR_VALUES,
        ori_change=ORI_CHANGE,
        color_change=COLOR_CHANGE,
        stim_size=STIM_SIZE,
        stim_size_units=STIM_SIZE_UNITS,
        fixation_radius=FIXATION_RADIUS,
    )
    angle_to_rgb = converter.angle_to_rgb

    win = visual.Window(
        fullscr=True,
        monitor="testMonitor",
        size=SCREEN_SIZE_PIXELS,
        units=STIM_SIZE_UNITS,
        color=WINDOW_BACKGROUND_RGB,
        waitBlanking=True,
        useRetina=True,
    )
    win.mouseVisible = False
    refresh_hz = (
        win.getActualFrameRate(nIdentical=20, nMaxFrames=120, threshold=1)
        or 1.0 / win.monitorFramePeriod
    )
    stimuli = stim_impl.init_stimuli(win)
    print(f"Running on monitor with refresh rate: {refresh_hz:.2f} Hz")
    stim_impl.preview_stimuli(win)
    stim_impl.display_change_examples(win)
    practice_kb = set_kb("any")
    practice_results: list[dict[str, Any]] = []
    whole_attempt = 0
    second_attempt = 0
    last_accuracy: float | None = None
    last_accuracy_label: str | None = None

    while True:
        action = show_practice_options(
            win,
            practice_kb,
            last_accuracy,
            last_accuracy_label,
        )
        if action == "skip":
            break

        if action == "whole":
            whole_attempt += 1
            if not show_practice_instructions(
                win, practice_kb, PRACTICE_INSTRUCTIONS_1
            ):
                break
            practice_schedule = make_practice_run(rng, 1, angle_to_rgb)
            run_time = datetime.now().strftime("%H%M%S")
            clock = masterClock(
                refresh_hz
            )  # set run's clock to start of practice block
            practice_kb.clock = clock
            block_1_results = run_practice_block(
                stim_impl,
                win,
                clock,
                practice_kb,
                stimuli,
                practice_schedule,
                attempt=whole_attempt,
                practice_part="key",
            )
            practice_results.extend(block_1_results)
            save_practice_results(subject, practice_results, date, run_time)
            last_accuracy = practice_accuracy(block_1_results)
            last_accuracy_label = "Practice 1"
            continue

        if not show_practice_2_instructions(win, practice_kb):
            break
        second_attempt += 1
        practice_schedule = make_practice_run(rng, 3, angle_to_rgb)
        run_time = datetime.now().strftime("%H%M%S")
        clock = masterClock(refresh_hz)  # set run's clock to start of practice block
        practice_kb.clock = clock
        block_2_results = run_practice_block(
            stim_impl,
            win,
            clock,
            practice_kb,
            stimuli,
            practice_schedule,
            attempt=second_attempt,
            practice_part="standard",
        )
        practice_results.extend(block_2_results)
        save_practice_results(subject, practice_results, date, run_time)
        last_accuracy = practice_accuracy(block_2_results)
        last_accuracy_label = "Practice part 2"
    shutdown(win)


if __name__ == "__main__":
    main()
