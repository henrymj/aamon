#!/usr/bin/env python3
"""Unified working-memory task with selectable stimulus implementations."""

from __future__ import annotations

from datetime import datetime
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from psychopy import core, gui, monitors, visual
from psychopy.hardware import keyboard

from aamon.color_utils import COLOR_CONVERTERS, AngleToRgb
from aamon.stimuli import STIMULUS_IMPLEMENTATIONS
from aamon.schedule_utils import (
    NUM_RUNS,
    NUM_TRIALS_PER_RUN,
    generate_runs,
)

FIXATION_BASELINE_DURATION = 0.4
STIM_PRES = 0.4
ISI = 0.4
DELAY = 11.2
PRACTICE_DELAY = 5.0
TEST = 1.6
LONG_ITIS = 8
SHORT_ITIS = 2.4
N_LONG_ITIS = 3
POST_RUN_WAIT = 8.0  # Counts as last long ITI for ITI assignment (N_LONG_ITIS + 1)
PRE_RUN_WAIT = 4.0

FIXATION_RADIUS = 0.1
FIXATION_BASELINE_START_SCALE = 0.5
FIXATION_BASELINE_MAX_SCALE = 1.5
FIXATION_BASELINE_PIVOT = 0.2

ORI_VALUES = (45, 135)
ORI_JITTER = 30
ORI_CHANGE = 15
COLOR_VALUES = (30, 170)
COLOR_JITTER = 35
COLOR_CHANGE = 17.5
TRIGGER_KEY = "5"
MATCH_KEY = "1"
MISMATCH_KEY = "2"
OUTPUT_DIR = Path("data")
RANDOM_SEED: int | None = None
MONITOR_WIDTH_CENTIMETERS = 30.3
VIEWING_DISTANCE_CENTIMETERS = 60.0
SCREEN_SIZE_PIXELS = (1512, 982)
# TODO: Remove this pilot-only color constant after piloting.
WINDOW_BACKGROUND_RGB = (-0.75, -0.75, -0.75)  # (-0.5, -0.5, -0.5)


def frames_for(seconds: float, refresh_hz: float) -> int:
    return max(0, round(seconds * refresh_hz))


def choose_bounded_change(
    current_angle: float,
    center_angle: float,
    jitter: int,
    change: float,
    rng: np.random.Generator,
) -> float:
    lower_bound = center_angle - jitter
    upper_bound = center_angle + jitter
    candidates = [
        candidate
        for candidate in (current_angle - change, current_angle + change)
        if lower_bound <= candidate <= upper_bound
    ]
    if not candidates:
        raise ValueError(
            f"No valid change from {current_angle} within "
            f"the range [{lower_bound}, {upper_bound}]."
        )
    return float(rng.choice(candidates))


def draw_fixation(stimuli: dict[str, Any], phase: str, scale: float = 1.0) -> None:
    stimuli["fixation_hollow"].radius = FIXATION_RADIUS * scale
    stimuli["fixation_solid"].radius = FIXATION_RADIUS * scale
    stimuli["fixation_hollow"].draw()
    if phase in {"baseline", "stimulus", "delay", "test"}:
        stimuli["fixation_solid"].draw()


def present_frames(
    win: Any,
    clock: core.Clock,
    kb: keyboard.Keyboard,
    frames: int,
    draw: Any,
    response_state: dict[str, Any] | None = None,
) -> float:
    onset: float | None = None
    for _ in range(frames):
        draw()
        win.flip()
        if onset is None:
            onset = clock.getTime()
        if response_state is not None:
            collect_response(kb, response_state)
    return onset if onset is not None else clock.getTime()


def collect_response(kb: keyboard.Keyboard, state: dict[str, Any]) -> None:
    for key in kb.getKeys((MATCH_KEY, MISMATCH_KEY), waitRelease=False):
        state["responses"].append({"key": key.name, "time": key.rt})


def present_baseline(
    win: Any,
    clock: core.Clock,
    kb: keyboard.Keyboard,
    stimuli: dict[str, Any],
    refresh_hz: float,
    response_state: dict[str, Any] | None = None,
) -> float:
    frames = frames_for(FIXATION_BASELINE_DURATION, refresh_hz)
    onset: float | None = None
    pivot = np.clip(FIXATION_BASELINE_PIVOT / FIXATION_BASELINE_DURATION, 0, 1)
    for frame in range(frames):
        progress = frame / max(frames - 1, 1)
        if progress <= pivot:
            scale = FIXATION_BASELINE_START_SCALE + (
                FIXATION_BASELINE_MAX_SCALE - FIXATION_BASELINE_START_SCALE
            ) * progress / max(pivot, 1e-12)
        else:
            scale = FIXATION_BASELINE_MAX_SCALE + (1 - FIXATION_BASELINE_MAX_SCALE) * (
                progress - pivot
            ) / max(1 - pivot, 1e-12)
        draw_fixation(stimuli, "baseline", scale)
        win.flip()
        if onset is None:
            onset = clock.getTime()
        if response_state is not None:
            collect_response(kb, response_state)
    return onset


def expand_schedule(
    schedule: pd.DataFrame, rng: np.random.Generator, angle_to_rgb: AngleToRgb
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    orientation_angles = {"left": ORI_VALUES[0], "right": ORI_VALUES[1]}
    color_angles = {"red": COLOR_VALUES[0], "green": COLOR_VALUES[1]}
    for run, group in schedule.groupby("run", sort=True):
        for _, source in group.sort_values("trial").iterrows():
            trial = source.to_dict()
            trial["feature_type"] = trial["condition"]
            trial["set_size"] = sum(
                trial[f"stim{i}_type"] != "placeholder" for i in (1, 2)
            )
            trial["test_feature_source"] = trial["test_feature"]
            for i in (1, 2):
                feature = trial[f"stim{i}_type"]
                color = (
                    color_angles[trial[f"stim{i}_color"]]
                    + rng.integers(-COLOR_JITTER, COLOR_JITTER + 1)
                    if feature in {"color", "conjunction"}
                    else None
                )
                orientation = (
                    orientation_angles[trial[f"stim{i}_ori"]]
                    + rng.integers(-ORI_JITTER, ORI_JITTER + 1)
                    if feature in {"orientation", "conjunction"}
                    else None
                )
                trial[f"stim{i}_color_angle"] = color
                trial[f"stim{i}_color_rgb"] = (
                    angle_to_rgb(color) if color is not None else None
                )
                trial[f"stim{i}_orientation"] = orientation
            source_feature = trial["test_feature"]
            test_feature = (
                "color" if source_feature.endswith("color") else "orientation"
            )
            source_index = source_feature[4]
            trial["test_feature"] = test_feature
            trial["test_color_angle"] = trial[f"stim{source_index}_color_angle"]
            trial["test_orientation"] = trial[f"stim{source_index}_orientation"]
            if trial["test_change"]:
                if test_feature == "color":
                    trial["test_color_angle"] = choose_bounded_change(
                        trial["test_color_angle"],
                        color_angles[trial[f"stim{source_index}_color"]],
                        COLOR_JITTER,
                        COLOR_CHANGE,
                        rng,
                    )
                else:
                    trial["test_orientation"] = choose_bounded_change(
                        trial["test_orientation"],
                        orientation_angles[trial[f"stim{source_index}_ori"]],
                        ORI_JITTER,
                        ORI_CHANGE,
                        rng,
                    )
            trial["test_color_rgb"] = (
                angle_to_rgb(trial["test_color_angle"])
                if test_feature == "color"
                else None
            )
            trial["test_match"] = not trial["test_change"]
            trial["iti"] = SHORT_ITIS
            rows.append(trial)
    expanded_df = (
        pd.DataFrame(rows).sort_values(["run", "trial"]).reset_index(drop=True)
    )

    # Assign ITIs so that each condition has an equal amount of long ITIs, including the last trial
    total_long_itis = N_LONG_ITIS + 1
    for run, run_trials in expanded_df.groupby("run", sort=True):
        conditions = run_trials.groupby("condition", sort=False)
        n_conditions = len(conditions)
        if n_conditions not in (2, 4):
            raise ValueError(
                f"Run {run} has {n_conditions} conditions; expected 2 or 4."
            )

        long_itis_per_condition, remainder = divmod(total_long_itis, n_conditions)
        if remainder:
            raise ValueError(
                f"Cannot balance {total_long_itis} long ITIs across "
                f"{n_conditions} conditions in run {run}."
            )

        last_trial_index = run_trials["trial"].idxmax()
        last_condition = expanded_df.loc[last_trial_index, "condition"]
        expanded_df.loc[last_trial_index, "iti"] = POST_RUN_WAIT

        for condition, condition_trials in conditions:
            n_to_assign = long_itis_per_condition - int(condition == last_condition)
            eligible_indices = condition_trials.index.drop(
                last_trial_index, errors="ignore"
            )
            if len(eligible_indices) < n_to_assign:
                raise ValueError(
                    f"Condition {condition!r} in run {run} does not have enough "
                    f"trials for {long_itis_per_condition} long ITIs."
                )
            if n_to_assign:
                selected_indices = rng.choice(
                    eligible_indices.to_numpy(), size=n_to_assign, replace=False
                )
                expanded_df.loc[selected_indices, "iti"] = LONG_ITIS

    return expanded_df


def prepare_run_structures(
    subject: str, start_run: int, rng: np.random.Generator, angle_to_rgb: AngleToRgb
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if start_run == 1:
        expanded = expand_schedule(generate_runs(rng), rng, angle_to_rgb)
        for run, group in expanded.groupby("run", sort=True):
            group.to_csv(
                OUTPUT_DIR / f"sub-{subject}_run-{run}_run_structure.csv", index=False
            )
    else:
        for run in range(start_run, NUM_RUNS + 1):
            load_run_structure(subject, run)


def load_run_structure(
    subject: str, run: int, angle_to_rgb: AngleToRgb
) -> pd.DataFrame:
    path = OUTPUT_DIR / f"sub-{subject}_run-{run}_run_structure.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run structure not found: {path}")
    table = pd.read_csv(path)
    if len(table) != NUM_TRIALS_PER_RUN or set(table["trial"]) != set(
        range(1, NUM_TRIALS_PER_RUN + 1)
    ):
        raise ValueError(f"{path} has invalid trial structure.")
    for column in ("stim1", "stim2", "test"):
        angle = f"{column}_color_angle"
        table[f"{column}_color_rgb"] = table[angle].apply(
            lambda value: angle_to_rgb(float(value)) if pd.notna(value) else None
        )
    return table.sort_values("trial").reset_index(drop=True)


# PRACTICE_CONDITIONS_BLOCK_1 = (
#     "orientation_SS1",
#     "color_SS1",
#     "conjunction_SS1",
#     "mixed_SS2",
#     "orientation_SS2",
#     "color_SS2",
#     "conjunction_SS2",
# )
# ABBBAAABAABAABBB
# TODO: remove this once practice is fully implemented
PRACTICE_1_TRIALS = [
    {
        "condition": "conjunction_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "conjunction",
        "stim2_ori": "left",
        "stim2_color": "green",
        "test_feature": "stim2_ori",  # left
        "test_change": True,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "red",
        "stim2_type": "orientation",
        "stim2_ori": "right",
        "stim2_color": np.nan,
        "test_feature": "stim1_color",  # red
        "test_change": False,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "left",
        "stim1_color": np.nan,
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "green",
        "test_feature": "stim1_ori",  # left
        "test_change": True,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "left",
        "stim1_color": np.nan,
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "red",
        "test_feature": "stim2_color",  # red
        "test_change": True,
    },
    {
        "condition": "conjunction_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "conjunction",
        "stim2_ori": "left",
        "stim2_color": "red",
        "test_feature": "stim2_color",  # red
        "test_change": False,
    },
    {
        "condition": "conjunction_SS1",
        "stim1_type": "conjunction",
        "stim1_ori": "left",
        "stim1_color": "green",
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_color",  # green
        "test_change": True,
    },
    {
        "condition": "conjunction_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "conjunction",
        "stim2_ori": "right",
        "stim2_color": "red",
        "test_feature": "stim2_ori",  # right
        "test_change": False,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "green",
        "stim2_type": "orientation",
        "stim2_ori": "right",
        "stim2_color": np.nan,
        "test_feature": "stim2_ori",  # right
        "test_change": False,
    },
    {
        "condition": "conjunction_SS1",
        "stim1_type": "conjunction",
        "stim1_ori": "left",
        "stim1_color": "red",
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_ori",  # left
        "test_change": False,
    },
    {
        "condition": "conjunction_SS1",
        "stim1_type": "conjunction",
        "stim1_ori": "right",
        "stim1_color": "red",
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_color",  # red
        "test_change": True,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "green",
        "stim2_type": "orientation",
        "stim2_ori": "left",
        "stim2_color": np.nan,
        "test_feature": "stim1_color",  # green
        "test_change": False,
    },
    {
        "condition": "conjunction_SS1",
        "stim1_type": "conjunction",
        "stim1_ori": "right",
        "stim1_color": "green",
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_ori",  # right
        "test_change": True,
    },
    {
        "condition": "conjunction_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "conjunction",
        "stim2_ori": "right",
        "stim2_color": "green",
        "test_feature": "stim2_color",  # green
        "test_change": False,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "right",
        "stim1_color": np.nan,
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "green",
        "test_feature": "stim2_color",  # green
        "test_change": True,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "red",
        "stim2_type": "orientation",
        "stim2_ori": "left",
        "stim2_color": np.nan,
        "test_feature": "stim2_ori",  # left
        "test_change": False,
    },
    {
        "condition": "mixed_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "right",
        "stim1_color": np.nan,
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "red",
        "test_feature": "stim1_ori",  # right
        "test_change": True,
    },
]
# simple feature trials
# A = Orientation SS1
# B = Orientation SS2
# C = Color SS1
# D = Color SS2
# CDDBDAACCBBABCAD
PRACTICE_2_TRIALS = [
    {
        "condition": "color_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "green",
        "test_feature": "stim2_color",  # green
        "test_change": True,
    },
    {
        "condition": "color_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "red",
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "green",
        "test_feature": "stim1_color",  # red
        "test_change": True,
    },
    {
        "condition": "color_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "red",
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "green",
        "test_feature": "stim2_color",  # green
        "test_change": True,
    },
    {
        "condition": "orientation_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "left",
        "stim1_color": np.nan,
        "stim2_type": "orientation",
        "stim2_ori": "right",
        "stim2_color": np.nan,
        "test_feature": "stim2_ori",  # right
        "test_change": False,
    },
    {
        "condition": "color_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "green",
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "red",
        "test_feature": "stim1_color",  # green
        "test_change": False,
    },
    {
        "condition": "orientation_SS1",
        "stim1_type": "orientation",
        "stim1_ori": "left",
        "stim1_color": np.nan,
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_ori",  # left
        "test_change": False,
    },
    {
        "condition": "orientation_SS1",
        "stim1_type": "orientation",
        "stim1_ori": "right",
        "stim1_color": np.nan,
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_ori",  # right
        "test_change": True,
    },
    {
        "condition": "color_SS1",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "green",
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_color",  # green
        "test_change": False,
    },
    {
        "condition": "color_SS1",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "red",
        "stim2_type": "placeholder",
        "stim2_ori": np.nan,
        "stim2_color": np.nan,
        "test_feature": "stim1_color",  # red
        "test_change": True,
    },
    {
        "condition": "orientation_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "right",
        "stim1_color": np.nan,
        "stim2_type": "orientation",
        "stim2_ori": "left",
        "stim2_color": np.nan,
        "test_feature": "stim2_ori",  # left
        "test_change": False,
    },
    {
        "condition": "orientation_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "right",
        "stim1_color": np.nan,
        "stim2_type": "orientation",
        "stim2_ori": "left",
        "stim2_color": np.nan,
        "test_feature": "stim1_ori",  # right
        "test_change": True,
    },
    {
        "condition": "orientation_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "orientation",
        "stim2_ori": "left",
        "stim2_color": np.nan,
        "test_feature": "stim2_ori",  # left
        "test_change": True,
    },
    {
        "condition": "orientation_SS2",
        "stim1_type": "orientation",
        "stim1_ori": "left",
        "stim1_color": np.nan,
        "stim2_type": "orientation",
        "stim2_ori": "right",
        "stim2_color": np.nan,
        "test_feature": "stim1_ori",  # left
        "test_change": True,
    },
    {
        "condition": "color_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "red",
        "test_feature": "stim2_color",  # red
        "test_change": False,
    },
    {
        "condition": "orientation_SS1",
        "stim1_type": "placeholder",
        "stim1_ori": np.nan,
        "stim1_color": np.nan,
        "stim2_type": "orientation",
        "stim2_ori": "right",
        "stim2_color": np.nan,
        "test_feature": "stim2_ori",  # right
        "test_change": False,
    },
    {
        "condition": "color_SS2",
        "stim1_type": "color",
        "stim1_ori": np.nan,
        "stim1_color": "green",
        "stim2_type": "color",
        "stim2_ori": np.nan,
        "stim2_color": "red",
        "test_feature": "stim2_color",  # red
        "test_change": False,
    },
]

PRACTICE_INSTRUCTIONS_1 = """Remember the orientations and/or colors.
Ignore items with neither color nor orientation.
At test, judge whether the presented orientation or color is the same (left) or different (right).
"""

PRACTICE_INSTRUCTIONS_2 = "For this next part of practice, each trial with have either color(s) or orientation(s)."

PRACTICE_OUTPUT_SUFFIX = "working_memory.csv"


def make_practice_schedule(rng: np.random.Generator) -> pd.DataFrame:
    blocks: list[list[dict[str, Any]]] = []

    block_1: list[dict[str, Any]] = []
    for trial in PRACTICE_1_TRIALS:
        trial = trial.copy()
        trial["run"] = 1
        trial["trial"] = len(block_1) + 1
        block_1.append(trial.copy())

    block_2: list[dict[str, Any]] = []
    for trial in PRACTICE_2_TRIALS:
        trial = trial.copy()
        trial["run"] = 2
        trial["trial"] = len(block_2) + 1
        block_2.append(trial.copy())

    blocks = [block_1, block_2]

    return pd.DataFrame([trial for block in blocks for trial in block])


def show_practice_instructions(
    win: Any,
    kb: keyboard.Keyboard,
    text: str,
) -> bool:
    instruction = visual.TextStim(
        win,
        text=f"{text}\n\nPress 'c' to continue.",
        height=0.5,
        wrapWidth=12,
        units="deg",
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
    kb: keyboard.Keyboard,
    stimuli: dict[str, Any],
    table: pd.DataFrame,
    refresh_hz: float,
    attempt: int = 1,
    practice_part: str = "ordered",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    clock = core.Clock()
    for _, row in table.sort_values("trial").iterrows():
        trial = row.to_dict()
        trial["iti"] = SHORT_ITIS
        result = run_trial(
            stim_impl,
            win,
            clock,
            kb,
            stimuli,
            trial,
            refresh_hz,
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


def save_practice_results(subject: str, results: list[dict[str, Any]]) -> None:
    if not results:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"Subject": subject, "Run": 0, **result} for result in results]
    ).to_csv(
        OUTPUT_DIR / f"sub-{subject}_run-0_{PRACTICE_OUTPUT_SUFFIX}",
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
        height=0.5,
        wrapWidth=12,
        units="deg",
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


def run_trial(
    stim_impl: Any,
    win: Any,
    clock: core.Clock,
    kb: keyboard.Keyboard,
    stimuli: dict[str, Any],
    trial: dict[str, Any],
    refresh_hz: float,
    placeholders_visible: bool = True,
    capture_early_responses: bool = False,
    initial_responses: list[dict[str, Any]] | None = None,
    delay_duration: float = DELAY,
) -> dict[str, Any]:
    state = {"responses": list(initial_responses or [])}
    timings = {
        "fixation_baseline_onset": present_baseline(
            win,
            clock,
            kb,
            stimuli,
            refresh_hz,
            state if capture_early_responses else None,
        )
    }
    # TODO: Remove pilot-only placeholder color override after piloting.
    for label, feature, color, orientation, duration, phase in (
        (
            "stim1",
            trial["stim1_type"],
            trial["stim1_color_rgb"]
            if trial["stim1_type"] not in {"placeholder", "orientation"}
            else (
                WINDOW_BACKGROUND_RGB
                if trial["stim1_type"] == "placeholder" and not placeholders_visible
                else stimuli["ph_gray"]
            ),
            trial["stim1_orientation"] or 0
            if not pd.isna(trial["stim1_orientation"])
            else 0,
            STIM_PRES,
            "stimulus",
        ),
        ("isi", None, None, 0, ISI, "stimulus"),
        (
            "stim2",
            trial["stim2_type"],
            trial["stim2_color_rgb"]
            if trial["stim2_type"] not in {"placeholder", "orientation"}
            else (
                WINDOW_BACKGROUND_RGB
                if trial["stim2_type"] == "placeholder" and not placeholders_visible
                else stimuli["ph_gray"]
            ),
            trial["stim2_orientation"] or 0
            if not pd.isna(trial["stim2_orientation"])
            else 0,
            STIM_PRES,
            "stimulus",
        ),
        ("delay", None, None, 0, delay_duration, "delay"),
        (
            "test",
            trial["test_feature"],
            trial["test_color_rgb"]
            if trial["test_feature"] == "color"
            else stimuli["ph_gray"],
            trial["test_orientation"] or 0
            if not pd.isna(trial["test_orientation"])
            else 0,
            TEST,
            "test",
        ),
        ("iti", None, None, 0, float(trial["iti"]), "ITI"),
    ):
        if feature is not None:
            stim_impl.prepare(stimuli, feature, color, orientation)
        response_state = (
            state if capture_early_responses or label in {"test", "iti"} else None
        )
        draw = (
            (lambda: (stim_impl.draw(stimuli), draw_fixation(stimuli, phase)))
            if feature is not None
            else (lambda: draw_fixation(stimuli, phase))
        )
        timings[f"{label}_onset"] = present_frames(
            win, clock, kb, frames_for(duration, refresh_hz), draw, response_state
        )
    test_onset = timings["test_onset"]
    response = min(
        (event for event in state["responses"] if event["time"] >= test_onset),
        key=lambda event: event["time"],
        default=None,
    )
    response_key = response["key"] if response is not None else None
    expected = MATCH_KEY if bool(trial["test_match"]) else MISMATCH_KEY
    trial.update(
        timings,
        response=response_key,
        response_time=(response["time"] - test_onset if response is not None else None),
        correct=(response_key == expected) if response_key else np.nan,
        responses=state["responses"],
    )
    return trial


def make_monitor() -> monitors.Monitor:
    monitor = monitors.Monitor("")
    monitor.setWidth(MONITOR_WIDTH_CENTIMETERS)
    monitor.setDistance(VIEWING_DISTANCE_CENTIMETERS)
    scalar = 2 if sys.platform == "darwin" else 1
    monitor.setSizePix([int(pixel * scalar) for pixel in SCREEN_SIZE_PIXELS])
    return monitor


def set_kb(kind: str) -> keyboard.Keyboard:
    device = -1
    if kind == "button_box":
        device_info = next(
            (
                item
                for item in keyboard.getKeyboards()
                if item.get("manufacturer") == "Current Designs, Inc."
                and item.get("product") == "932"
            ),
            None,
        )
        if device_info is not None:
            device = int(device_info["index"])
    return keyboard.Keyboard(device=device, deviceName=f"unified_task_{kind}")


def shutdown(win: Any) -> None:
    win.mouseVisible = True
    win.close()
    core.quit()


def show_ready_screen(
    win: Any, kb: keyboard.Keyboard, message: str = "Ready to begin."
) -> None:
    text = visual.TextStim(
        win,
        text=message,
        height=0.6,
        wrapWidth=12,
        units="deg",
        alignText="center",
        anchorVert="center",
    )
    kb.clearEvents()
    while True:
        if kb.getKeys(["escape"], waitRelease=False):
            shutdown(win)
        if kb.getKeys(["space"], waitRelease=False):
            return
        text.draw()
        win.flip()


def placeholder_instruction(placeholders_visible: bool) -> str:
    # TODO: Remove pilot-only placeholder instructions after piloting.
    visibility = "will appear" if placeholders_visible else "will not appear"
    return (
        f"Placeholder stimuli {visibility} during this half of the task.\n\n"
        "Press SPACEBAR to begin."
    )


def display_feedback(win: Any, kb: keyboard.Keyboard, run, accuracy: float) -> None:
    presses_remaining = 3
    text = visual.TextStim(
        win,
        text=f"Run {run}\n\nAccuracy: {accuracy:.2%}\n\nTake a short break.\n\nWhen ready, press the Left button\n\n{presses_remaining} times.",
        height=0.5,
        wrapWidth=8,
        units="deg",
    )
    kb.clearEvents()
    while True:
        if kb.getKeys(["escape"], waitRelease=False):
            shutdown(win)
        text.draw()
        win.flip()
        presses_remaining -= len(kb.getKeys([MATCH_KEY], waitRelease=False))
        if presses_remaining <= 0:
            return
        press_word = "time" if presses_remaining == 1 else "times"
        text.text = (
            f"Run {run}\n\nAccuracy: {accuracy:.2%}\n\nTake a short break.\n\n"
            f"When ready, press the Left button {presses_remaining} {press_word}."
        )


def main() -> None:
    fields = {
        "Subject": "",
        "Date": datetime.now().strftime("%Y%m%d"),
        "Run": "1",
        "Stimulus": ["Ellipses", "CircleLines", "ColorRings", "NestedRings"],
        "Color conversion": list(COLOR_CONVERTERS),
    }
    dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)
    if not dialog.OK:
        core.quit()
    subject = fields["Subject"].strip()
    if not subject:
        raise ValueError("Subject ID is required.")
    date = fields["Date"].strip()
    start_run = int(fields["Run"])
    converter = COLOR_CONVERTERS[fields["Color conversion"]]
    stim_impl = STIMULUS_IMPLEMENTATIONS[fields["Stimulus"]](converter)
    angle_to_rgb = converter.angle_to_rgb
    if not 1 <= start_run <= NUM_RUNS:
        raise ValueError(f"Run must be between 1 and {NUM_RUNS}.")
    seed = int(subject) if subject.isdigit() else RANDOM_SEED
    rng = np.random.default_rng(seed)
    first_half_end = NUM_RUNS // 2
    second_half_start = first_half_end + 1
    # TODO: Remove pilot-only placeholder randomization after piloting.
    first_half_placeholders_visible = seed % 2 == 0
    prepare_run_structures(subject, start_run, rng, angle_to_rgb)
    win = visual.Window(
        fullscr=True,
        monitor=make_monitor(),
        size=SCREEN_SIZE_PIXELS,
        units="deg",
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
    globals()["FIXATION_RADIUS"] = getattr(
        stim_impl, "fixation_radius", FIXATION_RADIUS
    )
    print(f"Running on monitor with refresh rate: {refresh_hz:.2f} Hz")
    stim_impl.preview_stimuli(win)
    stim_impl.display_change_examples(win)
    practice_kb = set_kb("any")
    practice_results: list[dict[str, Any]] = []
    whole_attempt = 0
    second_attempt = 0
    practice_schedule: pd.DataFrame | None = None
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
            practice_schedule = expand_schedule(
                make_practice_schedule(rng),
                rng,
                angle_to_rgb,
            )
            block_1_results = run_practice_block(
                stim_impl,
                win,
                practice_kb,
                stimuli,
                practice_schedule[practice_schedule["run"] == 1],
                refresh_hz,
                attempt=whole_attempt,
                practice_part="ordered",
            )
            practice_results.extend(block_1_results)
            save_practice_results(subject, practice_results)
            last_accuracy = practice_accuracy(block_1_results)
            last_accuracy_label = "Practice 1"
            continue

        if practice_schedule is None:
            practice_schedule = expand_schedule(
                make_practice_schedule(rng),
                rng,
                angle_to_rgb,
            )
        if not show_practice_2_instructions(win, practice_kb):
            break
        second_attempt += 1
        block_2_results = run_practice_block(
            stim_impl,
            win,
            practice_kb,
            stimuli,
            practice_schedule[practice_schedule["run"] == 2],
            refresh_hz,
            attempt=second_attempt,
            practice_part="random",
        )
        practice_results.extend(block_2_results)
        save_practice_results(subject, practice_results)
        last_accuracy = practice_accuracy(block_2_results)
        last_accuracy_label = "Practice part 2"
        practice_schedule = None
    initial_half_placeholders_visible = (
        first_half_placeholders_visible
        if start_run <= first_half_end
        else not first_half_placeholders_visible
    )
    # TODO: Remove pilot-only placeholder instructions after piloting.
    show_ready_screen(
        win,
        set_kb("any"),
        placeholder_instruction(initial_half_placeholders_visible),
    )
    for run in range(start_run, NUM_RUNS + 1):
        placeholders_visible = (
            first_half_placeholders_visible
            if run <= first_half_end
            else not first_half_placeholders_visible
        )
        if run == second_half_start and start_run < second_half_start:
            # TODO: Remove pilot-only second-half instruction after piloting.
            show_ready_screen(
                win,
                set_kb("any"),
                placeholder_instruction(placeholders_visible),
            )
        kb = set_kb("button_box")
        clock = core.Clock()
        kb.clock = clock
        table = load_run_structure(subject, run, angle_to_rgb)
        while not kb.getKeys([TRIGGER_KEY], waitRelease=False):
            draw_fixation(stimuli, "stimulus")
            win.flip()
        kb.clearEvents()
        clock.reset()
        run_time = datetime.now().strftime("%H%M%S")
        pre_run_state = {"responses": []}
        present_frames(
            win,
            clock,
            kb,
            frames_for(PRE_RUN_WAIT, refresh_hz),
            lambda: draw_fixation(stimuli, "iti"),
            pre_run_state,
        )
        rows = []
        for trial_index, (_, row) in enumerate(table.iterrows()):
            rows.append(
                run_trial(
                    stim_impl,
                    win,
                    clock,
                    kb,
                    stimuli,
                    row.to_dict(),
                    refresh_hz,
                    placeholders_visible=placeholders_visible,
                    capture_early_responses=True,
                    initial_responses=(
                        pre_run_state["responses"] if trial_index == 0 else None
                    ),
                )
            )
        output = pd.DataFrame([{"Subject": subject, "Run": run, **row} for row in rows])
        output.to_csv(
            OUTPUT_DIR
            / f"sub-{subject}_run-{run}_date-{date}_time-{run_time}_working_memory.csv",
            index=False,
        )
        display_feedback(
            win,
            set_kb("any"),
            run,
            output["correct"].sum(skipna=True) / len(output["correct"]),
        )
    shutdown(win)


if __name__ == "__main__":
    main()
