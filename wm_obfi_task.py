#!/usr/bin/env python3
"""Unified working-memory task with selectable stimulus implementations."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from psychopy import core, gui, visual
from psychopy.hardware import keyboard

from aamon.color_utils import COLOR_ANGLE_CONVERTERS, AngleToRgb, ColorConverter
from aamon.schedule_utils import (
    NUM_RUNS,
    NUM_TRIALS_PER_RUN,
    generate_runs,
)
from aamon.stimuli import STIMULUS_IMPLEMENTATIONS

# TIMING PARAMETERS
FIXATION_BASELINE_DURATION = 0.4
STIM_PRES = 0.4
ISI = 0.4
DELAY = 11.2
TEST = 1.6
LONG_ITIS = 8
SHORT_ITIS = 2.4
N_LONG_ITIS = 3
POST_RUN_WAIT = 8.0  # Counts as last long ITI for ITI assignment (N_LONG_ITIS + 1)
PRE_RUN_WAIT = 4.0

# DISPLAY PARAMETERS
SCREEN_SIZE_PIXELS = (1512, 982)  # 1280, 1024 (scanner) 1512, 982 (laptop)
STIM_SIZE_UNITS = "height"
STIM_SIZE = 750 / 900  # longest axis of ellipse
FIXATION_RADIUS = 10 / 900

# FIXATION PARAMETERS
# for grabbing participants' attention during the pre-trial baseline
FIXATION_BASELINE_START_SCALE = 0.5
FIXATION_BASELINE_MAX_SCALE = 1.5
FIXATION_BASELINE_PIVOT = 0.2

# COLOR PARAMETERS
# previous examples, for reference:
# 54, 18, -9  (Adam et al., 2017)
# 70, 21.5, 11.5  (Schurgin et al., 2020)
CIELAB_L = 35
CIELAB_A = 15
CIELAB_B = -15
CIELAB_RADIUS = 40
WINDOW_BACKGROUND_RGB = (-0.8, -0.8, -0.8)  # psychopy RGB values in [-1, 1] range

# STIMULUS VALUE PARAMETERS
ORI_VALUES = (35, 125)
ORI_JITTER = 30
ORI_CHANGE = 15
COLOR_VALUES = (45, 150)
COLOR_JITTER = 40
COLOR_CHANGE = 20

# HARDWARE / I/O PARAMETERS
TRIGGER_KEY = "5"
MATCH_KEY = "1"
MISMATCH_KEY = "2"
OUTPUT_DIR = Path("data")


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


def run_trial(
    stim_impl: Any,
    win: Any,
    clock: core.Clock,
    kb: keyboard.Keyboard,
    stimuli: dict[str, Any],
    trial: dict[str, Any],
    refresh_hz: float,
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
    for label, feature, color, orientation, duration, phase in (
        (
            "stim1",
            trial["stim1_type"],
            trial["stim1_color_rgb"]
            if trial["stim1_type"] not in {"placeholder", "orientation"}
            else (
                WINDOW_BACKGROUND_RGB
                if trial["stim1_type"] == "placeholder"
                else stimuli["gray"]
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
                if trial["stim2_type"] == "placeholder"
                else stimuli["gray"]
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
            else stimuli["gray"],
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
        height=50,
        wrapWidth=900,
        units="pix",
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


def display_feedback(win: Any, kb: keyboard.Keyboard, run, accuracy: float) -> None:
    presses_remaining = 3
    text = visual.TextStim(
        win,
        text=f"Run {run}\n\nAccuracy: {accuracy:.2%}\n\nTake a short break.\n\nWhen ready, press the Left button\n\n{presses_remaining} times.",
        height=50,
        wrapWidth=900,
        units="pix",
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
        "Color conversion": list(COLOR_ANGLE_CONVERTERS),
    }
    dialog = gui.DlgFromDict(fields, title="ObFi", sortKeys=False)
    if not dialog.OK:
        core.quit()
    subject = fields["Subject"].strip()
    if not subject:
        raise ValueError("Subject ID is required.")
    seed = int(subject) if subject.isdigit() else None
    rng = np.random.default_rng(seed)

    date = fields["Date"].strip()
    start_run = int(fields["Run"])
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
    if not 1 <= start_run <= NUM_RUNS:
        raise ValueError(f"Run must be between 1 and {NUM_RUNS}.")

    prepare_run_structures(subject, start_run, rng, angle_to_rgb)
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
    print(f"Running on monitor with refresh rate: {refresh_hz:.2f} Hz")

    stimuli = stim_impl.init_stimuli(win)

    show_ready_screen(win, set_kb("any"))
    for run in range(start_run, NUM_RUNS + 1):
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
