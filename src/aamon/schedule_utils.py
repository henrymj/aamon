"""Trial-generation utilities shared by the working-memory task and notebooks."""

from collections import Counter
from functools import lru_cache
from itertools import combinations, groupby, permutations, product
from typing import Any

import numpy as np
import pandas as pd


ORIENTATIONS = ("left", "right")
COLORS = ("red", "green")
KEY_CONDITIONS = ("conjunction_SS1", "mixed_SS2")
STANDARD_CONDITIONS = (
    "orientation_SS1",
    "orientation_SS2",
    "color_SS1",
    "color_SS2",
)
CONDITIONS = KEY_CONDITIONS + STANDARD_CONDITIONS
SIMPLE_CONDITIONS = set(STANDARD_CONDITIONS)
COMPLEX_CONDITIONS = set(KEY_CONDITIONS)
NUM_KEY_RUNS = 8
NUM_STANDARD_RUNS = 8
NUM_RUNS = NUM_KEY_RUNS + NUM_STANDARD_RUNS
NUM_TRIALS_PER_RUN = 16
KEY_MAX_RUN = 4
KEY_SETS = {
    "K-odd": (0, 2, 4, 6),
    "K-even": (1, 3, 5, 7),
}
STANDARD_SETS = {
    "S-odd-1": (0, 2),
    "S-odd-2": (4, 6),
    "S-even-1": (1, 3),
    "S-even-2": (5, 7),
}
NAN = np.nan

STIM_COLUMNS = [
    "stim1_type",
    "stim1_ori",
    "stim1_color",
    "stim2_type",
    "stim2_ori",
    "stim2_color",
]
STIMULUS_COLUMNS = ["condition", *STIM_COLUMNS, "test_feature"]
STIMULUS_AND_CHANGE_COLUMNS = STIMULUS_COLUMNS + ["test_change"]


def make_trial(
    condition: str,
    stim1_type: str,
    stim1_ori: Any,
    stim1_color: Any,
    stim2_type: str,
    stim2_ori: Any,
    stim2_color: Any,
    test_feature: str,
    test_change: bool = False,
) -> dict[str, Any]:
    return {
        "condition": condition,
        "stim1_type": stim1_type,
        "stim1_ori": stim1_ori,
        "stim1_color": stim1_color,
        "stim2_type": stim2_type,
        "stim2_ori": stim2_ori,
        "stim2_color": stim2_color,
        "test_feature": test_feature,
        "test_change": test_change,
    }


def generate_base_trials(condition: str) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    if condition == "orientation_SS1":
        for ori in ORIENTATIONS:
            trials += [
                make_trial(
                    condition,
                    "placeholder",
                    NAN,
                    NAN,
                    "orientation",
                    ori,
                    NAN,
                    "stim2_ori",
                ),
                make_trial(
                    condition,
                    "orientation",
                    ori,
                    NAN,
                    "placeholder",
                    NAN,
                    NAN,
                    "stim1_ori",
                ),
            ]
    elif condition == "orientation_SS2":
        for ori1, ori2 in permutations(ORIENTATIONS):
            for feature in ("stim1_ori", "stim2_ori"):
                trials.append(
                    make_trial(
                        condition,
                        "orientation",
                        ori1,
                        NAN,
                        "orientation",
                        ori2,
                        NAN,
                        feature,
                    )
                )
    elif condition == "color_SS1":
        for color in COLORS:
            trials += [
                make_trial(
                    condition,
                    "placeholder",
                    NAN,
                    NAN,
                    "color",
                    NAN,
                    color,
                    "stim2_color",
                ),
                make_trial(
                    condition,
                    "color",
                    NAN,
                    color,
                    "placeholder",
                    NAN,
                    NAN,
                    "stim1_color",
                ),
            ]
    elif condition == "color_SS2":
        for color1, color2 in permutations(COLORS):
            for feature in ("stim1_color", "stim2_color"):
                trials.append(
                    make_trial(
                        condition, "color", NAN, color1, "color", NAN, color2, feature
                    )
                )
    elif condition == "conjunction_SS1":
        for color, ori in product(COLORS, ORIENTATIONS):
            for values in (
                ("placeholder", NAN, NAN, "conjunction", ori, color, "stim2_"),
                ("conjunction", ori, color, "placeholder", NAN, NAN, "stim1_"),
            ):
                for suffix in ("color", "ori"):
                    trials.append(
                        make_trial(condition, *values[:6], values[6] + suffix)
                    )
    elif condition == "conjunction_SS2":
        for (color1, color2), (ori1, ori2) in product(
            permutations(COLORS), permutations(ORIENTATIONS)
        ):
            for feature in ("stim1_color", "stim2_color", "stim1_ori", "stim2_ori"):
                trials.append(
                    make_trial(
                        condition,
                        "conjunction",
                        ori1,
                        color1,
                        "conjunction",
                        ori2,
                        color2,
                        feature,
                    )
                )
    elif condition == "mixed_SS2":
        for color, ori in product(COLORS, ORIENTATIONS):
            for values in (
                (
                    "color",
                    NAN,
                    color,
                    "orientation",
                    ori,
                    NAN,
                    ("stim1_color", "stim2_ori"),
                ),
                (
                    "orientation",
                    ori,
                    NAN,
                    "color",
                    NAN,
                    color,
                    ("stim1_ori", "stim2_color"),
                ),
            ):
                for feature in values[6]:
                    trials.append(make_trial(condition, *values[:6], feature))
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return trials


def add_change_factor(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {**trial, "test_change": changed}
        for trial in trials
        for changed in (False, True)
    ]


PLACEHOLDER = ("placeholder", NAN, NAN)


def _single_feature_stim(feature: str, value: str) -> tuple[str, Any, Any]:
    if feature == "ori":
        return "orientation", value, NAN
    return "color", NAN, value


def condition_cells(
    condition: str,
) -> list[
    tuple[Any, tuple[tuple[str, Any, Any], tuple[str, Any, Any]], list[tuple[str, str]]]
]:
    """Return presentation cells and the probe options available in each."""
    cells = []
    if condition == "conjunction_SS1":
        for ori, color, position in product(ORIENTATIONS, COLORS, (1, 2)):
            conjunction = ("conjunction", ori, color)
            stims = (
                (conjunction, PLACEHOLDER)
                if position == 1
                else (PLACEHOLDER, conjunction)
            )
            probes = [
                (f"stim{position}_ori", ori),
                (f"stim{position}_color", color),
            ]
            cells.append(((ori, color, position), stims, probes))
    elif condition == "mixed_SS2":
        for ori, color, ori_position in product(ORIENTATIONS, COLORS, (1, 2)):
            ori_stim = _single_feature_stim("ori", ori)
            color_stim = _single_feature_stim("color", color)
            stims = (
                (ori_stim, color_stim) if ori_position == 1 else (color_stim, ori_stim)
            )
            probes = [
                (f"stim{ori_position}_ori", ori),
                (f"stim{3 - ori_position}_color", color),
            ]
            cells.append(((ori, color, ori_position), stims, probes))
    elif condition in ("orientation_SS1", "color_SS1"):
        feature, values = (
            ("ori", ORIENTATIONS)
            if condition.startswith("orientation")
            else ("color", COLORS)
        )
        for value, position in product(values, (1, 2)):
            stim = _single_feature_stim(feature, value)
            stims = (stim, PLACEHOLDER) if position == 1 else (PLACEHOLDER, stim)
            cells.append(
                (
                    (value, position),
                    stims,
                    [(f"stim{position}_{feature}", value)],
                )
            )
    elif condition in ("orientation_SS2", "color_SS2"):
        feature, values = (
            ("ori", ORIENTATIONS)
            if condition.startswith("orientation")
            else ("color", COLORS)
        )
        for order in permutations(values):
            stims = tuple(_single_feature_stim(feature, value) for value in order)
            for probe_position in (1, 2):
                cells.append(
                    (
                        (order, probe_position),
                        stims,
                        [
                            (
                                f"stim{probe_position}_{feature}",
                                order[probe_position - 1],
                            )
                        ],
                    )
                )
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return cells


def _random_perfect_matching(
    options: list[list[tuple[int, str, bool]]],
    rng: np.random.Generator,
) -> dict[int, int]:
    owners: dict[int, tuple[int, int]] = {}

    def augment(cell: int, seen: set[int]) -> bool:
        for slot_index in rng.permutation(len(options[cell])):
            slot_index = int(slot_index)
            class_id = options[cell][slot_index][0]
            if class_id in seen:
                continue
            seen.add(class_id)
            if class_id not in owners or augment(owners[class_id][0], seen):
                owners[class_id] = (cell, slot_index)
                return True
        return False

    for cell in rng.permutation(len(options)):
        if not augment(int(cell), set()):
            raise RuntimeError("Unable to balance stimulus cells in a run")
    return {cell: slot_index for cell, slot_index in owners.values()}


def balanced_assignments(
    cells: list[
        tuple[
            Any,
            tuple[tuple[str, Any, Any], tuple[str, Any, Any]],
            list[tuple[str, str]],
        ]
    ],
    rng: np.random.Generator,
) -> list[dict[Any, tuple[str, bool]]]:
    """Assign each cell one probe/change slot per run with balanced probe values."""
    if not cells:
        raise ValueError("A condition must have at least one presentation cell")

    class_ids: dict[tuple[str, bool], int] = {}
    slots: list[list[tuple[int, str, bool]]] = []
    for _, _, probes in cells:
        cell_slots = []
        for test_feature, value in probes:
            for change in (False, True):
                class_id = class_ids.setdefault((value, change), len(class_ids))
                cell_slots.append((class_id, test_feature, change))
        slots.append(cell_slots)

    if len(class_ids) != len(cells):
        raise ValueError(
            "Each condition needs one probe-value/change class per presentation cell"
        )

    remaining = [list(cell_slots) for cell_slots in slots]
    assignments = []
    for _ in range(len(remaining[0])):
        chosen = _random_perfect_matching(remaining, rng)
        run = {}
        for cell_index, (key, _, _) in enumerate(cells):
            _, test_feature, change = remaining[cell_index].pop(chosen[cell_index])
            run[key] = (test_feature, change)
        assignments.append(run)
    return assignments


def _make_scheduled_trial(
    condition: str,
    stims: tuple[tuple[str, Any, Any], tuple[str, Any, Any]],
    test_feature: str,
    test_change: bool,
) -> dict[str, Any]:
    stim1, stim2 = stims
    return make_trial(
        condition,
        *stim1,
        *stim2,
        test_feature,
        test_change,
    )


def condition_set_trials(
    condition: str,
    rng: np.random.Generator,
) -> list[list[dict[str, Any]]]:
    """Generate that condition's trials for every run in one complete set."""
    cells = condition_cells(condition)
    assignments = balanced_assignments(cells, rng)
    runs = []
    for assignment in assignments:
        runs.append(
            [
                _make_scheduled_trial(condition, stims, *assignment[key])
                for key, stims, _ in cells
            ]
        )
    return runs


def transition_counts(seq: str, symbols: str = "AB") -> list[int]:
    counts = Counter(zip(seq, seq[1:]))
    return [counts[(start, end)] for start in symbols for end in symbols]


def longest_run(seq: str) -> int:
    return max(len(list(group)) for _, group in groupby(seq))


@lru_cache(maxsize=None)
def key_sequence_pool(
    n_per_condition: int = 8,
    max_run: int = KEY_MAX_RUN,
) -> tuple[tuple[str, ...], ...]:
    """Return optimal key sequences grouped by their underrepresented transition."""
    n_trials = 2 * n_per_condition
    best_score = None
    best_sequences = []
    for a_positions in combinations(range(n_trials), n_per_condition):
        sequence = ["B"] * n_trials
        for position in a_positions:
            sequence[position] = "A"
        sequence = "".join(sequence)
        if longest_run(sequence) > max_run:
            continue
        counts = transition_counts(sequence)
        score = (
            max(counts) - min(counts),
            sum((count - sum(counts) / 4) ** 2 for count in counts),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_sequences = [(sequence, counts)]
        elif score == best_score:
            best_sequences.append((sequence, counts))

    grouped = [[] for _ in range(4)]
    for sequence, counts in best_sequences:
        if counts.count(min(counts)) != 1:
            raise RuntimeError("Key sequence must have one underrepresented transition")
        grouped[counts.index(min(counts))].append(sequence)
    return tuple(tuple(sequences) for sequences in grouped)


def draw_key_sequences(rng: np.random.Generator) -> list[str]:
    """Draw eight distinct key sequences balanced across their missing transitions."""
    pools = key_sequence_pool()
    picks = []
    for pool in pools:
        if len(pool) < 2:
            raise RuntimeError("Need two distinct key sequences per transition type")
        indices = rng.choice(len(pool), size=2, replace=False)
        picks.append([pool[int(index)] for index in indices])

    sequences: list[str | None] = [None] * NUM_KEY_RUNS
    for set_number, run_indices in enumerate(KEY_SETS.values()):
        for run_index, missing_transition in zip(run_indices, rng.permutation(4)):
            sequences[run_index] = picks[int(missing_transition)][set_number]
    if any(sequence is None for sequence in sequences):
        raise RuntimeError("Failed to assign all key-run sequences")
    return [sequence for sequence in sequences if sequence is not None]


def _extend_standard_walk(
    sequence: list[int],
    used: set[tuple[int, int]],
    n_conditions: int,
    repetitions: int,
    rng: np.random.Generator,
) -> list[int] | None:
    if len(sequence) == n_conditions * repetitions:
        return list(sequence)
    current = sequence[-1]
    for next_condition in rng.permutation(n_conditions):
        next_condition = int(next_condition)
        transition = (current, next_condition)
        if transition in used or sequence.count(next_condition) >= repetitions:
            continue
        used.add(transition)
        sequence.append(next_condition)
        result = _extend_standard_walk(sequence, used, n_conditions, repetitions, rng)
        if result is not None:
            return result
        sequence.pop()
        used.remove(transition)
    return None


def standard_walk(
    missing: tuple[int, int],
    rng: np.random.Generator,
    n_conditions: int = 4,
    repetitions: int = 4,
) -> list[int]:
    """Build a condition walk using every transition except `missing` once."""
    walk = _extend_standard_walk(
        [missing[1]], {missing}, n_conditions, repetitions, rng
    )
    if walk is None:
        raise RuntimeError(
            f"No standard condition walk for missing transition {missing}"
        )
    return walk


@lru_cache(maxsize=None)
def balanced_missing_sets() -> tuple[tuple[tuple[int, int], ...], ...]:
    """Return all balanced choices of eight omitted standard transitions."""
    cells = list(product(range(4), repeat=2))
    options = []
    for chosen in combinations(cells, NUM_STANDARD_RUNS):
        source_counts = Counter(source for source, _ in chosen)
        destination_counts = Counter(destination for _, destination in chosen)
        if all(
            source_counts[index] == 2 and destination_counts[index] == 2
            for index in range(4)
        ):
            options.append(chosen)
    return tuple(options)


def draw_standard_sequences(rng: np.random.Generator) -> list[list[int]]:
    """Draw standard walks with distinct, balanced omitted transitions."""
    options = balanced_missing_sets()
    if not options:
        raise RuntimeError("No balanced set of omitted standard transitions exists")
    chosen = options[int(rng.integers(len(options)))]
    missing = [chosen[int(index)] for index in rng.permutation(NUM_STANDARD_RUNS)]
    return [standard_walk(cell, rng) for cell in missing]


def order_trials(
    condition_sequence: list[str],
    trials_by_condition: dict[str, list[dict[str, Any]]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Shuffle each condition's trials and place them in sequence order."""
    queues = {
        condition: [trials[index] for index in rng.permutation(len(trials))]
        for condition, trials in trials_by_condition.items()
    }
    return [dict(queues[condition].pop()) for condition in condition_sequence]


def _transition_label(
    conditions: tuple[str, ...],
    cell: tuple[int, int],
) -> str:
    return f"{conditions[cell[0]]}>{conditions[cell[1]]}"


def build_key_runs(
    rng: np.random.Generator,
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Build key runs with their conditions and trial assignments."""
    sequences = draw_key_sequences(rng)
    trials_by_run = [dict() for _ in range(NUM_KEY_RUNS)]
    for run_indices in KEY_SETS.values():
        for condition in KEY_CONDITIONS:
            for run_index, trials in zip(
                run_indices, condition_set_trials(condition, rng)
            ):
                trials_by_run[run_index][condition] = trials

    built = []
    for index, (sequence, by_condition) in enumerate(zip(sequences, trials_by_run)):
        counts = transition_counts(sequence)
        missing = divmod(counts.index(min(counts)), 2)
        set_name = next(
            name for name, run_indices in KEY_SETS.items() if index in run_indices
        )
        metadata = {
            "run_type": "key",
            "run_in_type": index + 1,
            "parity": "odd" if index % 2 == 0 else "even",
            "stim_set": set_name,
            "missing_transition": _transition_label(KEY_CONDITIONS, missing),
        }
        conditions = [KEY_CONDITIONS["AB".index(symbol)] for symbol in sequence]
        built.append((metadata, order_trials(conditions, by_condition, rng)))
    return built


def build_standard_runs(
    rng: np.random.Generator,
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Build standard runs with their conditions and trial assignments."""
    sequences = draw_standard_sequences(rng)
    trials_by_run = [dict() for _ in range(NUM_STANDARD_RUNS)]
    for run_indices in STANDARD_SETS.values():
        for condition in STANDARD_CONDITIONS:
            for run_index, trials in zip(
                run_indices, condition_set_trials(condition, rng)
            ):
                trials_by_run[run_index][condition] = trials

    built = []
    for index, (sequence, by_condition) in enumerate(zip(sequences, trials_by_run)):
        used = set(zip(sequence, sequence[1:]))
        missing = next(
            (start, end)
            for start in range(4)
            for end in range(4)
            if (start, end) not in used
        )
        set_name = next(
            name for name, run_indices in STANDARD_SETS.items() if index in run_indices
        )
        metadata = {
            "run_type": "standard",
            "run_in_type": index + 1,
            "parity": "odd" if index % 2 == 0 else "even",
            "stim_set": set_name,
            "missing_transition": _transition_label(STANDARD_CONDITIONS, missing),
        }
        conditions = [STANDARD_CONDITIONS[value] for value in sequence]
        built.append((metadata, order_trials(conditions, by_condition, rng)))
    return built


COLUMNS = [
    "run",
    "trial",
    "run_type",
    "run_in_type",
    "parity",
    "stim_set",
    "missing_transition",
    "condition",
    *STIM_COLUMNS,
    "test_feature",
    "test_change",
]


def generate_runs(rng: np.random.Generator) -> pd.DataFrame:
    """Generate, validate, and return the 16-run trial schedule."""
    key_runs = build_key_runs(rng)
    standard_runs = build_standard_runs(rng)
    ordered_runs = []
    for index in range(0, NUM_KEY_RUNS, 2):
        ordered_runs.extend(key_runs[index : index + 2])
        ordered_runs.extend(standard_runs[index : index + 2])

    rows = [
        {
            **trial,
            **metadata,
            "run": run_number,
            "trial": trial_number,
        }
        for run_number, (metadata, trials) in enumerate(ordered_runs, start=1)
        for trial_number, trial in enumerate(trials, start=1)
    ]
    schedule = pd.DataFrame(rows)[COLUMNS]
    validate_schedule(schedule)
    return schedule


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _stim_key(trials: pd.DataFrame, with_probe: bool = False) -> pd.Series:
    columns = STIM_COLUMNS + (["test_feature"] if with_probe else [])
    return trials[columns].fillna("-").astype(str).apply("|".join, axis=1)


def _probed_values(trials: pd.DataFrame) -> pd.Series:
    return trials.apply(lambda row: row[row["test_feature"]], axis=1)


def _classes(trials: pd.DataFrame) -> Counter:
    return Counter(zip(_probed_values(trials), trials["test_change"]))


def _letters(conditions: pd.Series, order: tuple[str, ...]) -> str:
    return "".join("ABCD"[order.index(condition)] for condition in conditions)


def _check_trial_schema(row: pd.Series) -> None:
    expected_types = {
        "conjunction_SS1": ("conjunction", "placeholder"),
        "mixed_SS2": ("orientation", "color"),
        "orientation_SS1": ("orientation", "placeholder"),
        "orientation_SS2": ("orientation", "orientation"),
        "color_SS1": ("color", "placeholder"),
        "color_SS2": ("color", "color"),
    }
    condition = row["condition"]
    _check(condition in expected_types, f"Unknown condition: {condition}")
    _check(
        Counter((row["stim1_type"], row["stim2_type"]))
        == Counter(expected_types[condition]),
        f"{condition}: invalid stimulus types",
    )

    for index in (1, 2):
        stim_type = row[f"stim{index}_type"]
        ori = row[f"stim{index}_ori"]
        color = row[f"stim{index}_color"]
        if stim_type == "placeholder":
            _check(pd.isna(ori) and pd.isna(color), "Placeholder has feature values")
        elif stim_type == "orientation":
            _check(
                ori in ORIENTATIONS and pd.isna(color), "Invalid orientation stimulus"
            )
        elif stim_type == "color":
            _check(color in COLORS and pd.isna(ori), "Invalid color stimulus")
        else:
            _check(
                stim_type == "conjunction" and ori in ORIENTATIONS and color in COLORS,
                "Invalid conjunction stimulus",
            )

    for feature in ("ori", "color"):
        first = row[f"stim1_{feature}"]
        second = row[f"stim2_{feature}"]
        if pd.notna(first) and pd.notna(second):
            _check(first != second, f"{feature} value repeated within a trial")


def check_key_run(
    run: pd.DataFrame,
    max_run: int = KEY_MAX_RUN,
) -> tuple[str, int]:
    """Validate one key run and return its sequence and omitted transition index."""
    expected_counts = {condition: 8 for condition in KEY_CONDITIONS}
    _check(
        run["condition"].value_counts().to_dict() == expected_counts,
        "key run needs 8 trials per key condition",
    )
    for condition, trials in run.groupby("condition"):
        _check(
            _stim_key(trials).nunique() == 8,
            f"{condition}: every presentation cell should occur once per run",
        )
        classes = _classes(trials)
        _check(
            len(classes) == 8 and set(classes.values()) == {1},
            f"{condition}: each probed value needs one change and one no-change trial",
        )

    sequence = _letters(run["condition"], KEY_CONDITIONS)
    counts = transition_counts(sequence)
    _check(
        sorted(counts) == [3, 4, 4, 4],
        f"key transitions should be 4,4,4,3 (got {counts})",
    )
    _check(longest_run(sequence) <= max_run, f"streak longer than {max_run}")
    return sequence, counts.index(3)


def check_standard_run(
    run: pd.DataFrame,
) -> tuple[str, tuple[int, int]]:
    """Validate one standard run and return its sequence and omitted transition."""
    expected_counts = {condition: 4 for condition in STANDARD_CONDITIONS}
    _check(
        run["condition"].value_counts().to_dict() == expected_counts,
        "standard run needs 4 trials per condition",
    )
    for condition, trials in run.groupby("condition"):
        _check(
            _stim_key(trials, with_probe=True).nunique() == 4,
            f"{condition}: presentation/probe cells should be unique within a run",
        )
        classes = _classes(trials)
        _check(
            len(classes) == 4 and set(classes.values()) == {1},
            f"{condition}: each probed value needs one change and one no-change trial",
        )

    sequence = _letters(run["condition"], STANDARD_CONDITIONS)
    transitions = list(zip(sequence, sequence[1:]))
    _check(
        len(set(transitions)) == 15,
        f"standard run should use 15 distinct transitions: {sequence}",
    )
    missing = next(
        (start, end)
        for start in "ABCD"
        for end in "ABCD"
        if (start, end) not in transitions
    )
    return sequence, ("ABCD".index(missing[0]), "ABCD".index(missing[1]))


def validate_schedule(schedule: pd.DataFrame) -> None:
    """Raise AssertionError if the schedule violates any design constraint."""
    _check(
        set(COLUMNS).issubset(schedule.columns),
        "schedule is missing required columns",
    )
    _check(
        len(schedule) == NUM_RUNS * NUM_TRIALS_PER_RUN
        and sorted(schedule["run"].unique()) == list(range(1, NUM_RUNS + 1)),
        "expected 16 runs x 16 trials",
    )
    _check(
        schedule.groupby("run")["trial"]
        .apply(lambda trials: list(trials) == list(range(1, NUM_TRIALS_PER_RUN + 1)))
        .all(),
        "trials should be numbered 1..16 within each run",
    )
    expected_run_types = (["key"] * 2 + ["standard"] * 2) * 4
    run_types = schedule.groupby("run")["run_type"].first().tolist()
    _check(run_types == expected_run_types, "run order should be K,K,S,S,...")

    for run_type in ("key", "standard"):
        run_indices = (
            schedule[schedule["run_type"] == run_type]
            .groupby("run")["run_in_type"]
            .first()
        )
        _check(
            run_indices.tolist() == list(range(1, 9)),
            f"{run_type} runs should be numbered 1..8 in order",
        )

    _check(
        schedule["test_feature"]
        .isin(
            [
                f"stim{index}_{feature}"
                for index in (1, 2)
                for feature in ("ori", "color")
            ]
        )
        .all(),
        "test_feature must identify a stimulus feature column",
    )
    _check(
        schedule.apply(
            lambda row: pd.notna(row[row["test_feature"]]),
            axis=1,
        ).all(),
        "probed feature is not present",
    )
    _check(
        schedule["test_change"]
        .map(lambda value: isinstance(value, (bool, np.bool_)))
        .all(),
        "test_change must be Boolean",
    )
    for _, row in schedule.iterrows():
        _check_trial_schema(row)

    key_info = {}
    standard_info = {}
    for run_number, run in schedule.groupby("run"):
        run = run.sort_values("trial")
        run_type = run["run_type"].iloc[0]
        expected_parity = "odd" if int(run["run_in_type"].iloc[0]) % 2 == 1 else "even"
        _check(
            run["parity"].eq(expected_parity).all(),
            f"run {run_number}: parity metadata is incorrect",
        )
        if run_type == "key":
            key_info[run_number] = check_key_run(run)
            expected_missing = _transition_label(
                KEY_CONDITIONS,
                divmod(key_info[run_number][1], 2),
            )
        else:
            standard_info[run_number] = check_standard_run(run)
            expected_missing = _transition_label(
                STANDARD_CONDITIONS,
                standard_info[run_number][1],
            )
        _check(
            run["missing_transition"].eq(expected_missing).all(),
            f"run {run_number}: missing_transition metadata is incorrect",
        )

    _check(
        len({sequence for sequence, _ in key_info.values()}) == NUM_KEY_RUNS,
        "key sequences should all differ",
    )
    for parity in ("odd", "even"):
        runs = schedule[
            (schedule["run_type"] == "key") & (schedule["parity"] == parity)
        ]["run"].unique()
        _check(
            len(runs) == 4 and sorted(key_info[run][1] for run in runs) == [0, 1, 2, 3],
            f"{parity} key set: missing transitions are not balanced",
        )

    _check(
        len({sequence for sequence, _ in standard_info.values()}) == NUM_STANDARD_RUNS,
        "standard sequences should all differ",
    )
    missing_cells = [missing for _, missing in standard_info.values()]
    _check(
        len(set(missing_cells)) == NUM_STANDARD_RUNS,
        "standard runs should have different missing transitions",
    )
    source_counts = Counter(source for source, _ in missing_cells)
    destination_counts = Counter(destination for _, destination in missing_cells)
    _check(
        all(
            source_counts[index] == 2 and destination_counts[index] == 2
            for index in range(4)
        ),
        "each standard condition should be source and destination of two missing transitions",
    )

    for parity in ("odd", "even"):
        key_set = schedule[
            (schedule["run_type"] == "key") & (schedule["parity"] == parity)
        ]
        for condition, trials in key_set.groupby("condition"):
            table = pd.crosstab(
                _stim_key(trials, with_probe=True),
                trials["test_change"],
            )
            _check(
                table.shape == (16, 2) and (table.values == 1).all(),
                f"{condition} ({parity}): presentation/probe/change coverage is incomplete",
            )

    for set_name, run_indices in STANDARD_SETS.items():
        standard_set = schedule[
            (schedule["run_type"] == "standard") & (schedule["stim_set"] == set_name)
        ]
        _check(
            sorted(standard_set["run_in_type"].unique())
            == [index + 1 for index in run_indices],
            f"{set_name}: incorrect partner runs",
        )
        for condition, trials in standard_set.groupby("condition"):
            table = pd.crosstab(
                _stim_key(trials, with_probe=True),
                trials["test_change"],
            )
            _check(
                table.shape == (4, 2) and (table.values == 1).all(),
                f"{condition} ({set_name}): presentation/probe/change coverage is incomplete",
            )
