# Trial Schedule Specification

## 1. Experiment structure

- **16 runs × 16 trials = 256 trials.**
- **8 key runs** and **8 standard runs**.
- Overall run order, using run numbers within each type:

  `K1, K2, S1, S2, K3, K4, S3, S4, K5, K6, S5, S6, K7, K8, S7, S8`

- Each key run has 8 trials of each key condition (16 total).
- Each standard run has 4 trials of each standard condition (16 total).
- A transition is an adjacent pair of trials **within a run**. Transitions across run boundaries are not counted.

## 2. Stimulus and probe vocabulary

- Orientation values: `left`, `right`.
- Color values: `red`, `green`.
- A trial has two stimulus slots. A feature value must not repeat across the slots: if both slots show orientation, their orientations differ; if both show color, their colors differ.
- Every trial tests exactly one feature value that is present in its displayed stimulus or stimuli.
- `test_change` is a Boolean schedule label. The downstream experiment implements the actual unchanged or subtly changed test stimulus.

## 3. Conditions and trial cells

The schedule balances stimulus presentation, probed item/feature, and change status. A **cell** identifies one stimulus presentation together with the tested feature/item; change status is balanced separately.

### Key conditions

Each key run contains 8 trials of each condition:

| Condition | Presentation | Cells per condition |
|---|---|---:|
| `conjunction_SS1` | One conjunction carrying one orientation and one color, plus a placeholder. The conjunction may occupy either slot. | 2 orientations × 2 colors × 2 positions = 8 |
| `mixed_SS2` | One orientation stimulus and one color stimulus, in either order. | 2 orientations × 2 colors × 2 orders = 8 |

Each cell offers the features present in that cell as probe choices. Thus each condition has **16 presentation/probe combinations**. Across a complete 4-run key set, every such combination occurs once with `test_change=False` and once with `test_change=True`: **32 trials per condition per set**.

Within each run, each of the 8 presentation cells occurs once per key condition. Across the four runs, probe choices and change status cover every presentation/probe/change combination exactly once.

### Standard conditions

Each standard run contains 4 trials of each condition:

| Condition | Presentation | Cells per condition |
|---|---|---:|
| `orientation_SS1` | One orientation value in either slot; other slot is a placeholder. | 2 values × 2 positions = 4 |
| `orientation_SS2` | Both orientation values, which are different. | 2 display orders × 2 probed items = 4 |
| `color_SS1` | One color value in either slot; other slot is a placeholder. | 2 values × 2 positions = 4 |
| `color_SS2` | Both color values, which are different. | 2 display orders × 2 probed items = 4 |

For SS2, order and probed item are distinct parts of a cell. For example, `{left, right}`, probing `left`, is different from `{right, left}`, probing `left`.

Each standard condition has **4 presentation/probe cells**. Across its 2-run partner set, every cell occurs once with each change status: **8 trials per condition per set**. In each individual run, every cell occurs once for that condition.

## 4. Within-run trial balance

The schedule must satisfy these requirements separately for every condition in every run:

| Per condition, per run | Presentation-cell coverage | Probe balance | Changes / no-changes |
|---|---|---|---:|
| Key | Each of the 8 cells occurs once | Each of `left`, `right`, `red`, and `green` is probed twice: once under each change status | 4 / 4 |
| Standard | Each of the 4 cells occurs once | Each of the condition's two values is probed twice: once under each change status | 2 / 2 |

Across both key conditions, a key run therefore has 8 changed and 8 unchanged trials; a standard run also has 8 of each across its four conditions.

Across a complete key set, every presentation cell is paired with each of its two probe choices under both change statuses exactly once. Across a standard partner set, every presentation/probe cell occurs once under each change status. These across-set requirements are in addition to the per-run balances above.

The assignment method is not prescribed. Once trials are assigned to a run, their order must realize that run's condition sequence from Section 6, without changing the required per-run or across-set balances.

## 5. Run sets and partner runs

### Key sets

Key run indices are counted among key runs only:

- Odd-index set: `K1, K3, K5, K7`
- Even-index set: `K2, K4, K6, K8`

Each set contains four runs and independently completes the 32-trial-per-condition coverage described above.

### Standard partner sets

Standard run indices are counted among standard runs only. The four partner sets are:

- Odd-index pairs: `(S1, S3)` and `(S5, S7)`
- Even-index pairs: `(S2, S4)` and `(S6, S8)`

Each pair completes the 8-trial-per-condition coverage. These are the intended partners even though they are not adjacent in the standard-only numbering.

## 6. Condition-order transitions

Transitions are **directed**: `A→B` and `B→A` are different. Repeated conditions on adjacent trials (`A→A`) count as transitions.

Trials are randomized within a condition before being sorted according the transition sequence.

### Key runs

The two key conditions are represented as `A` and `B`. Each 16-trial run has 15 transitions:

- Each condition occurs 8 times.
- The four directed transitions `AA`, `AB`, `BA`, `BB` occur **4, 4, 4, and 3 times** (in any order).
- No same-condition streak is longer than 4 trials.
- Within each 4-run key set, each of the four directed transitions is the underrepresented transition (count 3) in exactly one run. Consequently, every transition has the same total count across that set.
- The eight key-run sequences are distinct.

### Standard runs

The four standard conditions are represented as four vertices in a directed transition matrix with 16 cells (all ordered condition pairs, including self-transitions). Each 16-trial run has 15 transitions:

- Each condition occurs 4 times.
- Each run uses 15 distinct transition-matrix cells exactly once; exactly one cell is omitted.
- Across the 8 standard runs, all omitted cells are different.
- In the set of 8 omitted cells, each condition is the source of exactly 2 and the destination of exactly 2.
- Therefore, across the 8 runs, each directed transition occurs either 7 or 8 times: 8 transitions occur 7 times (omitted once), and 8 occur 8 times (never omitted).

The standard sequence is a walk through the selected transition cells; the run starts at the destination of its omitted transition.

## 7. Schedule acceptance checks

A generated schedule is valid only if all of the following hold:

1. It has exactly 256 trials, 16 runs, and 16 sequentially numbered trials per run.
2. Run types follow the specified K,K,S,S order.
3. Every run has the required condition counts and legal stimulus presentations.
4. No feature value repeats within a trial, and each probe points to a value actually presented.
5. Per-run and across-set cell/change coverage matches Sections 3–5.
6. Key transition counts, streak limits, and set-level missing-transition balance match Section 6.
7. Standard transition uniqueness and omitted-cell balance match Section 6.

Use an explicit random seed when a reproducible schedule is required. The change Boolean remains a scheduling instruction; the downstream experiment is responsible for applying the corresponding test stimulus.
