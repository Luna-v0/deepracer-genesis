# S2B evaluation and queue start

The 55-cell S2B queue started detached at **2026-12-21 22:18:18 −03:00**. Before launch, `nvidia-smi` showed an idle RTX 4060 Ti with 2 MiB in use and no running GPU processes. The first cell, capped F-full at 1.0 m/s, A4, seed index 0, wrote a heartbeat with status `running`. Its worker log reached learning iteration 24 of 360 during startup verification. The queue log is `logs/campaign/s2b_queue.log` and the cell heartbeat is `logs/campaign/s2b/capped/F-full_1.0_A4_s0/heartbeat.json`.

## Evaluation change

The old `first_laps` scorer used code 3 as its fallback. The simulator sets the time-limit flag when the episode step count reaches its budget. Across the 26 available S2 audit runs, all 2,057 code-3 outcomes ended at step 1,286, the 90-second cap rounded up at the 0.07 s control interval. S2B reads the pre-reset timeout flag explicitly as code 3 and gives nonfinite simulator resets code 4. [First-lap scorer](experiments/sight_speed_pilot.py#L129) · [Simulator termination](deepracer_genesis/envs/mdp.py#L286)

The campaign derives each car's evaluation limit from its track's closed centre-line length with `T = 1.5 × length / cap + 10 s`, rounded up to the next whole control step. The steer-only comparison uses its nominal 1.0 m/s speed. Training episodes keep their 30-second limit and the CPU smoke evaluation keeps its 2-second limit. The run record includes each car's evaluation limit and its net first-episode lap fraction before reset, clipped to 0–1. A nonfinite reset retains the last valid fraction. [Campaign evaluation](experiments/campaign/cell.py#L131)

The analyzer reports clean %, off-track %, timeout % and mean lap fraction for each arm, speed and control. The decision table still uses clean first-lap rates and the plan's whole-seed 95% intervals and thresholds. S2B uses the same 55 job identities and order as S2, with output under `logs/campaign/s2b/`. The S2 audit files were preserved. No commit was created. [Analyzer](experiments/campaign/analyze.py) · [S2B queue](experiments/campaign/s2b.queue)

## Held-out track lengths and limits

Lengths come from the simulator's closed centre-line geometry. Times below are before rounding to control steps.

| Track | Length (m) | Limit at 1.0 m/s (s) | Limit at 1.5 m/s (s) |
|---|---:|---:|---:|
| `2022_august_open` | 43.31 | 74.97 | 53.31 |
| `2022_july_open` | 40.20 | 70.31 | 50.20 |
| `2022_may_open` | 46.13 | 79.20 | 56.13 |
| `2022_may_pro` | 63.86 | 105.79 | 73.86 |
| `Aragon` | 59.92 | 99.87 | 69.92 |
| `Canada_Training` | 21.74 | 42.61 | 31.74 |
| `FS_June2020` | 52.87 | 89.31 | 62.87 |
| `New_York_Track` | 21.88 | 42.82 | 31.88 |
| `Singapore` | 60.47 | 100.71 | 70.47 |
| `arctic_open` | 42.22 | 73.32 | 52.22 |
| `caecer_loop` | 35.09 | 62.64 | 45.09 |
| `hamption_open` | 45.93 | 78.90 | 55.93 |

At 1.0 m/s, the formula gives nine tracks less than the old 90 seconds, including `hamption_open`, `2022_august_open` and `FS_June2020`. S2B measures the effect of the specified track-scaled budgets.

## Tests

- `pytest -q tests/test_campaign_queue.py tests/test_campaign_policy.py tests/test_waypoint_policy_pilot.py tests/test_sight_speed_features.py tests/test_laps_target.py` on CPU gave **112 passed** and 14 TorchScript deprecation warnings.
- Regression tests cover different step deadlines within one batch, pre-reset lap fractions, off-track precedence on the deadline, nonfinite resets, the diagnostic columns and the ordered 55-cell queue match. [Evaluation test](tests/test_campaign_policy.py#L231) · [Queue test](tests/test_campaign_queue.py#L41) · [Analysis test](tests/test_campaign_queue.py#L125)
- Ruff and `git diff --check` passed.
