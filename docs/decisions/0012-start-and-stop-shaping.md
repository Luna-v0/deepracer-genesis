# 0012 — Slow start and rolling stop of the wheel-speed target

- Status: **proposed**
- Date: 2026-12-21

## Context

The 2026-12-21 lab (one car, carpet, one run each, exploratory;
`reports/2026-12-21_lab_data/`) shows the gap is how the car starts and stops.
Throttle 0.40 held 3 s reaches about 0.9 m/s and rolls 0.37 m (1.1 m/s²) after
the cut; October gave 0.4 ± 0.1 m/s² and a 0.5–0.7 s start delay; throttle 0.37
gave only about 0.2 m/s after 2.5 s.

**What the simulator did before** (CPU, throttle ramped 0.5 s like the lab,
cut at 3.0 s; speed in m/s):

| Run | 1.0 s | 2.0 s | 3.0 s | at cut | rolled | decel |
|---|---|---|---|---|---|---|
| lab 0.40 | - | - | about 0.9 | 0.9 | 0.37 m | 1.1 |
| sim now, legacy map `0.1+3.9t` | 0.41 | 1.10 | 1.63 | 1.64 | 1.91 m | 0.71 |
| sim now, ADR 0011 (2.25 per throttle) | 0.41 | 0.91 | 0.88 | 0.90 | 0.56 m | 0.71 |

The sim does roll (wheel velocity controller, torque cap 3 N·m) and starts at
0.7 m/s² with no delay: it starts too fast and its stop is 1.5x too long.

## Decision

Three per-episode ranges on the wheel-speed target, off by default (`None`,
hash-exempt, drawn after the ADR 0011 draws in `crn`, stripped by `strip_dr`,
need `throttle_scale`; fixed = lo equals hi):

| Knob (`action_dr.*`) | Range | Basis |
|---|---|---|
| `throttle_accel_limit` | `(0.3, 0.5)` m/s² | October 0.4 ± 0.1; today's 0.40 run |
| `throttle_decel_limit` | `(0.8, 1.4)` m/s² | 1.1 from one run, ± margin |
| `throttle_start_delay_s` | `(0.5, 0.7)` s | October; not re-measured |

`mdp.shape_wheel_speed`: a car at rest ignores a positive target for the delay,
then the command rises at most `accel*dt` and falls at most `decel*dt` (moving
cars never wait again). `throttle_decel_limit` also lifts the wheel torque cap
to 8 N·m (`BRAKE_TORQUE_NM`) because a limit on the target cannot brake harder
than the motor (checked: at 3 N·m limits 0.7/1.1/1.5 all gave 0.7 m/s²); it
therefore requires `throttle_accel_limit` (spec error otherwise) so the car does
not also start faster. Catalog, dr_editor (per episode) and the ADR 0011 bank
carry the knobs. Not changed: camera focal length (sessions disagree).

**After** (0.45, 0.5 s, 1.1; 0.40 run): 1.0 s 0.04, 2.0 s 0.48, 3.0 s 0.89 m/s;
rolled 0.38 m (1.07 m/s²).

## What does not fit

- **Throttle 0.37.** Same settings give 0.67 m/s at 2.5 s and 0.52 m travelled
  against the lab's 0.2 m/s and 0.35–0.40 m; accel 0.1 would fit it but break
  the 0.40 run. Likely the speed law just above the breakaway: not modelled.
- **Distance of the 0.40 run:** sim 0.96 m at the cut against 1.33 m from the
  tape (1.70 m minus the roll, measured along a curved path). A faster start
  fits the distance but not "0.9 m/s after 3 s"; unresolved.
- One car, one run each: the ranges are bounds, not fits.

Holdout: `strip_dr(keep=())` removes all three; `keep=("*",)` keeps them.
