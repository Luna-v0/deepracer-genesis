# 0011 — Car randomisation bounds from real steering and drive measurements

- Status: **proposed**
- Date: 2026-12-21

## Context

Real-car measurements (`reports/2026-12-21_swarm/maneuvers.md`; P24) show the
simulator overstates both steering authority and speed:

- **Steering (carpet, throttle 0.35, one car, ±10%):** full lock is 17.8 deg
  left (0.51 m radius) and 13.7 deg right (0.67 m radius), not ±30 deg; left is
  1.2–1.4× tighter than right; response is non-linear. On the mat, zero command
  pulls 4.7 deg right (1.9–2.0 m radius; straight needs about +0.15 command).
- **Drive (mat straight runs, throttle 0.35):** steady speed is 0.75–0.80 m/s
  (±10%, about 2.14–2.29 m/s per unit throttle; carpet 0.7–1.0 m/s, plateau not
  proven). The current simulator map (`0.1 + 0.35 × 3.9 = 1.47 m/s`) is about
  1.9× too fast. Throttle 0.35 is also the breakaway limit (16 of 17 runs
  moved; 1 stalled for 6 s then started on the same command).

Policies trained at ±30 deg fail under the measured curve (0.20 clean laps vs
0.99 when trained with `steer_curve`), yet fitting one car on carpet too
tightly risks overfitting to one surface, trim, and battery state. We therefore
use the measurements as **bounds** for per-episode domain randomisation.

## Decision

Keep all new knobs off by default (`None`, hash-exempt) so existing configs,
hashes, CRN banks, and results stay bit-identical. Around
`steer_curve=measurements.real_steer_curve()` and `throttle_scale`, draw one
car per episode (uniformly per bound, replayed per `(seed, track, slot, k)` in
`crn.ScenarioBank`; stripped by `strip_dr` while keeping `steer_curve` itself):

| Knob (`action_dr.*`) | Proposed range | Measurement behind it | Replaced by today's lab? |
|---|---|---|---|
| `steer_curve_left_gain` | `(0.80, 1.20)` | 17.8 deg full left ±10% (carpet, 1 car) + ±10% surface/car margin | **Checked, kept** — full left on carpet gave about 15.0 deg, gain 0.88 (one run, exploratory), inside the range |
| `steer_curve_right_gain` | `(0.80, 1.20)` | 13.7 deg full right ±10% (carpet, 1 car) + ±10% surface/car margin | **Checked, kept** — about 12.9 deg, gain 0.91, only if the car went 48 cm ahead (unconfirmed); inside the range |
| `steer_curve_offset_deg` | `(-3.0, 6.0)` | −4.7 deg zero-steer pull on mat; spans −7.7 deg pull through 0 deg straight to +1.3 deg | **Checked, kept** — zero command pulled 5.5 deg right on carpet (offset -0.8); +0.15 command gave 1.3-1.6 deg right (offset -1.4 to -1.7); same pull on carpet and mat |
| `throttle_mps_per_unit` | `(1.7, 2.7)` (m/s)/throttle | 0.75–0.80 m/s at throttle 0.35 (≈2.2 m/s per throttle, ±10%) + margin for battery sag and unmeasured higher throttles | **Checked, kept** — 2.25 (m/s)/throttle at 0.40 (end of a 3 s run, not a proven plateau); higher-throttle linearity still open |
| `throttle_deadband_range` | `(0.28, 0.40)` | 0.35 is the observed breakaway limit (intermittent stall/start); 0.45 reliably drove on 10-16 | **Yes, lower bound 0.30 -> 0.28** — on carpet 0.29 barely moved, 0.32 and 0.35 moved a little, 0.37 was slow (battery level 10, one run each) |

**Steering model:** gains scale excursion around the base curve's zero-command
angle (`deg = base(0) + offset + (base(c) - base(0)) * (g_L if c > 0 else g_R)`,
clamped to ±57 deg), keeping the curve continuous and monotone with `offset`
decoupled from the gains.

**Drive model:** when `throttle_mps_per_unit` is set (requiring
`throttle_scale`), speed above the deadband is `throttle * mps` instead of
`min_speed + throttle * (max_speed - min_speed)`. `throttle_deadband_range`
replaces scalar `throttle_deadband` (setting both is refused).

**Exclusion with `steer_asym_*`:** combining `steer_curve` (fixed or
randomised) with `steer_asym_ratio_range` or `steer_asym_trim` raises
`SpecError`: `steer_curve` already carries the car's asymmetry and zero pull,
and `steer_asym_*` acts in clipped command space `[-1, 1]`, which would
double-count both effects without scaling full-lock angle.

## Alternatives

- **Reuse `steer_asym_*` on top of `steer_curve`.** Rejected: command-space
  clamping at ±1 cannot widen full-lock angles beyond 17.8 / 13.7 deg and
  double-counts the curve's built-in asymmetry and −4.7 deg offset.
- **Lower `env.max_speed` instead of adding `throttle_mps_per_unit`.**
  Rejected: `max_speed` is part of the AWS action contract and scales the
  onboard speed-error features; changing it alters observations and exports.
- **Randomise `throttle_scale` to vary speed.** Rejected: `throttle_scale`
  changes the ESC throttle fraction before the deadband check, coupling speed
  variation to spurious stalls.

## Consequences

- Car-bound training runs can bracket steering lock, zero pull, speed gain, and
  breakaway threshold without changing observation spaces or existing hashes.
- Holdout evaluation with `strip_dr(spec, keep=())` keeps `steer_curve` (the
  nominal measured car) and removes per-episode perturbations; `keep=("*",)`
  evaluates under the randomised distribution.
- Acceleration ramp-up (`0.4 ± 0.1 m/s²`, 0.5–0.7 s start delay) and stopping
  distance are not part of this ADR; ADR 0012 proposes the start/stop shaping.
- The camera focal length is not changed here: the two sessions disagree
  (f 600 vs about 518 px) and are being re-fitted.
