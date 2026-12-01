# Output control: PID between the policy and the actuators

The policy emits a normalized `(steer, throttle)` command. This page documents
the opt-in controller that can sit in the seam between that command and the
actuators, correct it from the measured state, and leave the policy's own
action (its features, its action-rate penalty) alone.

It is **off by default**. A spec with no `control` block builds no controller
and takes the pre-existing path bit-for-bit; the inactive block is also absent
from the content hash, so existing run directories keep their ids.

## Switching it on

```python
from deepracer_genesis.experiment import OutputControl

Experiment = (FeatureEnvironment(...) >> VectorPolicy()
              >> DomainRandomizationActions(throttle_scale=0.45,
                                            throttle_deadband=0.35)
              >> OutputControl(steer={}, speed={})     # {} = this loop, defaults
              >> PPO())
```

Either loop can be omitted (or passed `None`) to run without it. The builder
emits the slice as the top-level `control` key the env reads:

```python
{"steer": {...}, "speed": {...}}     # per-loop dicts, keys below
```

## Where it sits

`env.step` applies, in order: the policy's clipped action → **the controller** →
the action-DR chain (noise, steering asymmetry, legacy delay, actuation
timing) → `mdp.map_command` → `Car.drive`. The controller therefore reads the
*previous* control step's measured state (causally available) and corrects a
command that the hardware's imperfections are applied to afterwards. It never
sees, and cannot compensate, the timing DR downstream of it.

## Steering loop

`e = -lateral` in metres (positive lateral = left of centre, positive steer =
left), derivative from the measured `v_lateral` rather than a differenced
offset:

```
u_rad = ff_gain * a_steer * max_steer + kp*e + ki*∫e + kd*ė
```

| key | default | unit | meaning |
|---|---|---|---|
| `kp` | 0.8 | rad / m | 0.1 m off centre asks for 4.6° |
| `ki` | 0.6 | rad / (m·s) | removes a steady pull (steering bias) |
| `kd` | 0.2 | rad / (m/s) | damping from the measured lateral velocity |
| `i_clamp` | 0.35 | rad | integral clamp ≈ 20°, two-thirds of the 30° cap |
| `ff_gain` | 1.0 | – | weight on the policy's own steering (feedforward) |

Anti-windup: the accumulator is clamped to `i_clamp` **and** frozen while the
output sits on the action cap and the error still pushes into it.

## Speed loop

Tracks the speed the policy *commanded* — its throttle mapped through the
action caps, curve included — with `kp*e + ki*∫e` in m/s, then rate-limits and
deadband-compensates before inverting the map back to an action. Inverting
means the env's own `map_command` reproduces the commanded speed exactly.

| key | default | unit | meaning |
|---|---|---|---|
| `kp` | 0.6 | – | speed error gain |
| `ki` | 0.4 | 1/s | integral gain |
| `kd` | 0.0 | s | derivative (off: a measured speed is noisy) |
| `i_clamp` | 1.0 | m/s | integral clamp |
| `rate_mps2` | 4.0 | m/s² | how fast the commanded speed may move |
| `deadband` | None | throttle fraction | None inherits the action-DR `throttle_deadband` |
| `deadband_margin` | 0.01 | throttle fraction | lift past the threshold by this much |
| `engage_frac` | 0.5 | – | of the deadband speed: when a stopped car starts driving |
| `release_frac` | 0.3 | – | of the deadband speed: when a driving car stops |

The loop saturates at the fastest speed the action map can reach, which with
the stock curve's `scale` is *not* `max_speed` (scale 0.45 → ~1.86 m/s on the
default caps). The deadband compensation is a hysteresis: below the friction
threshold the actuator either stops or drives at ≥ the threshold, never slower,
which is the one thing a throttle command cannot express on its own.

## What it records

With a controller active, the telemetry parquet carries an extra block beside
the v3 columns (absent otherwise, so controller-free files keep the v3 set):
`cmd_steer`/`cmd_throttle` (what the policy chose) against the existing
`steer`/`throttle` (what was applied), plus `pid_i_steer`, `pid_i_speed`,
`pid_u_steer`, `pid_u_speed`, `pid_sat_steer`, `pid_sat_speed`, `pid_deadband`
and the cumulative `pid_db_events` counter.

## Measured behaviour

The A/B that motivated the defaults (four arms, feature front, calibrated
actuation DR) is written up in `pid-overnight.md` in the maintainer's scratch
directory; the short version is that the steering loop costs completion and
lap time in simulation, where the policy already observes lateral error and
heading error directly, while cutting halts — so it is a deployment tool, not
a training-time win.
