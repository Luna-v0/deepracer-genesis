# Domain randomization

Domain randomization (DR) perturbs the simulator so a policy trained in Genesis
transfers to the real DeepRacer. This repo keeps **all DR *definitions* in one
folder** — `deepracer_genesis/randomization/` — even though each knob is *applied*
at a different layer.

> Mental model in one sentence: `randomization/` is the single home for *what can
> be randomized* (the `CATALOG`) and *how each knob samples* (a `Space`), while
> *where* it acts stays at its native layer — physics before stepping, visual in
> the renderer, actuation/image env-side in the sim step.

---

## The catalog — one table of every knob

`randomization/catalog.py` is documentation-as-data: importing it has no runtime
effect. Each `Knob` (`catalog.py:43`) records its name, a suggested `Space`, the
**layer** it acts at, the `cfg` key its value lands in, the **signal(s)** it
perturbs (the Part K vocabulary — see [Feature vectors](features.md)), and its
**compatibility** (`modalities` / `renderers` — see the
[compatibility matrix](#compatibility-matrix) below):

```python
Knob("friction", FloatRange(0.6, 1.4), "physics", "rand.friction_range",
     ("v_forward", "lateral"), "per-link friction ratio")
```

| Layer | Applied where | Schedule | Example knobs |
|-------|---------------|----------|---------------|
| `physics` | env `__init__`, before any stepping (`randomization/physics.py`) | once per run, per env | friction, mass_shift, com_shift, steer_kp_scale, wheel_kv_scale, armature |
| `geometry` | the rulebook width at reset (`base_env.reset_idx`); feature mode only | per episode | track_width_scale |
| `visual` | in the renderer (`randomization/visual.py`) | world_color per episode; mount jitter/height and FOV range once per run; env_map baked at build | world_color (YIQ remap), camera_pitch_jitter, camera_pos_jitter, camera_mount_height, camera_fov_range, pixel_noise, env_map_tint, env_map_multiplier |
| `actuation` | env-side in the sim step (`base_env._apply_action_dr`) | per step | steer_noise, speed_noise, delay_steps |
| `actuation` (timing) | a per-env command queue drained inside the substep loop (`randomization/actuation_timing.py`, ADR 0005) | latency_ms per episode; jitter and drops per decision | latency_ms, latency_jitter_ms, decision_drop |
| `actuation` (steering asymmetry) | env-side, after the other action DR (`base_env.reset_idx` draw, `_apply_action_dr` apply; `randomization/steer_asym.py`) | ratio/trim drawn per episode; applied per step | steer_asym_ratio, steer_asym_trim, steer_asym_symmetric_frac |
| `actuation` (throttle curve) | the action->speed map (`envs/mdp.map_command`) | fixed constant for the whole run | throttle_scale, throttle_deadband |
| `image` | env-side on the camera obs (`vision_env._observe_camera` → `apply_image_aug` in `randomization/image_aug.py`) | per step, per sub-env | brightness, contrast, saturation, hue, blur, cutout, noise, gamma, white_balance, vignette, distortion, crop, shot_noise |
| `image` (temporal) | env-side, stateful (`FrameLatency` in `randomization/latency.py`) | advanced once per step | latency_steps, frame_drop |
| `image` (camera stall) | env-side, stateful, after `FrameLatency` (`CameraStall` in `randomization/latency.py`) | multi-second events, advanced once per step | camera_stall_p, camera_stall_dur |

`CATALOG` (`catalog.py:69`) is the full list; `by_layer(layer)` filters it and
`BY_NAME` indexes it. DR, HPO, and the build-time learnability check all read this
one table. Each knob also carries a thesis `group` —`observation` (what the
policy sees: visual + image layers), `dynamics` (how the car responds: physics
+ actuation) or `task` (what it is asked to do: geometry) — as data only;
`by_group("dynamics")` lists the knobs of one ablation.

## Search-space types (shared with HPO)

Ranges are declared once as `Space` objects in `randomization/spaces.py` and reused
by both DR (sampled batched on GPU, at each layer's schedule — see the table above)
and [HPO](../guides/hpo.md) (searched as a scalar per trial):

- `FloatRange(lo, hi, log=False)` — continuous; `suggest()` for HPO, `sample(n, device)` for DR.
- `IntRange(lo, hi)` — integer, both paths.
- `SymRange(m)` — samples `[-m, m]`; DR-native (`suggest()` raises — no scalar to freeze).
- `Choice(values)` — HPO-only categorical; `sample()` raises (no batched-GPU categorical DR).

See the plan's Part H (`REFACTOR_PLAN.md`) for why one *type* is shared but the
declaration *sites* stay separate.

## What each layer perturbs

- **Physics** (`randomize_physics` + `randomize_armature`, applied **once per
  run** from the env's `__init__` — *not* per episode): per-link friction, base
  mass, COM offset, steering `kp`/`kv` scale, wheel `kv` scale, and `armature`
  (reflected rotor inertia added to the joint mass matrix). Once per run because
  per-reset genesis setters sporadically crash even on genesis 1.2.3
  (`randomization/physics.py:3-15`, `base_env.py:326-337`) — so each env keeps
  its own randomized body for the run and only spawn/state randomizes per
  episode.
- **Geometry** (`track_width_scale`, applied in the rulebook at reset, feature
  mode only): a per-episode scale on the rulebook half-width — torch-only, no
  crash-prone genesis setter. Under camera the *visible* width must vary
  instead: bake width-variant tracks with
  `tools.track_builder.width_variants()` (see [Tracks](tracks.md)).
- **Visual** (in the [renderer](renderers.md)): a per-episode **world-color YIQ
  remap** (hue/saturation/value shift in chroma space), camera-mount
  pitch/position/**height** jitter (Madrona + rasterizer, **once per run**
  alongside the physics DR), the per-env **vertical FOV range** (`camera_jitter=
  {"fov_deg": (lo, hi)}`, once per run, all renderers), additive pixel noise,
  and the per-env Nyx sky env-map tint/multiplier (baked at build → per-env-fixed
  for the run). Every renderer takes one FOV per camera, so the FOV range is a
  centre crop-zoom of the frame rendered at `EnvSpec.fov`: for a pinhole
  camera that is exactly the narrower view, at the cropped window's lower
  resolution, and `fov_deg` may not exceed `fov`. The mount pitch jitter is
  `±` around `EnvSpec.camera_tilt_deg`, the camera's total downward tilt below
  horizontal (None keeps the cfg default, 5° down: the cfg's
  `vision.camera_pitch_deg` tilts the view *up* from the URDF's 15°-down link).
  The mount **height** (`camera_jitter={"height_m": (lo, hi)}`, or the
  `camera_mount_height_m=...` shortcut) is an additive z offset applied on the
  same mount transform, along the camera_link's own axis — which the URDF
  tilts ~15° from vertical, so a *pure*-vertical delta needs a small (~3.5% at
  this tilt) compensation the knob does not apply for you; see
  [Calibrating to the physical car](#calibrating-to-the-physical-car) below.
- **Actuation** (`base_env._apply_action_dr`, env-side in the sim step): k-step
  command latency then per-channel Gaussian noise on `[steer, speed]`, then
  (if set) the steering-asymmetry gain/trim below. The noise and the asymmetry
  act on the **actuated** command only (`env.applied_actions`, what the car is
  driven with); `env.actions` keeps the command the policy chose, which the
  `last_action` feature and the `action_rate` / `steering` penalties read, as
  on the car. The legacy `delay_steps` still feeds `env.actions` the delayed
  command (see below).
- **Actuation timing** (ADR 0005; `randomization/actuation_timing.py`): the
  command the policy issues joins a per-env queue and lands at the physics
  substep where `max(previous landing, issue + latency)` elapses, so commands
  never reorder and the latency is exact to the 10 ms physics step.
  `latency_ms` is a `(lo, hi)` range drawn once per episode (placeholder
  30–90 ms until the Evo is measured), `latency_jitter_ms` adds a uniform `±`
  draw per decision, and `decision_drop` drops a decision with probability
  `p`, so the previous command holds one more period. The env keeps the
  *issued* command in `env.actions` (the features and the `steering` /
  `action_rate` penalties read it, as on the car); the queue carries the
  actuated one (after the noise and the steering asymmetry), and the delayed
  actuated command is `env.applied_actions` (physics and telemetry). The draws come from the
  env's own generator (`cfg["sim"]["seed"]`, set from `spec.seed`), so turning
  the knobs on leaves every spawn and image-aug draw unchanged; nothing is
  drawn while they are off. They cannot be combined with the legacy
  `delay_steps` (which feeds the features the delayed command) or with a
  discrete policy — `validate()` refuses both.
- **Steering asymmetry** (`randomization/steer_asym.py`; sim2real calibration
  for a car that pulls to one side): per episode, draw a log-uniform
  left/right gain ratio `r = g_L / g_R` (`steer_asym_ratio_range`, so
  `g_L = sqrt(r)`, `g_R = 1/sqrt(r)`) and a trim `b ~ U(-trim, trim)`
  (`steer_asym_trim`); a `steer_asym_symmetric_frac` share of episodes stay
  symmetric (`r=1, b=0`) instead. Applied to the commanded steering AFTER the
  other action DR, on the actuated command only (the policy sees and is charged
  for the steering it chose): `s' = clip(s * (g_L if s > 0 else g_R) + b, -1, 1)`. All
  three default to off (today's symmetric steering, bit-identical); combining
  them with a discrete policy refuses to build, same as the other action DR.
- **Stock throttle curve** (`envs/mdp.map_command`; sim2real calibration for
  the car's navigation-node throttle law): replaces the direct linear
  `action -> speed` map with `throttle = scale * f(x)`,
  `f(x) = -1.2x² + 2.2x`, `x = (speed_action + 1) / 2` (`throttle_scale`), and
  a static-friction **deadband** (`throttle_deadband`) that forces a full
  stop — not the `min_speed` floor — when the throttle fraction is below
  threshold. `throttle_scale=None` (the default) keeps today's behaviour;
  `throttle_deadband` needs `throttle_scale` set. Unlike the other actuation
  knobs this is a **fixed constant for the whole run**, not resampled per
  episode or step — it models one physical car's ESC trim, not noise.
- **Image** (env-side on the camera obs, `vision_env._observe_camera`):
  `apply_image_aug` (`randomization/image_aug.py`) resamples the 13 stateless
  per-frame effects — brightness/contrast/saturation/hue/blur/cutout/noise plus
  the Part P.2 sensor block (gamma, white_balance, vignette, distortion, crop,
  shot_noise) — per step per sub-env; the stateful temporal knobs
  (latency_steps, frame_drop) live in `FrameLatency`
  (`randomization/latency.py`), advanced once per control step, before the
  feature vector is built: the policy, and any feature set reading the frame
  stack, sees a frame exactly `latency_steps` steps old.
- **Camera stall events** (`CameraStall` in `randomization/latency.py`,
  applied AFTER `FrameLatency`): with probability `camera_stall_p` per second,
  an idle env starts a multi-second stall of duration
  `d ~ U(*camera_stall_dur)`; the observation FREEZES at the exact frame at
  onset — repeated every step, so the frame stack fully fills with it once the
  stall outlasts the stack depth — while the caller keeps stepping and
  deciding on the stale frame. This models the measured car behaviour of the
  **inference-node path** specifically: the node keeps deciding on stale
  frames through a stall. The car's `e2e_drive` fallback script instead holds
  the last command then **zeroes** it after 0.5 s (a watchdog on the drive
  side, not an observation effect) — that difference is NOT modelled here.

## Compatibility matrix

Every knob declares the env **modalities** it has any effect in and, for camera
envs, the **renderers** that actually apply it (`Knob.modalities` /
`Knob.renderers` in `randomization/catalog.py`). `ExperimentSpec.validate()`
enforces the matrix (`_validate_knob_compat`): an activated knob either acts or
**refuses to build** — never a silent no-op.

| Knob(s) | Modalities | Renderers |
|---------|------------|-----------|
| friction, mass_shift, com_shift, steer_kp_scale, wheel_kv_scale, armature | feature + camera | all |
| steer_noise, speed_noise, delay_steps, latency_ms, latency_jitter_ms, decision_drop | feature + camera | all |
| steer_asym_ratio, steer_asym_trim, steer_asym_symmetric_frac, throttle_scale, throttle_deadband | feature + camera | all |
| track_width_scale | feature only | — (feature envs render nothing) |
| world_color, pixel_noise, camera_fov_range, all 17 image knobs (incl. camera_stall_p, camera_stall_dur) | camera only | all |
| camera_pitch_jitter, camera_pos_jitter, camera_mount_height | camera only | madrona, rasterizer |
| env_map_tint, env_map_multiplier | camera only | nyx |

The renderer column is checked against `EnvSpec.effective_renderer` — the single
source of truth for which renderer will actually run: feature envs render
nothing; camera envs on the CPU backend always fall to the per-env rasterizer;
otherwise `render` picks Nyx or Madrona. What refuses to build:

- **`track_width` under a camera env** — the rendered mesh is baked, so scaling
  only the rulebook would desync what the camera sees from what the rules
  enforce. Use `tools.track_builder.width_variants()` to bake real
  width-variant tracks instead ([Tracks](tracks.md)).
- **Camera-mount jitter/height under Nyx** — Nyx has one shared sensor offset,
  no per-env mounts (Madrona batches the attach offset; the rasterizer holds
  one camera per env).
- **`env_map` under Madrona / rasterizer** — per-env sky maps exist only as Nyx
  `EnvironmentMapAsset`s baked at build; Madrona replicates its lights
  identically into every world.
- **Unknown `image_aug` / `physics` keys** — a typo would be silently ignored
  at runtime, so it is a build error (`SpecError`).

Neutral physics values (`NEUTRAL_PHYSICS` in `experiment/spec.py`) do not count
as activations — the physics stage always emits every key, so e.g. its default
`track_width=(1.0, 1.0)` still builds under a camera env.

## What is NOT randomized

- **Lighting** is fixed at build time (the Nyx sky env-map tint/multiplier above
  is per-env randomized, but also baked at build — fixed for the run).
- The **offline texture bake** in `randomization/appearance.py` (sha1-cached track/
  field variants) is a rasterizer tool and is **not wired into camera training**;
  train-time appearance DR is the world-color remap above.

## Authoring DR in an experiment

DR is added with `>>` stages (see [Experiments](experiments.md)):

```python
CameraEnvironment(render="madrona", num_envs=128)
    >> DomainRandomizationTrackAppearance(strength=0.6)      # world-color
    >> DomainRandomizationCamera(brightness=(0.7, 1.3), hue=0.05, blur=0.3,
                                 camera_jitter=True)          # image + mount
    >> DomainRandomizationPhysics()                           # friction/mass/...
    >> AsymmetricCameraPolicy(actor_keys=("camera",), critic_keys=("camera", "state"))
    >> DomainRandomizationActions(steer_noise=0.02, speed_noise=0.05, delay_steps=1)
```

Each stage accepts either a raw range/scalar or a `Space` (a suggested default
range lives in the catalog).

A car-faithful timing setup (ADR 0005) fixes the decision period and frame
spacing on the env stage and randomizes the actuator latency around it; the
PPO horizon is then given in seconds so it does not move with the rate:

```python
CameraEnvironment(render="madrona", num_envs=128, frame_stack=4,
                  control_dt_s=0.07,        # the Evo's ~15 fps decision period
                  frame_interval_s=0.07)    # one stacked frame per decision
    >> AsymmetricCameraPolicy()
    >> DomainRandomizationActions(latency_ms=(30, 90), latency_jitter_ms=10,
                                  decision_drop=0.05)
    >> PPO(horizon_s=2.0)                   # gamma = exp(-0.07 / 2.0) = 0.9656
```

## Calibrating to the physical car

The 2026-10-16/17 car sessions (`~/Deepracer/stats/sim-vs-real-discrepancies.md` §7
and `car-session-2026-10-16.md` on lcc) measured five sim2real gaps this
repo's knobs now cover. [Car calibration](../reference/calibration.md) gives,
for every value, what was measured, when, how and the source, and which values
are choices or placeholders. All five default off/unchanged; none moves an
existing spec's identity or behaviour unless explicitly set.

| What was measured | Value | Source | Knob(s) |
|---|---|---|---|
| Steering pull | the car pulls ~1.5x to one side; trim unmeasured | user, 2026-10-17; colab1 drives well one way only | `steer_asym_ratio_range` covering `r=1.5` and `r=1/1.5` (e.g. `(1/1.7, 1.7)`), `steer_asym_trim` (unmeasured — start from the wrapper's `±0.12` and tighten once `car-straight` runs give a number) |
| Camera height | sim ~16 cm, car 13.5 cm | car-session-2026-10-16: lens height, hand-measured | `camera_mount_height_m=-0.025` (the ~2.5 cm delta; see the vertical-tilt caveat above) |
| Throttle law | stock node: `throttle = scale * (-1.2x² + 2.2x)`; static friction stalls at ~0.35 on the mat, drives at 0.45 | NIGHT-MODELS.md "Throttle"; car-session-2026-10-16 | `throttle_scale=0.45`, `throttle_deadband=0.35` |
| Frame timing | idle 50 ms (20.2 Hz); driving median 92–124 ms (8–11 Hz), max 284–360 ms; jitter | measured, car-session-2026-10-16 | `latency_ms`/`latency_jitter_ms`/`decision_drop` (already existed, `cb7b0c9`) — a `latency_ms=(30, 90)`-style range with `latency_jitter_ms` centred higher (~90–120 ms) tracks the driving-load regime better than the idle one |
| Camera stalls | stalls of >= 1 s, 3–13 s into driving, in 4 of 5 recent runs; node path keeps deciding on stale frames, `e2e_drive` holds then zeroes after 0.5 s | measured, car-session-2026-10-16 | `camera_stall_p`/`camera_stall_dur` (models the node path only — see the caveat above) |

Two things this round does **not** calibrate, left for a later pass: the
barrel-distortion **bias** (the sim's `distortion` knob is symmetric-only;
the car needs a `k0 ≈ 0.25` bias — see `train_night.bias_distortion` in the
downstream studies repo for the in-process monkeypatch used so far, not
wired into this library), and the steering lock/bias themselves (open:
`car-radius`/`car-straight` runs).

## Common random numbers: replaying the same episodes across arms

Every per-episode draw above (spawn pose and direction, track-width scale,
steering-asymmetry gains, actuation latency) normally comes from the shared
global RNG. That makes an A/B "paired by seed" pair a *label*: the two arms
diverge on the first policy draw and evaluate different episodes.

`spec.crn = True` (or `run(..., crn=True)`) splits the streams instead:

* `deepracer_genesis.crn` materializes, for a given seed, a **scenario bank** —
  one entry per episode index holding `(track, waypoint, world pose, direction,
  DR vector)`, drawn from `SeedSequence([version, seed, episode])`;
* the env consumes its next entry on every reset (`env.attach_scenarios`), so
  the n-th episode of an env is the same episode in every arm;
* the bank is persisted beside the run as `scenarios_<seed>.json` and its
  SHA-256 is recorded in `eval_record.json`'s `scenario_bank` block, so a past
  comparison can be replayed and audited;
* the policy keeps its own stream (rsl-rl: the global torch RNG; the categorical
  trainer: `seeding.policy_generator`).

Off by default, which leaves every existing run bit-identical.

`scripts/crn_proof.py` measures the payoff on a real checkpoint: identical
replay under one bank is bit-for-bit reproducible; 264 matched episodes of two
controller arms replayed the identical bank entry 100% of the time; and for a
comparable arm (`pid-soft`) the variance of the paired difference fell to
**0.33×** the unpaired `Var(A)+Var(B)` (correlation 0.75), with the halt-episode
overlap (Jaccard) doubling from 0.24 to 0.50. The limit is worth knowing: for
the `none` vs `pid-both` contrast the arms fail on *different* scenarios
(only one arm ever halts at 3 of 5 seeds, both arms on the same episodes at
one, neither at one), so pairing removes nothing
(variance ratio 0.94) — common random numbers remove scenario variance, not an
arm × scenario interaction.
