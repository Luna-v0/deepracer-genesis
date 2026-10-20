# Domain randomization catalog

Every randomizable knob in the system, in one table. This page mirrors the
single source of truth — `deepracer_genesis/randomization/catalog.py` — which
also carries the **compatibility matrix**: which env modalities a knob has
any effect in, and (for camera envs) which renderers actually apply it.
`ExperimentSpec.validate()` enforces that matrix, so an experiment that
declares a knob its modality or renderer cannot apply **refuses to build**
instead of silently sampling nothing.

Each knob also carries its thesis **group** — the sim2real gap it closes:
`observation` (what the policy sees), `dynamics` (how the car responds) or
`task` (what it is asked to do). The group is data only (`Knob.group`,
`by_group()`); nothing dispatches on it.

Suggested ranges are starting points (the catalog's `Space` defaults), not
live config values. The values set from measurements of the real car, and where
each comes from, are on [Car calibration](calibration.md). To browse programmatically:

```python
from deepracer_genesis.randomization.catalog import CATALOG, BY_NAME, by_group, by_layer

BY_NAME["blur"].space        # suggested range
by_layer("physics")          # all physics knobs
by_group("dynamics")         # every knob of the dynamics ablation
```

Which pipeline stage turns each layer on:

| Catalog layer | Pipeline stage |
|---------------|----------------|
| Physics | `DomainRandomizationPhysics(...)` |
| Image + camera-mount jitter/height + FOV range + camera stalls | `DomainRandomizationCamera(...)` (`camera_jitter={"pitch_deg", "pos_m", "fov_deg", "height_m"}`, or `camera_mount_height_m=...`; `camera_stall_p`/`camera_stall_dur`) |
| Actuation (noise, legacy `delay_steps`, the ms timing knobs, steering asymmetry, the throttle curve) | `DomainRandomizationActions(...)` |
| Visual `world_color` | `DomainRandomizationTrackAppearance(strength=...)` |
| World/scene (tracks, widths, looks, walls) | the [track zoo](../guides/track-zoo.md) track list + `random_direction` |

The decision period itself (`control_dt_s`) and the frame-stack spacing
(`frame_interval_s`) are env-stage fields, not DR knobs: they are fixed per
run (ADR 0005). The three `actuation` timing knobs randomize the latency
around that period.

## Physics (dynamics before stepping)

| Knob | Suggested range | Group | Modalities | Renderers | Note |
|------|-----------------|-------|------------|-----------|------|
| `friction` | 0.6 – 1.4 | dynamics | camera + feature | all | per-link friction ratio |
| `mass_shift` | ±0.05 | dynamics | camera + feature | all | +/- kg per link |
| `com_shift` | ±0.01 | dynamics | camera + feature | all | +/- m per link, 3 axes |
| `steer_kp_scale` | 0.8 – 1.2 | dynamics | camera + feature | all | scales steering kp and kv |
| `wheel_kv_scale` | 0.8 – 1.2 | dynamics | camera + feature | all |  |
| `armature` | 0.0 – 0.01 | dynamics | camera + feature | all |  |

## Geometry (track shape)

| Knob | Suggested range | Group | Modalities | Renderers | Note |
|------|-----------------|-------|------------|-----------|------|
| `track_width_scale` | 0.9 – 1.15 | task | feature | all | per-episode scale on rulebook half-width; feature mode only (the mesh is fixed at build, so a camera env would see a road that contradicts the rules). Visible width under camera = width-variant tracks: tools.track_builder.width_variants() |

## Visual (world & camera mount)

| Knob | Suggested range | Group | Modalities | Renderers | Note |
|------|-----------------|-------|------------|-----------|------|
| `world_color` | 0.0 – 0.6 | observation | camera | all | per-episode YIQ remap strength |
| `camera_pitch_jitter` | ±2.0 | observation | camera | madrona + rasterizer | +/- deg mount pitch (per env, once per run) |
| `camera_pos_jitter` | ±0.01 | observation | camera | madrona + rasterizer | +/- m mount position (per env, once per run) |
| `camera_fov_range` | 50.0 – 90.0 | observation | camera | all | per-env vertical FOV range in deg (once per run), a centre crop-zoom of the frame rendered at EnvSpec.fov, so hi must not exceed fov |
| `camera_mount_height` | ±0.05 | observation | camera | madrona + rasterizer | additive z offset on the camera mount (per env, once per run), applied along the camera_link's own axis (tilted ~15 deg from vertical by the URDF mount angle); (0, 0) = off, the sim's unchanged default (~16 cm); measured car value 13.5 cm (car-session-2026-10-16, hand-measured) |
| `pixel_noise` | 0.0 – 0.05 | observation | camera | all | gaussian pixel noise scale |
| `env_map_tint` | 0.35 – 0.75 | observation | camera | nyx | per-env HDRI sky tint (Nyx; baked at build -> per-env-fixed) |
| `env_map_multiplier` | 0.5 – 2.0 | observation | camera | nyx | per-env sky exposure multiplier (Nyx; per-run) |

## Actuation (action-side)

| Knob | Suggested range | Group | Modalities | Renderers | Note |
|------|-----------------|-------|------------|-----------|------|
| `steer_noise` | 0.0 – 0.05 | dynamics | camera + feature | all | gaussian steering-command noise scale |
| `speed_noise` | 0.0 – 0.05 | dynamics | camera + feature | all | gaussian speed-command noise scale |
| `delay_steps` | 0 – 3 | dynamics | camera + feature | all | command latency in steps (legacy: features read the delayed command; prefer latency_ms) |
| `latency_ms` | 30.0 – 90.0 | dynamics | camera + feature | all | per-episode command latency range in ms, resolved to whole physics substeps (10 ms); placeholder until the Evo is measured |
| `latency_jitter_ms` | ±10.0 | dynamics | camera + feature | all | +/- ms uniform per-decision jitter on the episode's latency |
| `decision_drop` | 0.0 – 0.1 | dynamics | camera + feature | all | per-decision probability the command is dropped (the previous one holds one more period) |
| `steer_asym_ratio` | 0.588 – 1.7 (log) | dynamics | camera + feature | all | per-episode left/right steering-gain ratio r=g_L/g_R, log-uniform (a measured ~1.5x car pull needs lo<=1/1.5 and hi>=1.5); None = off (today's symmetric steering, unchanged) |
| `steer_asym_trim` | ±0.12 | dynamics | camera + feature | all | per-episode steering trim b ~ U(-trim, trim), added after the gain; 0 = off |
| `steer_asym_symmetric_frac` | 0.0 – 1.0 | dynamics | camera + feature | all | probability an episode draws symmetric gains (r=1, b=0) instead of the asymmetric draw; 0 = every episode (with the knob on) is asymmetric |
| `throttle_scale` | 0.3 – 1.0 | dynamics | camera + feature | all | stock navigation-node throttle law throttle = scale * f(x), f(x) = -1.2x^2 + 2.2x, x = (speed_action+1)/2, replacing the direct linear action->speed map; None = off (today's behaviour) |
| `throttle_deadband` | 0.0 – 0.5 | dynamics | camera + feature | all | static-friction threshold on the throttle fraction below which the car does not move (speed forced to 0); needs throttle_scale set; 0 = off |

## Image (post-render pixel pipeline)

| Knob | Suggested range | Group | Modalities | Renderers | Note |
|------|-----------------|-------|------------|-----------|------|
| `brightness` | 0.7 – 1.3 | observation | camera | all |  |
| `contrast` | 0.7 – 1.3 | observation | camera | all |  |
| `saturation` | 0.7 – 1.3 | observation | camera | all |  |
| `hue` | 0.0 – 0.1 | observation | camera | all | IQ-plane rotation fraction |
| `blur` | 0.0 – 0.5 | observation | camera | all | max gaussian sigma (one sigma per batch draw; a per-env coin picks which envs get the blurred frame) |
| `cutout` | 0.0 – 0.5 | observation | camera | all | per-env probability of one random occlusion patch |
| `noise` | 0.0 – 0.05 | observation | camera | all | additive gaussian pixel sigma (intensity-independent; see shot_noise for the intensity-dependent one) |
| `gamma` | 0.7 – 1.5 | observation | camera | all | exposure/tone curve (render has no auto-exposure) |
| `white_balance` | ±0.1 | observation | camera | all | per-channel gain magnitude; colour cast + R<->G insurance |
| `vignette` | 0.0 – 0.4 | observation | camera | all | max radial corner darkening |
| `distortion` | ±0.15 | observation | camera | all | wide-angle barrel/pincushion coefficient |
| `crop` | 0.0 – 0.2 | observation | camera | all | max crop fraction, resized back (FOV / principal-point jitter) |
| `shot_noise` | 0.0 – 0.05 | observation | camera | all | brightness-dependent (sqrt-intensity) sensor noise |
| `latency_steps` | 0 – 2 | observation | camera | all | camera pipeline delay in control steps (likely the largest untreated sim2real gap for a 4 m/s car) |
| `frame_drop` | 0.0 – 0.1 | observation | camera | all | per-step probability of repeating the previous frame |
| `camera_stall_p` | 0.0 – 0.3 | observation | camera | all | probability per second that the camera stream stalls (as measured on the car under CPU load); 0 = off. Models the inference-NODE path: the observation freezes (repeats the last frame stack) but decisions keep being made on the stale frames — unlike the car's e2e_drive fallback, which holds then zeroes the command after 0.5 s (not modelled here) |
| `camera_stall_dur` | 1.0 – 1.5 | observation | camera | all | (lo, hi) stall duration range in seconds, drawn per stall event; needs camera_stall_p > 0 |

---

*This page is generated from the catalog — to refresh it after editing
`randomization/catalog.py`, rerun the table script in the docs commit that
added this page (the tables above are its verbatim output).*
