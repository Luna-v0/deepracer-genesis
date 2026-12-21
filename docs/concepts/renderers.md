# Renderers

Camera training needs pixels, and there are three ways to make them. The
same scene, same track, same camera, three renderers:

> Mental model in one sentence: `make_renderer(vision_cfg)` picks `NullRenderer`
> (no camera), `MadronaRenderer` (fast batched rasterizer), `NyxRenderer` (path
> tracer), or `RasterizerObsRenderer` (the CPU fallback) — and the same strategy
> also owns the world-color DR and the debug views.

| Madrona (default) | Nyx (path tracer) | CPU rasterizer |
|---|---|---|
| ![Madrona sample](../assets/renderers/madrona.png) | ![Nyx sample](../assets/renderers/nyx.png) | ![Rasterizer sample](../assets/renderers/rasterizer.png) |
*(Onboard camera at native 160×120, upscaled 3× nearest-neighbour. Madrona
is flat-shaded and fast; Nyx ray-traces real lighting and shadows; the CPU
rasterizer is the no-GPU fallback. Madrona's default exposure clips the ground
and the lines to white; the opt-in [looks](#madrona-looks) render it at the
materials' colours.)*

## Comparison

| | **Madrona** | **Nyx** | **CPU rasterizer** |
|---|---|---|---|
| What it is | batched GPU rasterizer (one megakernel renders all envs) | GPU path tracer (ray-traced light transport) | one CPU camera per env |
| Select with | `CameraEnvironment(render="madrona")` — the default | `CameraEnvironment(render="nyx")` | `CameraEnvironment(backend="cpu")` (wins over `render`) |
| Measured rollout throughput¹ | ~9.5k–18k env-steps/s | ~1.5k env-steps/s (**≈11× slower**) | ~90 env-steps/s *training* incl. PPO (4 envs, no GPU at all) |
| Visual fidelity | flat-shaded, no shadows | ray-traced lighting, shadows, true texture colors | flat-shaded |
| Multi-track zoo tiling | yes | yes (all K meshes load into every env — watch memory, see the build warning) | yes |
| World-color DR | yes | yes | yes |
| Fixed look (`look=`) | `"neutral"`, `"calibrated"` (opt-in, default off) | no | no |
| Camera-mount jitter DR | yes (batched attach offsets) | **no** — one shared sensor, no per-env mounts | yes (per-env cameras) |
| Per-env sky (`env_map_*` DR) | no (lights are replicated identically) | **yes** (Nyx-only `EnvironmentMapAsset`s) | no |
| Cars see other envs' cars | no (per-env worlds) | no (per-env worlds) | **yes** — ghost cars: all envs share the raster scene (verified empirically; they never collide, physics stays per-env) |
| Role | camera **training** | photorealism / sim2real studies, small-N | no-GPU camera training (works end-to-end, ~30× too slow for real runs), debugging, CI |

¹ 64–128 envs at 160×120 on an RTX 4060 Ti, constant-action rollout
(recorded by the `best_camera` notebook's bench stage). PPO training runs
several times slower than rollout on every renderer; the *ratio* between
renderers is what transfers. In practice the 11× gap is why the
`best_camera` experiments train on Madrona: at Nyx speed, one 10M-step run
consumes the GPU-hours that otherwise fund an entire HPO study.

- `vision=False` → **`NullRenderer`** — state observations only; `obs()` returns None.
- `vision=True`, `vision_renderer="batch"` → **`MadronaRenderer`** — Genesis
  `BatchRenderer`, a camera attached to the car's `camera_link`. Fast; the default
  for camera training.
- `vision=True`, `vision_renderer="nyx"` → **`NyxRenderer`** — Nyx path-tracer
  sensors, true texture colors, slower.
- `vision=True`, `vision_renderer="rasterizer"` → **`RasterizerObsRenderer`** — the
  CPU path (`backend="cpu"`), where Madrona and Nyx are unavailable. One camera
  shared across envs, plus `env_separate_rigid` so each env renders only its own
  car. A debug / small-`num_envs` path, not a throughput one.
The [DR catalog](../reference/dr-catalog.md) carries this compatibility
matrix as data, and `ExperimentSpec.validate()` enforces it — a spec that
asks Nyx for camera-mount jitter, or Madrona for `env_map` sky DR, refuses
to build instead of silently sampling nothing.

## How the strategy is wired

The env holds one `Renderer` chosen from config (`envs/renderers.py`), and
the strategy owns every vision decision:

- **`NullRenderer`** — feature-vector training; no camera at all.
- **`MadronaRenderer`** — Genesis `BatchRenderer`, a camera attached to the
  car's `camera_link`, one batched render for all envs.
- **`NyxRenderer`** — Nyx path-tracer sensors. Sets
  `merge_fixed_links = False` (the Nyx exporter rejects merged links).
- **Rasterizer** — per-env Genesis cameras on the CPU backend.

Every observation forces a fresh render. Genesis otherwise renders once per
physics step, and a respawn moves the car without stepping, so a new episode
would open on the previous episode's last frame, repeated through the frame stack.
Steps without a respawn cost nothing extra; a step with one renders twice.

The camera is DeepRacer-native `(160, 120)` RGB with a 90° **vertical** FOV
(`EnvSpec.fov`; Genesis cameras take the vertical angle), looking 5° below
horizontal by default: the URDF tilts `camera_link` 15° down and the cfg's
`vision.camera_pitch_deg` (default 10) rotates the view back *up* from it.
`EnvSpec.camera_tilt_deg` sets the total downward tilt directly, and
`DomainRandomizationCamera(camera_jitter={"pitch_deg": ..., "fov_deg": (lo,
hi)})` randomizes tilt and vertical FOV per env (the FOV as a centre crop-zoom
of the frame rendered at `fov`). To eyeball what any experiment's cars see — before
training — use [`experiment.view_zoo`](../api/experiment/visualize.md):

```python
from deepracer_genesis.experiment import view_zoo

images = view_zoo(MyExperiment)          # PIL images, render inline in Jupyter
view_zoo(MyExperiment, save="sheet.png") # track-labelled contact sheet
```

## World-color domain randomization

Both GPU renderers keep a per-env color transform (`color_mat` `(N,3,3)` +
`color_bias`) applied to each frame; `resample_appearance()` redraws it on
reset via `sample_world_color()` — a hue rotation plus saturation/value
scaling in YIQ chroma space. See
[Domain randomization](domain-randomization.md).

## Madrona looks

At its default settings Madrona shades a surface as
`(light_intensity · max(0, n·l) + 0.05) · albedo`: textures are decoded from
sRGB, lit and encoded back, and the 0.05 ambient is a constant in its shader.
`light_intensity=6.0` lights a flat surface 5.42×, so the ground and the white
lines clip to white, the orange dashes to yellow, and reinvent_base's blue-grey
road texture, (36, 48, 64), renders (88, 114, 145). The plane's `field_color`
is taken as a linear colour, and `background_color` is not drawn: whatever lies
behind the walls stays black.

`CameraEnvironment(look=...)` (cfg `vision.look`) replaces those settings with
fixed ones. It is off by default, Madrona only (the spec refuses it under Nyx
and the CPU rasterizer), and `look=None` leaves every frame byte-identical to
the plain render.

```python
CameraEnvironment(render="madrona", look="calibrated")   # or look="neutral"
```

| `look` | scene | after the render |
|---|---|---|
| `None` (default) | `light_intensity` (6.0); `field_color` as linear | nothing |
| `"neutral"` | flat-surface gain 1 (light intensity 1.0621, `light_intensity` not read); `field_color` read as sRGB | pixels Madrona left empty take `background_color` |
| `"calibrated"` | as `"neutral"` | per channel `round(0.8895 · x + (32.54, 33.02, 45.35))`, clamped; empty pixels take (146, 74, 60) |

- **`"neutral"`** renders every material at its authored colour, close to the
  CPU rasterizer's frame.
- **`"calibrated"`** adds the car camera's response: lifted blacks, compressed
  whites and a blue offset. It is a least-squares fit on per-surface median
  colours (road, dash, line, ground): the palette track `lab_twin_stadium`,
  whose palette is the printed lab mat's, rendered at gain 1, against real
  onboard frames of the lab mat, fitted on four frames and checked on two held
  out. Its sky is the fit frames' median above the walls (the lab's wooden
  wall). The response is a transform after the render because no exposure
  setting reproduces it: the road's palette value 41 shows as about 84 on the
  car, while the grass's (92, 138, 92) shows as (81, 122, 94).

The look runs on the raw uint8 frame, before the world-color DR, the image
augmentation, camera latency and stalls, which all work on top of it; the
top-down view gets it too. Its output stays uint8, so with the DR off the
observation is still exactly `uint8 / 255`. It is fixed, not randomized: every
env and episode sees the same transform. On the GPU it costs 1.1–1.5 ms per
render call at 128 envs (the renderer's existing uint8-to-float conversion of
the same frames: 0.28 ms).

Per-surface mean absolute RGB error (8-bit units) of the median colours:

| comparison | default | `"neutral"` | `"calibrated"` |
|---|---|---|---|
| vs real frames, palette track, the four fit frames (road, dash, line, ground) | 46.2 | 26.4 | 19.0 |
| vs real frames, palette track, the two held-out frames | 47.5 | 44.2 | 32.3 |
| vs Nyx, reinvent_base, same pose (road, dash, line, ground, wall, sky) | 97.9 | 25.9 | 38.1 |
| whole-frame luma histogram distance (W1) vs Nyx | 44.7 | 13.3 | 37.7 |
| whole-frame luma histogram distance (W1) vs the held-out real frames | 40.2 | 35.9 | 30.1 |

For reference, the CPU rasterizer is 14.2 from Nyx on the per-surface error.

![Madrona looks next to Nyx and real onboard frames](../assets/renderers/madrona_looks_sheet.png)

| default | `look="neutral"` | `look="calibrated"` |
|---|---|---|
| ![Madrona default](../assets/renderers/madrona_look_off.png) | ![Madrona neutral look](../assets/renderers/madrona_look_neutral.png) | ![Madrona calibrated look](../assets/renderers/madrona_look_calibrated.png) |
*(reinvent_base at the pose of the Nyx sample above, 160×120, 3× nearest.)*

What a look does not change:

- **Shading.** One directional light and a constant ambient: flat surfaces are
  uniform, walls facing away from the light are near-black (as in Nyx), and
  nothing casts a shadow.
- **Assets.** The textures and palettes are what they are: reinvent_base's road
  stays blue-grey and its dashes orange, and lab_twin_stadium's walls are low
  and white where the lab's are tall green foam. Above the walls the
  calibrated look draws one flat colour where the car sees a room.
- **The camera beyond its tone.** The real frames come from a fisheye lens with
  motion blur, auto exposure and auto white balance: their colour cast changes
  from session to session (a magenta cast on the fit frames, a neutral one on a
  held-out frame), and the dashes print and photograph paler than the palette's
  orange. One fixed transform fits their median, not their spread.

A policy trained under a look sees different pixels from one trained without:
compare runs within one look. Deployment needs nothing; the look imitates the
car's camera, so the car's frames go to the policy as they are.

## Camera-mount jitter (Madrona + rasterizer)

`randomize_mount()` perturbs each env's camera pitch and position
(`camera_pitch_jitter_deg`, `camera_pos_jitter_m`) — applied **once per
run** from the env's `__init__`, alongside the physics DR. Madrona jitters
batched attach offsets; the rasterizer rewrites each per-env camera. Nyx is
excluded: a single batched sensor with one shared offset has no per-env
mounts to jitter.

## Debug views (independent of the obs renderer)

Two human-facing views work even in a feature-only env, because they use
their own cameras:

- **Spectator** (`render_spectator()`) — one high-resolution bird's-eye image of the
  whole track with every car, from a single static camera. `env_separate_rigid`
  (see `RasterizerObsRenderer`) batches that camera too and draws one car per
  frame, so the strategy recomposes the batch into one image: the median across
  envs is the empty track, and each car is pasted back where its own frame
  departs from it. Consumers always get a single `(H, W, 3)` fleet view.
- **Top-down** (`render_topdown()`) — an optional per-env bird's-eye view for
  validation. Madrona and the CPU rasterizer both pose it per track variant
  (tile offset included) and return `(N, H, W, 3)`; Nyx shares one pose.

`NyxRenderer` sets `merge_fixed_links = False` (the Nyx exporter rejects merged
links); Madrona merges them. Every strategy also declares `env_separate_rigid`
(default `False`), which `build_scene` reads straight off the port into
`VisOptions`.