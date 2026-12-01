# Action space: continuous vs discrete

Two ways to command the car, one seam underneath:

| | continuous | discrete |
|---|---|---|
| policy output | `[steer, throttle] ∈ [-1, 1]²` | an index `k ∈ {0..K-1}` |
| trainer | rsl-rl PPO (Gaussian) | `algorithms/categorical_ppo.py` (categorical) |
| env contract | `env.step((N, 2) tensor)` | `env.step((N,) index tensor)` |
| physical meaning | degrees and m/s via `mdp.map_command` | the same, via the table's normalized pairs |
| deployable on the AWS car | yes (one `action` node) | yes (argmax + table lookup) |

Both end in `mdp.map_command`, so domain randomization, the off-track
predicate, telemetry and the reward see exactly the same command either way.
The only difference is *who chooses the pair*.

## The table: AWS units, validated

A table is authored in the units a DeepRacer user reads — **steering in
degrees, speed in m/s** — and is the single source for both the sim's
normalized action space and the exported model card.

```python
from deepracer_genesis.action_table import aws_style_table, build_action_table

# the AWS-console shape: 5 steering bins over +-30 deg x 3 speeds
table = aws_style_table(steer_bins=5, speeds_mps=(1.5, 1.7, 1.85))   # K = 15
# or an explicit list, e.g. [(-30, 1.0), (0, 1.0), (30, 1.0), (-15, 0.6), (15, 0.6)]
table = build_action_table((-30, -15, 0, 15, 30), (1.0, 1.4, 1.8))
```

`ActionTable.validate` enforces what makes the table a legal DeepRacer action
space:

* at least two actions, and no duplicate `(steer, speed)` pair;
* steering inside `±max_steering_deg` (30° — the *action* cap, not the wider
  ±57° URDF hinge limit), sorted so the sign of steering never inverts;
* at least one near-zero steering entry (a car that cannot go straight is not
  drivable);
* speeds inside `[min_speed, max_speed]` (0.1–4.0 m/s by default);
* **reachability**: every speed must be askable through the throttle law the
  spec trains with, and must not land inside the static-friction deadband.

That last rule is where tables usually go wrong — see below.

Storage (`table.to_dict()`, `action_table.json` beside a run/export) is:

```json
{"steer_deg": [-30.0, 0.0, 30.0], "speed_mps": [1.0, 1.0, 1.0],
 "actions": [[-30.0, 1.0], [0.0, 1.0], [30.0, 1.0]]}
```

`ActionTable.normalized(caps, action_dr)` converts it to the `[-1, 1]` pairs
`env_cfg["action"]["action_table"]` and `PolicySpec.actions` carry. A policy
stage accepts an `ActionTable` directly and does that conversion (validating
against the env's own caps) when the pipeline is built:

```python
spec = FeatureEnvironment(tracks=("reinvent_base",)) >> VectorPolicy(actions=table) >> PPO()
```

## The deadband interaction

With the stock navigation-node throttle curve
(`DomainRandomizationActions(throttle_scale=0.45, throttle_deadband=0.35)`,
the 2026-10-17 car calibration), the action → speed map is not the linear one:

```
x = (a + 1) / 2
throttle = clip(0.45 * (-1.2x² + 2.2x), 0, 1)
speed    = 0 if throttle < 0.35 else 0.1 + throttle * 3.9
```

Two consequences a table must respect:

1. **The top speed is 1.86 m/s, not 4.0.** `f(x)` peaks at 1.008 at `x = 11/12`,
   so `throttle ≤ 0.454` and `speed ≤ 0.1 + 0.454·3.9 ≈ 1.86 m/s`. A table entry
   at 2.5 m/s is unreachable and `validate` rejects it.
2. **Speeds below ~1.47 m/s do not exist.** Reaching 1.47 m/s already needs
   `throttle = 0.35`, the deadband; anything slower commands a *true stop*. A
   table entry at 0.8 m/s would ship a "drive slowly" action that actually
   parks the car, so `validate` rejects it too.

`command_from_speed` inverts the curve exactly (`action_to_speed` is the
forward map and the two round-trip to 1e-4), which is what makes the
normalized pairs in the env mean the speeds the table says.

## Training a discrete policy

`run()` dispatches any spec whose `policy.actions` is set to
`algorithms/categorical_ppo.py`. It is a real categorical policy — `Categorical(logits)`,
categorical log-probability ratios, categorical entropy bonus — not a Gaussian
with its output discretised. The loop reuses the env's own rollout contract
(`env.step(index)`), so telemetry, DR and termination are untouched.

```python
from deepracer_genesis.experiment import FeatureEnvironment, PPO, VectorPolicy, run

spec = (FeatureEnvironment(tracks=("reinvent_base",), num_envs=16)
        >> VectorPolicy(actions=aws_style_table(5, (1.5, 1.7, 1.85))) >> PPO())
record = run(spec, total_env_steps=200_000)
```

The checkpoint is a weights-only dict (`actor_state_dict`, `num_actions`,
`hidden`, `activation`, `action_table`, `policy_kind: "categorical"`), and the
run's `eval_record.json` carries `train.action_table` and
`train.num_actions`.

## Measuring what discretising costs (no retraining)

`experiment/quantise.py` answers "how much does the car lose if I ship discrete
actions" for an already-trained continuous checkpoint: it snaps the
deterministic command to the nearest table entry (distance measured in physical
units — degrees and m/s — each normalised by its full range) and evaluates both
arms **on the same CRN scenario bank**, so the delta is the table's cost and not
a different episode draw.

```bash
env -u PYTHONPATH .venv/bin/python scripts/quantise_eval.py \
    --run-dir runs/pid_overnight/pid_overnight/none-0-7dc82464b93e \
    --steer-bins 5 --speeds 1.5 1.7 1.85 \
    --track reinvent_base --num-envs 12 --steps 1600 --episode-s 30 \
    --out runs/quantise/none-0-lap.json
```

### Measured cost on a real checkpoint

Policy: `runs/pid_overnight/pid_overnight/none-0-7dc82464b93e` (feature MLP,
6.0M env-steps, trained with the 0.45/0.35 throttle curve). Track
`reinvent_base`, 12 envs, 30 s episodes, one shared 64-entry scenario bank.

| table | K | completion | mean laps | mean progress | mean abs steer err | mean abs speed err |
|---|---|---|---|---|---|---|
| continuous (reference) | – | 1.000 | 3.203 | 56.72 m | – | – |
| `aws_style_table(5, (1.5, 1.7, 1.85))` | 15 | 1.000 (Δ 0.000) | 3.217 (Δ +0.014) | 56.97 m (Δ +0.25, +0.4%) | 2.47° | 0.058 m/s |
| `aws_style_table(3, (1.5, 1.85))` | 6 | 1.000 (Δ 0.000) | 3.210 (Δ +0.007) | 56.84 m (Δ +0.12) | 4.98° | 0.066 m/s |

So on this policy and track the 15-action table is **free**: the car still
completes every lap, at essentially the same lap time (9.37 s → 9.33 s), with
a 2.5° mean steering error. The coarse 3×2 table also costs nothing measurable —
the track is wide enough that 15° steering granularity does not bind.

**Read the delta together with the command error.** A table also caps the action
envelope, so a mismatch between the table's speed range and the policy's
operating point shows up as a large delta that is *not* a discretisation cost.
The same 5×3 table evaluated on a full-speed policy
(`runs/big_run/default/run-0-0b2ec4a0e7c9`, trained without the throttle curve,
cruising near 3.9 m/s) *raised* completion by +0.33 and cut 48 halts — because
the table's top speed (1.85 m/s) governed the car down, and the mean commanded
speed differed by 2.15 m/s. That is a speed governor, not a quantisation loss;
the honest reading needs both numbers.

## ONNX export

`deploy/onnx_discrete.py` exports a categorical checkpoint:

```bash
env -u PYTHONPATH .venv/bin/python -m deepracer_genesis.deploy.onnx_discrete \
    runs/discrete/<run>/model.pt
```

Contract (opset 11, static batch 1):

* input **`STATE`** — `(1, obs_dim)` float32 raw feature vector, normalisation
  baked into the graph (same node name the continuous feature export publishes);
* output **`action`** — `(1, K)` **logits**, not probabilities and not the
  argmax index. The node takes `argmax` and looks the index up in
  `action_table.json` (`steer_deg`, `speed_mps`), in row order.

Logits were chosen over the argmax index so the graph stays inspectable and a
consumer can apply its own tie-breaking or confidence threshold. The exporter
verifies both the logits (atol 1e-5) and the argmax against torch in
onnxruntime before writing `model_card.json`.

## Practical notes

* The categorical trainer is **feature-modality only**; camera discrete
  policies are not wired (`run()` raises a clear error).
* `num_actions` on the env is `K` whenever a table is set, so a trainer can size
  its head from the env alone.
* Turning CRN on (`spec.crn`) makes the quantisation comparison and any discrete
  re-evaluation replay the identical scenarios; off, both paths keep the legacy
  RNG draws unchanged.
