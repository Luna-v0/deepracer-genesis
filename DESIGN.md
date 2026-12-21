# Exploratory waypoint policy pilot

The goal is one spacing and count for the simulator, camera model, policy, and car.
The real camera resolves about 2 m of road at the network input size. The simulator
default supplies waypoints ahead through 4.5 m. Track points are the fixed,
irregularly spaced points in a track file. Waypoints ahead move with the car and
sample the centre line at fixed arclength distances in its driving direction.

| Arm | Count | Spacing (m) | Reach (m) |
|---|---:|---:|---:|
| A2 | 2 | 1.00 | 2.0 |
| A4 | 4 | 0.50 | 2.0 |
| A8 | 8 | 0.25 | 2.0 |
| A6 | 6 | 0.50 | 3.0 |
| A10 | 10 | 0.45 | 4.5 |

A2, A4 (the owner's proposal), and A8 compare spacing at 2 m. A4 versus A6
adds reach at fixed spacing. A10 represents the current default geometry and
changes both reach and spacing relative to A4 and A6.

## Observation and training

Every arm caps the commanded speed at 2 m/s and trains a state policy with
the same actor and critic inputs. Each uses 38 channels, comprising the
previous pilot's eight motion, local pose, and previous command channels,
ten signed body-frame x coordinates, ten signed body-frame y coordinates, and
ten validity flags. Coordinates share a 3 m scale across all arms. The local
route cursor starts at the scenario's spawn track point. It projects onto a
contiguous slice up to 0.48 m from its previous station in the direction of
car motion. A backward 0.05 m chord estimates the local tangent. Both distances
fit the common local observation. Waypoints ahead use distances spacing through
count × spacing from the cursor. Pad unused coordinate slots with zeros and
set their flags to zero after interpolating only the valid distances. Both
networks have the same shape, normalization configuration, optimizer settings,
and parameter budget. The observation tests change hidden road, including nearby
distractors and loop length, in both driving directions at each arm's reach.
A separate test verifies that interpolation only requests real slots.

Reuse the prior sight–speed pilot's band_A split (47 training tracks and 12
unseen evaluation tracks), randomized spawn and direction, 70 ms control
period, PPO, two 256-unit ReLU layers per network, and seeds 503057950,
2015481703, and 1717718458. Each run trains 256 cars for 360 rollouts of
24 steps (2,211,840 transitions), with a 30 s guard. The reward is
max(body-forward velocity, 0) × control period, with a −10 crash penalty.
Both phases use the measured steering curve. The earlier pilot also trained
with it. Its `build_spec` sets the curve before building the training sim,
and the archived run configs record the same curve for training and evaluation.
[Earlier design](experiments/sight_speed_DESIGN.md) · [Earlier pilot code](experiments/sight_speed_pilot.py)

## Evaluation and reporting

Use the final checkpoint and the first episode of each of the same 192
scenarios (12 unseen tracks × 16 cars, scenario seed 20261221). The evaluation
guard is 90 s with one full lap length required from the spawn. An off-track
or flipped step takes precedence over a same-step lap finish. Clean-lap rate
uses all 192 episodes. Actual speed is signed body-forward velocity measured
by the simulator. Average it over each car's active steps, including the final
step, then average over cars.

For evaluation only, map each track's centre line onto an even circular
arclength grid with cells no wider than 0.05 m. At each cell start, compute
signed circumcircle curvature from centre-line interpolations at the
station and at ±0.20 m. A tight bend is a contiguous run of the same
curvature sign with |curvature| strictly above 1/1.5 m⁻¹. Runs can span the
track seam. Reverse driving swaps left and right. For each control step,
traverse the cells between the simulator's two localized stations along
the shorter circular arc. Count each entry as a passage, including a
spawn inside a bend and a bend crossed entirely between control samples.
Re-entry starts another passage. Allocate the step's measured speed to
each crossed cell by its share of arclength traversed, assuming uniform
motion within the step. For stationary steps, localization jumps greater
than 1.5 × command cap × control period, and off-track exits, use the
start-of-step cell. This prevents a terminal position or respawn from
reassigning the exit. Flips and timeouts still contribute any visits made.
The left and right rates are off-track exits per attempted passage.
Actual speed on each side is averaged over the estimated time spent on
that side, including exit steps. The scorer only observes each car's
first episode. Different early exits can change which bends contribute,
and close or crossing track sections can affect simulator localization.

Report each arm at each seed with clean laps and their denominator, actual
speed, and left and right bend exits, passages, and actual speeds. Also
report an arm mean with equal weights across seeds and summed counts.
Retain per-scenario records and the scenario manifest for inspection.

## Decision registered before the full run

Use three rate measures. Maximize clean first-lap rate and minimize left
and right exits per passage. At a given seed, or on the three-seed means,
an arm qualifies when it is within **5 percentage points** of the best
arm on each rate and within **0.15 m/s** of the corresponding best arm
on that rate's actual-speed measure. Check the overall speed for clean
laps, left-bend speed for left exits, and right-bend speed for right exits.
Use all tied best arms for the speed comparisons. Among qualifying arms,
choose the shortest reach, then the smallest count at that reach. This
prefers a viable configuration within the camera's 2 m reach.

Report **3 seeds cannot tell** if the smallest qualifying arm differs
across seeds or from the mean choice, or if any of those four comparisons
has no qualifying arm. Also report it if any arm-seed has fewer than 30
passages on either side or if any seed has less than 5% clean laps even
in its best arm. These rules cover pace mismatch, trade-offs, sparse bend
exposure, and a failed lap-completion floor. They are exploratory agreement
criteria. The three training seeds do not support a statistical equivalence
claim.

A recommendation at 2 m is within the known camera reach and remains a
candidate for a camera and car test. A recommendation beyond 2 m identifies
a requirement under the state-policy test that the current camera reach
cannot supply. That outcome leaves a camera-compatible standard unresolved.

## Execution

Run the 15 GPU cells sequentially, seed first, in the table's arm order.
Use a 12-minute limit per cell. Freeze input provenance across resumes,
retain failed attempt logs, and publish each completed cell atomically.
A rerun reuses published cells and starts unfinished cells from their seed.
The runner queries the chosen GPU before starting any cell and refuses if
a reported process uses more than 1 GB of GPU memory or its use is unknown.

The CPU smoke runs all five arms for one rollout each, with four training
cars on one training track, four evaluation cars on one unseen track, and
a 2 s evaluation guard. It exercises the runner, training, checkpoint,
evaluation, and summary without applying the full-run decision rule.
