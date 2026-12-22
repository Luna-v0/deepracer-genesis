# Why the cars fail corners

## Short answer

**The simulated car cannot turn as tightly as the real car.** At the same steering angle its circle is about twice as wide.
`Car.drive` (`deepracer_genesis/envs/entities.py:118`) sends one speed to all four wheels. In a bend the inner and outer wheels must roll at different speeds, so the tyres scrub and push the car straight.

I gave each wheel its own rolling speed (a patch in an experiment file, no library change) and retrained with the same settings, budget, tracks and DR.
Clean held-out first laps went from about 50 % to **96-97 %** (3 runs), with **no stalls**.

All S2, S2b, S2d and S2e results so far were made with the wide-turning car. **I suggest pausing the S2e queue** (I did not touch it).

![Turning and clean laps](corner_radius.png)

| Full lock, 1.0 m/s | Real car (carpet, ±10 %) | Sim today | Sim with rolling wheel speeds |
|---|---:|---:|---:|
| Left, 17.8° | 0.51 m | 1.06 m | 0.52 m |
| Right, 13.7° | 0.67 m | 1.38 m | 0.70 m |

The real angles were computed from the measured radius, so the radius is the value the sim must match.
Lowering the wheel torque limit from 8 to 3 Nm changed almost nothing (1.10 → 1.05 m left).
The 0.57-0.60 m in the brief does not hold for this steering curve; it looks like the radius at the old 30° lock (likely, not checked).

## 1. Can the car finish each track?

"Need" is the widest turning radius that still finishes a lap in both directions, from a geometric search using the env's own off-track rule (0.1 m steps, one start per direction).
The other columns are % of the 16 evaluation cars per track, at 1.0 m/s.
"Shown" means the planned driver or one of six saved policies (3 F-full, 3 F-cam-speed) really finished in the simulator. "Drove" is the planned driver alone.

| Track | Need (m) | Today, DR off: shown | Today, DR on: shown | Today, DR on: F-full | Patched, DR off: drove | Patched, DR on: drove | Patched, DR on: F-full retrained |
|---|---:|---:|---:|---:|---:|---:|---:|
| FS_June2020 | 1.0 | 0 | 0 | 0 | 100 | 94 | 88 |
| hamption_open | 0.9 | 0 | 12 | 2 | 50 | 44 | 81 |
| 2022_august_open | 1.3 | 100 | 50 | 29 | 94 | 100 | 100 |
| Canada_Training | 1.1 | 75 | 75 | 44 | 100 | 100 | 100 |
| New_York_Track | 1.2 | 94 | 69 | 27 | 100 | 100 | 100 |
| 2022_july_open | 1.2 | 100 | 69 | 52 | 75 | 69 | 97 |
| caecer_loop | 1.2 | 100 | 75 | 60 | 100 | 100 | 100 |
| 2022_may_pro | 1.2 | 100 | 75 | 67 | 100 | 100 | 100 |
| arctic_open | 1.2 | 94 | 81 | 75 | 100 | 100 | 100 |
| Aragon | 1.3 | 100 | 81 | 75 | 94 | 94 | 100 |
| Singapore | 1.4 | 100 | 88 | 79 | 100 | 94 | 100 |
| 2022_may_open | 1.4 | 100 | 88 | 85 | 100 | 100 | 100 |
| **All** | | **80** | **64** | **50** | **93** | **91** | **97** |

- **FS_June2020 is not broken.** Its route, start and off-track rule work: the patched car finishes it. It needs a 1.0 m radius both ways; today's nominal car has 1.06 m left and 1.38 m right.
- It is not strictly impossible today. Using the tighter turning measured at 0.6 m/s, the search finds a lap for 31 % of the cars with DR on. Nobody drove one with DR on. With only the offset off, a few policy laps succeeded (6 % of cars).
- "Shown" is a lower limit. The search at 1.0 m/s gives 57 % with DR on; the slower, more optimistic search gives 72 %. The slow search is not a strict limit either: 4 of the 192 cars finished where it found no lap. Today's real ceiling is therefore roughly 64-75 %, and the policies reach 50 %.
- The planned driver is a simple path follower, not an optimal one. Where a policy beats it, its number is not the ceiling.

## 2. Training tracks or only held-out tracks?

**They fail equally on both, so this is not weak generalisation.** Mean action, DR on, 47 training tracks × 8 cars against 12 held-out tracks × 16 cars:

| Arm | Training tracks | Held-out tracks |
|---|---|---|
| F-full, seeds 0/1/2 | 47 / 52 / 44 % | 48 / 56 / 45 % |
| F-cam-speed, seeds 0/1/2 | 50 / 48 / 46 % | 50 / 50 / 48 % |

Each policy scored 0 % on 7-14 of the 47 training tracks. 35 of the 47 need a tighter radius than the 1.38 m that today's car has to the right.

## 3. Which DR parts cost the most?

**The steering offset, by far.** Fixed policies, one part off, change in clean-lap points (mean of 3 seeds). Each car keeps its other draws.

| Part off | F-full | F-cam-speed |
|---|---:|---:|
| Steering offset → 0° | **+17** | **+21** |
| Steering gain → 1 | +4 | +3 |
| Offset and gain | **+21** | **+27** |
| Start delay → 0 | -1 | -1 |
| Deadband → 0 | 0 | -1 |
| Throttle gain → 2.2 | 0 | -3 |
| All five | +20 | +25 |

A positive offset takes away right lock, which is already the weak side: 79-92 % of F-full's failures happen while steering right.
With the patch, the offset costs only about 3 points (97 → 100 %).

## 4. Why do cars still stop?

- **Proven: they stop when they run out of steering.** In every stall I replayed (6 policies) the car was at full lock when it began to slow. For F-full, stalls hit 38-73 % of the cars for which the 1.0 m/s search finds no lap, and 3-13 % of the others.
- **Proven by arithmetic: a stall is still cheaper than a crash.** The -10 arrives a median 58-78 steps after braking starts. With gamma 0.99 it is then worth only -4.6 to -5.6.
- **Likely:** that discount is why the policy prefers stopping. I did not retrain with a different penalty. With the patch, stalls fell to 0 % with the penalty unchanged, so this needs no fix now.

The high action std is mostly on the speed action (0.98-1.33, against 0.66-1.06 for steering). Likely cause: the speed command is clipped at the cap, so extra noise costs little while the entropy bonus rewards it.

## 5. Next experiments, best first

1. **Fix the drive model in genesis, then rerun the main S2d cells.** Per-wheel speeds as in `fit_differential` (`experiments/corner_lib.py`), plus a test that full lock gives 0.51 m left and 0.67 m right within 10 %. Then F-cam-noisy, F-cam-speed and F-full, A4, caps 1.0 and 1.5 m/s, 5 seeds, 360 iterations, same PPO and DR. Expected: about +45 points at 1.0 m/s. 1.5 m/s is untested.
2. **Speed and look-ahead on the fixed car.** F-cam-noisy and F-cam-speed, caps 1.5 and 2.0 m/s, A4 against A10, 3 seeds. At 1.0 m/s there is little left to gain, so differences should show here. Gain unknown.
3. **Narrower steering offset.** -3..+3° instead of -3..+6°, 3 seeds, still evaluated on the full range as well. The lab notes in ADR 0011 give offsets of -0.8 to -1.7°. Expected: 0-3 points.
4. **Lower entropy bonus.** `entropy_coef` 0.0046 → 0.001 at 1.5 m/s, 3 seeds. Expected: small, perhaps smoother driving.

I would not spend runs on longer training or track weighting now: the same 360 iterations reach 97 % once the car can turn.

## Proven and likely

**Proven in this simulator**
- The turning radius is about 2× too wide, and equal wheel speeds cause it: changing only the wheel speeds fixes it.
- That one change takes training from about 50 % to 97 / 97 % (F-full, seeds 0 and 1) and from about 42 % to 96 % (F-cam-noisy, seed 0).
- Control: the same CPU training script without the patch gives 44 % (F-full, seed 0; the GPU run gave 48 %), so the gain does not come from the script or the CPU.

**Likely, not proven**
- The real car behaves like the patched one. The patch matches its measured full-lock radii, but those come from one car on carpet at throttle 0.35. The patch assumes ideal rolling wheels, and I did not confirm the real drivetrain has differentials.
- Policies trained so far would steer too much on the real car. On the patched car, without retraining, the six saved policies finish 47-77 %.

## Limits

- The patched result is 3 training runs, all at 1.0 m/s.
- Everything ran on the CPU. CPU replays match the recorded GPU outcomes for 94-96 % of cars (F-full) and 85-91 % (F-cam-speed, whose sensor noise differs between devices).
- I went slightly beyond replays: four CPU training runs of about 9 minutes each, because only retraining could test the cause.

## Files

New scripts, all in `experiments/`: `corner_calib.py` (turning radius), `corner_need.py` and `corner_planner.py` (geometry), `corner_driver.py` (planned driver), `corner_replay.py` (questions 2-4), `corner_train.py` (retraining), `corner_summary.py` (prints the tables), `corner_lib.py`.
Data and logs: `logs/corner/`. No library change, no commit, no GPU use.
