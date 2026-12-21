# S0 policy result

Capped speed is the S2 default. PPO learns steering and a speed command
with a 1.0 or 1.5 m/s cap. F-cam-speed is the main car arm because the
CNN speed head reached **R² 0.82 on held-out simulation data**. The
steer-only comparison uses F-cam-speed with a fixed nominal 1.0 m/s command.
[Campaign plan, S2 and owner decision Q11](../../../../reports/2026-12-21_holiday_campaign/PLAN.md)

## Control and observations

- In capped mode, the simulator maps the speed action through the
  randomized ADR 0011 throttle response, caps the resulting wheel-speed
  target, and then applies the ADR 0012 slow start and rolling stop. The cap
  applies to the command. Achieved body speed is measured separately.
- Steer-only exposes one learned output. The adapter supplies a fixed
  throttle command calibrated to 1.0 m/s at the nominal 2.2 m/s per unit
  throttle. Both ADRs remain active in both modes, in training and
  evaluation.
- F-cam-speed applies 15% Gaussian per-step multiplicative noise to true
  forward speed and an independent, episode-fixed Gaussian gain bias. The
  bias standard deviation is 7.5%, half the step noise as in the camera
  noise model. Both draws use the environment RNG.
- The five feature arms have widths 38, 37, 37, 34, and 38 for F-full, F-cam,
  F-cam-noisy, F-wp, and F-cam-speed respectively. Waypoint layouts use ten
  padded slots and a validity mask. The geometry noise uses the 0.5 m W4
  lateral MAE as a proxy for local lateral error and holds error at the
  nearest measured endpoint outside the W4 distance range.

## Proposed S2 queue

The [exact queue file](../../experiments/campaign/s2.queue) contains **55 jobs**.
It lists 50 capped jobs (five feature arms × two caps × five seeds) and
five F-cam-speed steer-only jobs at 1.0 m/s. Every job uses A4. A2 and A10
remain available for a separate layout sweep. Seed indices 0–4 are
503057950, 2015481703, 1717718458, 834107921, and 1247393027.

Full cells use 360 PPO iterations and 2,211,840 transitions. They retain
the pilot's 47 training tracks and score one episode per car on the same
12 held-out tracks with 16 cars per track. The analysis compares capped
arms against F-full at each cap and gives a paired five-seed bootstrap
interval for capped F-cam-speed versus steer-only at 1.0 m/s. It reports
the 90% mean and 85% per-seed lap gate for the main arm and preserves the
plan's F-cam-noisy gate.

```bash
experiments/campaign/run_queue.sh experiments/campaign/s2.queue
/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python -m experiments.campaign.analyze experiments/campaign/s2.queue
```

## Verification and timing

**99 passed, 14 warnings in 13.58 s.** Changed-file Ruff lint and format,
Bash syntax, and `git diff --check` passed. The focused suite includes the two campaign test modules,
`test_sight_speed_features.py`, `test_waypoint_policy_pilot.py`, and
`test_start_stop.py`. Both caps were verified on CPU with randomized
throttle scaling and the active start/stop shaper.

| Cell | Scope | Worker wall time | PPO training | Evaluation |
|---|---|---:|---:|---:|
| Current F-cam-speed capped CPU smoke, 1.0 m/s | 1 iteration, 96 transitions, 4 held-out cars | 6.27 s | 0.19 s | 0.57 s |
| Earlier F-cam-noisy steer-only CPU smoke, 1.0 m/s | 1 iteration, 96 transitions, 4 held-out cars, warm cache | 6.34 s | 0.19 s | 0.57 s |
| Earlier F-cam-noisy steer-only GPU timing, 1.0 m/s, RTX 4060 Ti | 10 iterations, 61,440 transitions, 192 held-out cars | 80.82 s | 5.05 s | 18.07 s |

The capped smoke verified a two-output policy through training and
first-episode scoring. The capped GPU runtime remains unmeasured. The
full queue was left unstarted. [Capped CPU run](../../logs/campaign/verification/cpu-capped/run.json) ·
[Earlier GPU run](../../logs/campaign/verification/gpu/run.json)

## Files

- [Feature arms](../../experiments/waypoint_policy_features.py),
  [geometry sampler](../../experiments/sight_speed_features.py), and
  [pilot simulator and command cap](../../experiments/sight_speed_pilot.py).
- [Cell runner](../../experiments/campaign/cell.py), [job schema](../../experiments/campaign/jobs.py),
  [queue supervisor](../../experiments/campaign/queue.py), and
  [shell launcher](../../experiments/campaign/run_queue.sh). The supervisor records
  the control mode, writes 30-second heartbeats, and reuses matching
  completed runs. The pilot and queue share a
  [GPU admission check](../../experiments/gpu_guard.py) and lock.
- [Decision table](../../experiments/campaign/analyze.py),
  [shared pilot constants](../../experiments/policy_protocol.py),
  [policy tests](tests/test_campaign_policy.py), and
  [queue and analysis tests](tests/test_campaign_queue.py).
