# S2D stall termination and queue launch

The 61-job S2D queue started detached on **2026-12-21 at 22:52:52 −03:00**. Before launch, `nvidia-smi` reported an idle RTX 4060 Ti with 2 MiB in use and no running GPU processes. The first job, capped F-full at 1.0 m/s, A4, seed index 0, wrote a `running` heartbeat. The 30-second heartbeat reported 45 of 360 learning iterations. [Queue log](logs/campaign/s2d_queue.log) · [First heartbeat](logs/campaign/s2d/capped/F-full_1.0_A4_s0/heartbeat.json)

## Training and evaluation

An S2D episode ends when measured forward speed stays below 0.1 m/s for more than 2.0 seconds after that car’s sampled ADR 0012 start delay. Speed at or above the threshold clears the timer. The first control step beyond the deadline ends the episode, applies the same −10 terminal penalty as off-track and respawns the car. When another simulator terminal fires on the same step, it takes precedence. This rule lives in the campaign experiment and applies during both training and held-out evaluation. `run.json` records `stalled` as termination code `5`. Full evaluation keeps the S2B limit of `1.5 × track length / cap + 10 s`, using nominal speed for steer-only. [Stall rule](experiments/campaign/stall.py) · [Campaign cell](experiments/campaign/cell.py)

The analyzer reports clean, failed, off-track, stalled and timeout percentages and mean lap fraction. Every outcome other than a clean first lap counts as failed. The five-seed decision thresholds still use clean-lap rates. The curve comparison uses the three shared seed indices at each cap. [Analyzer](experiments/campaign/analyze.py)

## Queue

The queue contains 50 plain-reward capped jobs across the five feature arms, two caps and five seeds, plus five 1.0 m/s F-cam-speed steer-only jobs and six capped F-cam-speed curve-reward jobs. All 33 jobs at 1.0 m/s precede the 28 at 1.5 m/s. S2D outputs go under `logs/campaign/s2d/` and the S2 and S2B audit data were preserved. [S2D queue](experiments/campaign/s2d.queue)

The curve arm uses `speed_band` with `speed_shape="curv"` and simulator curvature in the training reward. I set the target floor to 0.6 m/s, the ceiling to the job cap and effective lateral acceleration to 1.0 m/s² so the reward can lower the target on bends at the 1.0 m/s cap. The environment applies the −10 failure penalty once, and held-out evaluation uses the plain reward across arms. [Curve reward configuration](experiments/campaign/cell.py)

## Verification

**84 CPU tests passed** across `test_campaign_policy.py`, `test_campaign_queue.py`, `test_waypoint_policy_pilot.py` and `test_start_stop.py`, with 14 TorchScript deprecation warnings. The tests cover parked cars, distinct start delays, timer reset after movement, slow cornering, the crash penalty and evaluation’s `stalled` code. Ruff and `git diff --check` passed.
