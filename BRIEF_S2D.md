# Task: "stalled = crash" in training, then rerun the S2 policy runs overnight (S2d)

Read RESULT_STALL.md here first. Finding: policies learn to STOP before a corner they cannot take (stop = reward 0, off-track = -10),
and wait for the time limit. Replayed with stopping forbidden, 93-97% of those cars leave the track. Manager decision: fix A —
**a car whose forward speed stays below a small threshold for more than 2 s (after the ADR 0012 start delay) ends its episode as a
failure with the same penalty as off-track**, in training AND evaluation. It is an experiment-level rule (no library change), recorded
in run.json as its own termination code ("stalled"). No sim-to-real cost: the real car does not need it.

## Do
1. Implement fix A in the campaign experiment code (experiments/*, the env subclass / reward used by S2), with the threshold and
   duration as named constants; tests (CPU, deterministic): a parked car ends at 2 s + start delay with the penalty; a car slowing
   in a corner but moving does not; the start delay is respected; evaluation reports code "stalled".
2. Analysis (experiments/campaign/analyze.py): clean %, off-track %, stalled %, timeout %, lap fraction; "failed" = everything but clean.
   Keep the plan's decision table on clean %.
3. Queue experiments/campaign/s2d.queue, outputs under logs/campaign/s2d/ (keep s2/ and s2b/ untouched — audit data). Cells:
   all 5 feature arms at caps 1.0 and 1.5 m/s (5 seeds) + F-cam-speed steer-only 1.0 (5 seeds) + a curve-slowdown arm: F-cam-speed
   trained with the existing `speed_band` reward with `speed_shape="curv"` (deepracer_genesis/envs/rewards.py:380) at 1.0 and 1.5
   (3 seeds), plus the plain-reward F-cam-speed at the same caps for comparison (already in the 5-arm block). Put the 1.0 m/s cells first.
   Use the evaluation time limit from S2b (length-scaled) — it is fine now that stalls end early.
4. Run the campaign tests + tests/test_waypoint_policy_pilot.py + tests/test_start_stop.py. Then start the queue detached exactly as
   before (`setsid -f experiments/campaign/run_queue.sh experiments/campaign/s2d.queue > logs/campaign/s2d_queue.log 2>&1 < /dev/null`)
   after `nvidia-smi` shows the GPU free; confirm the first cell writes a heartbeat; stop.
No commit, no push. Write RESULT_S2D.md: change, tests, queue size and start time.
