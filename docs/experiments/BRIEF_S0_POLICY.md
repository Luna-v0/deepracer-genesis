# Task S0-policy: car-observable policy arms + steer-only speed + a run queue (no long GPU runs)

Read first: /home/lunav0/.SecretProjects/reports/2026-12-21_holiday_campaign/PLAN.md (stage S2 table and decision rules),
docs/experiments/waypoint_policy_RESULT.md, experiments/waypoint_policy_pilot.py, experiments/waypoint_policy_features.py,
experiments/sight_speed_pilot.py, experiments/sight_speed_features.py, experiments/run_waypoint_policy_pilot.sh,
docs/decisions/ ADR 0011 (car bounds) and ADR 0012 (slow start / rolling stop), ../../CONVENTIONS.md (binding style).
Branch exp/holiday-campaign in this worktree. Python via /home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python.

## Build (experiments/ only, plus tests/; no edits to deepracer_genesis/ unless unavoidable — then stop and explain in the result)
1. Feature arms for the S2 table, as feature_set classes beside WaypointFeatures, all fixed-width:
   - F-full: the pilot's inputs (reference).
   - F-cam: 4 x 0.50 m body-frame waypoints + local lateral + heading error (sin, cos) + last 2 applied actions. NO speed, side speed or turn rate.
   - F-cam-noisy: F-cam + noise of the pilot CNN's size, drawn per step: per-distance lateral sd from
     docs/experiments/waypoints_camera_RESULT.md (W4 row means at 0.5/1.0/1.5/2.0 m, treat MAE as sd*sqrt(2/pi)), heading sd from
     the 12.8 deg MAE the same way, plus a per-episode bias of half that size. Seeded from the env RNG (deterministic).
   - F-wp: waypoints + last 2 actions only.
   - F-cam-speed: F-cam-noisy + forward speed with 15% multiplicative noise.
   Also a layout parameter so A2 / A4 / A10 (see ARMS) work with F-cam-noisy.
2. Steer-only constant speed: the policy outputs steering only; speed command is a constant (1.0 or 1.5 m/s parameter). Keep ADR 0012 start/stop and
   ADR 0011 car bounds ON in the training and evaluation specs. If the action space cannot drop to 1-D without touching the library, keep 2-D and
   override the speed action to the constant inside the experiment env wrapper, and say so.
3. A run queue: experiments/campaign/queue.py + run_queue.sh. Jobs = one line each in a queue file (arm, speed, layout, seed index, output).
   Runs one job at a time; reuse the pilot's gpu_guard + flock; skip a job whose output has a complete run.json; writes heartbeat.json every 30 s
   (job, iteration, elapsed, last metric, GPU memory) and on death the exit code + traceback tail; provenance in each run.json (git SHA, dirty flag,
   spec hash, seeds, tracks, command, date, GPU). Same 12 held-out tracks, first-episode-per-car scoring as the pilot. 5 seeds (the 3 pilot seeds + 2 new fixed ones, written in code).
   An analysis script that prints the decision-rule table from PLAN.md (whole-seed bootstrap) from finished runs.
4. Tests (CPU, deterministic, fast): feature widths and layouts, no speed/turn-rate leak in F-cam/F-cam-noisy/F-wp (assert by construction),
   noise sizes match targets within 5% over many draws, steer-only constant speed, queue skip/resume/heartbeat/death record, analysis on fake runs.
5. Verify: the CPU smoke path for one F-cam-noisy steer-only 1.0 m/s cell (like `run_waypoint_policy_pilot.sh smoke`), then ONE short real GPU cell of
   at most 3 minutes to measure its speed — only if `nvidia-smi` shows no other process using more than 1 GB; otherwise skip and say so.
   Run the touched tests plus tests/test_waypoint_policy_pilot.py tests/test_start_stop.py.

## Limits
No commit, no push, no network. Do not start the full queue. Do not touch other worktrees. Write RESULT_S0_POLICY.md here: files, test result line,
measured seconds per cell, the exact queue file you propose for S2 (all cells), and anything unsure.
