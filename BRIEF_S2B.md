# Task: fix the S2 evaluation time limit, then rerun S2 (tonight, GPU)

Finding (manager, from logs/campaign/s2 run.json files): at the 1.0 m/s cap, most failed first laps end with termination code 3
("other" = episode time limit, not off-track/flip). Per track (F-full, 5 seeds): hamption_open 94% timeouts, 2022_august_open 79%,
FS_June2020 71%; off-track is low except Canada_Training and New_York_Track. The evaluation episode is a fixed 90 s
(experiments/waypoint_policy_pilot.py specs(): episode_length_s=90.0), which a car capped at 1.0 m/s with a slow start cannot finish on
long tracks. So "clean %" mostly measures track length, not driving.

## Do (CPU work first; then GPU)
1. Confirm from code that code 3 is the time limit (experiments/sight_speed_pilot.py first_laps) and measure each held-out track's
   centre-line length.
2. Evaluation time limit per track: T = 1.5 × length / cap + 10 s (write the formula once, in one place, with a test). Training episodes
   stay as they are. Also record per car the distance driven as a fraction of the lap, so a timeout and an exit can be told apart
   in the analysis.
3. Analysis: report clean %, off-track %, timeout % and mean lap fraction per arm; keep the plan's decision table
   (/home/lunav0/.SecretProjects/reports/2026-12-21_holiday_campaign/PLAN.md) on clean % with the new limit.
4. New queue experiments/campaign/s2b.queue = the same 55 cells, output under logs/campaign/s2b/ (do NOT delete or overwrite
   logs/campaign/s2/ — it is audit data). Tests for the change; run the campaign tests.
5. Commit nothing. Then start the queue in the background exactly as before
   (`experiments/campaign/run_queue.sh experiments/campaign/s2b.queue > logs/campaign/s2b_queue.log 2>&1`, detached so it survives
   your session ending), check that the first cell starts and writes a heartbeat, and stop. The GPU is free now (verify with nvidia-smi).
Write RESULT_S2B.md: the change, test lines, track lengths and new limits, the queue start time.
