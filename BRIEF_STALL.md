# Task: why do the S2 policies stall or crawl? (diagnose; debug playbook)

Evidence (manager): in logs/campaign/s2/capped/*_1.0_A4_s*/run.json, termination code 3 = the 90 s time limit (confirmed: all ended at
step 1286). Those cars averaged only ~0.13–0.25 m/s (forward_speed_sum / active_steps), some ~0, while clean laps ran ~0.94 m/s.
So the failures are STALLS/CRAWLS, not long tracks. Timeouts: F-full 38%, F-cam 54%, F-cam-noisy 38%, F-wp 43%, F-cam-speed 33%.
Suspects: ADR 0011 throttle DR (throttle_mps_per_unit 0.45–0.715, deadband 0.28–0.40 drawn per episode) and ADR 0012 slow start —
a speed command that maps to a throttle below that episode's breakaway leaves the car standing; how the capped speed action maps to
throttle in experiments/sight_speed_pilot.py (_shape_speed, cap) and deepracer_genesis/envs/mdp.py; the reward
(v_forward*dt: zero reward when stopped, but no penalty); whether stalled episodes correlate with the drawn deadband / mps-per-unit;
whether the policy can even observe that it is stalled (F-cam/F-wp have no speed input).
Read /home/lunav0/.SecretProjects/deepracer-genesis/.claude/playbooks/debug.md first. Worktree: this folder (branch exp/holiday-campaign).
Python: /home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python. GPU is free (check nvidia-smi; one job at a time, short runs only,
< 10 min each); prefer replaying saved checkpoints (logs/campaign/s2/**) with per-episode logging of the drawn DR values, commanded speed,
throttle and actual speed.
## Output
RESULT_STALL.md here: plain short English verdict first (owner is not a native speaker), the cause with evidence (numbers, plot
stall_vs_deadband.png), and the smallest fix options (e.g. map the speed command so the cap sits above the highest breakaway;
a stall penalty; give the policy a "moving?" signal it can really get on the car), each with its sim-to-real cost. Do not change the
library; experiment code changes only in a new file, no commit. Do not start any queue.
