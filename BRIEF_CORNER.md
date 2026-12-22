# Task: why do the cars fail corners? (diagnosis, no fix)
Data: `/home/lunav0/.SecretProjects/wt/campaign/logs/campaign/s2d/*/*/` (61 finished runs; READ ONLY) and `wt/campaign/RESULT_STALL.md`.
Facts so far (S2d, clean first laps, 12 held-out tracks, 5 seeds): F-full 49% at 1.0 m/s, 45% at 1.5; steer-only 40%, 60% off-track.
Making a stall cost the same as a crash did NOT remove stalls (32% still). FS_June2020 is 0% in every arm and hamption_open 0-6%; 2022_may_open is ~80%.
Learning is flat after about a third of training; the policy's action std stays high (0.75-0.93) in plain arms, but falls to 0.45 in the curv arms.
Measured min centreline radius (0.5 m window): FS_June2020 0.54 m, hamption_open 0.21, 2022_august_open 0.34, Canada_Training 0.51, 2022_may_open 0.84. Car turning radius in sim 0.57-0.60 m. The mean road width is 0.74-1.45 m.

Answer with measurements, and say clearly what is proven and what is only likely:
1. Can the car physically finish each held-out track? Give a ceiling: a simple geometric or planned driver with true state, same car, with DR off and with DR on. FS_June2020 first: is it impossible, broken (mesh, route, start, off-track rule) or just hard?
2. Does the policy also fail on its TRAINING tracks? Compare clean first-lap rate, train versus held-out, without exploration noise (weak learning or weak generalisation?).
3. Which DR parts cost the most? Replay fixed policies with one part off at a time (steering offset -3..+6 deg, steering gain, start delay, deadband, throttle gain).
4. Why do cars still stop, now that stopping costs the same as a crash?
5. Rank at most 4 next training experiments by expected gain. Consider entropy coefficient/action std, training length, look-ahead, track weighting. Give exact settings.
Python: `/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python`, `PYTHONPATH=$PWD`. `experiments/stall_replay.py` is a good base. Work only in this worktree; write new files, change no library code.
GPU: the S2e queue holds `/home/lunav0/.SecretProjects/wt/campaign/logs/campaign/gpu.lock`. Do analysis and small replays on the CPU (max 4 threads). Do not use the GPU while the lock is held.
Do not commit, push, delete data or start other agents. Write `RESULT_CORNER.md` here, plain words, with one table for question 1 and small plots where useful.
