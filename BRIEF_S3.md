# Task: get S1 + S3 (lens corpus + CNN heads) running on the GPU with no idle gap
Read first: `/home/lunav0/.SecretProjects/reports/2026-12-21_holiday_campaign/PLAN.md` (S1, S3, S3b, S4, decision rules), CLAUDE.md, `../../CONVENTIONS.md`,
`experiments/perception/` and `deepracer_genesis/perception/`, `experiments/campaign/queue.py`, `docs/experiments/`. ADR 0013 = car lens (f 510 px, k1 -0.12).
Python: `/home/lunav0/.SecretProjects/deepracer-genesis/.venv/bin/python` with `PYTHONPATH=$PWD`. Work only in this worktree.

1. Make the corpus collector use the car lens. Use the fixed (rebaked) track meshes. Same train/held-out track split as `experiments/policy_protocol.py`.
2. S1: a timing run on a small piece (under 3 minutes). Report measured frames/s and the projected hours. No guesses.
3. S3: train W4 (4 x 0.50 m) + lateral + heading, 3 seeds. Then prepare S3b (160x120, 320x240, 160x120 + sharp far strip) and the S4 DR arms, 3 seeds each, as resumable queue entries.
4. One shell queue runs S1 -> S3 -> S3b -> S4. Each job: log, heartbeat file, exit code; a failed job must not stop later independent jobs. It must be restartable.
GPU rule: another queue (S2e, wt/campaign) owns the GPU now. Wait for it with a BLOCKING flock on `/home/lunav0/.SecretProjects/wt/campaign/logs/campaign/gpu.lock`,
hold that lock for the whole queue, and never kill or change that queue or any file in wt/campaign.
Launch the queue detached (setsid) as soon as S1 + S3 are ready and tested on CPU; S3b/S4 can be a second queue behind the same lock.
Tests for new code (CPU, fast, seeded). Before a full launch, look at a few saved frames and their labels drawn on top, and save them as PNG.
Do not commit, push, delete run data, use the network, or start other agents. Write `RESULT_S3.md`: what runs, measured hours, log paths, problems. Plain words.
