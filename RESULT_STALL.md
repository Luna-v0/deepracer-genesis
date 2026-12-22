# Why the S2 capped cars stall

## Verdict (short)

The cars do not stall because of the throttle deadband or the slow start. **The policy stops the car on purpose.**
It reaches a corner it cannot drive, commands full stop (speed action −1), and waits there until the 90 s limit.
Stopping costs nothing (reward 0), and leaving the track costs −10. So when the policy expects to crash, stopping is its best choice.
When I replayed the same policies with stopping forbidden, **93–97 % of the stalled cars left the track** and the clean rate did not change.
So a timeout here is a hidden off-track. The real problem is steering and cornering on the held-out tracks, not the speed chain.

## Evidence

Method: `experiments/stall_replay.py` (new file) replays each saved `model.pt` from `logs/campaign/s2/capped/*` on the same held-out first laps (90 s, `EVAL_SEED`).
It logs every step: speed action, throttle, speed after the deadband, capped target, shaped (slow-start) command, real `v_forward`, position, and the per-car DR draws.
All 26 replays reproduced the recorded `terminal` codes **100 %**. Arrays: `logs/stall_replay/*.npz`. Analysis script: `/tmp/claude-1000/s/084530228426/scratchpad/agg.py`.

1. **The policy chooses the stop.** In timed-out cars, the throttle was below that car's deadband on 75 % of the steps. On clean cars it was 0.5 %.
   The speed action is −1.00, a deliberate full stop, not a weak command that lands just under breakaway.
   Of the 1,929 stalled cars (cap 1.0, 25 runs), 99 % stay parked for ≥ 30 s (median 74 s).
   A car that commands motion but does not move is rare (3.9 % of timeout steps, mostly the start ramp).
2. **The DR draws do not matter.** corr(timeout, deadband) = −0.017. corr(timeout, breakaway speed = deadband × m/s-per-unit) = −0.015. No trend in the binned rates (plot, left and middle).
   All runs share the same 192 DR draws, because they use the same eval seed.
3. **Stalls happen at fixed places on each track.** The park position has an IQR of about 2 m on `2022_august_open` (36 m), `hamption_open` (25.5 m) and `caecer_loop` (14 m), with the car turned 0.4–1.2 rad from the track direction (median 0.69).
   This is a tight corner the car would miss, not a random plant draw. It also explains the per-track timeout rates: hamption_open 87 %, 2022_august_open 81 %, FS_June2020 74 %.
4. **Counterfactual (decisive).** Seed 0 of F-cam, F-full and F-wp with the speed command forced to full and the policy steering unchanged:

   | arm | clean / off-track / timeout, normal | same, stop forbidden | stalled cars that then… finish / leave track |
   |---|---|---|---|
   | F-cam | 47 / 17 / 35 % | 48 / 52 / 0 % | 3 % / 97 % |
   | F-full | 47 / 15 / 38 % | 47 / 53 / 0 % | 3 % / 97 % |
   | F-wp | 46 / 16 / 38 % | 49 / 51 / 0 % | 7 % / 93 % |
5. **Seeing its own speed does not help.** F-full and F-cam-speed observe speed and still stall (38 %, 33 %). F-cam and F-wp see their own applied command, so they know they stopped. This is not a perception gap.
6. Small side effect of ADR 0012: 16 % of parked cars send short "go" pulses (median 0.07 s). These are far shorter than the 0.5–0.7 s start delay, so the car never moves. This does not change the outcome.
7. F-full at the 1.5 m/s cap does the same: 44 % timeouts, 100 % of them parked.

Plot: `stall_vs_deadband.png`. Left and middle: the timeout rate against the drawn deadband and against the breakaway speed (flat). Right: the counterfactual.

Correction to the brief: the campaign draws `throttle_mps_per_unit` from 1.7–2.7, not 0.45–0.715. Breakaway is therefore 0.48–1.08 m/s.
For about 4 % of the draws it is above the 1.0 cap, and those cars jump from 0 straight to 1.0 m/s. This is visible but has no effect (point 2).

## Fix options (smallest first)

| option | what changes | expected effect | sim-to-real cost |
|---|---|---|---|
| A. Stall = crash | End the episode with the −10 crash penalty when `v_forward` < 0.1 m/s for > 2 s after the start delay (reward/termination in an experiment file) | Removes the "park" refuge. Training must then learn the corner or pay −10. Eval timeouts become honest off-tracks | None. It changes only the training signal, not the car's inputs or actuator |
| B. Time cost | Reward `v·dt − c·dt` with c ≈ 0.3–0.5, so a long stop costs about as much as a crash | Same idea, softer. Needs tuning of c, and it can push risky driving | None |
| C. No stop in the action | Map the speed action to [v_min, cap] with v_min above the highest breakaway (needs cap > 1.08, or a narrower deadband/m-per-unit DR) | Stalls are impossible, but the counterfactual shows this alone converts them to off-tracks (clean % unchanged) | On the car: needs a throttle floor above the real deadband, so a per-car calibration. The car can no longer stop by itself, so stopping needs a separate e-stop |
| D. "Moving?" input | Add measured speed or a stopped flag | **Will not help.** The arms that have speed already stall, and the stop is chosen | Needs a speed sensor or optical flow on the car |

Recommendation: **A**, possibly with C later. Report off-track + timeout together as "failed" in the S2/S2B analysis meanwhile, because today the timeout % is mostly a disguised off-track %.
The work that would raise the clean rate is cornering on unseen tight bends (steering DR range, sight distance, training-track curvature coverage), not the speed chain.

## Notes

- No library change, no commit. New file only: `experiments/stall_replay.py` (`--force-go` for the counterfactual). GPU replays ran one at a time, each < 10 min.
- The S2B queue was not running when I started. `logs/campaign/s2b/capped/F-full_1.0_A4_s4/heartbeat.json` says `interrupted`, exit −9 at about 22:29:42. Cell s3 had failed with −15 at 22:29:26. My first GPU job started at about 22:31:50, so this was not caused by me. Its exact start time is not logged; the file times point to about 22:31:50. Only s0–s2 of S2B finished.
