# Exploratory sight–speed pilot

**Answer.** The pilot leaves the high-speed sight limit unresolved. At nearly matched speeds of 0.95–0.96 m/s, both horizons completed 572 of 576 clean first laps. At the 4 m/s command cap, the 3 m policies drove 0.60 m/s faster on average and completed 12.7 percentage points fewer clean laps than the 0.5 m policies. The pace difference prevents a same-speed comparison at the high cap.

| Sight (m) | Command cap (m/s) | Clean laps | Clean rate, mean [seed range] | Actual speed (m/s), mean [seed range] | Actual speed on clean laps (m/s) |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 1 | 572/576 | 99.3% [99.0–100.0%] | 0.952 [0.950–0.954] | 0.952 |
| 3 | 1 | 572/576 | 99.3% [99.0–100.0%] | 0.961 [0.960–0.962] | 0.963 |
| 0.5 | 4 | 432/576 | 75.0% [62.0–83.9%] | 1.452 [1.384–1.499] | 1.522 |
| 3 | 4 | 359/576 | 62.3% [59.4–66.1%] | 2.052 [2.035–2.068] | 2.167 |

**Measured in simulation.** The four corner cells used 47 training tracks, 2,211,840 transitions per run, and three training seeds (503057950, 2015481703, 1717718458). Each final checkpoint ran the same 192 first-episode scenarios (12 unseen tracks × 16 cars, seed 20261221) with the measured steering curve, a 90 s guard, and `laps_target=1`. All failures were off-track exits. Speed is body-forward velocity averaged over each car’s active steps, then averaged across cars and seeds.

**Controls.** Every forward metre earned the same reward in every cell, with a shared −10 crash penalty. The observation passed hidden-road replacement tests at all four designed horizons. Tests also confirmed that visible edits change the vector. Ten points per horizon kept network input size fixed and made the wider view sample the near road more coarsely. [Design](experiments/sight_speed_DESIGN.md) · [Observation tests](tests/test_sight_speed_features.py)

**What would refute it.** At equal measured high speeds, repeatably high clean-lap rates within 10 percentage points across horizons would count against a material sight effect over that speed range. The slow control was already near the scoring ceiling.

**Next step.** Hold actual pace constant across horizons with a longitudinal controller and train steering at each pace. Use fixed waypoint spacing with masked samples past the horizon. Start at 1.5 and 2.0 m/s, near the two paces observed under the high cap.

**Provenance.** Dec 21, 2026, RTX 4060 Ti, headless with rendering disabled. All 12 runs completed in 2.77–3.65 min each. The pilot and timing job totaled 38.13 GPU minutes (0.636 hours), with 5,667 MiB peak sampled board use. Both worktrees were dirty. The provenance and per-run records contain both Git SHAs, config hashes, exact track lists and commands. [Provenance](runs/exploratory_sight_speed/pilot.provenance.log) · [Run ledger](runs/exploratory_sight_speed/pilot.ledger) · [Per-seed and per-track results](runs/exploratory_sight_speed/summary.json)
