# Camera waypoints ahead pilot

**Keep W4, four points spaced 0.50 m apart, as the waypoint design to test next. Keep ST as the baseline.** W4 had the lowest average lateral error of the waypoint heads. W8's denser spacing and W6's longer training horizon did not improve the four-distance score enough to change that choice. No arm met the preset usefulness threshold at any tested distance, including 0.5 m. The pilot therefore supports a spacing choice for further testing, while a useful reach remains unestablished.

W4 cut held-out lateral MAE from **21.4 to 13.7 cm** versus ST, a **35.7%** reduction over the four distances. The paired 95% track-bootstrap interval for the reduction was **6.2–9.0 cm**, and all three seeds improved. W4 missed the overall decision rule because heading error increased by **3.6°** and the shape flag rate increased by **11.6 percentage points**, exceeding the limits of 3° and 5 points. W8 and W6 also exceeded both limits. All three stayed within the bend-accuracy tolerance.

## Held-out results

Each row averages the scores of 12 tracks equally. Lateral errors are in centimetres. The primary column gives the four-distance mean and its 95% track-bootstrap interval. The next column gives that seed's best-to-worst track range. Angle and rate columns are heading MAE and percentages, respectively.

| Head | Seed | 0.5 m | 1.0 m | 1.5 m | 2.0 m | Primary [95% interval] | Track range | Heading ° | Bend % | Shape flags % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W4 | 0 | 10.3 | 10.9 | 13.0 | 19.1 | 13.3 [11.6–15.6] | 9.1–23.7 | 12.5 | 69.8 | 11.2 |
| W4 | 1 | 11.0 | 11.2 | 13.5 | 20.0 | 13.9 [12.2–16.2] | 9.7–24.5 | 13.2 | 67.9 | 13.9 |
| W4 | 2 | 11.2 | 11.4 | 13.6 | 19.7 | 14.0 [12.2–16.3] | 9.6–24.3 | 12.6 | 68.6 | 9.8 |
| W8 | 0 | 10.6 | 11.2 | 13.8 | 20.7 | 14.1 [12.4–16.3] | 9.9–23.9 | 11.5 | 66.1 | 10.3 |
| W8 | 1 | 10.6 | 11.2 | 13.9 | 21.0 | 14.2 [12.5–16.4] | 10.3–24.2 | 13.6 | 65.9 | 13.9 |
| W8 | 2 | 10.6 | 11.1 | 13.5 | 20.7 | 14.0 [12.3–16.1] | 9.8–23.7 | 13.3 | 66.1 | 7.9 |
| W6 | 0 | 11.4 | 12.0 | 14.0 | 18.3 | 13.9 [12.3–16.0] | 10.1–23.2 | 16.7 | 71.4 | 25.7 |
| W6 | 1 | 11.5 | 11.9 | 13.9 | 18.0 | 13.9 [12.2–16.0] | 10.3–23.6 | 16.7 | 69.8 | 26.4 |
| W6 | 2 | 11.5 | 12.1 | 14.3 | 18.7 | 14.2 [12.5–16.4] | 10.2–23.7 | 16.8 | 70.0 | 25.9 |
| ST | 0 | 10.7 | 17.3 | 24.8 | 32.9 | 21.4 [19.8–23.1] | 17.3–26.6 | 9.3 | 68.3 | 0.0 |
| ST | 1 | 10.1 | 16.8 | 24.6 | 32.5 | 21.0 [19.3–22.7] | 16.6–26.4 | 9.0 | 70.0 | 0.0 |
| ST | 2 | 10.6 | 17.5 | 25.3 | 33.6 | 21.8 [20.3–23.3] | 18.1–26.7 | 9.3 | 70.0 | 0.0 |

W8 averaged 0.32 cm more primary error than W4, with a paired 95% interval of 0.19–0.44 cm more. W6 averaged 0.24 cm more, with an interval from 0.01 cm less to 0.46 cm more. W6 had the lowest absolute error at 2 m at 18.3 cm. It flagged 26.0% of shapes through 2 m and 37.3% through 3 m.

| Head | Right recall | Straight recall | Left recall | Accuracy on turns of at least 30° |
|---|---:|---:|---:|---:|
| W4 | 72.9% | 60.5% | 75.4% | 82.5% |
| W8 | 70.7% | 58.9% | 69.6% | 78.5% |
| W6 | 79.9% | 56.7% | 78.5% | 86.9% |
| ST | 72.3% | 62.8% | 74.0% | 81.6% |

The heading from a waypoint head is extrapolated from the first two common chord angles. ST supplies heading directly. Its lateral and curvature channels are insufficient to specify a unique centreline ahead. The reported ST road is a curvature integration using a fixed training-median half-width, which enforces arc spacing and explains its low shape flag rate. Feeding exact stock state into the same decoder still gave **30.4 cm** MAE at 2 m, versus 33.0 cm from the trained ST head. The shape test flagged **0.12%** of exact route paths. All rates use the rule in [DESIGN.md](DESIGN.md).

### Useful reach

The preset limit is **10 cm MAE and 20 cm 90th-percentile error on every seed**. Cells show the largest seed result for each statistic after equal track weighting, in centimetres. Every column fails the rule for every arm. The nearest station came closest to passing. For W4, the largest seed's tail error nearly doubled from 23.3 cm at 0.5 m to 42.0 cm at 2 m.

| Head | 0.5 m MAE / p90 | 1.0 m MAE / p90 | 1.5 m MAE / p90 | 2.0 m MAE / p90 |
|---|---:|---:|---:|---:|
| W4 | 11.2 / 23.3 | 11.4 / 22.8 | 13.6 / 27.9 | 20.0 / 42.0 |
| W8 | 10.6 / 22.0 | 11.2 / 22.7 | 13.9 / 29.6 | 21.0 / 44.6 |
| W6 | 11.5 / 23.9 | 12.1 / 24.8 | 14.3 / 29.4 | 18.7 / 39.6 |
| ST | 10.7 / 22.2 | 17.5 / 37.3 | 25.3 / 53.5 | 33.6 / 70.2 |

## Real-image check

All 39 labelled frames and three lab poses were readable and scored on CPU. Bend matches use the report's visual left/right labels, with straight predictions counted as misses. Original and mirror columns show correct frames out of 39 for seeds 0, 1 and 2 in order. The shape counts use the four common points on the original frames. The photos show one centred spot at three headings. Each prediction uses the median of eight stacks per pose. The heading columns give each seed's three-pose MAE in degrees.

| Head | Original correct / 39 | Mirrored correct / 39 | Original shape flags / 39 | Lab heading MAE, nominal | Lab heading MAE, corrected |
|---|---:|---:|---:|---:|---:|
| W4 | 21, 22, 21 | 22, 20, 22 | 12, 19, 10 | 7.1, 3.2, 9.5 | 8.4, 2.4, 11.5 |
| W8 | 20, 22, 19 | 20, 20, 18 | 3, 14, 9 | 9.1, 6.5, 3.7 | 11.1, 7.1, 5.3 |
| W6 | 20, 20, 21 | 21, 26, 30 | 15, 15, 11 | 35.7, 21.9, 15.0 | 33.7, 23.9, 13.6 |
| ST | 20, 21, 25 | 23, 23, 25 | 0, 0, 0 | 3.1, 1.5, 6.1 | 5.1, 3.5, 8.1 |

The corrected lab headings use today's approximate **+20°, 0°, −16°** angles in place of the nominal +15°, 0°, −15°. The training pictures use the original **52° vertical** simulator view. Today's real-camera refit gives **76° horizontal × 55.5° vertical**, so the pilot includes a camera geometry mismatch. The corpus-to-real repainting also used heuristic recovery of randomized paint colors.

The 39 frames come from four runs and carry 11 left and 28 right labels. They lack metric centreline and heading ground truth, and the visual bend labels cover an approximate rather than fixed distance. The photographs test heading at one near-straight location. Metric accuracy through 2 m on a real curve, and performance under closed-loop control, remain unmeasured.

## Next step

Repeat the W4 and ST comparison with the refitted real camera geometry and a small measured real set. Record the centreline at 0.50 m intervals and the car's heading on straights, turn entries and tight bends. Use the same per-distance tolerances to decide how far the predictions are usable.

## Run record

- All 12 matched runs completed at 5,000 optimizer steps with a batch size of 128. Full training and held-out scoring used about 23 minutes 34 seconds on a single GPU worker, following the bounded smoke test. That worker continued through a terminal-session interruption and completed the pilot in one invocation. [Full log](runs/waypoints/full.log) · [Smoke log](runs/waypoints/smoke.log)
- The frozen split supplied 28,416 sampled stacks from 37 training tracks and 6,000 evaluation stacks from 12 held-out tracks. The 10 validation tracks contributed no training data. Each run directory contains its per-track metrics, checkpoint and raw held-out predictions. [Sample manifest](runs/waypoints/data/manifest.json) · [Split audit](runs/waypoints/split_audit.txt) · [Run directories](runs/waypoints/full) · [Summary](runs/waypoints/summary.json) · [Real scores and nominal photo predictions](runs/waypoints/real_scores.json)
- The 51 focused tests and changed-file lint and format checks passed. The repository-wide test run reported simulator cache errors and other failures outside the focused suite. Repository-wide lint and format checks also reported issues outside the changed files. [Focused tests](runs/waypoints/focused_tests.log) · [Repository tests](runs/waypoints/tests_retry.log)
