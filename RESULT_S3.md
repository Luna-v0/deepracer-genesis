# S1–S4 lens camera campaign

## Status

The camera queue restarted as PID 1515961 and finished the base corpus and all three S3 seeds. S1 collected 4,096 frames in 124.10 s, including simulator setup. That is **33.00 frames/s end to end** and **449.27 frames/s** during the collection window. The measured projection for collecting and preparing the 819,200 base frames was **2.39 hours**. S1 measured 30.62 MB of parquet for its window, yielding a 17.64 GB raw-rollout projection across base, lens and mount. [S1 timing](logs/s3/timing.json) · [Storage projection](logs/s3/storage-projection.json)

The collector uses the ADR 0013 lens at 510 px and k1 = −0.12, verifies every registered mesh against rebake `1689d18`, and takes the exact 47 training and 12 held-out tracks from the policy pilot. It saves four-frame stacks at 70 ms spacing. Each training cell uses 5,000 optimizer steps, batch size 128, and the pilot learning rate. Each arm has seeds 0, 1, and 2.

| Stage | Jobs |
| --- | --- |
| S1 | Time one GPU collection window on H_track. |
| S3 | Collect the base corpus and train four waypoints spaced 0.50 m apart, lateral offset, and heading. |
| S3b | Train 160×120, 320×240, and 160×120 with a native 320×48 strip near the horizon. All three use the same base frames. |
| S4 | Run paint, per-episode lens, camera height and pitch, blur/exposure/noise, floor appearance, and an auxiliary part-map head matched to the paint arm. |

The nominal pipeline uses a native 320×240 render and downsamples for the 160×120 runs. The camera mount uses the nominal −2.5 cm height correction. The S4 mount arm adds ±1.5 cm height jitter and ±2° pitch jitter. Floor appearance is a change in image texture and brightness on road pixels. The part-map targets come from the flat render colours. The jobs score held-out tracks and the 39 real bend frames. The S3b OpenVINO car-time decision remains pending.

## S4Q colour preprocessing

`poster4` rounds each RGB channel to 0, 1/3, 2/3, or 1. `gray` uses 0.299 R + 0.587 G + 0.114 B and repeats the result over three channels. Both use the same transform after resizing to 160×120 in training, held-out scoring, and scoring the 39 real bend frames. Each arm uses the existing base corpus, recipe, and seeds 0, 1, and 2. Checkpoints and metrics record the transform in `input_transform`. [Sim and real input comparison](logs/s3/s4q-inputs.png)

An arm passes if it gets **at least 3 more correct bends out of 39 in each of the three matched seeds** and the **held-out sim lateral MAE rises by less than 1 cm** compared with base. Use the same track-weighted mean lateral error across the four waypoints as S4.

The separate `s4q` queue waits for the same GPU lock. When it acquires the lock it checks every base training and held-out track and exits with code 4 if any corpus entry is incomplete. Its queue log and heartbeat are separate from the original queue. The 28 focused CPU tests passed, and both arms scored all 39 real frames in the CPU smoke. [S4Q tests](logs/s3/s4q-tests.log) · [Real-frame smoke](logs/s3/s4q-real-smoke.log)

The owner launched S4Q with a wait for the camera PID to exit before requesting the GPU lock, since lock waiters have no guaranteed order. The first S4Q attempt exited when the original camera process ended before completing the corpus. The relaunched S4Q is waiting for camera queue PID 1515961. [S4Q queue log](logs/s3/s4q-queue.log)

## S4ALL combined randomization and offline real scores

`alldr` uses the base corpus, with clean part labels computed once and used for paint and floor effects. Sensor blur, exposure and noise run last. `alldr_geo` adds the lens and mount training corpora. It draws 42 or 43 stacks per geometry in each 128-stack batch and rotates the remainder. Both arms use the existing recipe, clean base holdout, and seeds 0, 1, and 2. The launcher waits for the camera and S4Q processes by PID before requesting the GPU lock. Its CPU scorer scans completed attempts every 30 seconds through the end of S4ALL. No new rendering is needed.

The offline scorer keeps the original far score in the training metrics and writes a separate report and contact sheet for each finished attempt. All 39 frames have a far label. There are 38 near labels, including straight. An opposite answer is a left/right reversal of the far label. Cyan shows the predicted waypoints, and magenta marks detected dash outlines. The sheet starts at row 130. [Offline scores and sheets](logs/s3/real-offline/) · [Base seed 0 sheet](logs/s3/real-offline/s3/base/s0/attempt-6oa3_zva/overlay.png)

The point check uses the existing yellow HSV thresholds with the recorded camera pitch and height per run and the ADR 0013 lens. It compares the predicted left coordinate with the centre of a visible dash at the same forward depth. Points outside dash paint or at depths shared by multiple detections are omitted. The detector found usable dash paint in 36 of 39 frames. Coverage varies by model. Overexposed paint can be missed, and the errors depend on camera calibration. The report gives counts and lateral MAE for each waypoint. No thresholds were fitted on these frames.

| Base seed | Sim lateral MAE at 1 m | Correct far | Correct near | Opposite far | Dash points / frames | Dash lateral MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.66 cm | 3/39 | 7/38 | 28/39 | 45 / 30 | 13.80 cm |
| 1 | 5.79 cm | 3/39 | 11/38 | 24/39 | 59 / 29 | 19.28 cm |
| 2 | 5.86 cm | 7/39 | 10/38 | 19/39 | 62 / 32 | 14.83 cm |

The 35 focused CPU tests passed. The CPU smokes trained both new arms, and the before/after checks matched existing job manifests and seeded input tensors bit for bit. [Tests](logs/s3/s4all-tests.log) · [CPU training](logs/s3/s4all-train-smoke.log)

## Storage

Base keeps both frame sizes under `runs/s3/`. Lens and mount keep only 160×120 arrays there. Host parquet files go under `/mnt/hd/deepracer-s3-raw/` with the matching job and attempt directories. Each corpus record lists the absolute raw path and parquet size. CPU smokes exercised the same layout with a raw root inside this worktree.

| Geometry | Rollout frames | Maximum saved RGB frames | Array GB on /home | Smoke-based parquet GB on /mnt/hd |
| --- | ---: | ---: | ---: | ---: |
| Base | 819,200 | 168,384 | 48.50 | 33.58 |
| Lens jitter | 770,048 | 144,384 | 8.32 | 31.40 |
| Mount jitter | 770,048 | 144,384 | 8.32 | 31.76 |
| **Total** | **2,359,296** | **457,152** | **65.14** | **96.74** |

GB means decimal gigabytes. The smoke arrays use 57,600 bytes per 160×120 RGB frame and 230,400 bytes per 320×240 RGB frame. The array total budgets four distinct frames per sampled stack plus 72 bytes for its indices and labels. Stack overlap can reduce actual usage. The raw estimates scale the parquet bytes per frame from the 64-frame CPU smokes. Base weights its train and held-out smoke separately. Parquet compression varies with track and renderer.

The volumes had 151.90 GB and 155.50 GB available at the check. Before each job the queue stops with exit code 3 if free space falls below 40 GB on /home or 25 GB on /mnt/hd. After S1, it replaces the smoke parquet estimate with measured S1 bytes per frame and checks the remaining scheduled corpus jobs against both reserves before starting S3. It writes the calculation to [storage-projection.json](logs/s3/storage-projection.json). Failed attempts remain on disk and their bytes count against free space at restart.

## Checks and logs

- The focused test run passed 86 tests. Storage tests cover both disk floors, blocking S3 when the measured projection exceeds capacity, and saving native arrays for base only. [Focused tests](logs/s3/tests.log)
- CPU rollouts passed for base, held-out, lens jitter, and mount jitter. The CPU W4 smoke trained and scored on separate tracks. The high and strip inputs loaded all 39 real bend frames. [CPU training](logs/s3/disk-smoke-head-pilot-recipe.log) · [Additional head checks](logs/s3/extra-head-smoke.log)
- I checked three saved base and held-out label overlays. The cyan markers follow the centreline in the visible part of each image. [Training bend](logs/s3/disk-smoke/base/labels-000.png) · [Held-out turn](logs/s3/disk-smoke/held/labels-001.png) · [Held-out edge view](logs/s3/disk-smoke/held/labels-006.png)
- The [queue log](logs/s3/queue.log) shows the lock wait. The [current heartbeat](logs/s3/heartbeat.json) starts with the first job. Each attempt has its own `run.log`, `heartbeat.json`, and `exit_code` in `runs/s3/`. A restart reuses completed jobs and creates new attempt directories for failed jobs. The same process holds the shared GPU lock for S1 through S4. Independent jobs continue after a worker failure.

Manager's note, 2026-12-22 11:04: S4ALL was launched from the manager's shell. The helper's sandbox has its own process list, so its launch could not see the live S4Q waiter and stopped safely.
