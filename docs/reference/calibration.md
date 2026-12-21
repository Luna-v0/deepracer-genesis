# Car calibration: where each value comes from

Some knobs in this repo are set from measurements of the dissertation's real
AWS DeepRacer Evo rather than from defaults or tuning. This page records, for
each of those values, what was measured, on which session, how, and where the
numbers are written down, so a value can be traced back to its measurement or
recognised as a choice or a placeholder. The code carries a short version of
the same note at each definition and points here.

The values live in `deepracer_genesis/measurements.py` — the single source of
truth. Every field there carries its status, session, method and a pointer to
its section on this page; the calibrated example
(`examples/camera.py::CameraCarCalibrated`) and the downstream studies'
configs resolve from it, with `measurements.override()` / `using()` as the
explicit per-experiment control surface and `measurements.generic()` for the
uncalibrated defaults. Outside the calibrated path the knobs themselves
default to off, and nothing on this page changes a default.

**Status**:

- **measured**: read off the car with the method given;
- **derived**: computed from a measurement (the derivation is given);
- **choice**: picked by hand around a measurement (a margin, a range centre);
- **placeholder**: not measured yet.

## Summary

| Value | Used | On the car | Status |
|---|---|---|---|
| [Vertical FOV](#vertical-fov) | crop-zoom 38–52°, rendered at 52° | 43.6° ± 1 centre-equivalent, 47.2° ± 2 edge to edge | measured; range is a choice |
| [Camera pitch](#camera-pitch) | 12.3° down, ± 3° | 12.3° ± 0.3° down | measured; jitter is a choice |
| [Camera mount height](#camera-mount-height) | −0.025 m | lens at 13.5 cm; sim at ~16 cm | derived |
| [Lens distortion](#lens-distortion) | zero-mean, \|k\| ≤ 0.15 | barrel, k ≈ 0.29 in this library's model | derived; bias not reproduced |
| [Decision period, frame spacing](#decision-period-and-frame-spacing) | 110 ms | 92–124 ms median at the node while driving | choice |
| [Latency, jitter, dropped decisions](#latency-jitter-and-dropped-decisions) | 30–90 ms, ± 15 ms, 10 % | node callback 65 ms median | placeholder and choice |
| [Camera stalls](#camera-stalls) | 0.1 per s, 1.0–1.5 s | ≥ 1 s pauses in 8 of 10 runs (10-16) | measured that they happen; rate and length are choices |
| [Throttle curve](#throttle-curve) | `scale` 0.45, f(x) = −1.2x² + 2.2x | the stock node's law, matched on the car | law measured; scale is a choice |
| [Throttle deadband](#throttle-deadband) | 0.35 | 0.35 stalls on the mat, 0.45 drives | measured |
| [Steering asymmetry](#steering-asymmetry) | gain ratio in [1/1.7, 1.7], trim ± 0.12, 20 % symmetric | pulls ~1.5× to one side; trim unmeasured | user report; range, trim and share are choices |

## The car and the sessions

One car, two sessions:

- **2026-10-16**, the stock inference node, launched by the car kit: the camera
  geometry, frame timing and stall measurements, runs R05–R17.
- **2026-10-17**, the kit's fast node (mode `f01`): runs R18–R48, and the
  steering-pull report.

The car's CPU is an Intel Atom E3930 (2 cores at 1.3 GHz). Both cores are about
92 % busy at idle, from the stock sensor-fusion process (94–111 % of a core) and
the camera process (61–74 %). That load is the leading explanation for the
frame-timing spread and the stalls.

Sources, by the names used below:

- **car-session notes**: `car-session-2026-10-16.md`, in the author's car-stats
  folder (`Deepracer/stats/` on the car laptop, lcc).
- **frame-rates notes**: `frame-rates-2026-10-16.md`, same folder.
- **sim-vs-real notes**: `sim-vs-real-discrepancies.md`, same folder. Its §7
  lists the changes it asks of this simulator.
- **runs table**: `runs/RUNS.md`, same folder, one row per car run.
- **kit**: `car-session-2026-10-16/` (`NIGHT-MODELS.md`).
- **registry reports**: the dissertation's maintenance registry,
  `dissertation/deepracer-studies/reports/`.

## Camera

### Vertical FOV

- **Set:** `CameraEnvironment(fov=52.0)` with `camera_jitter={"fov_deg": (38.0, 52.0)}`
  in `CameraCarCalibrated`: a per-env crop-zoom of a 52° render.
- **Measured (2026-10-16):** vertical FOV 43.6° ± 1 as a centre-equivalent
  pinhole, 47.2° ± 2 edge to edge; horizontal 64.8° ± 2 edge to edge, equal to
  Gazebo's 64.7°.
- **How:** one raw 640×480 frame of a taped floor grid, two fits.
    1. A pinhole fit of the rows of 5 lines in the centre column against their
       taped distances: VFOV 43.9°, pitch 12.3°, 0.1 px residual. A Monte Carlo
       over 0.5 cm reading errors and 2 mm of height error gives ± 0.8° VFOV.
    2. A fisheye fit over 545 samples along every line: f = 600 px,
       k1 = −0.157, k2 = −0.058, 1.6 px rms.
- **Source:** car-session notes §6a; sim-vs-real notes §1.
- **Status:** measured. The range is a choice: it reaches at least 4.6° below
  and 7.4° above 43.6° ± 1°, so it also covers the edge-to-edge 47.2°. Its top
  cannot exceed the render FOV, hence the 52° render. Derivation: registry report
  `2026-10-17-overnight-e2e.md`, "Calibrated variant: derivation".
- The catalog's suggested `camera_fov_range` (50–90°) does not contain the car.

### Camera pitch

- **Set:** `camera_tilt_deg=12.3` with `camera_jitter={"pitch_deg": 3.0}`
  (9.3–15.3° down).
- **Measured (2026-10-16):** 12.3° ± 0.3° below horizontal.
- **How:** the FOV frame and fits above (Monte Carlo ± 0.2°; the fisheye fit
  gives 12.29°).
- **Source:** car-session notes §6a.
- **Status:** measured. The ± 3° is a choice; the sim-vs-real notes suggest
  8–16°.

### Camera mount height

- **Set:** `camera_mount_height_m=CAMERA_HEIGHT_DELTA_M` (−0.025 m).
- **Measured:** the car's lens is 13.5 cm above the floor (2026-10-16, measured
  by hand; it is also an input to the FOV fit). The sim's `camera_link` sits at
  about 0.16 m at spawn (read off the built scene, 2026-10-17; the URDF puts the
  mount 2.3 cm + 8.0 cm above `base_link`).
- **Source:** car-session notes §6a; registry reports
  `2026-10-17-overnight-e2e.md` ("Not calibrated") and
  `2026-10-17-overnight-decoupled.md`.
- **Status:** derived (13.5 cm − ~16 cm). The offset is added along the tilted
  `camera_link` axis (about 15° from vertical), a ~3.5 % approximation of a
  vertical shift. The sim-vs-real notes suggest randomizing 12–15 cm.

### Lens distortion

- **Set:** `distortion=0.15` in `CameraCarCalibrated`, a zero-mean draw
  `k ~ U(−0.15, 0.15)` per frame.
- **Measured (2026-10-16):** strong barrel distortion; the fisheye fit above
  (f = 600 px, k1 = −0.157, k2 = −0.058).
- **Derived:** mapped onto this library's one-coefficient model, where
  **`k > 0` is barrel**: k = 0.18 at the top and bottom edge centres, 0.38 at
  the left and right edge centres and at the corners, 0.29 by least squares over
  the frame.
- **Source:** car-session notes §6a; derivation in `2026-10-17-overnight-e2e.md`.
- **Status:** derived, and **not reproduced by this library**: the knob is
  zero-mean, so it cannot express a bias. The overnight runs shifted it
  in-process to `0.25 + U(−0.15, 0.15)`, outside this repo.

## Timing

### Decision period and frame spacing

- **Set:** `control_dt_s=0.11`, `frame_interval_s=0.11`.
- **Measured (2026-10-16):** the interval between frames at the inference node
  while driving: median 124 ms (R05b), 92 ms (R09) and 96 ms (R10), max
  284–360 ms. At idle the fused sensor topic the node reads runs at 20.2 Hz
  (period 4–130 ms, std 25.5 ms) and the camera topic at 30.0 Hz.
- **How:** the node's timing log per run; `ros2 topic hz`, 30 s per topic.
- **Source:** frame-rates notes; runs table.
- **Status:** choice. 110 ms is the centre of the 80–140 ms range asked for
  after the first kit runs' 124 ms median (registry report
  `2026-10-17-overnight-e2e.md`, "Timing").
- **Since then (2026-10-17, fast node):** the median frame interval of the
  `f01` runs fell into two groups, cause unknown: about 97–104 ms (R19–R21,
  R28–R31, R33–R36; R18 127 ms) and about 62–66 ms (R22–R25, R32, R37,
  R41–R48). The decision period stays fixed per run (ADR 0005; phase 2 is
  parked until the car's decision period is logged).

### Latency, jitter and dropped decisions

- **Set:** `latency_ms=(30.0, 90.0)`, `latency_jitter_ms=15.0`,
  `decision_drop=0.10`.
- **Measured (2026-10-16):** the node callback takes 65 ms median, of which
  inference is 7–11 ms. The camera-stamp-to-publish delay is logged but not
  analysed.
- **Source:** sim-vs-real notes §2.
- **Status:** the 30–90 ms range is ADR 0005's placeholder. The ± 15 ms and
  10 % are a choice: around the fixed 110 ms period they spread the intervals
  between actuations over about 80–140 ms.

### Camera stalls

- **Set:** `camera_stall_p=CAMERA_STALL_P` (0.1 per s),
  `camera_stall_dur=CAMERA_STALL_DUR` (1.0–1.5 s).
- **Measured (2026-10-16, stock node):** the command stream paused for at
  least 1 s in 8 of the 10 runs in the runs table (R07, R09–R12, R14, R16, R17;
  R05b and R13 ran to their time limit). The frame-rates notes put the pauses
  3–13 s after the start of driving.
- **How:** the drive script stops a run when no command arrives for 1.0 s, so
  every stall was cut at 1.0 s and the real stall lengths are not known.
- **Source:** runs table; frame-rates notes ("Update: under load");
  sim-vs-real notes §2.
- **Status:** measured that stalls happen and last at least 1 s. The rate and
  the 1.5 s upper bound are choices. A rough rate from the runs table (stalls
  divided by driving time, estimated as commands × median frame interval) is
  about 0.06 per s on 10-16. On 10-17, with the fast node, and with the
  launcher holding one ssh session instead of opening one every 2 s (changed
  on the evening of 10-16, car-session notes), 1 of 26 `f01` runs stalled
  (R18), about 0.001 per s.
- The knob models the inference-node path (decisions continue on the stale
  frame), not the `e2e_drive` fallback, which zeroes the command after 0.5 s.

## Actuation

### Throttle curve

- **Set:** `throttle_scale=THROTTLE_SCALE` (0.45).
- **Measured (2026-10-16, R05):** the stock navigation node sends
  throttle = scale × f(x), f(x) = −1.2x² + 2.2x, with x = v / `speed.high`
  ≈ (speed action + 1) / 2, so `speed.high` cancels out. The node's logged
  throttle matched the formula exactly (0.270, 0.272 and 0.274, predicted and
  sent).
- **Source:** car-session notes, "Findings from the first kit run"; kit
  `NIGHT-MODELS.md`, "Throttle".
- **Status:** the law is measured. The scale is a choice: 0.45 is the
  `--throttle` setting of R05b, the only full 30 s run on 10-16. The 10-17 runs
  used scales of 0.50–0.80, chosen per model to send a median of about 0.45.
- **Not measured:** the speed in m/s per throttle. The sim maps the throttle
  fraction linearly onto `[min_speed, max_speed]`.

### Throttle deadband

- **Set:** `throttle_deadband=THROTTLE_DEADBAND` (0.35).
- **Measured:** on the track mat, a sent throttle of 0.35 stalls the car and
  0.45 drives it. Measured before 2026-10-16 (the date is not recorded). R05 on
  10-16 agrees: at scale 0.35 the node sent 0.28, and the notes say the car
  "most likely did not have enough throttle".
- **Source:** sim-vs-real notes §3 ("measured earlier"); car-session notes, R05.
- **Status:** measured.

### Steering asymmetry

- **Set:** `steer_asym_ratio_range=STEER_ASYM_RATIO` (log-uniform gain ratio
  in [1/1.7, 1.7]), `steer_asym_trim=STEER_ASYM_TRIM` (± 0.12),
  `steer_asym_symmetric_frac=0.2`.
- **Measured (2026-10-17, ~13:30):** the car pulls about 1.5× to one side. This
  is the user's report; the method is not recorded and the side is not stated.
- **Source:** registry report `2026-10-17-asym-steer.brief.md`.
- **Status:** the ~1.5× is a user report. The range is a choice: it covers both
  sides, with 1.7 as margin. The trim is a placeholder (the value of the scratch
  wrapper that trained `asym-cal_t7s5`): the steering trim is unmeasured, and
  `car-straight` runs are planned. The 20 % symmetric share is a training
  choice, not a car property.
- One-sided steering means were seen on 10-16 (V1 +0.49 in R13, V2 −0.52 in
  R10), but on 10-17 the videos showed that the steering sign alone does not
  give the driving direction.

### Steering response

- **Set:** `DomainRandomizationActions(steer_curve=measurements.real_steer_curve())`.
  Not part of `calibrated()`; off unless asked for.
- **Measured (2026-12-21, carpet, throttle 0.35):** full command turns 17.8 deg
  left (0.51 m radius) and 13.7 deg right (0.67 m), not 30; the response is not
  linear in the command; at zero command the car curves right by 4.7 deg
  (radius 1.9-2.0 m). Left is 1.2-1.4x tighter than right.
- **Source:** `reports/2026-12-21_swarm/maneuvers.md`.
- **Status:** measured, +-10 % on the angles (scaled x1.32 to outside anchors),
  one car, one surface; the left points at -0.5 to -0.83 are interpolated.
- The policy's steer-error features keep the nominal 30 deg bicycle
  (`MAX_STEER_RAD`), so with the curve they read the lost authority as an error.
  The car code must compute them with the same 30 deg.

## Not calibrated yet

- **Speed per throttle** (m/s): unmeasured; `car-straight` gives it.
- **Steering lock** and **bias**: first measurement above (steering response);
  needs a repeat on the track mat.
- **Distortion bias**: the library's knob is zero-mean (above).
- **Lens fore-aft position**: about 1.5 cm behind the bumper tip on the car;
  the sim does not model it.
- **Exposure, white balance, motion blur, sensor noise**: not measured.
- **Decision-period variance**: the period is fixed per run (ADR 0005).

The steering sign is verified: + is left on both.
