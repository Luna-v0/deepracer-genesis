"""Single source of truth for the real-car measured values behind the simulator.

Every measured, derived, chosen or placeholder car value lives here once, with
its provenance; ``docs/reference/calibration.md`` is the long-form record and
each entry points at its section there. The calibrated car/camera config
resolves from this module (``calibrated()``), the uncalibrated simulator
defaults stay reachable (``generic()``), and ``override()`` / ``using()`` are
the explicit per-experiment control surface — nothing is silently wired::

    from deepracer_genesis import measurements

    cfg = measurements.calibrated()                # stage kwargs, measured defaults
    ms = measurements.override(pitch_deg=10.0)     # modified copy, default untouched
    with measurements.using(throttle_scale=0.6):   # temporary default, restored after
        cfg = measurements.calibrated()

``CarCameraConfig``'s three dicts splat straight into the experiment stages::

    CameraEnvironment(..., **cfg.env)
    DomainRandomizationCamera(..., **cfg.camera_dr)
    DomainRandomizationActions(..., **cfg.action_dr)

The module is stdlib-only on purpose: the downstream studies import it from
venvs where the simulator itself is not installed.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from typing import Any, ClassVar

#: Allowed provenance statuses (docs/reference/calibration.md): measured =
#: read off the car; derived = computed from a measurement; choice = picked by
#: hand around a measurement; placeholder = not measured yet.
STATUSES: tuple[str, ...] = ("measured", "derived", "choice", "placeholder")

_CALIBRATION_DOC = "docs/reference/calibration.md"


@dataclass(frozen=True)
class Provenance:
    """Where one value comes from: status, car session, method and source.

    Attributes:
        status: One of ``STATUSES`` (measured / derived / choice / placeholder).
        session: Date(s) of the car session or analysis the value comes from.
        method: One sentence on how the value was obtained.
        source: Pointer into ``docs/reference/calibration.md`` (``#anchor``) or
            the artefact the value was read from.
        uncertainty: Documented ± half-width in the value's units, or None.
    """

    status: str
    session: str
    method: str
    source: str
    uncertainty: float | None = None


@dataclass(frozen=True)
class Measurement:
    """One value paired with its provenance (returned by ``record()``).

    Attributes:
        value: The value itself, in the units its field documents.
        provenance: The Provenance record for the value.
    """

    value: Any
    provenance: Provenance


@dataclass(frozen=True)
class CarMeasurements:
    """The frozen set of real-car values; fields are plain, instances immutable.

    Provenance lives in the parallel ``PROVENANCE`` dict (``record()`` /
    ``provenance()``); ``override()`` returns a modified copy.

    Attributes:
        vfov_centre_deg: Vertical FOV, centre-equivalent pinhole fit (deg).
        vfov_edge_deg: Vertical FOV, edge to edge (deg).
        hfov_deg: Horizontal FOV, edge to edge (deg; Gazebo nominal 64.7).
        render_fov_deg: Vertical FOV the sim renders at (deg); the crop range
            below needs its top <= this.
        fov_crop_range_deg: Per-env crop-zoom range of the render (deg).
        pitch_deg: Camera pitch below horizontal (deg).
        pitch_jitter_deg: ± per-run mount-pitch jitter (deg).
        pos_jitter_m: ± per-run mount-position jitter (m).
        lens_height_m: Real car's lens height above the floor (m).
        sim_camera_link_height_m: Sim camera_link height at spawn (m).
        camera_height_delta_m: Additive sim mount offset, car − sim (m).
        distortion_barrel_k: Car's barrel distortion in the library's
            one-coefficient model (k > 0 = barrel); not reproducible by the
            zero-mean knob.
        distortion_zero_mean_k: Library knob: zero-mean per-frame draw
            k ~ U(−d, +d).
        fisheye_f_px: Fisheye-fit focal length (px) at ``image_hw`` (October).
        fisheye_k1: Fisheye radial coefficient k1 (normalised coordinates, October).
        fisheye_k2: Fisheye radial coefficient k2 (normalised coordinates, October).
        refit_fisheye_f_px: 2026-12-21 camera-refit focal length (px) at
            ``image_hw``; not wired into ``calibrated()`` until a checkerboard
            settles the October tape/height discrepancy.
        refit_fisheye_k1: 2026-12-21 camera-refit radial coefficient k1.
        refit_fisheye_k2: 2026-12-21 camera-refit radial coefficient k2 (0).
        refit_hfov_deg: 2026-12-21 edge-to-edge horizontal FOV (deg).
        refit_vfov_edge_deg: 2026-12-21 edge-to-edge vertical FOV (deg).
        refit_vfov_centre_deg: 2026-12-21 centre-equivalent vertical FOV (deg).
        refit_fisheye_f_range_px: Proposed per-episode focal-length DR range
            ``(lo, hi)`` in px at ``image_hw`` (ADR 0013).
        refit_fisheye_k1_range: Proposed per-episode barrel k1 DR range
            ``(lo, hi)``, always <= 0 (ADR 0013).
        image_hw: Real onboard frame size (H, W) in px.
        control_dt_s: Policy decision period (s).
        frame_interval_s: Spacing of the stacked frames (s).
        latency_ms: Per-episode command latency range (lo, hi) in ms.
        latency_jitter_ms: ± jitter on each decision's latency (ms).
        decision_drop: Per-decision probability the command is dropped.
        camera_stall_p: Probability per second the camera stream stalls.
        camera_stall_dur_s: Stall-duration range (lo, hi) in s.
        throttle_scale: Stock node's throttle-curve scale.
        throttle_law_coeffs: Stock node's throttle law f(x) = c2·x² + c1·x
            coefficients (c2, c1) with x ≈ (speed action + 1) / 2.
        throttle_deadband: Throttle fraction below which the car does not move.
        steer_asym_ratio_range: Per-episode left/right steering-gain ratio
            (lo, hi), log-uniform.
        steer_asym_trim: ± steering-trim draw magnitude.
        steer_asym_symmetric_frac: Fraction of episodes forced symmetric.
        real_steer_curve: Measured steering response ``((command, deg), ...)``,
            + = left: 17.8 deg left and 13.7 deg right at full command, 4.7 deg
            right at zero. Not part of ``calibrated()``: pass it explicitly as
            ``DomainRandomizationActions(steer_curve=real_steer_curve())``.
        speed_per_throttle_mps: Steady speed per unit sent throttle ((m/s) per
            throttle), one lab run at 0.40 (2026-12-21). Not in ``calibrated()``.
        start_delay_s: Seconds a car at rest ignores a new throttle (lo, hi).
        start_accel_mps2: Start acceleration range (lo, hi) in m/s^2 at 0.40 throttle.
        stop_decel_mps2: Deceleration after the throttle is cut, one lab run.
        speed_at_throttle_037_mps: Speed after 2.5 s at throttle 0.37, one lab run.
        track_width_edge_to_edge_m: Printed mat, border to border (m).
        track_width_line_centre_m: Printed mat, between the white lines'
            centres (m) — the selfcal W.
        track_line_width_m: Printed mat, painted white line width (m).
        track_dash_period_m: Printed mat, yellow centre-dash period (m).
        urdf_base_to_chassis_m: URDF base_link → chassis translation (m).
        urdf_chassis_to_zed_joint_m: URDF chassis → zed_camera_joint
            translation (m).
        urdf_zed_joint_pitch_rad: URDF zed_camera_joint down-pitch (rad).
        urdf_zed_link_to_camera_link_m: URDF zed_camera_link → camera_link
            translation (m).
        camera_link_tilt_deg: URDF camera-link tilt from vertical (deg).
        visible_range_real_m: Measured R on real footage: farthest ground bin
            the fixed detector locks at (m).
        visible_range_pixel_budget_m: Analytic 2-px pixel budget of the real
            camera at the line width (m).
        visible_range_render_pooled_m: Pooled render R across 160×120 /
            320×240 / 640×480 (m).
        receding_corridor_gain_m: Per-track receding-corridor R gain from
            160×120 to 320×240 (lo, hi) in m.
        receding_corridor_max_m: Best receding-corridor R over tracks and
            render resolutions (m).
    """

    # Camera optics and mount
    vfov_centre_deg: float = 43.6
    vfov_edge_deg: float = 47.2
    hfov_deg: float = 64.8
    render_fov_deg: float = 52.0
    fov_crop_range_deg: tuple[float, float] = (38.0, 52.0)
    pitch_deg: float = 12.3
    pitch_jitter_deg: float = 3.0
    pos_jitter_m: float = 0.005
    lens_height_m: float = 0.135
    sim_camera_link_height_m: float = 0.16
    camera_height_delta_m: float = -0.025
    distortion_barrel_k: float = 0.29
    distortion_zero_mean_k: float = 0.15
    # Fisheye intrinsics (640x480)
    fisheye_f_px: float = 600.0
    fisheye_k1: float = -0.157
    fisheye_k2: float = -0.058
    # 2026-12-21 camera refit (640x480; October defaults above stay active
    # until a checkerboard settles the tape/height discrepancy; ADR 0013)
    refit_fisheye_f_px: float = 510.0
    refit_fisheye_k1: float = -0.12
    refit_fisheye_k2: float = 0.0
    refit_hfov_deg: float = 76.0
    refit_vfov_edge_deg: float = 55.5
    refit_vfov_centre_deg: float = 50.4
    refit_fisheye_f_range_px: tuple[float, float] = (485.0, 535.0)
    refit_fisheye_k1_range: tuple[float, float] = (-0.15, -0.09)
    image_hw: tuple[int, int] = (480, 640)
    # Timing
    control_dt_s: float = 0.11
    frame_interval_s: float = 0.11
    latency_ms: tuple[float, float] = (30.0, 90.0)
    latency_jitter_ms: float = 15.0
    decision_drop: float = 0.10
    camera_stall_p: float = 0.1
    camera_stall_dur_s: tuple[float, float] = (1.0, 1.5)
    # Actuation
    throttle_scale: float = 0.45
    throttle_law_coeffs: tuple[float, float] = (-1.2, 2.2)
    throttle_deadband: float = 0.35
    steer_asym_ratio_range: tuple[float, float] = (1.0 / 1.7, 1.7)
    steer_asym_trim: float = 0.12
    steer_asym_symmetric_frac: float = 0.2
    real_steer_curve: tuple[tuple[float, float], ...] = (
        (-1.00, -13.7), (-0.83, -12.4), (-0.67, -10.6), (-0.50, -9.7), (0.00, -4.7),
        (0.50, 11.4), (0.67, 15.2), (0.83, 17.5), (1.00, 17.8))
    # Start and stop (not part of calibrated(); ADR 0012)
    speed_per_throttle_mps: float = 2.25
    start_delay_s: tuple[float, float] = (0.5, 0.7)
    start_accel_mps2: tuple[float, float] = (0.3, 0.5)
    stop_decel_mps2: float = 1.1
    speed_at_throttle_037_mps: float = 0.2
    # Track (printed mat)
    track_width_edge_to_edge_m: float = 0.74
    track_width_line_centre_m: float = 0.70
    track_line_width_m: float = 0.04
    track_dash_period_m: float = 0.386
    # Sim URDF camera mount chain (deepracer_processed.urdf + camera_offset_T)
    urdf_base_to_chassis_m: tuple[float, float, float] = (0.0, 0.0, 0.023249)
    urdf_chassis_to_zed_joint_m: tuple[float, float, float] = (0.091711, 0.0, 0.080023)
    urdf_zed_joint_pitch_rad: float = 0.2618
    urdf_zed_link_to_camera_link_m: tuple[float, float, float] = (0.044755, 0.0, 0.04)
    camera_link_tilt_deg: float = 15.0
    # Measured visible range (horizon study; NOT a scan-design radius)
    visible_range_real_m: float = 3.0
    visible_range_pixel_budget_m: float = 12.0
    visible_range_render_pooled_m: float = 1.5
    receding_corridor_gain_m: tuple[float, float] = (0.5, 1.5)
    receding_corridor_max_m: float = 4.0

    #: Per-field provenance, keyed by field name; kept parallel to the fields
    #: and validated at construction, so a new field without provenance fails.
    PROVENANCE: ClassVar[dict[str, Provenance]] = {
        "vfov_centre_deg": Provenance(
            "measured", "2026-10-16",
            "Pinhole fit of the rows of 5 lines in the centre column of one "
            "taped-floor-grid 640x480 frame (43.9 deg, 0.1 px residual); "
            "Monte Carlo over 0.5 cm reading and 2 mm height errors gives "
            "+/-0.8 deg.",
            f"{_CALIBRATION_DOC}#vertical-fov", uncertainty=1.0),
        "vfov_edge_deg": Provenance(
            "measured", "2026-10-16",
            "Edge-to-edge vertical FOV of the same taped-grid frame.",
            f"{_CALIBRATION_DOC}#vertical-fov", uncertainty=2.0),
        "hfov_deg": Provenance(
            "measured", "2026-10-16",
            "Edge-to-edge horizontal FOV, equal to Gazebo's nominal 64.7 deg.",
            f"{_CALIBRATION_DOC}#vertical-fov", uncertainty=2.0),
        "render_fov_deg": Provenance(
            "choice", "2026-10-17",
            "The render FOV the crop-zoom range needs (range top <= render); "
            "covers 43.6 +/-1 centre-equivalent and the 47.2 edge-to-edge.",
            f"{_CALIBRATION_DOC}#vertical-fov"),
        "fov_crop_range_deg": Provenance(
            "choice", "2026-10-17",
            "Per-env crop-zoom of the render; reaches at least 4.6 deg below "
            "and 7.4 deg above the measured centre.",
            f"{_CALIBRATION_DOC}#vertical-fov"),
        "pitch_deg": Provenance(
            "measured", "2026-10-16",
            "The FOV frame and fits (Monte Carlo +/-0.2 deg; the fisheye fit "
            "gives 12.29 deg), below horizontal.",
            f"{_CALIBRATION_DOC}#camera-pitch", uncertainty=0.3),
        "pitch_jitter_deg": Provenance(
            "choice", "2026-10-17",
            "+/- mount-pitch jitter (9.3-15.3 deg down); the sim-vs-real "
            "notes suggest 8-16 deg.",
            f"{_CALIBRATION_DOC}#camera-pitch"),
        "pos_jitter_m": Provenance(
            "choice", "2026-10-17",
            "+/- mount-position jitter of the cal_t7 recipe; not covered by "
            "calibration.md.",
            "examples/camera.py (cal_t7 recipe)"),
        "lens_height_m": Provenance(
            "measured", "2026-10-16",
            "Hand-measured lens height above the floor; also an input to the "
            "FOV fit.",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "sim_camera_link_height_m": Provenance(
            "derived", "2026-10-17",
            "Approximate camera_link height at spawn, read off the built "
            "scene (the URDF puts the mount 2.3 cm + 8.0 cm above base_link).",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "camera_height_delta_m": Provenance(
            "derived", "2026-10-17",
            "lens_height_m - sim_camera_link_height_m; added along the ~15 "
            "deg tilted camera_link axis, a ~3.5% approximation of a "
            "vertical shift.",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "distortion_barrel_k": Provenance(
            "derived", "2026-10-17",
            "The fisheye fit mapped onto this library's one-coefficient "
            "model (k > 0 barrel): 0.18 at top/bottom edge centres, 0.38 at "
            "left/right and corners, 0.29 by least squares over the frame.",
            f"{_CALIBRATION_DOC}#lens-distortion"),
        "distortion_zero_mean_k": Provenance(
            "choice", "2026-10-17",
            "Library knob magnitude: zero-mean per-frame draw k ~ U(-d, +d); "
            "it cannot express the measured barrel bias, which stays "
            "unreproduced.",
            f"{_CALIBRATION_DOC}#lens-distortion"),
        "fisheye_f_px": Provenance(
            "measured", "2026-10-16",
            "Fisheye fit over 545 samples along every line of the taped-grid "
            "frame, 1.6 px rms.",
            f"{_CALIBRATION_DOC}#vertical-fov"),
        "fisheye_k1": Provenance(
            "measured", "2026-10-16",
            "Radial coefficient of the same fisheye fit.",
            f"{_CALIBRATION_DOC}#vertical-fov"),
        "fisheye_k2": Provenance(
            "measured", "2026-10-16",
            "Radial coefficient of the same fisheye fit.",
            f"{_CALIBRATION_DOC}#vertical-fov"),
        "refit_fisheye_f_px": Provenance(
            "measured", "2026-12-21",
            "Refit across 3 tape-free pose photos (499 px), printed mat "
            "(501 px), range scene (484-526 px) and tape-free October frames "
            "(508-524 px) in r = f*(t + k1*t^3) at 640x480; October 600 px "
            "stays default until a checkerboard settles the tape/height input.",
            "reports/2026-12-21_camera_refit/REPORT.md",
            uncertainty=15.0),
        "refit_fisheye_k1": Provenance(
            "measured", "2026-12-21",
            "Cubic radial coefficient k1 in r = f*(t + k1*t^3) from the same "
            "2026-12-21 refit (always barrel).",
            "reports/2026-12-21_camera_refit/REPORT.md",
            uncertainty=0.02),
        "refit_fisheye_k2": Provenance(
            "measured", "2026-12-21",
            "Fifth-order radial term fixed to 0 in the 2026-12-21 refit "
            "(one-parameter barrel distortion fits to 0.3 px on pose photos).",
            "reports/2026-12-21_camera_refit/REPORT.md"),
        "refit_hfov_deg": Provenance(
            "derived", "2026-12-21",
            "Edge-to-edge horizontal FOV of the 2026-12-21 refit lens "
            "(f=510 px, k1=-0.12 at 640x480).",
            "reports/2026-12-21_camera_refit/REPORT.md",
            uncertainty=2.0),
        "refit_vfov_edge_deg": Provenance(
            "derived", "2026-12-21",
            "Edge-to-edge vertical FOV of the 2026-12-21 refit lens "
            "(f=510 px, k1=-0.12 at 640x480).",
            "reports/2026-12-21_camera_refit/REPORT.md",
            uncertainty=1.5),
        "refit_vfov_centre_deg": Provenance(
            "derived", "2026-12-21",
            "Centre-equivalent pinhole vertical FOV 2*atan(240/510) of the "
            "2026-12-21 refit lens.",
            "reports/2026-12-21_camera_refit/REPORT.md",
            uncertainty=1.3),
        "refit_fisheye_f_range_px": Provenance(
            "choice", "2026-12-21",
            "Recommended per-episode focal-length randomisation range "
            "(510 +/- 25 px, covering ~1.7 s.d., H 73-80 deg, V 53-58 deg).",
            "reports/2026-12-21_camera_refit/REPORT.md; "
            "docs/decisions/0013-car-lens.md"),
        "refit_fisheye_k1_range": Provenance(
            "choice", "2026-12-21",
            "Recommended per-episode barrel distortion k1 range (-0.15 to "
            "-0.09, always barrel).",
            "reports/2026-12-21_camera_refit/REPORT.md; "
            "docs/decisions/0013-car-lens.md"),
        "image_hw": Provenance(
            "measured", "2026-10-16",
            "Real onboard frame size (H, W) the intrinsics were fit at.",
            f"{_CALIBRATION_DOC}#vertical-fov"),
        "control_dt_s": Provenance(
            "choice", "2026-10-16",
            "Centre of the 80-140 ms range asked for after the measured "
            "92-124 ms medians of the node frame interval while driving.",
            f"{_CALIBRATION_DOC}#decision-period-and-frame-spacing"),
        "frame_interval_s": Provenance(
            "choice", "2026-10-17",
            "Stacked-frame spacing set to the decision period in the "
            "calibrated recipe.",
            f"{_CALIBRATION_DOC}#decision-period-and-frame-spacing"),
        "latency_ms": Provenance(
            "placeholder", "2026-10-16",
            "ADR 0005 placeholder range; the node callback measured 65 ms "
            "median (inference 7-11 ms), the camera-stamp-to-publish delay "
            "is logged but not analysed.",
            f"{_CALIBRATION_DOC}#latency-jitter-and-dropped-decisions"),
        "latency_jitter_ms": Provenance(
            "choice", "2026-10-17",
            "With the fixed 110 ms period it spreads the intervals between "
            "actuations over about 80-140 ms.",
            f"{_CALIBRATION_DOC}#latency-jitter-and-dropped-decisions"),
        "decision_drop": Provenance(
            "choice", "2026-10-17",
            "Per-decision drop probability (the previous command holds one "
            "more period), chosen with the jitter around the 110 ms period.",
            f"{_CALIBRATION_DOC}#latency-jitter-and-dropped-decisions"),
        "camera_stall_p": Provenance(
            "choice", "2026-10-16",
            "Stalls are measured (>=1 s command-stream pauses in 8 of 10 "
            "stock-node runs, ~0.06/s rough count; 1 of 26 fast-node runs on "
            "10-17); 0.1/s is a chosen rate, not a fit.",
            f"{_CALIBRATION_DOC}#camera-stalls"),
        "camera_stall_dur_s": Provenance(
            "choice", "2026-10-16",
            "The drive watchdog cut every observed stall at 1.0 s, so the "
            "true length is unknown: >=1 s measured, the 1.5 s upper bound "
            "is a choice.",
            f"{_CALIBRATION_DOC}#camera-stalls"),
        "throttle_scale": Provenance(
            "choice", "2026-10-16",
            "The law is measured; 0.45 is the --throttle setting of R05b, "
            "the only full 30 s run that day (10-17 runs used 0.50-0.80 per "
            "model). m/s per throttle is not measured.",
            f"{_CALIBRATION_DOC}#throttle-curve"),
        "throttle_law_coeffs": Provenance(
            "measured", "2026-10-16",
            "The stock navigation node's logged throttle matched f(x) = "
            "-1.2x^2 + 2.2x exactly (0.270, 0.272, 0.274 predicted and sent).",
            f"{_CALIBRATION_DOC}#throttle-curve"),
        "throttle_deadband": Provenance(
            "measured", "pre-2026-10-16",
            "On the track mat a sent throttle of 0.35 stalls the car and "
            "0.45 drives it; R05 on 10-16 agrees.",
            f"{_CALIBRATION_DOC}#throttle-deadband"),
        "steer_asym_ratio_range": Provenance(
            "choice", "2026-10-17",
            "The car pulls ~1.5x to one side (user report ~13:30; method not "
            "recorded, side not stated); the log-uniform range covers both "
            "sides with 1.7 as margin.",
            f"{_CALIBRATION_DOC}#steering-asymmetry"),
        "steer_asym_trim": Provenance(
            "placeholder", "2026-10-17",
            "Steering trim unmeasured (car-straight runs pending); the value "
            "of the scratch wrapper that trained asym-cal_t7s5.",
            f"{_CALIBRATION_DOC}#steering-asymmetry"),
        "steer_asym_symmetric_frac": Provenance(
            "choice", "2026-10-17",
            "Share of episodes forced to the symmetric draw; a training "
            "choice, not a car property.",
            f"{_CALIBRATION_DOC}#steering-asymmetry"),
        "real_steer_curve": Provenance(
            "measured", "2026-12-21",
            "Carpet, throttle 0.35: turn radius from onboard visual odometry "
            "scaled x1.32 to four outside anchors, converted to a bicycle "
            "angle; repeats within 2 %, absolute +-10 %, not linear. Left "
            "-0.5/-0.67/-0.83 are not measured (interpolated); the zero-command "
            "pull of 4.7 deg right is from the mat. Only one car, one surface.",
            "reports/2026-12-21_swarm/maneuvers.md; "
            f"{_CALIBRATION_DOC}#steering-response",
            uncertainty=0.10),
        "speed_per_throttle_mps": Provenance(
            "measured", "2026-12-21",
            "Carpet, battery level 10, one car, one run: throttle 0.40 held for "
            "about 3 s reached about 0.9 m/s at the end (still rising?). "
            "Exploratory; inside the ADR 0011 range 1.7-2.7, so no default moves.",
            "reports/2026-12-21_lab_data/RANGES.md; LAB_2026-12-21.md"),
        "start_delay_s": Provenance(
            "measured", "2026-10 (day not recorded here)",
            "October start delay of 0.5-0.7 s as carried in ADR 0011; today's "
            "recorder missed the first 0.6 s of commands, so it was not re-measured.",
            "docs/decisions/0011-car-randomisation-bounds.md"),
        "start_accel_mps2": Provenance(
            "measured", "2026-10 (day not recorded here); 2026-12-21",
            "October 0.4 +/- 0.1 m/s^2; today throttle 0.40 reached about 0.9 m/s "
            "after 3 s, which agrees. One car, one run today. The 0.40 tape "
            "distance (1.70 m incl. the roll) hints at a faster start; not resolved.",
            "reports/2026-12-21_lab_data/RANGES.md; "
            "docs/decisions/0012-start-and-stop-shaping.md"),
        "stop_decel_mps2": Provenance(
            "measured", "2026-12-21",
            "Rolled about 0.37 m from about 0.9 m/s after the cut (outside tape "
            "and camera size, ac_roll.py), v^2/2d = 1.1 m/s^2. One car, one run, "
            "carpet; the fit depends on the assumed distance to the wall unit.",
            "reports/2026-12-21_lab_data/RANGES.md; LAB_2026-12-21.md"),
        "speed_at_throttle_037_mps": Provenance(
            "measured", "2026-12-21",
            "Throttle 0.37 for 2.47 s moved the car about 0.35-0.40 m; speed "
            "about 0.2 m/s at the end. One run. Not explained by a start delay or "
            "acceleration limit; it sits just above the breakaway.",
            "reports/2026-12-21_lab_data/RANGES.md; LAB_2026-12-21.md"),
        "track_width_edge_to_edge_m": Provenance(
            "measured", "undated (printed mat)",
            "Border-to-border width of the printed track mat.",
            "deepracer-studies perception-horizon design doc section 2.1; "
            "not covered by calibration.md"),
        "track_width_line_centre_m": Provenance(
            "measured", "undated (printed mat)",
            "Distance between the two white lines' centres (the selfcal W).",
            "deepracer-studies perception-horizon design doc section 2.1; "
            "not covered by calibration.md"),
        "track_line_width_m": Provenance(
            "measured", "undated (printed mat)",
            "Painted white line width.",
            "deepracer-studies perception-horizon design doc section 2.1; "
            "not covered by calibration.md"),
        "track_dash_period_m": Provenance(
            "measured", "undated (printed mat)",
            "Yellow centre-dash period.",
            "deepracer-studies perception-horizon design doc section 2.1; "
            "not covered by calibration.md"),
        "urdf_base_to_chassis_m": Provenance(
            "derived", "2026-10-17",
            "base_link -> chassis translation in deepracer_processed.urdf; "
            "the sim's base_pos is the base_link pose.",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "urdf_chassis_to_zed_joint_m": Provenance(
            "derived", "2026-10-17",
            "chassis -> zed_camera_joint translation in "
            "deepracer_processed.urdf.",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "urdf_zed_joint_pitch_rad": Provenance(
            "derived", "2026-10-17",
            "zed_camera_joint's 15 deg down-pitch (rad).",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "urdf_zed_link_to_camera_link_m": Provenance(
            "derived", "2026-10-17",
            "zed_camera_link -> camera_link translation in "
            "deepracer_processed.urdf.",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "camera_link_tilt_deg": Provenance(
            "derived", "2026-10-17",
            "URDF link tilt; camera_offset_T pitches the view up by (link "
            "tilt - total tilt), so the total below horizontal is pitch_deg.",
            f"{_CALIBRATION_DOC}#camera-mount-height"),
        "visible_range_real_m": Provenance(
            "measured", "2026-12-12",
            "Farthest ground-distance bin with lock rate >=0.80 and median "
            "Michelson contrast >=0.30 on real onboard footage (WA0009, "
            "chamfer-registered to the LARA twin); optics/blur-limited, ~4x "
            "below the pixel budget. Distinct from any scan-design radius R.",
            "deepracer-studies runs/perception_horizon/horizon_study.json "
            "(verdict.R_real_m)"),
        "visible_range_pixel_budget_m": Provenance(
            "derived", "2026-12-12",
            "Analytic 2-px budget f * line_width / 2 = 600 * 0.04 / 2 at "
            "640x480.",
            "deepracer-studies runs/perception_horizon/horizon_study.json "
            "(verdict.pixel_budget_m)"),
        "visible_range_render_pooled_m": Provenance(
            "measured", "2026-12-12",
            "Pooled render R with the same detector, identical at 160x120, "
            "320x240 and 640x480 (pooled resolution gain 0.0 m).",
            "deepracer-studies runs/perception_horizon/horizon_study.json "
            "(verdict.R_render_*)"),
        "receding_corridor_gain_m": Provenance(
            "measured", "2026-12-12",
            "Per-track receding-corridor R gain from 160x120 to 320x240 "
            "(+0.5 Canada/Bowtie, +1.0 lab twin, +1.5 H_track).",
            "deepracer-studies runs/perception_horizon/horizon_study.json "
            "(verdict.receding_R_m)"),
        "receding_corridor_max_m": Provenance(
            "measured", "2026-12-12",
            "Best receding-corridor R (lab_twin_stadium at 320x240 and "
            "640x480).",
            "deepracer-studies runs/perception_horizon/horizon_study.json "
            "(verdict.receding_R_m)"),
    }

    def __post_init__(self) -> None:
        """Fail at construction when fields and provenance drift apart."""
        known = {f.name for f in fields(self)}
        have = set(self.PROVENANCE)
        if known != have:
            raise ValueError(
                f"PROVENANCE mismatch: missing {sorted(known - have)}, "
                f"unknown {sorted(have - known)}")
        for name, prov in self.PROVENANCE.items():
            if prov.status not in STATUSES:
                raise ValueError(
                    f"{name}: status {prov.status!r} not in {STATUSES}")

    def record(self, name: str) -> Measurement:
        """One field as a value + provenance pair.

        Args:
            name: Field name of this dataclass.

        Returns:
            The Measurement for that field.

        Raises:
            KeyError: If ``name`` is not a field.
        """
        return Measurement(value=getattr(self, name),
                           provenance=self.provenance(name))

    def provenance(self, name: str) -> Provenance:
        """The provenance record of one field.

        Args:
            name: Field name of this dataclass.

        Returns:
            The Provenance for that field.

        Raises:
            KeyError: If ``name`` is not a field.
        """
        known = {f.name for f in fields(self)}
        if name not in known:
            raise KeyError(f"unknown measurement {name!r}; "
                           f"known: {sorted(known)}")
        return self.PROVENANCE[name]

    def override(self, **changes: Any) -> "CarMeasurements":
        """A modified copy; this instance stays untouched.

        Provenance keeps describing the default value — an override records
        the experiment's choice, not a new measurement.

        Args:
            **changes: Field names mapped to their new values.

        Returns:
            A new CarMeasurements with the fields replaced.

        Raises:
            KeyError: If a name is not a field.
        """
        known = {f.name for f in fields(self)}
        unknown = set(changes) - known
        if unknown:
            raise KeyError(f"unknown measurement(s) {sorted(unknown)}; "
                           f"known: {sorted(known)}")
        return replace(self, **changes)

    def as_dict(self) -> dict[str, Any]:
        """All values as a plain ``{field: value}`` dict.

        Returns:
            A copy of the field values, keyed by field name.
        """
        return dataclasses.asdict(self)


#: The frozen measured default set — the calibrated path's source of truth.
CALIBRATED = CarMeasurements()

_CURRENT: CarMeasurements = CALIBRATED


def current() -> CarMeasurements:
    """The measurement set in effect right now.

    Returns:
        ``CALIBRATED`` unless a ``using()`` block replaced it.
    """
    return _CURRENT


def override(**changes: Any) -> CarMeasurements:
    """A modified copy of ``current()``; the current set stays untouched.

    Args:
        **changes: Field names mapped to their new values.

    Returns:
        A new CarMeasurements with the fields replaced.

    Raises:
        KeyError: If a name is not a field.
    """
    return current().override(**changes)


@contextlib.contextmanager
def using(**changes: Any) -> Iterator[CarMeasurements]:
    """Temporarily make ``current()`` an overridden set; restore on exit.

    Args:
        **changes: Field names mapped to their new values.

    Yields:
        The overridden CarMeasurements in effect inside the block.

    Raises:
        KeyError: If a name is not a field (raised before anything is set).
    """
    global _CURRENT
    overridden = _CURRENT.override(**changes)   # validates before swapping
    previous, _CURRENT = _CURRENT, overridden
    try:
        yield overridden
    finally:
        _CURRENT = previous


@dataclass(frozen=True)
class CarCameraConfig:
    """Resolved stage kwargs for the calibrated car/camera configuration.

    Attributes:
        env: CameraEnvironment kwargs (FOV, tilt, decision cadence).
        camera_dr: DomainRandomizationCamera kwargs (lens, jitter, mount
            height, stalls).
        action_dr: DomainRandomizationActions kwargs (latency, drops,
            steering asymmetry, throttle curve).
    """

    env: dict
    camera_dr: dict
    action_dr: dict


def real_steer_curve(ms: CarMeasurements | None = None) -> tuple[tuple[float, float], ...]:
    """The measured steering response, ready for ``steer_curve``.

    Args:
        ms: Measurement set to read, or None for ``current()``.

    Returns:
        Knots ``((command, degrees), ...)``, + = left.
    """
    return (current() if ms is None else ms).real_steer_curve


def calibrated(ms: CarMeasurements | None = None) -> CarCameraConfig:
    """Resolve the calibrated stage kwargs from a measurement set.

    Args:
        ms: Measurement set to resolve from, or None for ``current()``.

    Returns:
        CarCameraConfig with fresh dicts splattable into the three stages.
    """
    m = current() if ms is None else ms
    env = {
        "fov": m.render_fov_deg,
        "camera_tilt_deg": m.pitch_deg,
        "control_dt_s": m.control_dt_s,
        "frame_interval_s": m.frame_interval_s,
    }
    camera_dr = {
        "distortion": m.distortion_zero_mean_k,
        "camera_jitter": {
            "pitch_deg": m.pitch_jitter_deg,
            "pos_m": m.pos_jitter_m,
            "fov_deg": tuple(m.fov_crop_range_deg),
        },
        "camera_mount_height_m": m.camera_height_delta_m,
        "camera_stall_p": m.camera_stall_p,
        "camera_stall_dur": tuple(m.camera_stall_dur_s),
    }
    action_dr = {
        "latency_ms": tuple(m.latency_ms),
        "latency_jitter_ms": m.latency_jitter_ms,
        "decision_drop": m.decision_drop,
        "steer_asym_ratio_range": tuple(m.steer_asym_ratio_range),
        "steer_asym_trim": m.steer_asym_trim,
        "steer_asym_symmetric_frac": m.steer_asym_symmetric_frac,
        "throttle_scale": m.throttle_scale,
        "throttle_deadband": m.throttle_deadband,
    }
    return CarCameraConfig(env=env, camera_dr=camera_dr, action_dr=action_dr)


def generic() -> CarCameraConfig:
    """The uncalibrated preset: empty kwargs, so stages keep their defaults.

    Returns:
        CarCameraConfig with empty dicts (fov 90, 5 deg tilt, 0.02 s control
        period, no calibrated DR knob), for experiments that assume the
        generic DeepRacer defaults.
    """
    return CarCameraConfig(env={}, camera_dr={}, action_dr={})
