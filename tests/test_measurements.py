"""Contracts of deepracer_genesis/measurements.py, the measured-value source.

Guards the single source of truth: every field carries a valid provenance
record whose calibration.md anchor exists, the pinned values match the doc,
override()/using() change values explicitly and restore, the calibrated
config (and examples/camera.py) resolve from the module, and generic() keeps
the uncalibrated simulator defaults reachable.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from deepracer_genesis import measurements
from deepracer_genesis.experiment import run
from examples import camera as camera_example
from examples.camera import CameraCarCalibrated

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_MD = (ROOT / "docs" / "reference" / "calibration.md").read_text()
# the doc uses the unicode minus in fitted coefficients
CALIBRATION_ASCII = CALIBRATION_MD.replace("\u2212", "-")


def _md_anchors() -> set[str]:
    """GitHub-style heading slugs of calibration.md.

    Returns:
        The set of anchor names every ``#section`` link can target.
    """
    slugs = set()
    for line in CALIBRATION_MD.splitlines():
        m = re.match(r"^#+\s+(.*)", line)
        if m:
            slug = re.sub(r"[^\w\s-]", "", m.group(1).strip().lower())
            slugs.add(re.sub(r"\s+", "-", slug))
    return slugs


def test_every_field_has_valid_provenance():
    known = {f.name for f in dataclasses.fields(measurements.CarMeasurements)}
    assert known == set(measurements.CarMeasurements.PROVENANCE)
    for name in known:
        prov = measurements.CALIBRATED.provenance(name)
        assert prov.status in measurements.STATUSES, name
        assert prov.session and prov.method and prov.source, name


def test_calibration_md_anchors_exist():
    anchors = _md_anchors()
    checked = 0
    for name, prov in measurements.CarMeasurements.PROVENANCE.items():
        if not prov.source.startswith("docs/reference/calibration.md#"):
            continue
        checked += 1
        anchor = prov.source.split("#", 1)[1]
        assert anchor in anchors, f"{name}: #{anchor} not a heading slug"
    assert checked >= 25      # most values are documented in the md


def test_values_match_calibration_doc():
    ms = measurements.CALIBRATED
    # camera
    assert ms.vfov_centre_deg == 43.6 and ms.vfov_edge_deg == 47.2
    assert ms.hfov_deg == 64.8
    assert ms.render_fov_deg == 52.0 and ms.fov_crop_range_deg == (38.0, 52.0)
    assert ms.pitch_deg == 12.3 and ms.pitch_jitter_deg == 3.0
    assert ms.lens_height_m == 0.135 and ms.camera_height_delta_m == -0.025
    assert (ms.fisheye_f_px, ms.fisheye_k1, ms.fisheye_k2) == (600.0, -0.157, -0.058)
    assert ms.image_hw == (480, 640)
    assert ms.distortion_barrel_k == 0.29 and ms.distortion_zero_mean_k == 0.15
    # timing
    assert ms.control_dt_s == 0.11 and ms.frame_interval_s == 0.11
    assert ms.latency_ms == (30.0, 90.0)
    assert ms.latency_jitter_ms == 15.0 and ms.decision_drop == 0.10
    assert ms.camera_stall_p == 0.1 and ms.camera_stall_dur_s == (1.0, 1.5)
    # actuation
    assert ms.throttle_scale == 0.45 and ms.throttle_deadband == 0.35
    assert ms.throttle_law_coeffs == (-1.2, 2.2)
    assert ms.steer_asym_ratio_range == (1.0 / 1.7, 1.7)
    assert ms.steer_asym_trim == 0.12 and ms.steer_asym_symmetric_frac == 0.2
    # track (printed mat) and the URDF mount chain
    assert (ms.track_width_edge_to_edge_m, ms.track_width_line_centre_m,
            ms.track_line_width_m, ms.track_dash_period_m) == (0.74, 0.70,
                                                               0.04, 0.386)
    assert ms.urdf_base_to_chassis_m == (0.0, 0.0, 0.023249)
    assert ms.urdf_chassis_to_zed_joint_m == (0.091711, 0.0, 0.080023)
    assert ms.urdf_zed_joint_pitch_rad == 0.2618
    assert ms.urdf_zed_link_to_camera_link_m == (0.044755, 0.0, 0.04)
    assert ms.camera_link_tilt_deg == 15.0
    # measured visible range (horizon study, 2026-12-12)
    assert ms.visible_range_real_m == 3.0
    assert ms.visible_range_pixel_budget_m == 12.0
    assert ms.visible_range_render_pooled_m == 1.5
    assert ms.receding_corridor_gain_m == (0.5, 1.5)
    assert ms.receding_corridor_max_m == 4.0
    # the doc really carries the pinned measurement strings
    for needle in ("43.6", "47.2", "64.8", "12.3", "13.5 cm", "-0.025",
                   "600 px", "-0.157", "-0.058", "0.29", "0.11", "0.35",
                   "0.45", "1.7", "0.12"):
        assert needle in CALIBRATION_ASCII, needle


def test_statuses_match_the_doc_for_known_values():
    prov = measurements.CarMeasurements.PROVENANCE
    assert prov["vfov_centre_deg"].status == "measured"
    assert prov["camera_height_delta_m"].status == "derived"
    assert prov["control_dt_s"].status == "choice"
    assert prov["latency_ms"].status == "placeholder"
    assert prov["throttle_deadband"].status == "measured"
    assert prov["steer_asym_trim"].status == "placeholder"
    assert prov["visible_range_real_m"].status == "measured"
    assert prov["vfov_centre_deg"].uncertainty == 1.0
    assert prov["pitch_deg"].uncertainty == 0.3


def test_record_pairs_value_and_provenance():
    rec = measurements.CALIBRATED.record("pitch_deg")
    assert rec.value == 12.3
    assert rec.provenance.status == "measured"
    with pytest.raises(KeyError):
        measurements.CALIBRATED.provenance("not_a_field")


def test_override_returns_modified_copy():
    before = measurements.current()
    ms = measurements.override(pitch_deg=9.9, throttle_scale=0.6)
    assert ms.pitch_deg == 9.9 and ms.throttle_scale == 0.6
    # the default and the frozen set are untouched
    assert measurements.current() is before
    assert before.pitch_deg == 12.3
    assert measurements.CALIBRATED.throttle_scale == 0.45
    with pytest.raises(KeyError):
        measurements.override(no_such_value=1.0)


def test_using_changes_current_and_restores():
    with measurements.using(pitch_deg=10.0) as inside:
        assert inside.pitch_deg == 10.0
        assert measurements.current().pitch_deg == 10.0
        with measurements.using(pitch_deg=11.0):       # nests
            assert measurements.current().pitch_deg == 11.0
        assert measurements.current().pitch_deg == 10.0
    assert measurements.current().pitch_deg == 12.3
    assert measurements.current() is measurements.CALIBRATED
    # restored even when the block raises; bad names never swap anything
    with pytest.raises(ZeroDivisionError):
        with measurements.using(control_dt_s=0.05):
            assert measurements.current().control_dt_s == 0.05
            raise ZeroDivisionError
    assert measurements.current().control_dt_s == 0.11
    with pytest.raises(KeyError):
        with measurements.using(bogus=1):
            pass
    assert measurements.current() is measurements.CALIBRATED


def test_calibrated_config_resolves_from_current():
    cfg = measurements.calibrated()
    assert cfg.env == {"fov": 52.0, "camera_tilt_deg": 12.3,
                       "control_dt_s": 0.11, "frame_interval_s": 0.11}
    assert cfg.camera_dr["distortion"] == 0.15
    assert cfg.camera_dr["camera_jitter"] == {"pitch_deg": 3.0, "pos_m": 0.005,
                                              "fov_deg": (38.0, 52.0)}
    assert cfg.camera_dr["camera_mount_height_m"] == -0.025
    assert cfg.camera_dr["camera_stall_p"] == 0.1
    assert cfg.camera_dr["camera_stall_dur"] == (1.0, 1.5)
    assert cfg.action_dr["latency_ms"] == (30.0, 90.0)
    assert cfg.action_dr["decision_drop"] == 0.10
    assert cfg.action_dr["throttle_scale"] == 0.45
    assert cfg.action_dr["throttle_deadband"] == 0.35
    with measurements.using(render_fov_deg=50.0):
        assert measurements.calibrated().env["fov"] == 50.0
    assert measurements.calibrated().env["fov"] == 52.0
    # an explicit set resolves too, without touching current()
    ms = measurements.override(pitch_deg=9.0)
    assert measurements.calibrated(ms).env["camera_tilt_deg"] == 9.0
    assert measurements.calibrated().env["camera_tilt_deg"] == 12.3


def test_generic_config_keeps_sim_defaults():
    cfg = measurements.generic()
    assert cfg.env == {} and cfg.camera_dr == {} and cfg.action_dr == {}


def test_camera_car_calibrated_resolves_from_measurements():
    spec = run(CameraCarCalibrated, build_only=True)
    spec.validate()
    ms = measurements.CALIBRATED
    assert spec.env.fov == ms.render_fov_deg == 52.0
    assert spec.env.camera_tilt_deg == ms.pitch_deg == 12.3
    assert spec.env.control_dt_s == ms.control_dt_s == 0.11
    assert spec.env.frame_interval_s == ms.frame_interval_s == 0.11
    aug = spec.obs_dr.image_aug
    assert aug["distortion"] == ms.distortion_zero_mean_k
    assert aug["camera_stall_p"] == ms.camera_stall_p
    assert aug["camera_stall_dur"] == (1.0, 1.5)
    assert spec.obs_dr.camera_jitter == {
        "pitch_deg": ms.pitch_jitter_deg, "pos_m": ms.pos_jitter_m,
        "fov_deg": ms.fov_crop_range_deg,
        "height_m": (ms.camera_height_delta_m, ms.camera_height_delta_m)}
    adr = spec.action_dr
    assert adr.latency_ms == tuple(ms.latency_ms)
    assert adr.latency_jitter_ms == ms.latency_jitter_ms
    assert adr.decision_drop == ms.decision_drop
    assert adr.steer_asym_ratio_range == pytest.approx(ms.steer_asym_ratio_range)
    assert adr.steer_asym_trim == ms.steer_asym_trim
    assert adr.steer_asym_symmetric_frac == ms.steer_asym_symmetric_frac
    assert adr.throttle_scale == ms.throttle_scale
    assert adr.throttle_deadband == ms.throttle_deadband


def test_override_reaches_the_calibrated_example_end_to_end():
    with measurements.using(pitch_deg=10.0, throttle_scale=0.6):
        spec = run(CameraCarCalibrated, build_only=True)
        assert spec.env.camera_tilt_deg == 10.0
        assert spec.action_dr.throttle_scale == 0.6
    spec = run(CameraCarCalibrated, build_only=True)
    assert spec.env.camera_tilt_deg == 12.3
    assert spec.action_dr.throttle_scale == 0.45


def test_example_constants_alias_measurements():
    ms = measurements.CALIBRATED
    assert camera_example.STEER_ASYM_RATIO == ms.steer_asym_ratio_range
    assert camera_example.STEER_ASYM_TRIM == ms.steer_asym_trim
    assert camera_example.CAMERA_HEIGHT_DELTA_M == ms.camera_height_delta_m
    assert camera_example.THROTTLE_SCALE == ms.throttle_scale
    assert camera_example.THROTTLE_DEADBAND == ms.throttle_deadband
    assert camera_example.CAMERA_STALL_P == ms.camera_stall_p
    assert camera_example.CAMERA_STALL_DUR == ms.camera_stall_dur_s
