"""The camera overlay: lens geometry, sign conventions per CNN, fit, rendering."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch

from deepracer_genesis import measurements
from deepracer_genesis.analysis.overlay import GroundCamera
from deepracer_genesis.analysis.overlay import OverlayRenderer
from deepracer_genesis.analysis.overlay import SessionCalibration
from deepracer_genesis.analysis.overlay import decode_mask
from deepracer_genesis.analysis.overlay import decode_output
from deepracer_genesis.analysis.overlay import fit_mount
from deepracer_genesis.analysis.overlay.__main__ import main
from deepracer_genesis.analysis.overlay.checks import warnings_for
from deepracer_genesis.analysis.overlay.heads import LAYOUTS
from deepracer_genesis.analysis.overlay.heads import SCAN_AZIMUTHS
from deepracer_genesis.analysis.overlay.heads import SCAN_ORIGIN_M
from deepracer_genesis.analysis.overlay.heads import SCAN_RADIUS_M
from deepracer_genesis.analysis.overlay.heads import WAYPOINT_DISTANCES_M
from deepracer_genesis.envs.track import MultiTrack
from deepracer_genesis.perception.schema import SCHEMAS

HALF_WIDTH = 0.35
FLOOR = np.array([[x, y] for x in (0.5, 0.8, 1.2, 2.0, 3.0) for y in (-0.3, 0.0, 0.3)])


def _state_output(lateral=0.0, heading=0.0, curv1=0.0, curv3=0.0):
    """Builds a 7-channel output from physical values."""
    return [lateral / HALF_WIDTH, heading / math.pi, 0.25, 0.0, 0.0,
            curv1 / 2.5, curv3 / 2.5]


def _straight_waypoints(offset=0.0):
    return [0.25, *(d / 3 for d in WAYPOINT_DISTANCES_M), *([offset / 3] * 6), 0.0]


# --- camera -----------------------------------------------------------------

def test_lens_reproduces_the_measured_field_of_view():
    camera = GroundCamera.measured()
    ms = measurements.current()
    for half_px, fov in ((320, ms.hfov_deg), (240, ms.vfov_edge_deg)):
        angle = math.radians(fov / 2)
        edge = camera.focal_px * camera.image_radius(angle)
        assert edge == pytest.approx(half_px, abs=1.5)


def test_projection_matches_opencv_fisheye():
    camera = GroundCamera.measured()
    pitch = math.radians(camera.pitch_deg)
    ahead = FLOOR[:, 0] - camera.forward_m
    points = np.column_stack([
        -FLOOR[:, 1],
        camera.height_m * math.cos(pitch) - ahead * math.sin(pitch),
        camera.height_m * math.sin(pitch) + ahead * math.cos(pitch)])
    matrix = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    lens = np.array([camera.k1, camera.k2, 0, 0])
    expected, _ = cv2.fisheye.projectPoints(points[:, None], np.zeros(3), np.zeros(3),
                                            matrix, lens)
    np.testing.assert_allclose(camera.project(FLOOR), expected[:, 0], atol=1e-6)


@pytest.mark.parametrize("fisheye", [True, False])
def test_projection_round_trip(fisheye):
    base = GroundCamera.measured(pitch_deg=10.0, height_m=0.16)
    camera = GroundCamera(**{**vars(base), "fisheye": fisheye}).resized(960)
    np.testing.assert_allclose(camera.to_floor(camera.project(FLOOR)), FLOOR, atol=1e-6)


def test_left_is_left_and_far_is_up():
    left, right, far = GroundCamera.measured().project([[1, 0.2], [1, -0.2], [2, 0]])
    assert left[0] < 320 < right[0]
    assert far[1] < left[1]


def test_points_past_the_fold_do_not_reappear():
    camera = GroundCamera.measured()
    # Steep side rays, far outside the 65 degree view, at a depth in front.
    pixels = camera.project([[camera.forward_m + 0.2, y] for y in (0.5, 1, 3, 10)])
    assert not camera.visible(pixels).any()
    assert np.isnan(pixels[-1]).all()
    assert np.isnan(camera.project([[-1.0, 0.0]])).all()
    corner = math.hypot(320, 240) / camera.focal_px
    assert camera.image_radius(camera.max_angle) > corner


def test_sky_has_no_floor_point():
    assert np.isnan(GroundCamera.measured().to_floor([[320, 10]])).all()


# --- heads against simulator geometry -----------------------------------------

def _steady_corner(track, sign):
    """Finds where the road ahead bends with the most constant curvature."""
    starts = torch.arange(0.0, float(track.total_len[0]), 0.1)
    kappa = torch.stack([track.curvature_ahead(
        s[None], (0.1, 0.3, 0.5, 0.7, 0.9, 1.0), dir_sign=sign)[0] for s in starts])
    spread = kappa.max(dim=1).values - kappa.min(dim=1).values
    spread[kappa.abs().min(dim=1).values < 0.4] = math.inf
    assert torch.isfinite(spread).any()
    return starts[spread.argmin()][None]


@pytest.mark.parametrize("dir_sign", [1.0, -1.0])
@pytest.mark.parametrize("lateral,heading", [(0.15, 0.2), (-0.1, -0.25)])
def test_state_head_draws_the_simulators_centreline(dir_sign, lateral, heading):
    track = MultiTrack(["reinvent_base"], num_envs=1, device="cpu")
    sign = torch.tensor([dir_sign])
    arc = _steady_corner(track, sign)
    road = track.lookahead_points_m(arc, [0.0, 0.05, 0.4, 0.8], dir_sign=sign)
    road = road[0].double().numpy()
    along = math.atan2(*(road[1] - road[0])[::-1])
    # envs/base_env.py: lateral + is left of, and heading + turned left from,
    # the driving direction.
    car = road[0] + lateral * np.array([-math.sin(along), math.cos(along)])
    yaw = along + heading
    truth = (road - car) @ np.array([[math.cos(yaw), -math.sin(yaw)],
                                     [math.sin(yaw), math.cos(yaw)]])
    curvature = [float(k) for k in track.curvature_ahead(arc, (1.0, 1.0), sign)[0]]

    def worst_gap(lateral, heading, curvature):
        belief = decode_output(_state_output(lateral, heading, *curvature), HALF_WIDTH)
        gaps = np.linalg.norm(belief.path_xy[:, None] - truth[None], axis=2)
        return gaps.min(axis=0).max()

    assert worst_gap(lateral, heading, curvature) < 0.05
    assert worst_gap(-lateral, heading, curvature) > 0.1
    assert worst_gap(lateral, -heading, curvature) > 0.1
    assert worst_gap(lateral, heading, [-k for k in curvature]) > 0.1


def test_state_signs():
    left_of_centre = decode_output(_state_output(lateral=0.2), HALF_WIDTH)
    assert left_of_centre.path_xy[0] == pytest.approx([0.0, -0.2])
    pointing_left = decode_output(_state_output(heading=0.3), HALF_WIDTH)
    assert pointing_left.path_xy[-1, 1] < 0
    bends_left = decode_output(_state_output(curv1=0.5, curv3=0.5), HALF_WIDTH)
    assert bends_left.path_xy[-1, 1] > 0


def test_waypoints_are_forward_then_left():
    belief = decode_output(_straight_waypoints(offset=0.3), HALF_WIDTH)
    np.testing.assert_allclose(belief.waypoints_xy[:, 0], WAYPOINT_DISTANCES_M)
    np.testing.assert_allclose(belief.waypoints_xy[:, 1], 0.3)
    assert belief.speed_mps == pytest.approx(1.0)


@pytest.mark.parametrize("extra", [(), (0.0, 0.0)])
def test_scan_rays_land_on_the_lane_edges(extra):
    # Car 0.1 m left of centre in a straight lane: the left edge is closer.
    edges = np.where(SCAN_AZIMUTHS > 0, HALF_WIDTH - 0.1, HALF_WIDTH + 0.1)
    reach = edges / np.abs(np.sin(SCAN_AZIMUTHS))
    hit = reach <= SCAN_RADIUS_M
    red = np.minimum(reach, SCAN_RADIUS_M) / SCAN_RADIUS_M
    belief = decode_output([0.1 / HALF_WIDTH, 0, 0, 0, 0, *red,
                            *np.where(hit, 4.0, -4.0), *extra], HALF_WIDTH)
    np.testing.assert_array_equal(belief.ray_hit, hit)
    assert belief.ray_xy[-1, 1] == pytest.approx(HALF_WIDTH - 0.1)
    assert belief.ray_xy[0, 1] == pytest.approx(-(HALF_WIDTH + 0.1))
    assert np.hypot(belief.ray_xy[7, 0] - SCAN_ORIGIN_M, belief.ray_xy[7, 1]
                    ) == pytest.approx(SCAN_RADIUS_M)


def test_layouts_match_the_exported_schemas():
    for schema in SCHEMAS.values():
        layout = LAYOUTS[schema.channel_count]
        assert [(c.name, c.scale, c.mean) for c in layout] == [
            (c.name, c.scale, c.mean) for c in schema.channels]


def test_unknown_output_is_refused():
    with pytest.raises(ValueError, match="no known CNN"):
        decode_output([0.0] * 5, HALF_WIDTH)
    with pytest.raises(ValueError, match="layout has 7"):
        decode_output([0.0] * 6, HALF_WIDTH, LAYOUTS[7])


# --- session calibration --------------------------------------------------------

def test_fit_recovers_pitch_and_height_from_noisy_clicks():
    truth = GroundCamera(**{**vars(GroundCamera.measured(
        pitch_deg=9.5, height_m=0.158)), "forward_m": 0.0})
    tape = np.array([[x, y] for x in (0.3, 0.6, 1.0, 1.5) for y in (-0.2, 0.0, 0.2)])
    yaw = math.radians(2.0)
    seen = tape @ np.array([[math.cos(yaw), -math.sin(yaw)],
                            [math.sin(yaw), math.cos(yaw)]])
    pixels = truth.project(seen)
    exact = fit_mount(pixels, tape)
    assert (exact.pitch_deg, exact.height_m, exact.yaw_deg) == pytest.approx(
        (9.5, 0.158, 2.0), abs=1e-4)

    noise = np.random.default_rng(0).normal(0, 1.0, pixels.shape)
    noisy = fit_mount(pixels + noise, tape)
    assert noisy.pitch_deg == pytest.approx(9.5, abs=0.3)
    assert noisy.height_m == pytest.approx(0.158, abs=0.003)
    assert 0.5 < noisy.rms_px < 2.5


def test_fit_needs_three_points():
    with pytest.raises(ValueError, match="at least 3"):
        fit_mount([[320, 300], [320, 250]], [[0.5, 0], [1, 0]])


def test_session_json_round_trip_and_defaults(tmp_path):
    path = tmp_path / "session.json"
    path.write_text('{"pitch_deg": 11.5}')
    session = SessionCalibration.load(path)
    assert session.status == "estimated"
    assert session.camera().pitch_deg == 11.5
    assert session.height_m == measurements.current().lens_height_m
    assert session.half_width_m == HALF_WIDTH
    session.save(path)
    assert SessionCalibration.load(path) == session


# --- warnings -------------------------------------------------------------------

@pytest.mark.parametrize("output,expected", [
    (_state_output(), []),
    (_state_output(lateral=0.4), ["CAR OFF TRACK (LEFT)"]),
    (_state_output(heading=-1.2), ["PATH OFF FRAME (LEFT)"]),
    (_straight_waypoints(), []),
    (_straight_waypoints(offset=0.6), ["CAR OFF TRACK (RIGHT)"]),
    ([0.25, 0.2, 0.4, 0.3, 0.5, 0.6, 0.7, *[0.0, 0.1, -0.1, 0.1, 0.0, 0.0], 0.0],
     ["IMPOSSIBLE ROAD SHAPE"]),
    ([0] * 5 + [1.3] * 16 + [-5] * 16, ["SCAN OUT OF RANGE", "NO EDGE SEEN"]),
])
def test_warnings(output, expected):
    belief = decode_output(output, HALF_WIDTH)
    found = warnings_for(belief, GroundCamera.measured())
    assert found == expected


def test_jump_and_frozen_warnings():
    renderer = OverlayRenderer(width=320)
    frame = np.zeros((480, 640, 3), np.uint8)
    here, there = _straight_waypoints(), _straight_waypoints(offset=0.5)

    def show(output, time_s):
        belief = decode_output(output, HALF_WIDTH)
        return renderer.render(frame, belief, time_s, output=output)[1]["warnings"]

    assert show(here, 0.0) == []
    assert "JUMPED 0.5 m" in show(there, 0.07)
    assert show(here, 2.0) == []      # after a long gap there is nothing to compare
    # Fourth-decimal flicker, as logged in the frozen K02 run, still counts.
    repeats = [show([v + 1e-4 * (i % 2) for v in here], 2.0 + 0.07 * i)
               for i in range(1, 11)]
    assert repeats[-1] == ["CNN OUTPUT FROZEN"]
    assert repeats[-2] == []


# --- rendering ------------------------------------------------------------------

OUTPUTS = {
    "state": _state_output(0.1, 0.1, 0.3, 0.3),
    "waypoints": _straight_waypoints(0.05),
    "scan": [0] * 5 + [0.4] * 16 + [3] * 8 + [-3] * 8,
}


@pytest.mark.parametrize("kind", [*OUTPUTS, "mask"])
def test_render_is_deterministic_and_draws_something(kind):
    frame = np.full((480, 640, 3), 90, np.uint8)
    if kind == "mask":
        belief = decode_mask(np.eye(120, 160), HALF_WIDTH)
    else:
        belief = decode_output(OUTPUTS[kind], HALF_WIDTH)
    first, record = OverlayRenderer().render(frame, belief, 0.0, steer=0.5)
    again, _ = OverlayRenderer().render(frame, belief, 0.0, steer=0.5)
    np.testing.assert_array_equal(first, again)
    assert first.shape == (720 + 72, 960, 3)
    assert (first[150:720] != 90).any()     # below the legend, on the road
    assert (frame == 90).all()              # the input frame is left alone
    assert record["kind"] == kind
    json.dumps(record)


def test_uncalibrated_session_is_stated_on_the_image():
    frame = np.full((480, 640, 3), 90, np.uint8)
    belief = decode_output(_state_output(), HALF_WIDTH)
    default = SessionCalibration.default()
    fitted = SessionCalibration(default.pitch_deg, default.height_m, HALF_WIDTH,
                                status="fitted")
    corner = np.s_[10:40, 560:950]
    plain, _ = OverlayRenderer(fitted).render(frame, belief, 0.0)
    warned, _ = OverlayRenderer(default).render(frame, belief, 0.0)
    assert (plain[corner] == 90).all()
    assert (warned[corner] != 90).any()


def test_command_line_renders_a_run_and_fits_a_session(tmp_path):
    run = tmp_path / "run"
    (run / "frames").mkdir(parents=True)
    with (run / "perception.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_ns", "frame_idx", "cnn_json", "cmd_steer"])
        for i in range(3):
            cv2.imwrite(str(run / "frames" / f"f_{i:06d}.jpg"),
                        np.full((480, 640, 3), 90, np.uint8))
            writer.writerow([i * 70_000_000, i, json.dumps(_state_output()), 0.1 * i])

    camera = GroundCamera.measured(pitch_deg=11.0, height_m=0.15)
    points = tmp_path / "points.csv"
    with points.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["u", "v", "ahead_m", "left_m"])
        for ahead, left in ((0.4, 0.1), (0.7, -0.1), (1.0, 0.1), (1.5, 0.0)):
            u, v = camera.project([[ahead + camera.forward_m, left]])[0]
            writer.writerow([u, v, ahead, left])
    session = tmp_path / "session.json"
    main(["fit", str(points), "--out", str(session)])
    assert json.loads(session.read_text())["height_m"] == pytest.approx(0.15, abs=1e-5)

    out = tmp_path / "out"
    main(["render", str(run), "--out", str(out), "--session", str(session),
          "--frames", "1", "2"])
    assert {p.name for p in out.iterdir()} == {
        "run_f000001.png", "run_f000002.png", "run.json"}
    records = json.loads((out / "run.json").read_text())
    assert records["2"]["calibration"] == "fitted"


def test_import_stays_light():
    code = ("import sys, deepracer_genesis.analysis.overlay; "
            "print([m for m in ('torch', 'genesis', 'imageio', 'pandas', 'matplotlib')"
            " if m in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, check=True)
    assert result.stdout.strip() == "[]"
