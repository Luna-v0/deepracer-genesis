"""Check combined appearance DR and offline real-frame diagnostics."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from deepracer_genesis.analysis.overlay.camera import GroundCamera
from experiments.campaign.s3_queue import jobs
from experiments.perception.real_look import lens_heads
from experiments.perception.real_look.real_bend_check import (
    Dash,
    bend_scores,
    lateral_errors,
    yellow_dashes,
)


@pytest.mark.parametrize("arm", ("alldr", "alldr_geo"))
def test_combined_effects_use_clean_parts_and_sensor_last(
    monkeypatch, arm: str
) -> None:
    images = torch.zeros((1, 4, 3, 2, 2))
    labels = torch.ones((1, 4, 2, 2), dtype=torch.long)
    calls = []

    def classify(clean: Tensor) -> Tensor:
        assert clean is images
        calls.append("labels")
        return labels

    def paint(clean: Tensor, parts: Tensor) -> Tensor:
        assert clean is images and parts is labels
        calls.append("paint")
        return clean + 1

    def floor(painted: Tensor, parts: Tensor) -> Tensor:
        assert painted.eq(1).all() and parts is labels
        calls.append("floor")
        return painted + 1

    def sensor(floored: Tensor, settings: dict) -> Tensor:
        assert floored.eq(2).all() and settings is lens_heads.SENSOR
        calls.append("sensor")
        return floored + 1

    for name, function in (
        ("part_labels", classify),
        ("_paint", paint),
        ("_floor", floor),
        ("apply_image_aug", sensor),
    ):
        monkeypatch.setattr(lens_heads, name, function)
    rgb, auxiliary = lens_heads.appearance(images, arm)
    assert rgb.eq(3).all() and auxiliary is None
    assert calls == ["labels", "paint", "floor", "sensor"]
    untouched, _ = lens_heads._input(
        np.zeros((1, 4, 2, 2, 3), np.uint8), None, "cpu", arm
    )
    assert untouched.eq(0).all() and len(calls) == 4


def test_geometry_groups_have_equal_draws_and_new_jobs_only_train() -> None:
    bounds = np.array([0, 20, 120, 340])
    rng = np.random.default_rng(3)
    total = np.zeros(3, dtype=int)
    for step in range(3):
        picked = lens_heads.mixed_picks(rng, bounds, 128, step)
        assert len(picked) == 128
        counts = np.histogram(picked, bins=bounds)[0]
        assert sorted(counts) == [42, 43, 43]
        total += counts
    np.testing.assert_equal(total, [128, 128, 128])
    assert Counter(job.args[0] for job in jobs(("s4all",))) == {
        "alldr": 3,
        "alldr_geo": 3,
    }
    assert all(job.artifact == "metrics.json" for job in jobs(("s4all",)))


def test_mixed_arm_uses_base_validation_and_loads_all_three_corpora(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        lens_heads, "policy_split", lambda: {"train": ("train",), "held-out": ("held",)}
    )
    monkeypatch.setattr(lens_heads, "ROOT", tmp_path)
    monkeypatch.setattr(lens_heads, "completed", lambda root, job, artifact: root / job)
    monkeypatch.setattr(
        lens_heads, "Frames", lambda path, arm, geometry: (path, geometry)
    )
    train = lens_heads._data("alldr_geo", "train")
    assert list(train) == ["base/train", "lens/train", "mount/train"]
    assert [geometry for _, geometry in train.values()] == ["base", "lens", "mount"]
    assert lens_heads._data("alldr_geo", "held-out") == {
        "held": (tmp_path / "corpus/base/held-out/held", "base")
    }


def test_near_and_opposite_have_separate_denominators() -> None:
    rows = [
        {"bend_far": "left", "bend_near": "straight"},
        {"bend_far": "right", "bend_near": "right"},
        {"bend_far": "left", "bend_near": ""},
    ]
    assert bend_scores(rows, np.array([0, 1, 1])) == {
        "far_correct": 1,
        "far_total": 3,
        "far_opposite": 1,
        "near_correct": 1,
        "near_total": 2,
    }


def test_dash_reference_uses_only_projected_supported_depths() -> None:
    image = np.zeros((480, 640, 3), np.uint8)
    image[300:320, 310:330] = (0, 220, 255)
    image[100:118, 310:330] = (0, 220, 255)  # excluded above fixed search row
    image[440:480, 310:330] = (0, 220, 255)  # clipped at frame bottom
    camera = GroundCamera(510, -0.12, 0, 12.3, 0.135, 0.0, 640, 480)
    dashes = yellow_dashes(image, camera)
    assert len(dashes) == 1
    dash = dashes[0]
    middle = dash.forward.mean()
    points = np.array([[middle, 0.1], [dash.forward[-1] + 0.001, 0]])
    errors = lateral_errors(points, dashes)
    assert errors[0] == pytest.approx(0.1, abs=1e-6) and errors[1] is None
    duplicate = Dash(dash.contour, dash.forward, dash.lateral + 0.2)
    assert lateral_errors(points, (*dashes, duplicate)) == [None, None]
