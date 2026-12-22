"""Exercise colour preprocessing through the three camera input paths."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from deepracer_genesis.perception.model import load_checkpoint
from experiments.campaign import s3_queue
from experiments.campaign.jobs import read_record, write_record
from experiments.perception.real_look import lens_heads
from experiments.perception.real_look.colour_quantization import preprocess_colour


class CameraProbe(nn.Module):
    """Capture the tensor the CNN receives while retaining a trainable output."""

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(kwargs.get("n_targets", 10)))
        self.last: Tensor | None = None

    def forward(self, frames: Tensor) -> Tensor:
        self.last = frames.detach().clone()
        return self.bias.expand(len(frames), -1)


def test_colour_levels_and_luminance() -> None:
    rgb = (torch.arange(256, dtype=torch.float32) / 255).expand(3, 1, 256)
    poster = preprocess_colour(rgb, "poster4")
    torch.testing.assert_close(poster.unique(), torch.arange(4) / 3)
    torch.testing.assert_close(
        poster[0, 0, [42, 43, 127, 128, 212, 213]], torch.tensor([0, 1, 1, 2, 2, 3]) / 3
    )
    primaries = torch.eye(3).reshape(3, 1, 3)
    gray = preprocess_colour(primaries, "gray")
    expected = torch.tensor([0.299, 0.587, 0.114]).expand_as(gray)
    torch.testing.assert_close(gray, expected)
    for arm in (
        "base",
        "low",
        "high",
        "strip",
        "paint",
        "lens",
        "mount",
        "sensor",
        "floor",
        "partmap",
    ):
        assert preprocess_colour(rgb, arm) is rgb


@pytest.mark.parametrize("arm", ("base", "poster4", "gray"))
def test_colour_used_for_training_sim_and_real(tmp_path: Path, monkeypatch, arm: str):
    rng = np.random.default_rng(712)
    rgb = np.broadcast_to(
        rng.integers(256, size=(4, 1, 1, 3), dtype=np.uint8), (4, 120, 160, 3)
    ).copy()
    np.save(tmp_path / "low.npy", rgb)
    np.save(tmp_path / "lookup.npy", np.arange(4).reshape(1, 4))
    np.save(tmp_path / "target.npy", np.zeros((1, 10), dtype=np.float32))
    frames = lens_heads.Frames(tmp_path, arm)
    normalized = torch.from_numpy(rgb).movedim(-1, 1).float().unsqueeze(0) / 255
    expected = preprocess_colour(normalized, arm).flatten(1, 2)
    monkeypatch.setattr(lens_heads, "PerceptionCNN", CameraProbe)
    model = lens_heads.train([frames], arm, 0, "cpu", steps=1, batch_size=1)
    torch.testing.assert_close(model.last, expected)

    lens_heads.evaluate(model, {"held": frames}, "cpu", tmp_path, arm=arm)
    torch.testing.assert_close(model.last, expected)
    if arm == "base":
        lens_heads.evaluate(model, {"held": frames}, "cpu", tmp_path, arm="sensor")
        torch.testing.assert_close(model.last, expected)

    # read_bends calls the source's car preprocessing on each four-frame stack.
    bgr = [frame[..., ::-1] for frame in rgb]
    source = SimpleNamespace(
        labels=lambda: [
            {"run": "camera", "frame": str(i), "bend_far": "left"} for i in range(39)
        ],
        real_frames=lambda run, index: bgr,
        stack=lambda frames: (
            np.concatenate(
                [frame[..., ::-1].transpose(2, 0, 1) for frame in frames], axis=0
            )[None].astype(np.float32)
            / 255
        ),
    )
    monkeypatch.setattr(lens_heads, "_bend_source", lambda: source)
    report = lens_heads.real_bends(model, arm, "cpu")
    assert report["total"] == 39
    torch.testing.assert_close(model.last, expected.expand(39, -1, -1, -1))


@pytest.mark.parametrize("arm", ("poster4", "gray"))
def test_transform_in_metrics_and_checkpoint(tmp_path: Path, monkeypatch, arm: str):
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "low.npy", np.full((4, 120, 160, 3), 90, dtype=np.uint8))
    np.save(data / "lookup.npy", np.arange(4).reshape(1, 4))
    np.save(data / "target.npy", np.zeros((1, 10), dtype=np.float32))
    out = tmp_path / "run"
    monkeypatch.setattr(
        "sys.argv", ["lens_heads", arm, "0", str(out), "--smoke", str(data), str(data)]
    )
    lens_heads.main()
    path = out / "perception.pt"
    payload = torch.load(path, weights_only=True)
    assert payload["input_transform"] == arm
    assert load_checkpoint(path).arch["in_channels"] == 12
    assert read_record(out / "metrics.json")["input_transform"] == arm


def test_s4q_queue_waits_for_complete_base_corpus(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        s3_queue, "policy_split", lambda: {"train": ("a",), "held-out": ("b",)}
    )
    queue = s3_queue.jobs(("s4q",))
    assert [job.args for job in queue] == [
        (arm, str(seed)) for arm in ("poster4", "gray") for seed in (0, 1, 2)
    ]
    assert all(job.module == s3_queue.TRAIN for job in queue)
    assert len({job.name for job in queue}) == 6
    status = tmp_path / "s4q-heartbeat.json"
    ran = []

    def worker(job, *args, **kwargs):
        ran.append(job.name)
        return 0

    monkeypatch.setattr(s3_queue, "run_job", worker)
    monkeypatch.setattr(
        s3_queue, "check_space", lambda *args: (200 * 10**9, 200 * 10**9)
    )
    for group, track in (("train", "a"), ("held-out", "b")):
        attempt = tmp_path / s3_queue.corpus_name("base", group, track) / "attempt-1"
        attempt.mkdir(parents=True)
        write_record(
            attempt.parent / "complete.json", {"exit_code": 0, "attempt": attempt.name}
        )
        write_record(attempt / "corpus.json", {"track": track})
        for file in ("lookup", "target"):
            (attempt / f"{file}.npy").touch()
        if group == "train":
            (attempt / "low.npy").touch()
    assert s3_queue.run_campaign(queue, tmp_path, tmp_path / "raw", status, None) == 4
    assert read_record(status)["reason"].endswith("held-out/b")
    assert not ran
    (attempt / "low.npy").touch()
    assert s3_queue.run_campaign(queue, tmp_path, tmp_path / "raw", status, None) == 0
    assert ran == [job.name for job in queue]
