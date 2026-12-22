"""Fast seeded checks for the lens corpus, head and detached queue."""

from io import BytesIO
from pathlib import Path
from sys import executable
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from deepracer_genesis.perception.model import load_checkpoint, save_checkpoint
from experiments.campaign import s3_queue
from experiments.campaign.jobs import read_record, write_record
from experiments.campaign.s3_queue import Job, completed, jobs, run_job
from experiments.perception.real_look import lens_corpus
from experiments.perception.real_look.lens_corpus import (
    mesh_hash,
    policy_split,
    targets,
)
from experiments.perception.real_look.lens_heads import Frames, _input, decode, train
from experiments.perception.real_look.waypoint_geometry import Route


def test_split_and_queue() -> None:
    split = policy_split()
    assert [len(tracks) for tracks in split.values()] == [47, 12]
    assert not set(split["train"]) & set(split["held-out"])
    for tracks in split.values():
        assert all(len(mesh_hash(track)) == 64 for track in tracks)
    queue = jobs(("s1", "s3", "s3b", "s4"))
    assert [job.name for job in queue if job.module.endswith("lens_heads")][:3] == [
        "s3/base/s0",
        "s3/base/s1",
        "s3/base/s2",
    ]
    assert len(queue) == len({job.name for job in queue}) == 184


def test_label_units_and_direction() -> None:
    center = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], dtype=float)
    route = Route(np.column_stack((center, center + 0.5, center - 0.5)))
    pose = np.array([[0.4, 0.1, 0.0, 0.4], [3.6, -0.1, np.pi, 3.6]])
    # The second pose localizes to the next vertex whose forward tangent is +y.
    state = np.array([[0.1, 0.0], [0.1, -0.5]])
    pose[1, 3] = 4.0 - 0.1
    road = decode(targets(route, pose, state))
    np.testing.assert_allclose(road.points[..., 0], [[0.5, 1, 1.5, 2]] * 2, atol=1e-6)
    np.testing.assert_allclose(road.points[..., 1], [[-0.1] * 4] * 2, atol=1e-6)


def test_sharp_strip_mirrors_before_packing() -> None:
    rgb = np.zeros((1, 4, 120, 160, 3), dtype=np.uint8)
    strip = np.zeros((1, 4, 48, 320, 3), dtype=np.uint8)
    strip[0, 0, 0, 0, 0] = 255
    image, _ = _input(rgb, strip, "cpu", "base", torch.tensor([True]))
    assert image.shape == (1, 60, 120, 160)
    assert image.sum() == 1
    assert image[0, 4, 47, 159] == 1


def test_cpu_optimizer_and_checkpoint(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    random = np.random.default_rng(7)
    np.save(
        tmp_path / "low.npy",
        random.integers(256, size=(8, 120, 160, 3), dtype=np.uint8),
    )
    np.save(tmp_path / "target.npy", random.normal(size=(2, 10)).astype(np.float32))
    np.save(tmp_path / "lookup.npy", np.arange(8).reshape(2, 4))
    data = [Frames(tmp_path, "base")]
    model = train(data, "base", 1, "cpu", steps=2, batch_size=2)
    image = torch.zeros(2, 12, 120, 160)
    path = tmp_path / "perception.pt"
    save_checkpoint(model, path, frame_interval_s=0.07)
    with torch.inference_mode():
        clone = load_checkpoint(path)
        assert clone.frame_interval_s == 0.07
        torch.testing.assert_close(clone(image), model(image))
        assert clone(image).shape == (2, 10)


def test_queue_records_failure_and_reuses_success(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert Path(executable).is_file()
    (tmp_path / "s3_fixture.py").write_text(
        "from pathlib import Path\n"
        "from sys import argv\n"
        "if argv[1] == 'bad':\n    raise SystemExit(7)\n"
        "Path(argv[2], 'artifact').touch()\n"
    )
    heartbeat = tmp_path / "heartbeat.json"
    bad = Job("bad", "s3_fixture", ("bad",), "artifact", 5)
    good = Job("good", "s3_fixture", ("ok",), "artifact", 5)
    assert run_job(bad, tmp_path, heartbeat, None, 0.01) == 7
    assert run_job(good, tmp_path, heartbeat, None, 0.01) == 0
    attempt = completed(tmp_path, "good", "artifact")
    assert attempt is not None
    assert (attempt / "exit_code").read_text() == "0\n"
    assert run_job(good, tmp_path, heartbeat, None, 0.01) == 0
    assert len(list((tmp_path / "good").glob("attempt-*"))) == 1
    assert len(list((tmp_path / "bad").glob("attempt-*"))) == 1


@pytest.mark.parametrize("geometry", ["base", "lens", "mount"])
def test_native_arrays_only_for_base(
    tmp_path: Path, monkeypatch, geometry: str
) -> None:
    monkeypatch.setattr(
        lens_corpus, "targets", lambda route, poses, states: np.zeros((len(poses), 10))
    )
    rng = np.random.default_rng(27)
    image = rng.integers(256, size=(240, 320, 3), dtype=np.uint8)
    png = BytesIO()
    Image.fromarray(image).save(png, format="PNG")
    shard = tmp_path / "raw.parquet"
    pq.write_table(
        pa.table(
            {
                "env": [0] * 4,
                "episode": [0] * 4,
                "t": list(range(4)),
                "pose": [[0.0] * 4] * 4,
                "state": [[0.0] * 7] * 4,
                "image": [png.getvalue()] * 4,
            }
        ),
        shard,
    )
    data = tmp_path / "dataset"
    data.mkdir()
    assert (
        lens_corpus.prepare([shard], "H_track", data, 1, 17, geometry, preview=False)
        == 1
    )
    low = np.load(data / "low.npy")
    assert low.shape == (4, 120, 160, 3)
    assert (data / "native.npy").exists() == (geometry == "base")
    assert shard.is_file()


@pytest.mark.parametrize("low_disk", ["home", "raw"])
def test_queue_stops_when_either_disk_drops_below_floor(
    tmp_path: Path,
    monkeypatch,
    low_disk: str,
) -> None:
    home = tmp_path / "home"
    raw = tmp_path / "raw" / "rollouts"
    status = tmp_path / "heartbeat.json"
    seen = []

    def free(path: Path) -> SimpleNamespace:
        reserve = s3_queue.HOME_RESERVE if path == home else s3_queue.RAW_RESERVE
        low_path = home if low_disk == "home" else raw.parent
        # The floors themselves are allowed. The next job sees one byte less.
        return SimpleNamespace(free=reserve - int(bool(seen) and path == low_path))

    def worker(job, *args, **kwargs) -> int:
        seen.append(job.name)
        return 0

    monkeypatch.setattr(s3_queue, "disk_usage", free)
    monkeypatch.setattr(s3_queue, "run_job", worker)
    queue = [Job(str(i), "unused", (), "unused", 5) for i in range(2)]
    assert s3_queue.run_campaign(queue, home, raw, status, None) == 3
    assert seen == ["0"]
    assert read_record(status)["exit_code"] == 3
    assert (
        str(home if low_disk == "home" else raw.parent) in read_record(status)["reason"]
    )


def test_s1_parquet_projection_is_checked_before_s3(
    tmp_path: Path,
    monkeypatch,
) -> None:
    home = tmp_path / "home"
    raw = tmp_path / "raw" / "rollouts"
    status = tmp_path / "heartbeat.json"
    attempt = home / "s1" / "attempt-measured"
    attempt.mkdir(parents=True)
    write_record(attempt / "corpus.json", {"parquet_bytes": 4_000_000, "frames": 4096})
    write_record(
        attempt.parent / "complete.json", {"exit_code": 0, "attempt": attempt.name}
    )

    def fail_if_called(*args, **kwargs) -> int:
        pytest.fail("S3 must stop before running a worker")

    monkeypatch.setattr(s3_queue, "run_job", fail_if_called)
    monkeypatch.setattr(
        s3_queue,
        "disk_usage",
        lambda path: SimpleNamespace(
            free=150 * s3_queue.GB if path == home else s3_queue.RAW_RESERVE + 1
        ),
    )
    assert s3_queue.run_campaign(jobs(("s3", "s4")), home, raw, status, None) == 3
    projection = read_record(tmp_path / "storage-projection.json")
    assert projection["s1_parquet_bytes"] == 4_000_000
    assert projection["per_geometry"]["base"]["parquet_bytes"] == 800_000_000
    assert projection["per_geometry"]["lens"]["parquet_bytes"] == 752_000_000
    assert projection["per_geometry"]["mount"]["npy_bytes"] < 9 * s3_queue.GB


def test_raw_path_accepts_the_relative_root_used_at_launch(tmp_path, monkeypatch):
    # mkdtemp returns an absolute path even when the campaign root is relative.
    monkeypatch.chdir(tmp_path)
    job = Job("s1", "missing_module_for_test", (), "corpus.json", 5)
    root = Path("runs/s3")
    assert run_job(job, root, Path("heartbeat.json"), None, raw_root=tmp_path / "raw") != 0
    assert (root / "s1" / "heartbeat.json").is_file()
