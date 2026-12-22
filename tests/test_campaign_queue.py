"""Exercise queue recovery and S2 scoring without training a policy."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from sys import executable

from pytest import MonkeyPatch

from experiments.campaign import queue
from experiments.campaign.analyze import CELLS

# isort: split
from experiments.campaign.analyze import SeedScore

# isort: split
from experiments.campaign.analyze import load_scores

# isort: split
from experiments.campaign.analyze import table
from experiments.campaign.jobs import SCHEMA

# isort: split
from experiments.campaign.jobs import SEEDS

# isort: split
from experiments.campaign.jobs import Job

# isort: split
from experiments.campaign.jobs import read_jobs

# isort: split
from experiments.campaign.jobs import read_record

# isort: split
from experiments.campaign.jobs import write_record
from experiments.policy_protocol import EVAL_SEED


def test_proposed_queue_contains_every_s2_cell_once() -> None:
    jobs = read_jobs(Path("experiments/campaign/s2.queue"))
    counts = Counter(
        (job.arm, job.speed_mps, job.layout, job.control, job.reward, job.seed_index)
        for job in jobs
    )
    assert len(jobs) == 55
    assert counts == {(*cell, seed): 1 for cell in CELLS for seed in range(len(SEEDS))}
    assert Counter(job.control for job in jobs) == {"capped": 50, "steer-only": 5}
    rerun = read_jobs(Path("experiments/campaign/s2b.queue"))
    assert [job.identity() for job in rerun] == [job.identity() for job in jobs]
    assert [job.output for job in rerun] == [
        Path("logs/campaign/s2b") / job.output.relative_to("logs/campaign/s2")
        for job in jobs
    ]


def test_s2d_queue_groups_all_jobs_by_cap() -> None:
    path = Path("experiments/campaign")
    jobs = read_jobs(path / "s2d.queue")
    plain = read_jobs(path / "s2b.queue")
    assert len(jobs) == 61
    assert [job.speed_mps for job in jobs] == [1.0] * 33 + [1.5] * 28
    assert {job.protocol for job in jobs} == {"s2d"}
    assert all(job.output.is_relative_to("logs/campaign/s2d") for job in jobs)
    assert {
        (job.arm, job.speed_mps, job.layout, job.seed_index, job.control)
        for job in jobs
        if job.reward == "plain"
    } == {
        (job.arm, job.speed_mps, job.layout, job.seed_index, job.control)
        for job in plain
    }
    assert {
        (job.arm, job.speed_mps, job.layout, job.seed_index, job.control)
        for job in jobs
        if job.reward == "curv"
    } == {
        ("F-cam-speed", speed, "A4", seed, "capped")
        for speed in (1.0, 1.5)
        for seed in range(3)
    }


def test_heartbeat_death_and_resume(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    job = Job("F-cam-noisy", 1.0, "A4", 0, tmp_path / "output")
    job.output.mkdir()
    (job.output / "run.json").write_text("{", encoding="utf-8")
    heartbeat = tmp_path / "heartbeat.json"
    script = f"""
from json import loads
from pathlib import Path
from time import monotonic, sleep
print('Learning iteration 0/1\\nMean reward: 1.25', flush=True)
deadline = monotonic() + 5
path = Path({str(heartbeat)!r})
while monotonic() < deadline:
    if path.exists() and loads(path.read_text())["iteration"] == 1:
        assert loads(path.read_text())["last_metric"] == {{"mean_reward": 1.25}}
        raise RuntimeError("test traceback")
    sleep(0.01)
raise RuntimeError("heartbeat was not refreshed")
"""
    assert (
        queue.run_job(
            job, "smoke", [executable, "-c", script], heartbeat, interval=0.02
        )
        == 1
    )
    death = read_record(heartbeat)
    assert death["exit_code"] == 1 and death["status"] == "failed"
    assert death["iteration"] == 1 and death["elapsed_s"] > 0
    assert death["job"]["arm"] == "F-cam-noisy" and death["gpu_memory_mib"] is None
    assert "RuntimeError: test traceback" in death["traceback_tail"]
    assert read_record(job.output / "run.json") == {}

    record = {
        "schema": SCHEMA,
        "mode": "smoke",
        "complete": True,
        "iterations": 1,
        "terminal": [0, 1],
        "provenance": {},
        **job.identity(),
    }
    worker = f"""
from json import dumps
from pathlib import Path
from sys import argv
(Path(argv[1]) / "run.json").write_text(dumps({record!r}))
"""
    run_job = queue.run_job

    def retry(job: Job, mode: str, command: list, heartbeat: Path, **kwargs) -> int:
        return run_job(job, mode, [executable, "-c", worker], heartbeat, interval=0.02)

    monkeypatch.setattr(queue, "run_job", retry)
    assert queue.run_queue([job], "smoke", tmp_path, 30, 0) == 0
    assert len(list(job.output.glob("attempt-*"))) == 2
    attempts = list(job.output.glob("attempt-*/heartbeat.json"))
    assert {read_record(path)["status"] for path in attempts} == {"complete", "failed"}
    assert read_record(heartbeat)["last_metric"] == {"clean_first_lap_rate": 0.5}
    assert read_record(job.output / "run.json")["train_seed"] == SEEDS[0]

    def unexpected(*args, **kwargs) -> None:
        raise AssertionError("A completed run was scheduled again")

    monkeypatch.setattr(queue, "run_job", unexpected)
    assert queue.run_queue([job], "smoke", tmp_path, 30, 0) == 0


def test_analysis_on_fake_runs(tmp_path: Path) -> None:
    jobs = []
    for arm, control, reward, clean in (
        ("F-full", "capped", "plain", (178, 179, 180, 181, 182)),
        ("F-cam-speed", "capped", "plain", (175, 176, 177, 178, 179)),
        ("F-cam-speed", "steer-only", "plain", (166, 167, 168, 169, 170)),
        ("F-cam-noisy", "capped", "plain", (170, 171, 172, 173, 174)),
        ("F-cam-speed", "capped", "curv", (177, 178, 179)),
    ):
        for seed, n_clean in enumerate(clean):
            output = tmp_path / f"{arm}-{control}-{reward}-{seed}"
            output.mkdir()
            job = Job(arm, 1.0, "A4", seed, output, control, "s2d", reward)
            jobs.append(job)
            write_record(
                output / "run.json",
                {
                    "schema": SCHEMA,
                    **job.identity(),
                    "mode": "full",
                    "complete": True,
                    "iterations": 360,
                    "provenance": {},
                    "tracks": [f"track{i}" for i in range(12)],
                    "track_index": list(range(12)) * 16,
                    "terminal": [0] * n_clean
                    + [1, 1, 2, 4, 5, 5]
                    + [3] * (186 - n_clean),
                    "termination_codes": {"timeout": 3, "stalled": 5},
                    "lap_fraction": [1.0] * n_clean + [0.25] * (192 - n_clean),
                    "evaluation_seed": EVAL_SEED,
                    "scenario_sha256": "consistent",
                },
            )
    result = table(load_scores(jobs))
    assert "Main car arm (F-cam-speed, 1.0 m/s cap) meets the lap gate? Yes" in result
    assert "Plan's F-cam-noisy lap gate at 1.0 m/s cap? No" in result
    assert "-1.6 [-1.6, -1.6] | Yes" in result
    assert "| 6.2 | 1.0 | 1.0 | 3.1 | 0.953 |" in result
    assert "capped minus steer-only: +4.7 [+4.7, +4.7] pp" in result
    assert "curv minus plain (3 paired seeds): +1.0 pp" in result
    partial = table(load_scores(jobs[:5]))
    assert (
        "Main car arm (F-cam-speed, 1.0 m/s cap) meets the lap gate? Pending" in partial
    )
    other_layouts = {
        ("F-cam-noisy", 1.0, "A4", "capped", "plain"): dict.fromkeys(
            range(len(SEEDS)), SeedScore(0.91, 0.09)
        ),
        ("F-cam-noisy", 1.0, "A2", "capped", "plain"): dict.fromkeys(
            range(len(SEEDS)), SeedScore(0.95, 0.05)
        ),
    }
    assert "A2 minus A4: +4.0 [+4.0, +4.0] pp. Eligible to replace A4" in table(
        other_layouts
    )
