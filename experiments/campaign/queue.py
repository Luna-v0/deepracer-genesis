"""Run one S2 job at a time and record progress and child process failures."""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Sequence
from fcntl import LOCK_EX

# isort: split
from fcntl import LOCK_NB

# isort: split
from fcntl import flock
from math import isfinite
from os import environ

# isort: split
from os import killpg
from pathlib import Path
from re import findall
from shlex import join
from signal import SIGINT

# isort: split
from signal import SIGKILL

# isort: split
from signal import SIGTERM

# isort: split
from signal import signal
from subprocess import STDOUT

# isort: split
from subprocess import Popen

# isort: split
from subprocess import SubprocessError

# isort: split
from subprocess import TimeoutExpired

# isort: split
from subprocess import run
from sys import executable
from tempfile import mkdtemp
from time import monotonic
from types import FrameType
from typing import Any

from experiments.campaign.jobs import Job

# isort: split
from experiments.campaign.jobs import is_complete

# isort: split
from experiments.campaign.jobs import matches

# isort: split
from experiments.campaign.jobs import read_jobs

# isort: split
from experiments.campaign.jobs import read_record

# isort: split
from experiments.campaign.jobs import write_record
from experiments.gpu_guard import gpu_guard

ROOT = Path("logs/campaign")
HEARTBEAT_S = 30.0


def _tail(path: Path) -> str:
    with path.open("rb") as log:
        end = log.seek(0, 2)
        log.seek(max(0, end - 65_536))
        return log.read().decode(errors="replace")


def _gpu_memory(uuid: str | None) -> int | None:
    if uuid is None:
        return None
    try:
        result = run(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return int(result.stdout.strip())
    except (OSError, SubprocessError, ValueError):
        return None


def run_job(
    job: Job,
    mode: str,
    command: Sequence[str],
    heartbeat: Path,
    *,
    interval: float = HEARTBEAT_S,
    gpu_uuid: str | None = None,
    lock_fd: int | None = None,
) -> int:
    """Supervise a child and publish its run record only after a clean exit."""
    job.output.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix="attempt-", dir=job.output))
    log_path = attempt / "run.log"
    argv = [*command, str(attempt), "--mode", mode]
    start = monotonic()
    progress: dict[str, Any] = {
        "job": {**job.identity(), "output": str(job.output), "mode": mode},
        "log": str(log_path),
        "iteration": None,
        "last_metric": None,
    }

    def beat(status: str, **details: Any) -> None:
        tail = _tail(log_path)
        iterations = findall(r"Learning iteration\s+(\d+)/\d+", tail)
        if iterations:
            progress["iteration"] = int(iterations[-1]) + 1
        rewards = findall(r"Mean reward:\s+([-+\d.eE]+)", tail)
        if rewards:
            reward = float(rewards[-1])
            if isfinite(reward):
                progress["last_metric"] = {"mean_reward": reward}
        record = {
            **progress,
            "status": status,
            "elapsed_s": round(monotonic() - start, 3),
            "gpu_memory_mib": _gpu_memory(gpu_uuid),
            **details,
        }
        write_record(attempt / "heartbeat.json", record)
        write_record(job.output / "heartbeat.json", record)
        write_record(heartbeat, record)

    print(f"Starting {job.output} ({log_path})", flush=True)
    env = dict(environ, CUDA_VISIBLE_DEVICES=gpu_uuid or "-1")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"{join(argv)}\n")
        log.flush()
        try:
            child = Popen(
                argv,
                stdout=log,
                stderr=STDOUT,
                env=env,
                start_new_session=True,
                pass_fds=() if lock_fd is None else (lock_fd,),
            )
        except OSError as error:
            beat("failed", exit_code=1, traceback_tail=str(error))
            return 1
        try:
            next_beat = start
            while True:
                beat("running")
                next_beat += interval
                try:
                    status = child.wait(timeout=max(0, next_beat - monotonic()))
                except TimeoutExpired:
                    continue
                break
        finally:
            if child.poll() is None:
                try:
                    killpg(child.pid, SIGKILL)
                except ProcessLookupError:
                    pass
                status = child.wait()
                beat(
                    "interrupted",
                    exit_code=status,
                    traceback_tail=_tail(log_path)[-4000:],
                )

    if status == 0:
        record = read_record(attempt / "run.json")
        if is_complete(record) and matches(record, job, mode):
            record["artifacts"] = attempt.name
            record["provenance"].update(argv=argv, cuda_visible_device=gpu_uuid)
            write_record(job.output / "run.json", record)
            beat(
                "complete",
                exit_code=0,
                iteration=record["iterations"],
                last_metric={
                    "clean_first_lap_rate": record["terminal"].count(0)
                    / len(record["terminal"])
                },
            )
            return 0
        with log_path.open("a", encoding="utf-8") as log:
            log.write("Worker exited without a matching complete run.json\n")
        status = 1
    beat("failed", exit_code=status, traceback_tail=_tail(log_path)[-4000:])
    print(f"Failed {job.output} with exit code {status}", flush=True)
    return status


def run_queue(
    jobs: Sequence[Job], mode: str, root: Path, limit_s: int, lock_fd: int
) -> int:
    """Reuse finished jobs and restart incomplete jobs in fresh attempt folders."""
    failed = False
    for job in jobs:
        record = read_record(job.output / "run.json")
        if is_complete(record):
            if not matches(record, job, mode):
                raise ValueError(
                    f"Completed run belongs to a different job: {job.output}"
                )
            print(f"Reusing {job.output}", flush=True)
            continue
        gpu = None if mode == "smoke" else gpu_guard()
        command = [
            "timeout",
            "--signal=KILL",
            f"{limit_s}s",
            executable,
            "-u",
            "-m",
            "experiments.campaign.cell",
            job.arm,
            str(job.speed_mps),
            job.layout,
            str(job.seed_index),
            str(job.output),
            "--control",
            job.control,
            "--protocol",
            job.protocol,
            "--reward",
            job.reward,
        ]
        status = run_job(
            job, mode, command, root / "heartbeat.json", gpu_uuid=gpu, lock_fd=lock_fd
        )
        failed |= status != 0
    return int(failed)


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--mode", choices=("full", "smoke", "timing"), default="full")
    parser.add_argument("--limit-s", type=int)
    args = parser.parse_args()
    root = ROOT / args.mode
    root.mkdir(parents=True, exist_ok=True)
    limit = (
        args.limit_s
        if args.limit_s is not None
        else (180 if args.mode == "timing" else 1800)
    )
    if limit <= 0 or (args.mode == "timing" and limit > 180):
        parser.error("Time limit must be positive and at most 180 s for timing mode")
    signal(SIGINT, _interrupt)
    signal(SIGTERM, _interrupt)
    try:
        jobs = read_jobs(args.queue)
        if args.mode != "full" and len(jobs) != 1:
            parser.error("Smoke and timing modes require exactly one job")
        lock_path = ROOT / "gpu.lock"
        with lock_path.open("a") as lock:
            flock(lock, LOCK_EX | LOCK_NB)
            return run_queue(jobs, args.mode, root, limit, lock.fileno())
    except (OSError, SubprocessError, ValueError) as error:
        parser.exit(1, f"{getattr(error, 'stderr', None) or error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
