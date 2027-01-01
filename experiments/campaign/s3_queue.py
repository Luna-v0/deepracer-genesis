"""Keep the GPU lock across the lens corpus and CNN campaign."""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from os import fstat
from pathlib import Path
from shlex import join
from shutil import disk_usage
from signal import SIGINT, SIGTERM, signal
from subprocess import STDOUT, Popen, TimeoutExpired
from sys import executable
from tempfile import mkdtemp
from time import perf_counter
from types import FrameType

from experiments.campaign.jobs import read_record, write_record
from experiments.perception.real_look.colour_quantization import COLOUR_ARMS
from experiments.perception.real_look.lens_corpus import (
    CARS,
    KEEP_NATIVE,
    LOW,
    NATIVE,
    RAW_ROOT,
    REPEATS,
    ROOT,
    SAMPLES,
    WINDOW,
    policy_split,
)

STATUS = Path("logs/s3/heartbeat.json")
S3C_STATUS = STATUS.with_name("s3c-heartbeat.json")
S3D_STATUS = STATUS.with_name("s3d-heartbeat.json")
S4Q_STATUS = STATUS.with_name("s4q-heartbeat.json")
S4ALL_STATUS = STATUS.with_name("s4all-heartbeat.json")
S4LOOK_STATUS = STATUS.with_name("s4look-heartbeat.json")
S4MIX_STATUS = STATUS.with_name("s4mix-heartbeat.json")
S4LONG_STATUS = STATUS.with_name("s4long-heartbeat.json")
S4SPEED_STATUS = STATUS.with_name("s4speed-heartbeat.json")
S4EDGE_STATUS = STATUS.with_name("s4edge-heartbeat.json")
S4WIDE_STATUS = STATUS.with_name("s4wide-heartbeat.json")
S4LONGEST_STATUS = STATUS.with_name("s4longest-heartbeat.json")
S4NARROW_STATUS = STATUS.with_name("s4narrow-heartbeat.json")
S4UNET_STATUS = STATUS.with_name("s4unet-heartbeat.json")
SEEDS = (0, 1, 2)
COLLECT = "experiments.perception.real_look.lens_corpus"
TRAIN = "experiments.perception.real_look.lens_heads"
GB = 10**9
HOME_RESERVE = 40 * GB
RAW_RESERVE = 25 * GB
DISK_EXIT_CODE = 3
MISSING_CORPUS_EXIT_CODE = 4


class StorageError(ValueError):
    """The queue cannot stay within its disk budget."""


@dataclass(frozen=True)
class Job:
    name: str
    module: str
    args: tuple[str, ...]
    artifact: str
    limit: int


def corpus_name(geometry: str, group: str, track: str) -> str:
    return f"corpus/{geometry}/{group}/{track}"


def jobs(stages: Sequence[str]) -> list[Job]:
    """Generate stable names and matched seeds in stage order."""
    split = policy_split()
    queue = []
    if "s1" in stages:
        queue.append(
            Job(
                "s1",
                COLLECT,
                ("H_track", "train", "base", "timing"),
                "corpus.json",
                165,
            )
        )
    if "s3" in stages:
        queue.extend(_corpora("base", split))
        queue.extend(_training("s3", ("base",)))
    if "s3b" in stages:
        # The base result is also the matched 160 x 120 comparison.
        queue.extend(_training("s3b", ("low", "high", "strip")))
    if "s3c" in stages:
        queue.extend(_corpora("sharp", split))
        queue.extend(_training("s3c", ("low_sharp", "high_sharp")))
    if "s3d" in stages:
        # Is it the pixels or the training length? Uses the pictures of s3c.
        queue.extend(
            _training("s3d", ("low_sharp_long", "high_sharp_long", "low_sharp_longest"))
        )
    if "s4" in stages:
        for geometry in ("lens", "mount"):
            queue.extend(
                Job(
                    corpus_name(geometry, "train", track),
                    COLLECT,
                    (track, "train", geometry, "full"),
                    "corpus.json",
                    900,
                )
                for track in split["train"]
            )
        queue.extend(
            _training("s4", ("paint", "lens", "mount", "sensor", "floor", "partmap"))
        )
    if "s4q" in stages:
        queue.extend(_training("s4q", COLOUR_ARMS))
    if "s4all" in stages:
        queue.extend(_training("s4all", ("alldr", "alldr_geo")))
    if "s4look" in stages:
        queue.extend(_training("s4look", ("jitter", "border", "real")))
    if "s4mix" in stages:
        queue.extend(_training("s4mix", ("mix", "real_long", "mix_long")))
    if "s4long" in stages:
        queue.extend(_training("s4long", ("base_long",)))
    if "s4speed" in stages:
        queue.extend(_training("s4speed", ("speed_long",)))
    if "s4edge" in stages:
        queue.extend(_training("s4edge", ("edge_long",)))
    if "s4wide" in stages:
        queue.extend(_training("s4wide", ("wide_long",)))
    if "s4longest" in stages:
        # The two networks for the car, trained three times longer; up to 6 hours each.
        queue.extend(_training("s4longest", ("wide_longest", "mix_longest"), 21_600))
    if "s4narrow" in stages:
        # As the wide arms, with half of each batch from roads as narrow as the real mat.
        queue.extend(_training("s4narrow", ("narrow_long", "narrow_longest"), 21_600))
    if "s4unet" in stages:
        # A U-Net front instead of the direct CNN; corpus, batches and looks of wide_long.
        queue.extend(_training("s4unet", ("unet_map", "unet_joint"), 21_600))
    return queue


def _corpora(geometry: str, split: dict[str, tuple[str, ...]]) -> list[Job]:
    """One picture-collecting job per track, training tracks first."""
    return [
        Job(
            corpus_name(geometry, group, track),
            COLLECT,
            (track, group, geometry, "full"),
            "corpus.json",
            900,
        )
        for group, tracks in split.items()
        for track in tracks
    ]


def _training(stage: str, arms: Sequence[str], limit_s: int = 7200) -> list[Job]:
    return [
        Job(f"{stage}/{arm}/s{seed}", TRAIN, (arm, str(seed)), "metrics.json", limit_s)
        for arm in arms
        for seed in SEEDS
    ]


def completed(root: Path, name: str, artifact: str) -> Path | None:
    """Resolve an attempt only after its worker and artifact checks passed."""
    folder = root / name
    record = read_record(folder / "complete.json")
    if record is not None and record.get("exit_code") == 0:
        attempt = folder / record["attempt"]
        if (attempt / artifact).is_file():
            return attempt
    return None


def _missing_base_tracks(root: Path) -> list[str]:
    missing = []
    for group, tracks in policy_split().items():
        for track in tracks:
            attempt = completed(root, corpus_name("base", group, track), "corpus.json")
            if attempt is None or not all(
                (attempt / f"{name}.npy").is_file()
                for name in ("low", "lookup", "target")
            ):
                missing.append(f"{group}/{track}")
    return missing


def check_space(home: Path, raw_volume: Path) -> tuple[int, int]:
    """Check both free-space floors and return the available byte counts."""
    home_free = disk_usage(home).free
    raw_free = disk_usage(raw_volume).free
    if home_free < HOME_RESERVE or raw_free < RAW_RESERVE:
        raise StorageError(
            f"Low disk space: {home.resolve()} has {home_free / GB:.2f} GB free "
            f"(needs 40 GB); {raw_volume} has {raw_free / GB:.2f} GB free "
            "(needs 25 GB)"
        )
    return home_free, raw_free


def projected_storage(jobs_remaining: Sequence[Job], root: Path, timing: dict) -> dict:
    """Budget unfinished corpus jobs using the measured S1 parquet size."""
    raw = timing.get("parquet_bytes", 0)
    frames = timing.get("frames", 0)
    if raw <= 0 or frames <= 0:
        raise StorageError("S3 requires a successful S1 parquet measurement")
    geometries = {}
    for job in jobs_remaining:
        if job.module != COLLECT or job.args[3] != "full":
            continue
        if completed(root, job.name, job.artifact) is not None:
            continue
        _, group, geometry, _ = job.args
        collected = CARS * WINDOW * REPEATS[group]
        unique = min(collected, 4 * SAMPLES[group])
        bytes_per_frame = 3 * LOW[0] * LOW[1]
        if geometry in KEEP_NATIVE:
            bytes_per_frame += 3 * NATIVE[0] * NATIVE[1]
        budget = geometries.setdefault(geometry, {"npy_bytes": 0, "parquet_bytes": 0})
        # Each sample also keeps four int64 indices and ten float32 labels.
        budget["npy_bytes"] += unique * bytes_per_frame + SAMPLES[group] * 72
        budget["parquet_bytes"] += ceil(collected * raw / frames)
    return {
        "s1_parquet_bytes": raw,
        "s1_frames": frames,
        "s1_parquet_bytes_per_frame": raw / frames,
        "per_geometry": geometries,
        "npy_bytes": sum(value["npy_bytes"] for value in geometries.values()),
        "parquet_bytes": sum(value["parquet_bytes"] for value in geometries.values()),
    }


def require_budget(budget: dict, home_free: int, raw_free: int) -> None:
    """Refuse a campaign whose remaining output would cross either floor."""
    if (
        budget["npy_bytes"] > home_free - HOME_RESERVE
        or budget["parquet_bytes"] > raw_free - RAW_RESERVE
    ):
        raise StorageError(
            f"Projected remaining output after S1 is "
            f"{budget['npy_bytes'] / GB:.2f} GB on /home and "
            f"{budget['parquet_bytes'] / GB:.2f} GB on /mnt/hd. "
            f"The free space above the reserves is "
            f"{(home_free - HOME_RESERVE) / GB:.2f} GB and "
            f"{(raw_free - RAW_RESERVE) / GB:.2f} GB respectively."
        )


def run_job(
    job: Job,
    root: Path,
    heartbeat: Path,
    lock_fd: int | None,
    interval: float = 15,
    raw_root: Path = RAW_ROOT,
) -> int:
    """Keep every attempt and publish its log, heartbeat and exit code."""
    if completed(root, job.name, job.artifact) is not None:
        print(f"Reusing {job.name}", flush=True)
        return 0
    folder = root / job.name
    folder.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
    log_path = attempt / "run.log"
    argv = [executable, "-u", "-m", job.module, *job.args, str(attempt)]
    if job.module == COLLECT:
        argv.extend(
            ("--raw-dir", str(raw_root / attempt.resolve().relative_to(root.resolve())))
        )
    begin = perf_counter()

    def beat(status: str, code: int | None = None) -> dict:
        record = {
            "job": job.name,
            "attempt": attempt.name,
            "log": str(log_path),
            "status": status,
            "exit_code": code,
            "elapsed_s": round(perf_counter() - begin, 3),
        }
        for path in (attempt / "heartbeat.json", folder / "heartbeat.json", heartbeat):
            write_record(path, record)
        return record

    print(f"Starting {job.name}: {log_path}", flush=True)
    code = 1
    try:
        with log_path.open("w") as log:
            log.write(f"{join(argv)}\n")
            log.flush()
            try:
                with Popen(
                    argv,
                    stdout=log,
                    stderr=STDOUT,
                    pass_fds=() if lock_fd is None else (lock_fd,),
                ) as child:
                    try:
                        while child.poll() is None:
                            beat("running")
                            remaining = job.limit - (perf_counter() - begin)
                            if remaining <= 0:
                                child.kill()
                                child.wait()
                                log.write("Job exceeded its time limit\n")
                                code = 124
                                break
                            try:
                                child.wait(timeout=min(remaining, interval))
                            except TimeoutExpired:
                                continue
                        else:
                            code = child.returncode
                    finally:
                        if child.poll() is None:
                            child.kill()
                            child.wait()
            except OSError as error:
                log.write(f"{error}\n")
            if code == 0 and not (attempt / job.artifact).is_file():
                log.write(f"Expected artifact missing: {job.artifact}\n")
                code = 1
    finally:
        record = beat("complete" if code == 0 else "failed", code)
        (attempt / "exit_code").write_text(f"{code}\n")
        if code == 0:
            write_record(folder / "complete.json", record)
    print(f"Finished {job.name} with exit code {code}", flush=True)
    return code


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def run_campaign(
    queue: Sequence[Job],
    root: Path,
    raw_root: Path,
    status: Path,
    lock_fd: int | None,
) -> int:
    """Run jobs in order while enforcing both storage floors."""
    failed = False
    budget_checked = False
    try:
        root.mkdir(parents=True, exist_ok=True)
        if queue and queue[0].name.startswith("s4q/"):
            missing = _missing_base_tracks(root)
            if missing:
                reason = f"S4Q requires the finished base corpus. Missing {', '.join(missing)}"
                print(f"Queue stopped: {reason}", flush=True)
                write_record(
                    status,
                    {
                        "status": "stopped",
                        "reason": reason,
                        "exit_code": MISSING_CORPUS_EXIT_CODE,
                    },
                )
                return MISSING_CORPUS_EXIT_CODE
        for index, job in enumerate(queue):
            free = check_space(root, raw_root.parent)
            if job.module == COLLECT and job.args[3] == "full" and not budget_checked:
                timing = completed(root, "s1", "corpus.json")
                measurement = read_record(timing / "corpus.json") if timing else {}
                budget = projected_storage(queue[index:], root, measurement)
                write_record(status.with_name("storage-projection.json"), budget)
                require_budget(budget, *free)
                budget_checked = True
                print(
                    f"Storage budget passed: {budget['npy_bytes'] / GB:.2f} GB arrays, "
                    f"{budget['parquet_bytes'] / GB:.2f} GB raw rollouts",
                    flush=True,
                )
            code = run_job(job, root, status, lock_fd, raw_root=raw_root)
            failed |= code != 0
            if job.name == "s1" and code == 0:
                timing = completed(root, "s1", "corpus.json")
                write_record(
                    status.with_name("timing.json"), read_record(timing / "corpus.json")
                )
    except (OSError, StorageError) as error:
        print(f"Queue stopped before the next job: {error}", flush=True)
        write_record(
            status,
            {"status": "stopped", "reason": str(error), "exit_code": DISK_EXIT_CODE},
        )
        return DISK_EXIT_CODE
    return int(failed)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "stages", nargs="+", choices=("s1", "s3", "s3b", "s3c", "s3d", "s4", "s4q", "s4all", "s4look", "s4mix", "s4long", "s4speed", "s4edge", "s4wide", "s4longest", "s4narrow", "s4unet")
    )
    stages = parser.parse_args().stages
    if "s4q" in stages and stages != ["s4q"]:
        parser.error("Run s4q as a separate queue")
    if "s4all" in stages and stages != ["s4all"]:
        parser.error("Run s4all as a separate queue")
    try:
        locked = fstat(9)
        expected = Path("../campaign/logs/campaign/gpu.lock").stat()
        if (locked.st_dev, locked.st_ino) != (expected.st_dev, expected.st_ino):
            raise OSError("unexpected lock descriptor")
        if Path.cwd().stat().st_dev == RAW_ROOT.parent.stat().st_dev:
            raise StorageError(
                f"{RAW_ROOT.parent} must be mounted on a separate filesystem"
            )
    except StorageError as error:
        parser.exit(DISK_EXIT_CODE, f"Queue stopped: {error}\n")
    except OSError as error:
        parser.exit(1, f"Start with experiments/campaign/run_s3.sh: {error}\n")
    signal(SIGINT, _interrupt)
    signal(SIGTERM, _interrupt)
    status = {"s3c": S3C_STATUS, "s3d": S3D_STATUS, "s4q": S4Q_STATUS, "s4all": S4ALL_STATUS, "s4look": S4LOOK_STATUS, "s4mix": S4MIX_STATUS, "s4long": S4LONG_STATUS, "s4speed": S4SPEED_STATUS, "s4edge": S4EDGE_STATUS, "s4wide": S4WIDE_STATUS, "s4longest": S4LONGEST_STATUS, "s4narrow": S4NARROW_STATUS, "s4unet": S4UNET_STATUS}.get(stages[0], STATUS)
    return run_campaign(jobs(stages), ROOT, RAW_ROOT, status, 9)


if __name__ == "__main__":
    raise SystemExit(main())
