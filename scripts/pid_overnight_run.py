"""Drive the overnight PID A/B: 4 arms x 2 seeds, bounded, resumable.

Every run is capped by its env-step budget (no wall-clock-only runs), a run is
skipped when its directory already holds an ``eval_record.json``, and the whole
sweep stops launching new runs at ``--deadline`` (local ``HH:MM``) so the
morning has a complete ledger either way. Each launched run also gets a
generous per-run timeout as a crash guard; a killed run keeps whatever the run
directory managed to write and the ledger records the failure.

Usage::

    env -u PYTHONPATH .venv/bin/python scripts/pid_overnight_run.py \
        --root runs/pid_overnight --seeds 0 1 --deadline 05:30
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ARMS = ("none", "pid-steer", "pid-speed", "pid-both")


def _run_dir(root: str, arm: str, seed: int) -> str | None:
    """The finished run directory for one (arm, seed), if it exists.

    Args:
        root: Runs root passed to the CLI.
        arm: Arm name.
        seed: Seed.

    Returns:
        The directory holding an ``eval_record.json``, or None.
    """
    pattern = os.path.join(root, "pid_overnight", f"{arm}-{seed}-*")
    for path in sorted(glob.glob(pattern)):
        if os.path.exists(os.path.join(path, "eval_record.json")):
            return path
    return None


def _deadline_ts(text: str) -> float:
    """Epoch seconds of the next local occurrence of ``HH:MM``.

    Args:
        text: ``HH:MM`` wall-clock time (tomorrow if already past).

    Returns:
        A UNIX timestamp.
    """
    hour, minute = (int(p) for p in text.split(":"))
    now = dt.datetime.now()
    when = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if when <= now:
        when += dt.timedelta(days=1)
    return when.timestamp()


def main(argv: list[str] | None = None) -> int:
    """Run the sweep, appending one ledger line per (arm, seed).

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 even when a run fails; the ledger is the record).
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/pid_overnight")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--steps", type=int, default=6_000_000)
    ap.add_argument("--eval-every", type=int, default=1_500_000)
    ap.add_argument("--deadline", default="05:30")
    ap.add_argument("--run-timeout", type=int, default=2400)
    args = ap.parse_args(argv)

    deadline = _deadline_ts(args.deadline)
    ledger = os.path.join(args.root, "ledger.jsonl")
    os.makedirs(args.root, exist_ok=True)
    total = len(args.arms) * len(args.seeds)
    done = 0
    print(f"[sweep] {total} runs, deadline {args.deadline}, "
          f"budget {args.steps:,} steps each", flush=True)

    for arm in args.arms:
        for seed in args.seeds:
            done += 1
            existing = _run_dir(args.root, arm, seed)
            if existing:
                print(f"[sweep] {done}/{total} {arm} seed={seed} already done "
                      f"({existing})", flush=True)
                continue
            if time.time() > deadline:
                print(f"[sweep] deadline reached before {arm} seed={seed}; "
                      "stopping (partials kept)", flush=True)
                return 0
            cmd = [sys.executable, "-m", "deepracer_genesis.experiment",
                   "experiments.pid_overnight:PIDAB",
                   "--set", f"arm={arm}", "--set", f"seed={seed}",
                   "--steps", str(args.steps),
                   "--eval-every", str(args.eval_every),
                   "--root", args.root]
            t0 = time.time()
            print(f"[sweep] {done}/{total} start {arm} seed={seed}", flush=True)
            rec = {"arm": arm, "seed": seed, "cmd": " ".join(cmd),
                   "started": dt.datetime.now().isoformat(timespec="seconds")}
            try:
                proc = subprocess.run(
                    cmd, cwd=REPO, timeout=args.run_timeout, check=False,
                    env={**os.environ, "PYTHONPATH": ""},
                    capture_output=True, text=True)
                rec["returncode"] = proc.returncode
                tail = (proc.stdout or "").strip().splitlines()[-3:]
                rec["tail"] = tail
                if proc.returncode != 0:
                    rec["stderr_tail"] = (proc.stderr or "").strip().splitlines()[-15:]
            except subprocess.TimeoutExpired:
                rec["returncode"] = "timeout"
            rec["wall_s"] = round(time.time() - t0, 1)
            run_dir = _run_dir(args.root, arm, seed)
            rec["run_dir"] = run_dir
            if run_dir:
                with open(os.path.join(run_dir, "eval_record.json")) as fh:
                    record = json.load(fh)
                rec["metrics"] = record.get("metrics")
                rec["train"] = record.get("train")
            with open(ledger, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[sweep] {done}/{total} {arm} seed={seed} "
                  f"rc={rec['returncode']} in {rec['wall_s']}s -> {run_dir}",
                  flush=True)
    print("[sweep] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
