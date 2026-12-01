"""Measure what a discrete table costs an existing continuous checkpoint.

No retraining: the checkpoint's deterministic actions are snapped to the
nearest table entry and both arms are rolled out on the SAME CRN scenario bank,
so the completion/progress delta is the table's cost, not different episodes.

Usage::

    env -u PYTHONPATH .venv/bin/python scripts/quantise_eval.py \\
        --run-dir runs/pid_overnight/pid_overnight/none-0-7dc82464b93e \\
        --speeds 1.5 2.2 3.0 --out runs/quantise/none-0.json
"""

import argparse
import json
import os
import sys
from dataclasses import replace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if os.path.join(REPO, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "scripts"))

from deepracer_genesis.experiment.quantise import evaluate_quantisation  # noqa: E402


def main(argv=None) -> int:
    """Build the table, run the quantisation eval, print the delta.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    from deepracer_genesis.action_table import aws_style_table
    from deepracer_genesis.experiment.quantise import evaluate_quantisation
    from pid_cross_eval import _load_spec

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--track", default="reinvent_base")
    ap.add_argument("--steer-bins", type=int, default=5)
    ap.add_argument("--speeds", type=float, nargs="+",
                    default=[1.5, 1.7, 1.85])
    ap.add_argument("--num-envs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--episode-s", type=float, default=8.0)
    ap.add_argument("--episodes", type=int, default=64, help="bank length")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the spec seed (default: the run's own)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    spec = _load_spec(args.run_dir)
    assert spec.env is not None
    spec = replace(spec, env=replace(spec.env, episode_length_s=args.episode_s))
    if args.seed is not None:
        spec = replace(spec, seed=args.seed)
    table = aws_style_table(args.steer_bins, tuple(args.speeds))
    report = evaluate_quantisation(
        spec, table, checkpoint=args.checkpoint, run_dir=args.run_dir,
        track=args.track, num_envs=args.num_envs, steps=args.steps,
        episodes=args.episodes, out=args.out)
    print(json.dumps({"delta": report["delta"],
                      "error": report["quantisation_error"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
