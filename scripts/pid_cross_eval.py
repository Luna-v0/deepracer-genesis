"""Cross-evaluate trained policies under every controller arm.

Holds the policy fixed and switches the controller underneath it, which is the
deployment question (a policy trained without the loop, run with it) separated
from the training confound. Each policy is rolled out on the holdout tracks
under the SAME calibrated actuation DR it trained with, once per controller arm,
with per-step telemetry so the analysis can measure smoothness, saturation and
the integral terms.

Usage::

    env -u PYTHONPATH .venv/bin/python scripts/pid_cross_eval.py \
        --run-root runs/pid_overnight --out runs/pid_overnight/cross_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from deepracer_genesis.envs import DeepRacerEnv
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.evaluator import evaluate_policy
from deepracer_genesis.experiment.rsl_backend import (
    _RslActor,
    spec_to_train_cfg,
)
from deepracer_genesis.experiment.spec import ControlSpec

#: The controller arms of the A/B, as ControlSpec kwargs. ``pid-soft`` is an
#: eval-only arm (never trained): the same two loops at half the gains, to
#: separate "the controller" from "these gains".
ARMS = {
    "none": {},
    "pid-steer": {"steer": {}},
    "pid-speed": {"speed": {}},
    "pid-both": {"steer": {}, "speed": {}},
    "pid-soft": {"steer": {"kp": 0.4, "ki": 0.3, "kd": 0.1},
                 "speed": {"kp": 0.3, "ki": 0.2}},
}


def _load_spec(run_dir: str):
    """Rebuild an experiment spec from a run's stored record.

    The eval record embeds the spec dict; a standalone ``spec.json`` is used
    when present.

    Args:
        run_dir: The run directory holding ``eval_record.json`` (or ``spec.json``).

    Returns:
        The reconstructed, validated ExperimentSpec.
    """
    spec_path = os.path.join(run_dir, "spec.json")
    if os.path.exists(spec_path):
        with open(spec_path) as fh:
            return _spec_from_dict(json.load(fh))
    with open(os.path.join(run_dir, "eval_record.json")) as fh:
        return _spec_from_dict(json.load(fh)["spec"])


def _spec_from_dict(payload: dict):
    """Reconstruct an ExperimentSpec from its JSON dump.

    The dump stores callables by name and classes as strings, so only the
    fields the cross-eval needs are restored; the reward stays the built-in
    default and the feature set the default ClassicFeatures, exactly as the
    stored run used them.

    Args:
        payload: The ``spec.json`` content.

    Returns:
        A validated ExperimentSpec.
    """
    from deepracer_genesis.experiment.spec import (
        ActionDRSpec,
        AlgorithmSpec,
        ControlSpec,
        EncoderSpec,
        EnvSpec,
        EvalConfig,
        ExperimentSpec,
        PolicySpec,
    )

    def _env(d: dict) -> EnvSpec:
        fields = set(EnvSpec.__dataclass_fields__)
        kw = {k: v for k, v in d.items() if k in fields}
        kw["tracks"] = tuple(kw.get("tracks") or ("reinvent_base",))
        kw["resolution"] = tuple(kw.get("resolution") or (160, 120))
        return EnvSpec(**kw)

    def _action_dr(d: dict) -> ActionDRSpec:
        fields = set(ActionDRSpec.__dataclass_fields__)
        kw = {k: v for k, v in d.items() if k in fields}
        for key in ("latency_ms", "steer_asym_ratio_range"):
            if kw.get(key) is not None:
                kw[key] = tuple(kw[key])
        return ActionDRSpec(**kw)

    def _eval(d: dict) -> EvalConfig:
        fields = set(EvalConfig.__dataclass_fields__)
        kw = {k: v for k, v in d.items() if k in fields}
        kw["real_tracks"] = tuple(kw.get("real_tracks") or ())
        return EvalConfig(**kw)

    def _policy(d: dict | None) -> PolicySpec | None:
        if not d:
            return None
        fields = set(PolicySpec.__dataclass_fields__)
        kw = {k: v for k, v in d.items() if k in fields}
        for key in ("actor_keys", "critic_keys"):
            if kw.get(key) is not None:
                kw[key] = tuple(kw[key])
        return PolicySpec(**kw)

    def _algo(d: dict | None) -> AlgorithmSpec | None:
        if not d:
            return None
        return AlgorithmSpec(ppo=dict(d.get("ppo") or {}),
                             lagrangian=dict(d.get("lagrangian") or {}),
                             params=dict(d.get("params") or {}))

    spec = ExperimentSpec(
        env=_env(payload["env"]),
        action_dr=_action_dr(payload.get("action_dr") or {}),
        control=ControlSpec(**(payload.get("control") or {})),
        encoder=EncoderSpec(),
        policy=_policy(payload.get("policy")),
        algorithm=_algo(payload.get("algorithm")),
        eval=_eval(payload.get("eval") or {}),
        total_env_steps=payload.get("total_env_steps", 0),
        seed=payload.get("seed", 0),
        variant=payload.get("variant"),
        group=payload.get("group"),
    )
    return spec.validate()


def _build(spec, track: str, num_envs: int):
    """Build a single-track sim with the spec's actuation DR kept.

    Args:
        spec: The experiment spec (its ``control`` slice selects the arm).
        track: The track to build.
        num_envs: Parallel envs.

    Returns:
        A built DeepRacerEnv.
    """
    from deepracer_genesis._gs import ensure_init
    from deepracer_genesis.envs import DeepRacerEnv

    single = replace(spec, env=replace(spec.env, tracks=(track,)))
    cfg = Builder(single).sim_cfg()
    cfg["sim"]["track"] = track
    ensure_init(cfg["sim"].get("backend", "gpu"))
    return DeepRacerEnv(num_envs=num_envs, env_cfg=cfg)


def _policy_from(run_dir: str, spec, sim):
    """Load a trained checkpoint into an inference policy for ``sim``.

    Args:
        run_dir: The run directory holding ``model.pt``.
        spec: The spec the checkpoint was trained under.
        sim: The freshly built sim the policy will drive.

    Returns:
        The deterministic inference policy callable.
    """
    from rsl_rl.runners import OnPolicyRunner

    train_cfg = spec_to_train_cfg(spec)
    runner = OnPolicyRunner(sim, train_cfg, run_dir, device=str(sim.device))
    ckpt = os.path.join(run_dir, "model.pt")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(run_dir, "model_best.pt")
    runner.load(ckpt)
    return runner.get_inference_policy(device=str(sim.device))


def main(argv: list[str] | None = None) -> int:
    """Run the cross-evaluation grid and write one JSON result file.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", default="runs/pid_overnight")
    ap.add_argument("--group", default="pid_overnight")
    ap.add_argument("--out", default="runs/pid_overnight/cross_eval.json")
    ap.add_argument("--tracks", default="Oval_track,Spain_track")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--telemetry-envs", type=int, default=32)
    ap.add_argument("--only", default=None,
                    help="comma list of variant labels to include "
                         "(e.g. none,pid-both)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="only these seeds (default all)")
    ap.add_argument("--eval-arms", default=None,
                    help="comma list of controller arms to evaluate against "
                         "(e.g. none,pid-steer); default all")
    args = ap.parse_args(argv)

    root = os.path.join(args.run_root, args.group)
    runs = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        path = os.path.join(root, name)
        if os.path.isdir(path) and os.path.exists(
                os.path.join(path, "eval_record.json")):
            runs.append((name, path))
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        runs = [(n, p) for n, p in runs if _load_spec(p).variant in keep]
    if args.seeds is not None:
        keep_seeds = set(args.seeds)
        runs = [(n, p) for n, p in runs
                if _load_spec(p).seed in keep_seeds]
    if not runs:
        raise SystemExit(f"no run dirs under {root}")

    tracks = [t for t in args.tracks.split(",") if t]
    arm_names = ([a.strip() for a in args.eval_arms.split(",") if a.strip()]
                 if args.eval_arms else list(ARMS))
    bad = [a for a in arm_names if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown eval arm(s) {bad}; available {sorted(ARMS)}")
    results = []
    # arm/track outermost so exactly one extra scene is alive at a time (the
    # GPU is shared with the training run); every policy is replayed on the
    # same scene for a given arm+track
    for arm in arm_names:
        kwargs = ARMS[arm]
        for track in tracks:
            sim: DeepRacerEnv | None = None
            for run_name, run_dir in runs:
                spec = _load_spec(run_dir)
                variant = spec.variant or run_name
                if sim is None:
                    sim = _build(replace(spec, control=ControlSpec(**kwargs)),
                                 track, args.num_envs)
                arm_spec = replace(spec, control=ControlSpec(**kwargs))
                policy = _RslActor(_policy_from(run_dir, arm_spec, sim))
                tel = os.path.join(run_dir, "telemetry",
                                   f"cross_{arm}_{track}.parquet")
                metrics = evaluate_policy(
                    sim, policy, telemetry=tel,
                    telemetry_envs=args.telemetry_envs)
                results.append({
                    "run": run_name, "variant": variant, "seed": spec.seed,
                    "trained_arm": variant, "eval_arm": arm, "track": track,
                    "metrics": metrics, "telemetry": tel,
                })
                print(f"[cross] {variant}/s{spec.seed} -> {arm} on {track}: "
                      f"completion={metrics.get('completion_rate', 0):.3f} "
                      f"progress={metrics.get('mean_progress_m', 0):.1f}",
                      flush=True)
                del policy
            del sim

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"[cross] wrote {args.out} ({len(results)} rollouts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
