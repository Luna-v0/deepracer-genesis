"""Prove the CRN scenario bank numerically on a real checkpoint.

Three measurements, all on a trained feature policy and its own spec:

1. **Bit-identical replay** -- the same policy, twice, under the same bank must
   produce exactly the same observations, actions and terminal flags.
2. **Bound halts** -- two controller arms under one bank replay the same spawn
   poses/DR draws, so their off-track/flip episodes land on the same
   ``(env, ordinal)`` keys far more often than under the legacy shared RNG.
   Reported as the Jaccard overlap of the two halt sets.
3. **Paired vs unpaired variance** -- the variance of the per-episode paired
   difference under CRN against ``Var(A) + Var(B)``, the variance a difference
   of independently drawn episodes has. A negative result is reported as-is.

Usage::

    env -u PYTHONPATH .venv/bin/python scripts/crn_proof.py \\
        --run-dir runs/pid_overnight/pid_overnight/none-0-7dc82464b93e \\
        --out runs/crn_proof/proof.json
"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if os.path.join(REPO, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "scripts"))

import numpy as np
import torch

from deepracer_genesis.crn import build_scenario_bank
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.experiment.evaluator import evaluate_policy
from deepracer_genesis.experiment.rsl_backend import _RslActor
from deepracer_genesis.experiment.spec import ControlSpec
from deepracer_genesis.seeding import seed_everything
from pid_cross_eval import ARMS, _load_spec, _policy_from


def _build(spec, track: str, num_envs: int, episode_s: float | None):
    """Build a single-track sim for one arm under the spec's own DR.

    Args:
        spec: The experiment spec (already swapped to the arm's controller).
        track: Track name to evaluate on.
        num_envs: Parallel envs.
        episode_s: Episode length override in seconds, or None to keep the
            spec's own.

    Returns:
        A built DeepRacerEnv.
    """
    from deepracer_genesis._gs import ensure_init
    from deepracer_genesis.envs import DeepRacerEnv

    env = spec.env
    kw = {"tracks": (track,), "num_envs": num_envs}
    if episode_s is not None:
        kw["episode_length_s"] = float(episode_s)
    single = replace(spec, env=replace(env, **kw))
    cfg = Builder(single).sim_cfg()
    cfg["sim"]["track"] = track
    ensure_init(cfg["sim"].get("backend", "gpu"))
    return DeepRacerEnv(num_envs=num_envs, env_cfg=cfg)


def _trajectory_hash(sim, actor, steps: int, bank) -> tuple[str, float]:
    """Roll ``steps`` deterministic steps and hash obs/action/done every step.

    Args:
        sim: The sim to drive (it is reset first).
        actor: Inference policy returning a TensorDict with an ``action`` key.
        steps: Control steps to hash.
        bank: Scenario bank to replay, or None for the RNG path.

    Returns:
        ``(sha256 hex, mean absolute action)`` -- the hash identifies the
        trajectory, the mean action makes a mismatch legible.
    """
    sim.attach_scenarios(bank)
    sim.reset_scenarios()
    n = sim.num_envs
    sim.reset_idx(torch.arange(n, device=sim.device))
    sim._post_physics(torch.arange(n, device=sim.device))
    h = hashlib.sha256()
    act_sum = 0.0
    with torch.no_grad():
        for _ in range(steps):
            td = sim.get_observations().clone()
            a = actor(td)["action"]
            obs, rew, done, _ = sim.step(a)
            h.update(td["state"].detach().cpu().numpy().tobytes())
            h.update(a.detach().cpu().numpy().tobytes())
            h.update(done.cpu().numpy().tobytes())
            act_sum += float(a.abs().mean())
    return h.hexdigest(), act_sum / max(steps, 1)


def _halt_keys(log: list) -> set:
    """The ``(env, ordinal)`` keys of episodes that ended by a halt.

    Args:
        log: Episode log from :func:`evaluate_policy`.

    Returns:
        Set of keys whose episode ended off-track or flipped.
    """
    return {(e["env"], e["ordinal"]) for e in log if e["halt"]}


def _pair(log_a: list, log_b: list, metric: str = "progress_m") -> list[tuple[float, float]]:
    """Pair two arms' episodes by ``(env, ordinal)`` -- the CRN pairing unit.

    Args:
        log_a: Episodes of arm A.
        log_b: Episodes of arm B.
        metric: Episode field to return (``progress_m`` or ``return``).

    Returns:
        ``(a_value, b_value)`` for every key both arms finished.
    """
    ka = {(e["env"], e["ordinal"]): e[metric] for e in log_a}
    kb = {(e["env"], e["ordinal"]): e[metric] for e in log_b}
    return [(ka[k], kb[k]) for k in sorted(set(ka) & set(kb))]


def _halt_stats(per_seed: list, ref: str, other: str) -> dict:
    """Jaccard overlap of the two arms' halt episode sets, CRN vs RNG.

    Args:
        per_seed: One ``{"seed", "runs"}`` row per seed.
        ref: Reference arm name.
        other: Contrast arm name.

    Returns:
        Mean/median Jaccard under CRN and under the shared RNG, plus the two
        arms' halt counts (the support behind each overlap).
    """
    jac_on, jac_off = [], []
    counts = []
    for row in per_seed:
        ra, rb = row["runs"][ref], row["runs"][other]
        jac_on.append(_jaccard(_halt_keys(ra["on"]), _halt_keys(rb["on"])))
        jac_off.append(_jaccard(_halt_keys(ra["off"]), _halt_keys(rb["off"])))
        counts.append({"a": sum(1 for e in ra["on"] if e["halt"]),
                       "b": sum(1 for e in rb["on"] if e["halt"]),
                       "a_off": sum(1 for e in ra["off"] if e["halt"]),
                       "b_off": sum(1 for e in rb["off"] if e["halt"])})
    return {"jaccard_on_mean": float(np.nanmean(jac_on)),
            "jaccard_off_mean": float(np.nanmean(jac_off)),
            "jaccard_on": jac_on, "jaccard_off": jac_off,
            "halt_counts": counts}


def _pair_stats(per_seed: list, ref: str, other: str, metric: str) -> dict:
    """Paired vs unpaired variance of one arm contrast on one metric.

    ``var_paired`` is Var(a_e - b_e) over episodes matched by ``(env, ordinal)``
    under CRN. ``var_unpaired`` is Var(a) + Var(b) over the same arms' RNG-path
    episodes -- what the difference of two independently drawn episodes has.
    Their ratio (and the implied correlation) is the variance reduction CRN
    actually buys; the standard-error ratio is what a 5-seed comparison sees.

    Args:
        per_seed: One ``{"seed", "runs"}`` row per seed.
        ref: Reference arm name.
        other: Contrast arm name.
        metric: Episode field (``progress_m`` or ``return``).

    Returns:
        Dict of variances, ratio, correlation, standard errors and the
        per-seed point estimates of the arm difference.
    """
    pairs_all, diffs = [], []
    off_ref, off_oth = [], []
    est_on, est_off = [], []
    scen_match, scen_total = 0, 0
    for row in per_seed:
        ra, rb = row["runs"][ref], row["runs"][other]
        pairs = _pair(ra["on"], rb["on"], metric)
        pairs_all.extend(pairs)
        diffs.extend([a - b for a, b in pairs])
        off_ref.extend(e[metric] for e in ra["off"])
        off_oth.extend(e[metric] for e in rb["off"])
        est_on.append(float(np.mean([e[metric] for e in ra["on"]])
                            - np.mean([e[metric] for e in rb["on"]])))
        est_off.append(float(np.mean([e[metric] for e in ra["off"]])
                             - np.mean([e[metric] for e in rb["off"]])))
        ka = {(e["env"], e["ordinal"]): e["scenario"] for e in ra["on"]}
        kb = {(e["env"], e["ordinal"]): e["scenario"] for e in rb["on"]}
        keys = set(ka) & set(kb)
        scen_match += sum(1 for k in keys if ka[k] == kb[k])
        scen_total += len(keys)
    n = len(diffs)
    var_paired = float(np.var(diffs, ddof=1)) if n > 1 else float("nan")
    var_unpaired = (float(np.var(off_ref, ddof=1) + np.var(off_oth, ddof=1))
                    if len(off_ref) > 1 and len(off_oth) > 1 else float("nan"))
    se_paired = (float(np.sqrt(var_paired / n)) if n > 0 else float("nan"))
    se_unpaired = (float(np.sqrt(np.var(off_ref, ddof=1) / len(off_ref)
                                 + np.var(off_oth, ddof=1) / len(off_oth)))
                   if len(off_ref) > 1 and len(off_oth) > 1 else float("nan"))
    return {
        "metric": metric,
        "n_pairs": n,
        "scenario_match_rate": (scen_match / scen_total) if scen_total else float("nan"),
        "n_episodes_off": [len(off_ref), len(off_oth)],
        "mean_diff_crn": float(np.mean(diffs)) if diffs else float("nan"),
        "var_paired_diff": var_paired,
        "var_unpaired_diff": var_unpaired,
        "var_ratio_paired_over_unpaired": (var_paired / var_unpaired
                                           if var_unpaired else float("nan")),
        "sd_ratio_paired_over_unpaired": (float(np.sqrt(var_paired / var_unpaired))
                                          if var_unpaired else float("nan")),
        "se_paired": se_paired,
        "se_unpaired": se_unpaired,
        "corr_paired": _corr(pairs_all),
        "mean_arm_diff_crn": float(np.mean(est_on)),
        "mean_arm_diff_off": float(np.mean(est_off)),
        "sd_arm_diff_across_seeds_crn": (float(np.std(est_on, ddof=1))
                                         if len(est_on) > 1 else float("nan")),
        "sd_arm_diff_across_seeds_off": (float(np.std(est_off, ddof=1))
                                         if len(est_off) > 1 else float("nan")),
        "per_seed_arm_diff_crn": est_on,
        "per_seed_arm_diff_off": est_off,
    }


def _jaccard(a: set, b: set) -> float:
    """Jaccard overlap of two key sets (1.0 = identical episode ids).

    Args:
        a: First set.
        b: Second set.

    Returns:
        ``|a & b| / |a | b|``, or NaN when both are empty.
    """
    union = a | b
    return float(len(a & b) / len(union)) if union else float("nan")


def main(argv=None) -> int:
    """Run the three CRN measurements and write one JSON report.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="runs/pid_overnight/pid_overnight/"
                                       "none-0-7dc82464b93e")
    ap.add_argument("--track", default="reinvent_base")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--episode-s", type=float, default=8.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--arms", default="none,pid-both")
    ap.add_argument("--out", default="runs/crn_proof/proof.json")
    args = ap.parse_args(argv)

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    base = _load_spec(args.run_dir)
    base = replace(base, obs_dr=replace(
        base.obs_dr, physics={"track_width_scale": (0.85, 1.15)}))

    per_seed = []
    hashes = {}
    for seed in args.seeds:
        runs = {}
        for arm in arm_names:
            spec = replace(base, control=ControlSpec(**ARMS[arm]))
            # A fresh process would start here: the seed pin is the only thing
            # the two arms share on the legacy path.
            seed_everything(seed)
            sim = _build(spec, args.track, args.num_envs, args.episode_s)
            policy = _RslActor(_policy_from(args.run_dir, spec, sim))
            sim.attach_scenarios(None)
            log_off: list = []
            m_off = evaluate_policy(sim, policy, steps=args.steps,
                                    episode_log=log_off)
            bank = build_scenario_bank(seed, args.episodes, sim)
            log_on: list = []
            m_on = evaluate_policy(sim, policy, steps=args.steps,
                                   episode_log=log_on, scenarios=bank)
            h1, _ = _trajectory_hash(sim, policy, min(args.steps, 200), bank)
            h2, _ = _trajectory_hash(sim, policy, min(args.steps, 200), bank)
            hashes.setdefault(seed, {})[arm] = (h1, h2)
            runs[arm] = {"off": log_off, "on": log_on,
                         "m_off": m_off, "m_on": m_on,
                         "bank": bank.digest()}
            log_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                   "episodes")
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
                for mode, log in (("off", log_off), ("on", log_on)):
                    with open(os.path.join(log_dir, f"{seed}_{arm}_{mode}.jsonl"),
                              "w") as fh:
                        for e in log:
                            fh.write(json.dumps(e) + "\n")
            print(f"[crn] seed {seed} arm {arm}: "
                  f"off prog={m_off.get('mean_progress_m', 0):.2f} "
                  f"on prog={m_on.get('mean_progress_m', 0):.2f} "
                  f"halts off/on={m_off.get('halts')}/{m_on.get('halts')} "
                  f"replay={'same' if h1 == h2 else 'DIFF'} "
                  f"bank={runs[arm]['bank'][:8]}", flush=True)
            del policy, sim
        per_seed.append({"seed": seed, "runs": runs})

    # ---- 1. bit-identical replay -----------------------------------------
    replay = []
    for seed, arms in hashes.items():
        for arm, (h1, h2) in arms.items():
            replay.append({"seed": seed, "arm": arm,
                           "identical": h1 == h2, "hash": h1})
    all_identical = all(r["identical"] for r in replay)

    # ---- 2/3. halt binding + paired vs unpaired variance -------------------
    ref = arm_names[0]
    contrasts = {}
    for other in arm_names[1:]:
        contrasts[f"{ref}_vs_{other}"] = {
            metric: _pair_stats(per_seed, ref, other, metric)
            for metric in ("progress_m", "return")}

    report = {
        "run_dir": os.path.abspath(args.run_dir),
        "track": args.track,
        "seeds": list(args.seeds),
        "arms": arm_names,
        "num_envs": args.num_envs,
        "steps": args.steps,
        "episode_s": args.episode_s,
        "bank_episodes": args.episodes,
        "replay": {"all_identical": all_identical, "runs": replay},
        "halts": {
            f"{ref}_vs_{other}": _halt_stats(per_seed, ref, other)
            for other in arm_names[1:]},
        "variance": contrasts,
        "per_seed": [_seed_summary(row) for row in per_seed],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("replay", "halts", "variance")},
                     indent=1)[:4000])
    print(f"[crn] wrote {args.out}")
    return 0


def _seed_summary(row: dict) -> dict:
    """JSON-safe per-seed summary: numeric metrics, per arm and mode.

    Args:
        row: One ``{"seed", "runs"}`` entry from the measurement loop.

    Returns:
        ``{seed, arms: {arm: {off: {...}, on: {...}, bank}}}`` with only the
        scalar metrics kept (NaN-free).
    """
    def scalars(metrics: dict) -> dict:
        return {k: float(v) for k, v in metrics.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}

    return {"seed": row["seed"],
            "arms": {arm: {"off": scalars(r["m_off"]),
                           "on": scalars(r["m_on"]),
                           "bank": r["bank"]}
                     for arm, r in row["runs"].items()}}


def _corr(paired: list) -> float:
    """Correlation implied by a paired difference's variance, when computable.

    Args:
        paired: Per-episode ``(a, b)`` progress pairs.

    Returns:
        Pearson correlation of the two arms' per-episode progress, or NaN for
        fewer than two pairs (the correlation is what makes Var(a-b) small).
    """
    if len(paired) < 2:
        return float("nan")
    a = np.array([p[0] for p in paired], dtype=float)
    b = np.array([p[1] for p in paired], dtype=float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


if __name__ == "__main__":
    raise SystemExit(main())
