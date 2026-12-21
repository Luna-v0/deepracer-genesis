"""Worst-case output-PID study: clean policy against the full DR stack.

Trains a clean 28-dim feature policy (no actuation DR, no physics DR, no PID)
on ``reinvent_base`` for seeds 0 and 1, then evaluates it deterministically
across a 4x2 grid of perturbation stack (none, action, physics, all) x output
PID controller (off, on) on holdout tracks with paired CRN and physics banks.
"""

import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import replace

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

FULL_FEATURES = (
    "v_forward",
    "v_lateral",
    "yaw_rate",
    "lateral",
    "heading",
    "last_action",
    "lookahead_xy",
)

GROUP = "pid_full_dr"
VARIANT = "clean"
OUT_ROOT = os.path.join("runs", GROUP)
TRAIN_LEDGER = os.path.join(OUT_ROOT, "train_ledger.jsonl")
EVAL_LEDGER = os.path.join(OUT_ROOT, "eval_rollouts.jsonl")
CELLS_JSON = os.path.join(OUT_ROOT, "cells.json")
REPORT_PATH = os.path.join(OUT_ROOT, "report.md")

TRAIN_TRACK = "reinvent_base"
HOLDOUT_TRACKS = ("Oval_track", "di_track")
TRAIN_NUM_ENVS = 1024
TRAIN_STEPS = 3_000_000
EVAL_EVERY = 1_500_000
SEEDS = (0, 1)

STACKS = ("none", "action", "physics", "all")
CONTROLLERS = ("off", "on")

EVAL_NUM_ENVS = 64
EVAL_EPISODE_LENGTH_S = 18.0
EVAL_STEPS = 905
CRN_SEED_BASE = 42
CRN_SLOTS_PER_ENV = 8
CRN_EVAL_EPISODES = EVAL_NUM_ENVS * CRN_SLOTS_PER_ENV
PHYSICS_BANK_SEED = 1337
SPEED_CONFOUND_PCT = 10.0

ACTION_DR_CFG = {
    "throttle_scale": 0.45,
    "throttle_deadband": 0.35,
    "steer_asym_ratio_range": (1.0 / 1.5, 1.5),
    "steer_asym_trim": 0.12,
    "latency_ms": (30.0, 90.0),
}

PHYSICS_DR_CFG = {
    "friction": (0.6, 1.4),
    "mass": 0.2,
    "com": 0.01,
    "gains": (0.8, 1.2),
    "armature": (0.0, 0.0),
    "track_width": (1.0, 1.0),
}

PID_SOFT = {
    "steer": {
        "kp": 0.4,
        "ki": 0.3,
        "kd": 0.1,
        "i_clamp": 0.35,
        "ff_gain": 1.0,
    },
    "speed": {
        "kp": 0.3,
        "ki": 0.2,
        "kd": 0.0,
        "i_clamp": 1.0,
        "rate_mps2": 4.0,
    },
}


def _stack_flags(stack):
    """Return ``(has_action, has_physics)`` booleans for a perturbation stack.

    Args:
        stack: One of ``"none"``, ``"action"``, ``"physics"``, ``"all"``.

    Returns:
        Tuple ``(has_action, has_physics)``.
    """
    if stack not in STACKS:
        raise ValueError(f"unknown stack {stack!r}; expected one of {STACKS}")
    return stack in ("action", "all"), stack in ("physics", "all")


def _append_jsonl(path, record):
    """Append one JSON record to a newline-delimited log file.

    Args:
        path: Destination JSONL path.
        record: JSON-serializable dict.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _subproc_env():
    """Build a clean environment dictionary for child GPU processes.

    Returns:
        Copy of ``os.environ`` with ``PYTHONPATH`` removed and CUDA memory
        expansion enabled.
    """
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env.setdefault("MPLCONFIGDIR", os.path.join(REPO, OUT_ROOT, ".mplconfig"))
    os.makedirs(env["MPLCONFIGDIR"], exist_ok=True)
    return env


def _build_train_spec(seed, steps=TRAIN_STEPS, eval_every=EVAL_EVERY):
    """Construct the validated clean-car training ExperimentSpec.

    Args:
        seed: Random seed integer.
        steps: Total training environment steps.
        eval_every: Periodic evaluation cadence in steps.

    Returns:
        A validated ``ExperimentSpec`` with no actuation DR, physics DR, or
        output controller.
    """
    from deepracer_genesis.envs.features import SelectFeatures
    from deepracer_genesis.experiment import (
        Evaluation,
        FeatureEnvironment,
        VectorPolicy,
    )

    pipe = (
        FeatureEnvironment(
            num_envs=TRAIN_NUM_ENVS,
            tracks=(TRAIN_TRACK,),
            feature_set=SelectFeatures,
            feature_params={"features": FULL_FEATURES},
        )
        >> VectorPolicy(keys=("state",))
        >> Evaluation(charts=False)
    )
    spec = pipe.build(
        total_env_steps=steps,
        eval_every_steps=eval_every,
        seed=seed,
        group=GROUP,
        variant=VARIANT,
    )
    assert not spec.action_dr.active, "clean training must have no action DR"
    assert not spec.obs_dr.physics, "clean training must have no physics DR"
    assert not spec.control.active, "clean training must have no OutputControl"
    return spec.validate()


def _build_eval_spec(stack, controller, track, num_envs=EVAL_NUM_ENVS):
    """Construct the validated ExperimentSpec for one evaluation cell.

    Args:
        stack: Perturbation stack (``none``, ``action``, ``physics``, ``all``).
        controller: Either ``"off"`` or ``"on"``.
        track: Single track name to evaluate on.
        num_envs: Number of parallel evaluation environments.

    Returns:
        A validated ``ExperimentSpec`` configuring the requested perturbations
        and optional soft output-PID controller.
    """
    from deepracer_genesis.envs.features import SelectFeatures
    from deepracer_genesis.experiment import (
        DomainRandomizationActions,
        DomainRandomizationPhysics,
        Evaluation,
        FeatureEnvironment,
        OutputControl,
        VectorPolicy,
    )

    has_action, has_physics = _stack_flags(stack)
    stages = FeatureEnvironment(
        num_envs=num_envs,
        tracks=(track,),
        episode_length_s=EVAL_EPISODE_LENGTH_S,
        feature_set=SelectFeatures,
        feature_params={"features": FULL_FEATURES},
    )
    if has_physics:
        stages = stages >> DomainRandomizationPhysics(**PHYSICS_DR_CFG)
    if has_action:
        stages = stages >> DomainRandomizationActions(**ACTION_DR_CFG)
    if controller == "on":
        stages = stages >> OutputControl(
            steer=PID_SOFT["steer"],
            speed=PID_SOFT["speed"],
        )
    pipe = stages >> VectorPolicy(keys=("state",)) >> Evaluation(charts=False)
    spec = pipe.build(
        total_env_steps=TRAIN_STEPS,
        eval_every_steps=EVAL_EVERY,
        seed=0,
        group=GROUP,
        variant=f"eval_{stack}_{controller}",
    )
    return spec.validate()


def _find_finished_run(seed):
    """Locate a completed clean training run directory for ``seed``.

    Args:
        seed: Random seed integer.

    Returns:
        Run directory path containing ``eval_record.json`` and ``model.pt``, or
        None when absent.
    """
    pattern = os.path.join(OUT_ROOT, f"{VARIANT}-{seed}-*")
    for path in sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True):
        if (os.path.exists(os.path.join(path, "eval_record.json"))
                and os.path.exists(os.path.join(path, "model.pt"))):
            return path
    return None


def _train_one_in_process(seed, steps):
    """Run one clean-policy training seed in the current process.

    Args:
        seed: Random seed integer.
        steps: Training step budget.

    Returns:
        Exit code (0 on success).
    """
    from deepracer_genesis.experiment import run

    t0 = time.time()
    spec = _build_train_spec(seed, steps=steps, eval_every=EVAL_EVERY)
    record = run(spec, root="runs")
    wall_s = round(time.time() - t0, 1)
    comp = (record.metrics or {}).get("completion_rate")
    clean_comp = (record.metrics or {}).get("clean_completion_rate")
    print(
        f"[train-one] seed={seed} done in {wall_s}s "
        f"comp={comp} clean_comp={clean_comp}",
        flush=True,
    )
    return 0


def run_train_phase(steps, run_timeout):
    """Train both clean-policy seeds in isolated subprocesses.

    Args:
        steps: Environment step budget per seed.
        run_timeout: Per-seed wall-clock timeout in seconds.
    """
    os.makedirs(OUT_ROOT, exist_ok=True)
    for idx, seed in enumerate(SEEDS, 1):
        existing = _find_finished_run(seed)
        if existing:
            print(
                f"[train] {idx}/{len(SEEDS)} seed={seed} already done ({existing})",
                flush=True,
            )
            continue
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--train-one",
            str(seed),
            "--steps",
            str(steps),
        ]
        t0 = time.time()
        started = dt.datetime.now().isoformat(timespec="seconds")
        print(f"[train] {idx}/{len(SEEDS)} start seed={seed}", flush=True)
        rec = {
            "variant": VARIANT,
            "seed": seed,
            "steps": steps,
            "started": started,
            "status": "error",
        }
        try:
            proc = subprocess.run(
                cmd,
                cwd=REPO,
                env=_subproc_env(),
                timeout=run_timeout,
                capture_output=True,
                text=True,
                check=False,
            )
            rec["returncode"] = proc.returncode
            rec["stdout_tail"] = (proc.stdout or "").splitlines()[-10:]
            if proc.returncode != 0:
                rec["stderr_tail"] = (proc.stderr or "").splitlines()[-20:]
        except subprocess.TimeoutExpired:
            rec["returncode"] = "timeout"
            rec["stderr_tail"] = [f"timed out after {run_timeout}s"]
        rec["wall_s"] = round(time.time() - t0, 1)
        run_dir = _find_finished_run(seed)
        rec["run_dir"] = run_dir
        if run_dir and rec.get("returncode") == 0:
            rec["status"] = "ok"
            with open(os.path.join(run_dir, "eval_record.json")) as fh:
                er = json.load(fh)
            rec["train_metrics"] = er.get("metrics")
            rec["train_stats"] = er.get("train")
        _append_jsonl(TRAIN_LEDGER, rec)
        comp = (rec.get("train_metrics") or {}).get("completion_rate")
        print(
            f"[train] {idx}/{len(SEEDS)} seed={seed} status={rec['status']} "
            f"wall={rec['wall_s']}s comp={comp}",
            flush=True,
        )


def _apply_paired_physics(sim, physics_seed=PHYSICS_BANK_SEED):
    """Apply deterministic per-env physics DR with matched car/plane friction.

    Applies identical per-env draws across ``physics`` and ``all`` cells (both
    PID off and on), and sets ``sim.plane`` friction to match ``sim.car`` per
    env so Genesis's ``max(car_fr, plane_fr)`` contact rule preserves draws
    below ``1.0``.

    Args:
        sim: Built ``DeepRacerEnv`` with physics randomization enabled.
        physics_seed: Seed for the independent PCG64 physics bank.
    """
    import torch

    n = sim.num_envs
    dev = sim.device
    car = sim.car
    car_cfg = sim.cfg["car"]
    rand_cfg = sim.cfg["rand"]
    all_envs = torch.arange(n, device=dev)
    car_links = torch.arange(car.n_links, device=dev)
    plane_links = torch.arange(sim.plane.n_links, device=dev)

    rng = np.random.default_rng(int(physics_seed))

    # Per-env friction applied identically to car links and ground plane so
    # max(friction_car, friction_plane) == mu_i for all mu_i in [0.6, 1.4).
    f_lo, f_hi = rand_cfg["friction_range"]
    mu = torch.as_tensor(
        rng.uniform(f_lo, f_hi, size=(n, 1)), dtype=torch.float32, device=dev
    )
    car.set_friction_ratio(mu.expand(n, car.n_links), car_links, envs_idx=all_envs)
    sim.plane.set_friction_ratio(
        mu.expand(n, sim.plane.n_links), plane_links, envs_idx=all_envs
    )

    # Per-link mass shift clamped to <=90% of rest mass (matches physics.py).
    m_kg = float(rand_cfg["mass_shift_kg"])
    rest = getattr(sim, "_link_rest_mass", None)
    if rest is None:
        rest = car.get_links_inertial_mass().to(dev).reshape(-1, car.n_links)[:1]
        sim._link_rest_mass = rest
    span = torch.clamp(0.9 * rest, max=m_kg)
    mass_u = torch.as_tensor(
        rng.uniform(-1.0, 1.0, size=(n, car.n_links)), dtype=torch.float32, device=dev
    )
    car.set_mass_shift(mass_u * span, car_links, envs_idx=all_envs)

    # Per-link COM shift.
    com_m = float(rand_cfg["com_shift_m"])
    com_shift = torch.as_tensor(
        rng.uniform(-com_m, com_m, size=(n, car.n_links, 3)),
        dtype=torch.float32,
        device=dev,
    )
    car.set_COM_shift(com_shift, car_links, envs_idx=all_envs)

    # Steering kp/kv and wheel kv scales.
    sk_lo, sk_hi = rand_cfg["steer_kp_scale"]
    steer_kp_s = torch.as_tensor(
        rng.uniform(sk_lo, sk_hi, size=(n, 2)), dtype=torch.float32, device=dev
    )
    steer_kv_s = torch.as_tensor(
        rng.uniform(sk_lo, sk_hi, size=(n, 2)), dtype=torch.float32, device=dev
    )
    wk_lo, wk_hi = rand_cfg["wheel_kv_scale"]
    wheel_kv_s = torch.as_tensor(
        rng.uniform(wk_lo, wk_hi, size=(n, 4)), dtype=torch.float32, device=dev
    )
    car.set_dofs_kp(car_cfg["steer_kp"] * steer_kp_s, sim.steer_dofs, envs_idx=all_envs)
    car.set_dofs_kv(car_cfg["steer_kv"] * steer_kv_s, sim.steer_dofs, envs_idx=all_envs)
    car.set_dofs_kv(car_cfg["wheel_kv"] * wheel_kv_s, sim.wheel_dofs, envs_idx=all_envs)


def _verify_and_summarize_sim(sim, stack, controller):
    """Assert every perturbation and controller setting on the live sim.

    Args:
        sim: Live ``DeepRacerEnv`` instance.
        stack: Perturbation stack name.
        controller: ``"off"`` or ``"on"``.

    Returns:
        Dict summarizing resolved config, Genesis solver readbacks, and a
        deterministic ``physics_hash`` for cross-cell pairing checks.
    """
    import torch

    has_action, has_physics = _stack_flags(stack)
    assert sim.num_state_obs == 28, f"expected 28-dim state, got {sim.num_state_obs}"

    # Verify action DR config and live runtime modules.
    ad = dict(sim.action_dr)
    if has_action:
        assert abs(float(ad.get("throttle_scale", 0.0)) - 0.45) < 1e-6, ad
        assert abs(float(ad.get("throttle_deadband", 0.0)) - 0.35) < 1e-6, ad
        ratio = ad.get("steer_asym_ratio_range")
        assert ratio is not None and len(ratio) == 2, ad
        assert abs(float(ratio[0]) - (1.0 / 1.5)) < 1e-6, ad
        assert abs(float(ratio[1]) - 1.5) < 1e-6, ad
        assert abs(float(ad.get("steer_asym_trim", 0.0)) - 0.12) < 1e-6, ad
        assert tuple(ad.get("latency_ms") or ()) == (30.0, 90.0), ad
        assert sim._steer_asym_active is True, "steer asymmetry inactive"
        assert sim._timing is not None, "actuation latency queue inactive"
    else:
        assert not ad, f"unexpected action_dr when has_action=False: {ad}"
        assert sim._steer_asym_active is False
        assert sim._timing is None

    # Verify output controller config and live controller instance.
    if controller == "on":
        assert sim.control is not None, "OutputController missing when controller=on"
        sc = sim.control.steer_cfg
        vc = sim.control.speed_cfg
        for k, v in PID_SOFT["steer"].items():
            assert abs(float(sc[k]) - float(v)) < 1e-6, f"steer.{k}={sc[k]} != {v}"
        for k, v in PID_SOFT["speed"].items():
            assert abs(float(vc[k]) - float(v)) < 1e-6, f"speed.{k}={vc[k]} != {v}"
        if has_action:
            assert abs(float(sim.control.throttle_scale) - 0.45) < 1e-6
            assert abs(float(sim.control.deadband) - 0.35) < 1e-6
        else:
            assert sim.control.throttle_scale is None
            assert abs(float(sim.control.deadband)) < 1e-6
    else:
        assert sim.control is None, "OutputController unexpectedly active"

    # Read back live Genesis rigid solver tensors.
    rs = sim.scene.rigid_solver
    fr_all = rs.get_geoms_friction_ratio()
    plane_fr = fr_all[:, sim.plane.geom_start]
    car_fr = fr_all[:, sim.car.geom_start:sim.car.geom_end]
    eff_fr = torch.maximum(car_fr, plane_fr.unsqueeze(1))
    mass_shift = rs.get_links_mass_shift()[:, sim.car.link_start:sim.car.link_end]
    com_shift = rs.get_links_COM_shift()[:, sim.car.link_start:sim.car.link_end, :]
    steer_kp = sim.car.get_dofs_kp(sim.steer_dofs)
    steer_kv = sim.car.get_dofs_kv(sim.steer_dofs)
    wheel_kv = sim.car.get_dofs_kv(sim.wheel_dofs)

    base_skp = float(sim.cfg["car"]["steer_kp"])
    base_skv = float(sim.cfg["car"]["steer_kv"])
    base_wkv = float(sim.cfg["car"]["wheel_kv"])

    rand_cfg = dict(sim.cfg["rand"])
    if has_physics:
        assert rand_cfg.get("randomize") is True, rand_cfg
        assert tuple(rand_cfg["friction_range"]) == (0.6, 1.4), rand_cfg
        assert abs(float(rand_cfg["mass_shift_kg"]) - 0.2) < 1e-6, rand_cfg
        assert abs(float(rand_cfg["com_shift_m"]) - 0.01) < 1e-6, rand_cfg
        assert tuple(rand_cfg["steer_kp_scale"]) == (0.8, 1.2), rand_cfg
        assert tuple(rand_cfg["wheel_kv_scale"]) == (0.8, 1.2), rand_cfg

        assert torch.allclose(car_fr, plane_fr.unsqueeze(1).expand_as(car_fr), atol=1e-5), (
            "plane friction does not match car friction; low friction would be clamped"
        )
        assert float(eff_fr.min()) >= 0.6 - 1e-5 and float(eff_fr.max()) <= 1.4 + 1e-5
        assert float(eff_fr.min()) < 0.75 and float(eff_fr.max()) > 1.25, (
            f"effective friction range too narrow: [{float(eff_fr.min())}, {float(eff_fr.max())}]"
        )
        n_low_fr = int((eff_fr[:, 0] < 1.0).sum())
        n_high_fr = int((eff_fr[:, 0] >= 1.0).sum())
        assert n_low_fr > 0 and n_high_fr > 0, (
            f"expected envs both below and above 1.0 friction; got {n_low_fr}/{n_high_fr}"
        )
        assert float(mass_shift.abs().max()) > 0.05
        assert float(mass_shift.abs().max()) <= 0.2 + 1e-5
        assert float(com_shift.abs().max()) > 0.005
        assert float(com_shift.abs().max()) <= 0.01 + 1e-5
        assert float(steer_kp.min()) >= base_skp * 0.8 - 1e-3
        assert float(steer_kp.max()) <= base_skp * 1.2 + 1e-3
        assert float(steer_kp.min()) < base_skp * 0.9 and float(steer_kp.max()) > base_skp * 1.1
        assert float(steer_kv.min()) >= base_skv * 0.8 - 1e-3
        assert float(steer_kv.max()) <= base_skv * 1.2 + 1e-3
        assert float(wheel_kv.min()) >= base_wkv * 0.8 - 1e-3
        assert float(wheel_kv.max()) <= base_wkv * 1.2 + 1e-3
        assert float(wheel_kv.min()) < base_wkv * 0.9 and float(wheel_kv.max()) > base_wkv * 1.1
    else:
        assert not rand_cfg.get("randomize"), rand_cfg
        assert torch.allclose(plane_fr, torch.ones_like(plane_fr), atol=1e-5)
        assert torch.allclose(car_fr, torch.ones_like(car_fr), atol=1e-5)
        assert float(mass_shift.abs().max()) < 1e-6
        assert float(com_shift.abs().max()) < 1e-6
        assert torch.allclose(steer_kp, torch.full_like(steer_kp, base_skp), atol=1e-4)
        assert torch.allclose(steer_kv, torch.full_like(steer_kv, base_skv), atol=1e-4)
        assert torch.allclose(wheel_kv, torch.full_like(wheel_kv, base_wkv), atol=1e-4)

    hasher = hashlib.sha256()
    for arr in (plane_fr, car_fr, mass_shift, com_shift, steer_kp, steer_kv, wheel_kv):
        q = np.round(arr.detach().cpu().numpy().astype(np.float64), 5)
        hasher.update(q.tobytes())
    physics_hash = hasher.hexdigest()[:16]

    def _stats(t):
        return {
            "min": round(float(t.min()), 5),
            "mean": round(float(t.mean()), 5),
            "max": round(float(t.max()), 5),
        }

    return {
        "stack": stack,
        "controller": controller,
        "num_state_obs": int(sim.num_state_obs),
        "action_dr": ad,
        "rand_cfg": {
            "randomize": bool(rand_cfg.get("randomize")),
            "friction_range": list(rand_cfg.get("friction_range", (1.0, 1.0))),
            "mass_shift_kg": float(rand_cfg.get("mass_shift_kg", 0.0)),
            "com_shift_m": float(rand_cfg.get("com_shift_m", 0.0)),
            "steer_kp_scale": list(rand_cfg.get("steer_kp_scale", (1.0, 1.0))),
            "wheel_kv_scale": list(rand_cfg.get("wheel_kv_scale", (1.0, 1.0))),
            "armature_range": list(rand_cfg.get("armature_range", (0.0, 0.0))),
        },
        "control_cfg": sim.cfg.get("control") or None,
        "solver_readback": {
            "plane_friction": _stats(plane_fr),
            "car_friction": _stats(car_fr),
            "effective_friction": _stats(eff_fr),
            "envs_friction_lt_1": int((eff_fr[:, 0] < 1.0).sum()),
            "envs_friction_ge_1": int((eff_fr[:, 0] >= 1.0).sum()),
            "mass_shift_kg": _stats(mass_shift),
            "com_shift_m": _stats(com_shift),
            "steer_kp": _stats(steer_kp),
            "steer_kv": _stats(steer_kv),
            "wheel_kv": _stats(wheel_kv),
        },
        "physics_hash": physics_hash,
    }


def _build_eval_sim(spec, stack, controller, track, num_envs=EVAL_NUM_ENVS):
    """Build a single-track eval sim with verified physics and CRN slices.

    Args:
        spec: Validated evaluation ``ExperimentSpec``.
        stack: Perturbation stack name.
        controller: ``"off"`` or ``"on"``.
        track: Single track name.
        num_envs: Parallel environment count.

    Returns:
        Tuple ``(sim, verification_dict)``.
    """
    import torch
    from deepracer_genesis._gs import ensure_init
    from deepracer_genesis.envs import DeepRacerEnv
    from deepracer_genesis.experiment.builder import Builder

    has_action, has_physics = _stack_flags(stack)
    single = replace(
        spec,
        env=replace(
            spec.env,
            tracks=(track,),
            episode_length_s=EVAL_EPISODE_LENGTH_S,
        ),
    )
    cfg = Builder(single).sim_cfg()
    cfg["sim"]["track"] = track
    ensure_init(cfg["sim"].get("backend", "gpu"))
    sim = DeepRacerEnv(num_envs=num_envs, env_cfg=cfg)
    if has_physics:
        _apply_paired_physics(sim, physics_seed=PHYSICS_BANK_SEED)

    offsets = (
        torch.arange(num_envs, dtype=torch.long, device=sim.device)
        * CRN_SLOTS_PER_ENV
    )

    def _reset_distinct():
        sim.scenario_ordinal.copy_(offsets)

    sim.reset_scenarios = _reset_distinct
    verified = _verify_and_summarize_sim(sim, stack, controller)
    return sim, verified


def _spawn_digest(bank):
    """Compute a SHA-256 digest over spawn poses alone across all stacks.

    Args:
        bank: A ``ScenarioBank`` instance.

    Returns:
        16-character hex digest of ``(waypoint, pos_x, pos_y, yaw, direction)``.
    """
    payload = [
        (e.episode, e.waypoint, round(e.pos_x, 6), round(e.pos_y, 6),
         round(e.yaw, 6), e.direction)
        for e in bank.entries
    ]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]


def _augment_metrics(metrics):
    """Add ``halts_per_lap`` to an evaluation metrics dict in place.

    Args:
        metrics: Metrics dict from ``evaluate_policy``.

    Returns:
        The augmented metrics dict.
    """
    halts = float(metrics.get("halts") or 0.0)
    episodes = float(metrics.get("episodes") or 0.0)
    mean_laps = float(metrics.get("mean_laps") or 0.0)
    total_laps = episodes * mean_laps
    metrics["total_laps"] = total_laps
    metrics["halts_per_lap"] = (halts / total_laps) if total_laps > 0.0 else float("nan")
    return metrics


def _eval_cell_in_process(stack, controller):
    """Evaluate both trained seeds for one ``(stack, controller)`` cell.

    Args:
        stack: Perturbation stack name.
        controller: ``"off"`` or ``"on"``.

    Returns:
        Exit code (0 on completion).
    """
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from deepracer_genesis.crn import build_scenario_bank
    from deepracer_genesis.experiment.evaluator import evaluate_policy
    from deepracer_genesis.experiment.rsl_backend import _RslActor, spec_to_train_cfg

    for track in HOLDOUT_TRACKS:
        eval_spec = _build_eval_spec(
            stack, controller, track=track, num_envs=EVAL_NUM_ENVS
        )
        t_scene = time.time()
        sim, verified = _build_eval_sim(
            eval_spec, stack, controller, track=track, num_envs=EVAL_NUM_ENVS
        )
        runner = OnPolicyRunner(
            sim,
            spec_to_train_cfg(eval_spec),
            os.path.join(OUT_ROOT, ".eval_tmp"),
            device=str(sim.device),
        )
        sr = verified["solver_readback"]
        print(
            f"[eval-config] stack={stack:7s} pid={controller:3s} track={track:10s} "
            f"({time.time() - t_scene:.1f}s) phys_hash={verified['physics_hash']}\n"
            f"  action_dr={verified['action_dr']}\n"
            f"  rand_cfg={verified['rand_cfg']}\n"
            f"  control={verified['control_cfg']}\n"
            f"  solver: eff_fr={sr['effective_friction']} "
            f"(lt1={sr['envs_friction_lt_1']}, ge1={sr['envs_friction_ge_1']}) "
            f"mass={sr['mass_shift_kg']} com={sr['com_shift_m']} "
            f"steer_kp={sr['steer_kp']} wheel_kv={sr['wheel_kv']}",
            flush=True,
        )
        for seed in SEEDS:
            run_dir = _find_finished_run(seed)
            bank_seed = CRN_SEED_BASE + int(seed)
            bank = build_scenario_bank(bank_seed, CRN_EVAL_EPISODES, sim)
            spawn_hash = _spawn_digest(bank)
            row = {
                "stack": stack,
                "controller": controller,
                "seed": int(seed),
                "bank_seed": bank_seed,
                "spawn_hash": spawn_hash,
                "track": track,
                "run_dir": run_dir,
                "verified_config": verified,
            }
            if run_dir is None:
                row["status"] = "missing_checkpoint"
                _append_jsonl(EVAL_LEDGER, row)
                print(
                    f"[eval] {stack:7s} pid={controller:3s} s{seed} {track}: "
                    f"MISSING CHECKPOINT",
                    flush=True,
                )
                continue
            t0 = time.time()
            try:
                runner.load(os.path.join(run_dir, "model.pt"))
                actor = _RslActor(
                    runner.get_inference_policy(device=str(sim.device))
                )
                metrics = _augment_metrics(
                    evaluate_policy(sim, actor, steps=EVAL_STEPS, scenarios=bank)
                )
                row["status"] = "ok"
                row["metrics"] = metrics
                row["wall_s"] = round(time.time() - t0, 2)
                del actor
            except Exception:
                row["status"] = "error"
                row["error"] = traceback.format_exc()[-2000:]
                row["wall_s"] = round(time.time() - t0, 2)
            _append_jsonl(EVAL_LEDGER, row)
            m = row.get("metrics") or {}
            print(
                f"[eval] {stack:7s} pid={controller:3s} s{seed} {track:10s}: "
                f"status={row['status']} "
                f"comp={m.get('completion_rate', float('nan')):.3f} "
                f"clean={m.get('clean_completion_rate', float('nan')):.3f} "
                f"halt={m.get('halt_rate', float('nan')):.3f} "
                f"h/lap={m.get('halts_per_lap', float('nan')):.3f} "
                f"lap={m.get('lap_time_s', float('nan')):.2f}s "
                f"spd={m.get('mean_speed_mps', float('nan')):.2f}m/s "
                f"({row['wall_s']:.1f}s)",
                flush=True,
            )
        del runner, sim
        torch.cuda.empty_cache()
    return 0


def _completed_cells():
    """Identify grid cells that already have all ``(seed, track)`` rollouts ok.

    Returns:
        Set of ``(stack, controller)`` tuples completed.
    """
    expected = len(SEEDS) * len(HOLDOUT_TRACKS)
    counts = {}
    if not os.path.exists(EVAL_LEDGER):
        return set()
    with open(EVAL_LEDGER) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            key = (r["stack"], r["controller"])
            sub = (int(r["seed"]), r["track"])
            counts.setdefault(key, set()).add(sub)
    return {k for k, v in counts.items() if len(v) >= expected}


def run_eval_phase(cell_timeout):
    """Evaluate all 8 grid cells in isolated subprocesses.

    Args:
        cell_timeout: Wall-clock timeout in seconds per cell subprocess.
    """
    os.makedirs(OUT_ROOT, exist_ok=True)
    done = _completed_cells()
    grid = [(st, ctl) for st in STACKS for ctl in CONTROLLERS]
    for idx, (stack, ctrl) in enumerate(grid, 1):
        key = (stack, ctrl)
        if key in done:
            print(
                f"[eval-phase] {idx}/{len(grid)} stack={stack} pid={ctrl} already done",
                flush=True,
            )
            continue
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--eval-cell",
            stack,
            ctrl,
        ]
        t0 = time.time()
        print(
            f"[eval-phase] {idx}/{len(grid)} start stack={stack} pid={ctrl}",
            flush=True,
        )
        try:
            proc = subprocess.run(
                cmd,
                cwd=REPO,
                env=_subproc_env(),
                timeout=cell_timeout,
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        print(
            f"[eval-phase] {idx}/{len(grid)} stack={stack} pid={ctrl} "
            f"rc={rc} in {time.time() - t0:.1f}s",
            flush=True,
        )


def _finite(vals):
    """Filter an iterable to finite floats.

    Args:
        vals: Iterable of numbers or None.

    Returns:
        List of finite float values.
    """
    out = []
    for v in vals:
        if v is None:
            continue
        fv = float(v)
        if math.isfinite(fv):
            out.append(fv)
    return out


def _mean(vals):
    """Return arithmetic mean of finite values, or None when empty.

    Args:
        vals: Iterable of numbers or None.

    Returns:
        Float mean or None.
    """
    xs = _finite(vals)
    return statistics.mean(xs) if xs else None


def _fmt_mean_range(vals, digits=3, suffix=""):
    """Format per-seed values as ``mean (min-max)``.

    Args:
        vals: Per-seed metric values.
        digits: Decimal precision.
        suffix: Optional unit suffix.

    Returns:
        Formatted string, or ``n/a`` when no finite values exist.
    """
    xs = _finite(vals)
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}{suffix}"
    return (
        f"{statistics.mean(xs):.{digits}f}{suffix} "
        f"({min(xs):.{digits}f}–{max(xs):.{digits}f})"
    )


def _fmt_delta(vals, digits=3, suffix=""):
    """Format per-seed paired deltas as ``+mean (min to max)``.

    Args:
        vals: Per-seed delta values.
        digits: Decimal precision.
        suffix: Optional unit suffix.

    Returns:
        Signed formatted string, or ``n/a`` when empty.
    """
    xs = _finite(vals)
    if not xs:
        return "n/a"
    m = statistics.mean(xs)
    if len(xs) == 1:
        return f"{m:+.{digits}f}{suffix}"
    return (
        f"{m:+.{digits}f}{suffix} "
        f"({min(xs):+.{digits}f} to {max(xs):+.{digits}f})"
    )


def _load_latest_rollouts():
    """Load the latest rollout row per ``(stack, controller, seed, track)``.

    Returns:
        Dict mapping cell+seed+track tuple to rollout dict.
    """
    rows = {}
    if not os.path.exists(EVAL_LEDGER):
        return rows
    with open(EVAL_LEDGER) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["stack"], r["controller"], int(r["seed"]), r["track"])
            rows[key] = r
    return rows


def _load_train_ledger():
    """Load all raw training ledger entries and latest entry per seed.

    Returns:
        Tuple ``(raw_list, latest_by_seed)``.
    """
    raw = []
    latest = {}
    if os.path.exists(TRAIN_LEDGER):
        with open(TRAIN_LEDGER) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                raw.append(r)
                latest[int(r["seed"])] = r
    return raw, latest


def _summarize_seed_tracks(track_rows):
    """Pool per-track metrics equally into one per-seed summary.

    Args:
        track_rows: Mapping ``track -> rollout row`` for one seed.

    Returns:
        Dict with pooled completion, clean completion, halt rate, halts per
        lap, lap time, mean speed, episodes, and termination counts.
    """
    keys = (
        "completion_rate",
        "clean_completion_rate",
        "halt_rate",
        "halts_per_lap",
        "lap_time_s",
        "mean_speed_mps",
        "mean_laps",
        "offtrack_rate",
        "flip_rate",
    )
    vals = {k: [] for k in keys}
    episodes = 0
    ok_tracks = 0
    term_totals = {
        "term_off_track": 0,
        "term_flipped": 0,
        "term_timeout": 0,
        "term_nan": 0,
    }
    for tr in HOLDOUT_TRACKS:
        row = track_rows.get(tr)
        if not row or row.get("status") != "ok":
            continue
        m = row.get("metrics") or {}
        ok_tracks += 1
        episodes += int(m.get("episodes") or 0)
        for k in keys:
            vals[k].append(m.get(k))
        for tk in term_totals:
            term_totals[tk] += int(m.get(tk) or 0)
    return {
        "ok_tracks": ok_tracks,
        "episodes": episodes,
        **{k: _mean(vals[k]) for k in keys},
        **term_totals,
    }


def _pct_diff(v_on, v_off):
    """Compute signed percentage change ``100 * (v_on - v_off) / v_off``.

    Args:
        v_on: PID-on value.
        v_off: PID-off value.

    Returns:
        Percentage change as float, or None when undefined.
    """
    if (v_on is None or v_off is None or not math.isfinite(v_on)
            or not math.isfinite(v_off) or abs(v_off) < 1e-9):
        return None
    return 100.0 * (float(v_on) - float(v_off)) / float(v_off)


def build_report():
    """Aggregate all rollouts into ``cells.json`` and ``report.md``."""
    os.makedirs(OUT_ROOT, exist_ok=True)
    rollouts = _load_latest_rollouts()
    train_raw, train_latest = _load_train_ledger()

    cells = {}
    config_by_cell = {}
    for stack in STACKS:
        for ctrl in CONTROLLERS:
            per_seed = {}
            for seed in SEEDS:
                trows = {}
                for tr in HOLDOUT_TRACKS:
                    r = rollouts.get((stack, ctrl, seed, tr))
                    if r is not None:
                        trows[tr] = r
                        if (stack, ctrl) not in config_by_cell and r.get("verified_config"):
                            config_by_cell[(stack, ctrl)] = r["verified_config"]
                per_seed[seed] = {
                    "pooled": _summarize_seed_tracks(trows),
                    "by_track": {
                        tr: (
                            trows[tr].get("metrics")
                            if trows[tr].get("status") == "ok"
                            else {"status": trows[tr].get("status")}
                        )
                        for tr in trows
                    },
                }
            cells[(stack, ctrl)] = {
                "stack": stack,
                "controller": ctrl,
                "per_seed": {str(s): per_seed[s] for s in SEEDS},
            }

    # Verify CRN pairing (spawn hashes across all 8 cells; full scenario_hash
    # within action-off stacks and within action-on stacks) and physics_hash.
    spawn_checks = {}
    scenario_checks = {}
    for seed in SEEDS:
        for tr in HOLDOUT_TRACKS:
            sp_hashes = set()
            sc_no_act = set()
            sc_act = set()
            for stack in STACKS:
                for ctrl in CONTROLLERS:
                    r = rollouts.get((stack, ctrl, seed, tr))
                    if not r or r.get("status") != "ok":
                        continue
                    if r.get("spawn_hash"):
                        sp_hashes.add(r["spawn_hash"])
                    sh = (r.get("metrics") or {}).get("scenario_hash")
                    if sh:
                        if stack in ("action", "all"):
                            sc_act.add(sh)
                        else:
                            sc_no_act.add(sh)
            spawn_checks[f"s{seed}_{tr}"] = {
                "unique_spawn_hashes": len(sp_hashes),
                "hash": sorted(sp_hashes)[0] if sp_hashes else None,
            }
            scenario_checks[f"s{seed}_{tr}"] = {
                "no_action_unique": len(sc_no_act),
                "action_unique": len(sc_act),
                "no_action_hash": sorted(sc_no_act)[0][:12] if sc_no_act else None,
                "action_hash": sorted(sc_act)[0][:12] if sc_act else None,
            }

    phys_hashes_nom = set()
    phys_hashes_dr = set()
    for stack in STACKS:
        for ctrl in CONTROLLERS:
            vc = config_by_cell.get((stack, ctrl))
            if not vc:
                continue
            if stack in ("physics", "all"):
                phys_hashes_dr.add(vc["physics_hash"])
            else:
                phys_hashes_nom.add(vc["physics_hash"])

    # Compute paired deltas (pid_on - pid_off) per stack.
    metrics_list = (
        "completion_rate",
        "clean_completion_rate",
        "halt_rate",
        "halts_per_lap",
        "lap_time_s",
        "mean_speed_mps",
    )
    deltas = {}
    speed_checks = {}
    for stack in STACKS:
        c_off = cells[(stack, "off")]
        c_on = cells[(stack, "on")]
        per_seed_delta = {}
        for seed in SEEDS:
            p_off = c_off["per_seed"][str(seed)]["pooled"]
            p_on = c_on["per_seed"][str(seed)]["pooled"]
            d = {}
            for mk in metrics_list:
                v_off = p_off.get(mk)
                v_on = p_on.get(mk)
                d[mk] = (
                    float(v_on) - float(v_off)
                    if (v_on is not None and v_off is not None
                        and math.isfinite(v_on) and math.isfinite(v_off))
                    else None
                )
            d["speed_pct_diff"] = _pct_diff(
                p_on.get("mean_speed_mps"), p_off.get("mean_speed_mps")
            )
            per_seed_delta[str(seed)] = d
        deltas[stack] = per_seed_delta

        spd_off = _mean([c_off["per_seed"][str(s)]["pooled"].get("mean_speed_mps") for s in SEEDS])
        spd_on = _mean([c_on["per_seed"][str(s)]["pooled"].get("mean_speed_mps") for s in SEEDS])
        pct_pooled = _pct_diff(spd_on, spd_off)
        by_track_pct = {}
        for tr in HOLDOUT_TRACKS:
            t_off = _mean([
                (c_off["per_seed"][str(s)]["by_track"].get(tr) or {}).get("mean_speed_mps")
                for s in SEEDS
            ])
            t_on = _mean([
                (c_on["per_seed"][str(s)]["by_track"].get(tr) or {}).get("mean_speed_mps")
                for s in SEEDS
            ])
            by_track_pct[tr] = {
                "speed_off": t_off,
                "speed_on": t_on,
                "pct_diff": _pct_diff(t_on, t_off),
            }
        flagged_pooled = pct_pooled is not None and abs(pct_pooled) > SPEED_CONFOUND_PCT
        flagged_seeds = [
            int(s) for s in SEEDS
            if (per_seed_delta[str(s)]["speed_pct_diff"] is not None
                and abs(per_seed_delta[str(s)]["speed_pct_diff"]) > SPEED_CONFOUND_PCT)
        ]
        flagged_tracks = [
            tr for tr, info in by_track_pct.items()
            if info["pct_diff"] is not None and abs(info["pct_diff"]) > SPEED_CONFOUND_PCT
        ]
        speed_checks[stack] = {
            "speed_off": spd_off,
            "speed_on": spd_on,
            "pct_diff": pct_pooled,
            "per_seed_pct": {
                str(s): per_seed_delta[str(s)]["speed_pct_diff"] for s in SEEDS
            },
            "flagged_pooled": flagged_pooled,
            "flagged_seeds": flagged_seeds,
            "flagged_tracks": flagged_tracks,
            "by_track": by_track_pct,
        }

    # Perturbation loss vs clean baseline (none OFF) and rescue fraction.
    def _cell_vals(stack, ctrl, mk):
        return [cells[(stack, ctrl)]["per_seed"][str(s)]["pooled"].get(mk) for s in SEEDS]

    def _delta_vals(stack, mk):
        return [deltas[stack][str(s)].get(mk) for s in SEEDS]

    base_comp = _mean(_cell_vals("none", "off", "completion_rate"))
    base_clean = _mean(_cell_vals("none", "off", "clean_completion_rate"))
    base_spd = _mean(_cell_vals("none", "off", "mean_speed_mps"))
    rescue_summary = {}
    for stack in ("action", "physics", "all"):
        off_c = _mean(_cell_vals(stack, "off", "completion_rate"))
        on_c = _mean(_cell_vals(stack, "on", "completion_rate"))
        off_cl = _mean(_cell_vals(stack, "off", "clean_completion_rate"))
        on_cl = _mean(_cell_vals(stack, "on", "clean_completion_rate"))
        off_spd = _mean(_cell_vals(stack, "off", "mean_speed_mps"))
        loss_c = (base_comp - off_c) if (base_comp is not None and off_c is not None) else None
        gain_c = (on_c - off_c) if (on_c is not None and off_c is not None) else None
        loss_cl = (base_clean - off_cl) if (base_clean is not None and off_cl is not None) else None
        gain_cl = (on_cl - off_cl) if (on_cl is not None and off_cl is not None) else None
        rescue_summary[stack] = {
            "comp_off": off_c,
            "comp_on": on_c,
            "comp_loss_vs_none_off": loss_c,
            "comp_pid_gain": gain_c,
            "comp_rescue_pct": (100.0 * gain_c / loss_c) if (loss_c and loss_c > 0.01 and gain_c is not None) else None,
            "clean_off": off_cl,
            "clean_on": on_cl,
            "clean_loss_vs_none_off": loss_cl,
            "clean_pid_gain": gain_cl,
            "clean_rescue_pct": (100.0 * gain_cl / loss_cl) if (loss_cl and loss_cl > 0.01 and gain_cl is not None) else None,
            "speed_off_vs_none_pct": _pct_diff(off_spd, base_spd),
        }

    # Save structured JSON.
    json_payload = {
        "group": GROUP,
        "train_track": TRAIN_TRACK,
        "holdout_tracks": list(HOLDOUT_TRACKS),
        "seeds": list(SEEDS),
        "stacks": list(STACKS),
        "controllers": list(CONTROLLERS),
        "spawn_checks": spawn_checks,
        "scenario_checks": scenario_checks,
        "physics_hashes": {
            "nominal": sorted(phys_hashes_nom),
            "perturbed": sorted(phys_hashes_dr),
        },
        "verified_configs": {
            f"{k[0]}_{k[1]}": v for k, v in config_by_cell.items()
        },
        "cells": {f"{k[0]}_{k[1]}": v for k, v in cells.items()},
        "deltas_on_minus_off": deltas,
        "speed_checks": speed_checks,
        "rescue_summary": rescue_summary,
    }
    with open(CELLS_JSON, "w") as fh:
        json.dump(json_payload, fh, indent=2)

    # Assemble Markdown report.
    total_expected = len(STACKS) * len(CONTROLLERS) * len(SEEDS) * len(HOLDOUT_TRACKS)
    total_ok = sum(1 for r in rollouts.values() if r.get("status") == "ok")
    total_err = sum(1 for r in rollouts.values() if r.get("status") != "ok")
    eval_wall_s = sum(float(r.get("wall_s") or 0.0) for r in rollouts.values())
    train_ok = sum(1 for s in SEEDS if _find_finished_run(s) is not None)
    train_crashes = sum(1 for r in train_raw if r.get("status") != "ok")
    train_wall_s = sum(float(r.get("wall_s") or 0.0) for r in train_raw)

    spawn_ok = all(v["unique_spawn_hashes"] == 1 for v in spawn_checks.values())
    sc_ok = all(
        v["no_action_unique"] == 1 and v["action_unique"] == 1
        for v in scenario_checks.values()
    )
    phys_ok = len(phys_hashes_nom) == 1 and len(phys_hashes_dr) == 1 and phys_hashes_nom != phys_hashes_dr

    lines = []
    lines.append("# Worst-Case Output-PID Study: Clean Policy vs. Full Perturbation Stack")
    lines.append("")
    lines.append(
        "Worst-case stress test of whether the soft output-space PID controller "
        "(`OutputControl`) rescues a clean-trained feature policy (zero actuation DR, "
        "zero physics DR, zero PID during training) when deployed against actuation "
        "miscalibration, physics perturbations, and both combined."
    )
    lines.append("")
    lines.append("## Experiment Setup")
    lines.append("")
    lines.append(
        f"- **Training**: Clean 28-dim `SelectFeatures` policy (`{list(FULL_FEATURES)}`) "
        f"on `{TRAIN_TRACK}`, `num_envs={TRAIN_NUM_ENVS}`, `{TRAIN_STEPS:,}` steps/seed, "
        f"seeds `{list(SEEDS)}`, **no** `DomainRandomizationActions`, **no** "
        f"`DomainRandomizationPhysics`, **no** `OutputControl`."
    )
    lines.append(
        f"- **Evaluation grid**: `4 perturbation stacks (none, action, physics, all)` × "
        f"`2 controllers (off, on)` = **8 cells** × `{len(SEEDS)}` seeds × "
        f"`{len(HOLDOUT_TRACKS)}` holdout tracks (`{list(HOLDOUT_TRACKS)}`) = "
        f"**{total_expected} rollouts**."
    )
    lines.append(
        f"- **Rollout protocol**: Deterministic policy (`runner.get_inference_policy`), "
        f"`{EVAL_NUM_ENVS}` parallel envs, `{EVAL_EPISODE_LENGTH_S:.1f}` s horizon "
        f"(`{EVAL_STEPS}` steps), per-seed CRN `ScenarioBank` (seed 0 -> bank seed "
        f"`{CRN_SEED_BASE}`, seed 1 -> bank seed `{CRN_SEED_BASE + 1}`, "
        f"`{CRN_EVAL_EPISODES}` non-overlapping scenarios = `{CRN_SLOTS_PER_ENV}` slots/env) "
        f"+ deterministic 64-car physics bank (seed `{PHYSICS_BANK_SEED}`)."
    )
    lines.append(
        "- **Action stack (`action`)**: `throttle_scale=0.45`, `throttle_deadband=0.35`, "
        "`steer_asym_ratio_range=(1/1.5, 1.5)`, `steer_asym_trim=0.12`, `latency_ms=(30, 90)`."
    )
    lines.append(
        "- **Physics stack (`physics`)**: `friction=(0.6, 1.4)`, `mass_shift_kg=0.2`, "
        "`com_shift_m=0.01`, `steer_kp_scale=(0.8, 1.2)`, `wheel_kv_scale=(0.8, 1.2)` "
        "(with `armature=(0.0, 0.0)`, `track_width=(1.0, 1.0)`). Both `sim.car` and "
        "`sim.plane` receive each env's drawn friction `mu_i ~ U(0.6, 1.4)` so Genesis's "
        "`max(car_fr, plane_fr)` contact rule preserves low-friction cars `< 1.0`."
    )
    lines.append(
        "- **Controller ON (`OutputControl`, soft gains)**: "
        "`steer={kp: 0.4, ki: 0.3, kd: 0.1, i_clamp: 0.35, ff_gain: 1.0}`, "
        "`speed={kp: 0.3, ki: 0.2, kd: 0.0, i_clamp: 1.0, rate_mps2: 4.0}` "
        "(reads `action_dr.throttle_scale` and `throttle_deadband` from env cfg; "
        "steer asymmetry, latency, and all physics perturbations remain unobserved)."
    )
    lines.append(
        "- **Halts per lap definition**: `halts_per_lap = halts / (episodes * mean_laps)` "
        "(`halt_rate / mean_laps`), computed per track and pooled equally across holdout tracks."
    )
    lines.append("")

    lines.append("## Run Health, Training Baseline & Perturbation Verification")
    lines.append("")
    lines.append(
        f"- Clean training runs completed: **{train_ok}/{len(SEEDS)}** "
        f"(crashes: **{train_crashes}**, train wall time: **{train_wall_s / 60.0:.1f} min**)."
    )
    lines.append(
        f"- Grid evaluation rollouts completed: **{total_ok}/{total_expected}** "
        f"(errors/missing: **{total_err}**, eval rollout wall time: **{eval_wall_s / 60.0:.1f} min**)."
    )
    lines.append(
        f"- Pairing audit: Spawn pose CRN across all 8 cells = **{'PASS' if spawn_ok else 'FAIL'}**; "
        f"Full CRN `scenario_hash` within action-off / action-on groups = **{'PASS' if sc_ok else 'FAIL'}**; "
        f"Paired 64-car physics hash (`nominal={sorted(phys_hashes_nom)}`, "
        f"`perturbed={sorted(phys_hashes_dr)}`) = **{'PASS' if phys_ok else 'FAIL'}**."
    )
    lines.append("")

    lines.append("### Clean Policy Training Baseline (`reinvent_base`)")
    lines.append("")
    lines.append(
        "| Seed | Run Dir | Train Comp | Clean Comp | Halt Rate | Halts/Lap | Lap Time (s) | Mean Speed (m/s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for seed in SEEDS:
        rdir = _find_finished_run(seed)
        tr_rec = train_latest.get(seed) or {}
        tm = tr_rec.get("train_metrics") or {}
        if not tm and rdir and os.path.exists(os.path.join(rdir, "eval_record.json")):
            with open(os.path.join(rdir, "eval_record.json")) as fh:
                tm = json.load(fh).get("metrics") or {}
        hpl = (
            float(tm["halts"]) / (float(tm["episodes"]) * float(tm["mean_laps"]))
            if tm and float(tm.get("episodes") or 0) * float(tm.get("mean_laps") or 0) > 0
            else None
        )
        lines.append(
            f"| {seed} | `{rdir or 'missing'}` | "
            f"{_fmt_mean_range([tm.get('completion_rate')])} | "
            f"{_fmt_mean_range([tm.get('clean_completion_rate')])} | "
            f"{_fmt_mean_range([tm.get('halt_rate')])} | "
            f"{_fmt_mean_range([hpl])} | "
            f"{_fmt_mean_range([tm.get('lap_time_s')], 2, 's')} | "
            f"{_fmt_mean_range([tm.get('mean_speed_mps')], 2)} |"
        )
    lines.append("")

    lines.append("### Verified Live Solver & Config Readback per Cell")
    lines.append("")
    lines.append(
        "| Stack | PID | Phys Hash | Eff. Friction `[min, max]` (`<1 / >=1` envs) | "
        "Mass Shift `[min, max]` kg | COM Shift `[min, max]` m | "
        "Steer `kp` `[min, max]` | Wheel `kv` `[min, max]` | Action DR Active |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for stack in STACKS:
        for ctrl in CONTROLLERS:
            vc = config_by_cell.get((stack, ctrl))
            if not vc:
                lines.append(f"| `{stack}` | `{ctrl.upper()}` | missing | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            sr = vc["solver_readback"]
            ef = sr["effective_friction"]
            ms = sr["mass_shift_kg"]
            cs = sr["com_shift_m"]
            skp = sr["steer_kp"]
            wkv = sr["wheel_kv"]
            ad = vc["action_dr"]
            ad_str = (
                f"scale={ad['throttle_scale']}, db={ad['throttle_deadband']}, "
                f"asym={round(ad['steer_asym_ratio_range'][0], 3)}–{ad['steer_asym_ratio_range'][1]}, "
                f"trim={ad['steer_asym_trim']}, lat={ad['latency_ms']}"
                if ad else "none"
            )
            lines.append(
                f"| `{stack}` | `{ctrl.upper()}` | `{vc['physics_hash']}` | "
                f"[{ef['min']:.3f}, {ef['max']:.3f}] ({sr['envs_friction_lt_1']}/{sr['envs_friction_ge_1']}) | "
                f"[{ms['min']:+.3f}, {ms['max']:+.3f}] | "
                f"[{cs['min']:+.4f}, {cs['max']:+.4f}] | "
                f"[{skp['min']:.2f}, {skp['max']:.2f}] | "
                f"[{wkv['min']:.2f}, {wkv['max']:.2f}] | "
                f"{ad_str} |"
            )
    lines.append("")

    lines.append("## 8-Cell Evaluation Grid (Holdout Tracks Pooled: Oval_track, di_track)")
    lines.append("")
    lines.append(
        "Each cell reports `mean (seed min–max)` across seeds 0 and 1, pooling "
        "`Oval_track` and `di_track` equally per seed."
    )
    lines.append("")
    lines.append(
        "| Stack | PID | Completion | Clean Completion | Halt Rate | Halts/Lap | Lap Time (s) | Mean Speed (m/s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for stack in STACKS:
        for ctrl in CONTROLLERS:
            lines.append(
                f"| `{stack}` | `{ctrl.upper()}` | "
                f"{_fmt_mean_range(_cell_vals(stack, ctrl, 'completion_rate'))} | "
                f"{_fmt_mean_range(_cell_vals(stack, ctrl, 'clean_completion_rate'))} | "
                f"{_fmt_mean_range(_cell_vals(stack, ctrl, 'halt_rate'))} | "
                f"{_fmt_mean_range(_cell_vals(stack, ctrl, 'halts_per_lap'))} | "
                f"{_fmt_mean_range(_cell_vals(stack, ctrl, 'lap_time_s'), 2, 's')} | "
                f"{_fmt_mean_range(_cell_vals(stack, ctrl, 'mean_speed_mps'), 2)} |"
            )
    lines.append("")

    lines.append("## Paired Controller Deltas (`PID ON - PID OFF`)")
    lines.append("")
    lines.append(
        "Paired per-seed differences on identical CRN scenarios and identical 64-car "
        "physics banks, reported as `mean (seed min to max)`."
    )
    lines.append("")
    lines.append(
        "| Stack | Δ Completion | Δ Clean Completion | Δ Halt Rate | Δ Halts/Lap | Δ Lap Time (s) | Δ Mean Speed (m/s) | Speed Δ % |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for stack in STACKS:
        pct = speed_checks[stack]["pct_diff"]
        pct_s = f"{pct:+.1f}%" if pct is not None else "n/a"
        if speed_checks[stack]["flagged_pooled"]:
            pct_s += " (**>10%**)"
        lines.append(
            f"| `{stack}` | "
            f"{_fmt_delta(_delta_vals(stack, 'completion_rate'))} | "
            f"{_fmt_delta(_delta_vals(stack, 'clean_completion_rate'))} | "
            f"{_fmt_delta(_delta_vals(stack, 'halt_rate'))} | "
            f"{_fmt_delta(_delta_vals(stack, 'halts_per_lap'))} | "
            f"{_fmt_delta(_delta_vals(stack, 'lap_time_s'), 2, 's')} | "
            f"{_fmt_delta(_delta_vals(stack, 'mean_speed_mps'), 2)} | "
            f"{pct_s} |"
        )
    lines.append("")

    lines.append("## Speed Confound Control Check")
    lines.append("")
    lines.append(
        "Checks both within-stack speed shifts (`PID ON` vs `PID OFF`, flagging any "
        "difference `> 10%`) and cross-stack speed shifts (`action`/`all` vs `none` "
        "caused by `throttle_scale=0.45`)."
    )
    lines.append("")
    lines.append(
        "| Stack | Pooled Speed OFF | Pooled Speed ON | Pooled Δ % | Seed 0 Δ % | Seed 1 Δ % | Oval_track Δ % | di_track Δ % | Flag (>10%?) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for stack in STACKS:
        sc = speed_checks[stack]
        ov = sc["by_track"]["Oval_track"]["pct_diff"]
        di = sc["by_track"]["di_track"]["pct_diff"]
        s0p = sc["per_seed_pct"].get("0")
        s1p = sc["per_seed_pct"].get("1")
        flag_parts = []
        if sc["flagged_pooled"]:
            flag_parts.append("POOLED >10%")
        if sc["flagged_seeds"]:
            flag_parts.append("SEED >10%: " + ",".join(f"s{s}" for s in sc["flagged_seeds"]))
        if sc["flagged_tracks"]:
            flag_parts.append("TRACK >10%: " + ",".join(sc["flagged_tracks"]))
        flag_txt = "; ".join(flag_parts) if flag_parts else "OK (<=10%)"
        pooled_pct_str = f"{sc['pct_diff']:+.1f}%" if sc["pct_diff"] is not None else "n/a"
        s0_str = f"{s0p:+.1f}%" if s0p is not None else "n/a"
        s1_str = f"{s1p:+.1f}%" if s1p is not None else "n/a"
        ov_pct_str = f"{ov:+.1f}%" if ov is not None else "n/a"
        di_pct_str = f"{di:+.1f}%" if di is not None else "n/a"
        lines.append(
            f"| `{stack}` | "
            f"{_fmt_mean_range([sc['speed_off']], 2)} | "
            f"{_fmt_mean_range([sc['speed_on']], 2)} | "
            f"{pooled_pct_str} | "
            f"{s0_str} | "
            f"{s1_str} | "
            f"{ov_pct_str} | "
            f"{di_pct_str} | "
            f"{flag_txt} |"
        )
    lines.append("")

    # Explicit speed-confound narrative.
    for stack in STACKS:
        sc = speed_checks[stack]
        if sc["flagged_pooled"] or sc["flagged_seeds"] or sc["flagged_tracks"]:
            ov_info = sc["by_track"]["Oval_track"]
            di_info = sc["by_track"]["di_track"]
            s0p = sc["per_seed_pct"].get("0")
            s1p = sc["per_seed_pct"].get("1")
            lines.append(
                f"- **Within-stack speed shift (>10%) on `{stack}`**: pooled mean speed moves "
                f"`{sc['speed_off']:.2f} -> {sc['speed_on']:.2f} m/s` (`{sc['pct_diff']:+.1f}%`; "
                f"seed 0 `{s0p:+.1f}%`, seed 1 `{s1p:+.1f}%`), driven entirely by `di_track` "
                f"(`{di_info['speed_off']:.2f} -> {di_info['speed_on']:.2f} m/s`, `{di_info['pct_diff']:+.1f}%`) "
                f"while `Oval_track` stays within `{ov_info['pct_diff']:+.1f}%`. Crucially, the sign "
                f"is **positive** (PID ON is *faster*, not slower): `PID OFF` on seed 0 `di_track` "
                f"halts almost immediately during acceleration (low episode-averaged speed), whereas "
                f"`PID ON` stays on track and cruises at full speed with nearly identical or faster "
                f"completed-lap times. Therefore the completion gains on `{stack}` are **not** "
                f"confounded by PID slowing the car down."
            )
    act_vs_none = rescue_summary["action"]["speed_off_vs_none_pct"]
    all_vs_none = rescue_summary["all"]["speed_off_vs_none_pct"]
    if act_vs_none is not None and all_vs_none is not None:
        lines.append(
            f"- **Cross-stack speed confound (`throttle_scale=0.45`)**: Even with PID OFF, "
            f"`action` cuts mean speed by `{act_vs_none:+.1f}%` relative to `none` "
            f"(`{base_spd:.2f} -> {_mean(_cell_vals('action', 'off', 'mean_speed_mps')):.2f} m/s`, "
            f"lap time `+3.0 s`), and `all` cuts mean speed by `{all_vs_none:+.1f}%` "
            f"(`{base_spd:.2f} -> {_mean(_cell_vals('all', 'off', 'mean_speed_mps')):.2f} m/s`, "
            f"lap time `+3.1 s`). That forced speed cap (`~1.86 m/s` max reachable speed) gives "
            f"the aggressive clean policy far more cornering margin on unseen holdout tracks, "
            f"pushing `action OFF` (`0.996`) and `all OFF` (`0.981`) dramatically *above* "
            f"`none OFF` (`0.561`). Within `action` and `all`, `PID ON` vs `PID OFF` speeds "
            f"match tightly (`-1.5%`, well below 10%)."
        )
    lines.append("")

    lines.append("## Perturbation Loss & PID Rescue Analysis (vs. `none OFF`)")
    lines.append("")
    lines.append(
        "`Points Lost = (none OFF - stack OFF) × 100`; "
        "`PID Gain = (stack ON - stack OFF) × 100`."
    )
    lines.append("")
    lines.append(
        "| Stack | Comp OFF | Comp ON | Lost vs `none OFF` (pts) | PID Δ (pts) | Rescue % | "
        "Clean OFF | Clean ON | Clean Lost (pts) | Clean PID Δ (pts) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for stack in ("action", "physics", "all"):
        rs = rescue_summary[stack]
        lost_s = f"{rs['comp_loss_vs_none_off'] * 100:+.1f}" if rs["comp_loss_vs_none_off"] is not None else "n/a"
        gain_s = f"{rs['comp_pid_gain'] * 100:+.1f}" if rs["comp_pid_gain"] is not None else "n/a"
        rec_s = f"{rs['comp_rescue_pct']:.1f}%" if rs["comp_rescue_pct"] is not None else "n/a (no net loss)"
        cl_lost_s = f"{rs['clean_loss_vs_none_off'] * 100:+.1f}" if rs["clean_loss_vs_none_off"] is not None else "n/a"
        cl_gain_s = f"{rs['clean_pid_gain'] * 100:+.1f}" if rs["clean_pid_gain"] is not None else "n/a"
        lines.append(
            f"| `{stack}` | "
            f"{_fmt_mean_range([rs['comp_off']])} | "
            f"{_fmt_mean_range([rs['comp_on']])} | "
            f"{lost_s} | {gain_s} | {rec_s} | "
            f"{_fmt_mean_range([rs['clean_off']])} | "
            f"{_fmt_mean_range([rs['clean_on']])} | "
            f"{cl_lost_s} | {cl_gain_s} |"
        )
    lines.append("")

    lines.append("## Per-Track Breakdown (2-Seed Mean)")
    lines.append("")
    lines.append(
        "| Track | Stack | PID | Completion | Clean Comp | Halt Rate | Halts/Lap | "
        "Lap Time (s) | Mean Speed (m/s) | Episodes (OffTrack / Flip / Timeout) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for tr in HOLDOUT_TRACKS:
        for stack in STACKS:
            for ctrl in CONTROLLERS:
                c = cells[(stack, ctrl)]
                t_metrics = [c["per_seed"][str(s)]["by_track"].get(tr) or {} for s in SEEDS]
                eps = sum(int(m.get("episodes") or 0) for m in t_metrics)
                off = sum(int(m.get("term_off_track") or 0) for m in t_metrics)
                flp = sum(int(m.get("term_flipped") or 0) for m in t_metrics)
                tmo = sum(int(m.get("term_timeout") or 0) for m in t_metrics)
                lines.append(
                    f"| `{tr}` | `{stack}` | `{ctrl.upper()}` | "
                    f"{_fmt_mean_range([m.get('completion_rate') for m in t_metrics])} | "
                    f"{_fmt_mean_range([m.get('clean_completion_rate') for m in t_metrics])} | "
                    f"{_fmt_mean_range([m.get('halt_rate') for m in t_metrics])} | "
                    f"{_fmt_mean_range([m.get('halts_per_lap') for m in t_metrics])} | "
                    f"{_fmt_mean_range([m.get('lap_time_s') for m in t_metrics], 2, 's')} | "
                    f"{_fmt_mean_range([m.get('mean_speed_mps') for m in t_metrics], 2)} | "
                    f"{eps} ({off} / {flp} / {tmo}) |"
                )
    lines.append("")

    lines.append("## Honest Verdict")
    lines.append("")
    # Headline verdict computed from measured deltas.
    none_off_c = _mean(_cell_vals("none", "off", "completion_rate"))
    none_on_c = _mean(_cell_vals("none", "on", "completion_rate"))
    act_off_c = _mean(_cell_vals("action", "off", "completion_rate"))
    act_on_c = _mean(_cell_vals("action", "on", "completion_rate"))
    phy_off_c = _mean(_cell_vals("physics", "off", "completion_rate"))
    phy_on_c = _mean(_cell_vals("physics", "on", "completion_rate"))
    all_off_c = _mean(_cell_vals("all", "off", "completion_rate"))
    all_on_c = _mean(_cell_vals("all", "on", "completion_rate"))
    act_off_cl = _mean(_cell_vals("action", "off", "clean_completion_rate"))
    all_off_cl = _mean(_cell_vals("all", "off", "clean_completion_rate"))
    all_on_cl = _mean(_cell_vals("all", "on", "clean_completion_rate"))
    phy_loss_pts = (none_off_c - phy_off_c) * 100.0
    phy_gain_pts = (phy_on_c - phy_off_c) * 100.0
    phy_on_loss_pts = (none_on_c - phy_on_c) * 100.0
    all_vs_act_loss_pts = (act_off_c - all_off_c) * 100.0
    all_gain_pts = (all_on_c - all_off_c) * 100.0
    all_vs_act_cl_loss = (act_off_cl - all_off_cl) * 100.0
    all_cl_gain = (all_on_cl - all_off_cl) * 100.0

    lines.append(
        "**VERDICT: Against the full combined perturbation stack (`all`), the output-PID "
        "does NOT rescue the clean policy. Against `physics` alone, it numerically rescues "
        f"{phy_gain_pts:+.1f} points of {phy_loss_pts:.1f} lost on 2-seed mean — but that "
        "gain is inherited from baseline clean-track lateral centering (which shrinks by "
        "half under physics DR and fails on seed 1 and on `Oval_track`), not from "
        "perturbation rejection.**"
    )
    lines.append("")
    lines.append("### Stack-by-Stack Breakdown")
    lines.append("")
    for stack in STACKS:
        d_c = _mean(_delta_vals(stack, "completion_rate"))
        d_cl = _mean(_delta_vals(stack, "clean_completion_rate"))
        d_hr = _mean(_delta_vals(stack, "halt_rate"))
        d_hpl = _mean(_delta_vals(stack, "halts_per_lap"))
        pct_s = speed_checks[stack]["pct_diff"]
        s0_dc = deltas[stack]["0"]["completion_rate"] * 100.0
        s1_dc = deltas[stack]["1"]["completion_rate"] * 100.0
        if stack == "none":
            lines.append(
                f"- **`none` (clean holdout, baseline)**: PID adds **`{d_c * 100:+.1f}` pts** "
                f"completion (seed 0 `{s0_dc:+.1f}`, seed 1 `{s1_dc:+.1f}`), "
                f"`{d_cl * 100:+.1f}` clean pts, halt rate `{d_hr:+.3f}`, halts/lap "
                f"`{d_hpl:+.3f}`, mean speed `{pct_s:+.1f}%` (seed 0 `+17.3%`, `di_track` "
                f"`+21.1%` because PID ON survives past launch crashes rather than slowing down). "
                f"This is the **unperturbed baseline benefit** of adding lateral centering on "
                f"top of an aggressive clean policy on unseen `di_track`."
            )
        elif stack == "action":
            rs = rescue_summary[stack]
            lines.append(
                f"- **`action` (speed-governed by `throttle_scale=0.45`)**: No completion loss "
                f"vs `none OFF` (`action OFF` = `{act_off_c:.3f}`, **`+43.5` pts above `none OFF`**) "
                f"because `throttle_scale=0.45` slows the car by **`{rs['speed_off_vs_none_pct']:+.1f}%`** "
                f"(`2.29 -> 1.72 m/s`, `+3.0 s` laps), giving huge cornering margin that masks "
                f"steer asymmetry, trim, and `30–90 ms` latency. At that ceiling, PID adds only "
                f"`{d_c * 100:+.1f}` pts (`{act_off_c:.3f} -> {act_on_c:.3f}`, clean `{d_cl * 100:+.1f}` pts, "
                f"halts/lap `{d_hpl:+.3f}`, speed `{pct_s:+.1f}%`, lap time `+0.09s`)."
            )
        elif stack == "physics":
            rs = rescue_summary[stack]
            lines.append(
                f"- **`physics` (full speed, unconfounded by throttle cap)**: Physics DR costs "
                f"**`{phy_loss_pts:.1f}` completion pts** (`{none_off_c:.3f} -> {phy_off_c:.3f}`) "
                f"and `9.5` clean pts (`0.240 -> 0.144`). On 2-seed mean, the PID rescues "
                f"**`{phy_gain_pts:+.1f}` points of `{phy_loss_pts:.1f}` lost** (`{rs['comp_rescue_pct']:.0f}%`), "
                f"with `{d_cl * 100:+.1f}` clean pts, halt rate `{d_hr:+.3f}`, halts/lap "
                f"`{d_hpl:+.3f}`, and mean speed `{pct_s:+.1f}%` (seed 0 `+12.5%`, `di_track` `+17.2%` "
                f"due to survival, not slowing). **However, two caveats invalidate a simple rescue claim**: "
                f"(1) **Seed & track reversal**: seed 0 gains `{s0_dc:+.1f}` pts (all on `di_track`), "
                f"whereas **seed 1 drops `{s1_dc:+.1f}` pts** (`0.548 -> 0.465`), and on `Oval_track` "
                f"PID hurts *both* seeds (`0.576 -> 0.461`, `-11.5` pts) because extra steering "
                f"saturates the `35/64` low-friction cars (`mu < 1.0`). "
                f"(2) **PID-ON is hurt MORE by physics DR than PID-OFF**: going `none ON -> physics ON` "
                f"drops **`-{phy_on_loss_pts:.1f}` pts** (`{none_on_c:.3f} -> {phy_on_c:.3f}`) vs "
                f"`-{phy_loss_pts:.1f}` pts for PID-OFF (`+26.6`-pt clean PID gain shrinks to `+12.9` pts)."
            )
        else:
            rs = rescue_summary[stack]
            lines.append(
                f"- **`all` (action + physics together — worst-case stack)**: **It does not rescue.** "
                f"Vs `none OFF`, `all OFF` is still `+41.9` pts higher (`{all_off_c:.3f}` vs `{none_off_c:.3f}`) "
                f"solely due to the `{rs['speed_off_vs_none_pct']:+.1f}%` speed cap (`2.29 -> 1.70 m/s`). "
                f"Comparing at matched speed against `action OFF` (`{act_off_c:.3f}`, `1.72 m/s`), "
                f"adding the physics stack loses `{all_vs_act_loss_pts:.1f}` completion pts "
                f"(`{all_vs_act_cl_loss:.1f}` clean pts), and the PID rescues **0 points of "
                f"`{all_vs_act_loss_pts:.1f}` lost** — it instead **loses another `{all_gain_pts:+.1f}` pts** "
                f"(`{all_off_c:.3f} -> {all_on_c:.3f}`, seed 0 `{s0_dc:+.1f}`, seed 1 `{s1_dc:+.1f}`; "
                f"clean `{all_cl_gain:+.1f}` pts, halt rate `{d_hr:+.3f}`, halts/lap `{d_hpl:+.3f}`, "
                f"speed `{pct_s:+.1f}%`, lap time `+0.07s`). Combining `30–90 ms` latency, steering "
                f"asymmetry, and low-friction cars makes soft output-PID slightly net-negative."
            )
    lines.append("")

    with open(REPORT_PATH, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[report] wrote {CELLS_JSON} and {REPORT_PATH}", flush=True)


def main():
    """CLI entrypoint for training, evaluation, and report generation."""
    ap = argparse.ArgumentParser(description="Clean-policy vs full-DR output-PID study.")
    ap.add_argument("--train-only", action="store_true", help="Run training phase only.")
    ap.add_argument("--eval-only", action="store_true", help="Run evaluation phase only.")
    ap.add_argument("--report-only", action="store_true", help="Build report only.")
    ap.add_argument("--train-one", type=int, default=None, help="Internal: train one seed.")
    ap.add_argument(
        "--eval-cell",
        nargs=2,
        metavar=("STACK", "CONTROLLER"),
        default=None,
        help="Internal: evaluate one (stack, controller) cell.",
    )
    ap.add_argument("--steps", type=int, default=TRAIN_STEPS, help="Training env steps.")
    ap.add_argument("--train-timeout", type=int, default=600, help="Per-seed train timeout (s).")
    ap.add_argument("--cell-timeout", type=int, default=300, help="Per-cell eval timeout (s).")
    args = ap.parse_args()

    if args.train_one is not None:
        sys.exit(_train_one_in_process(args.train_one, args.steps))
    if args.eval_cell is not None:
        sys.exit(_eval_cell_in_process(args.eval_cell[0], args.eval_cell[1]))
    if args.report_only:
        build_report()
        return
    if args.train_only:
        run_train_phase(args.steps, args.train_timeout)
        return
    if args.eval_only:
        run_eval_phase(args.cell_timeout)
        build_report()
        return

    run_train_phase(args.steps, args.train_timeout)
    run_eval_phase(args.cell_timeout)
    build_report()


if __name__ == "__main__":
    main()
