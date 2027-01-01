"""Episodic metric aggregation over torchrl-agnostic (T, N) tensors."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from .records import EvalRecord  # noqa: F401 - its historical import path

if TYPE_CHECKING:
    from tensordict import TensorDict

    from ..envs.deepracer_env import DeepRacerEnv
    from .spec import ExperimentSpec


def evaluate_policy(sim: DeepRacerEnv,
                    actor: Callable[[TensorDict], TensorDict],
                    steps: int | None = None,
                    obs_transform: Callable[[TensorDict], TensorDict] | None = None,
                    cost_budget: float | None = None,
                    telemetry: str | None = None,
                    telemetry_envs: int | None = None,
                    teacher_fn: Callable[[TensorDict], torch.Tensor] | None = None,
                    state_key: str = "state",
                    scenarios=None,
                    episode_log: list | None = None) -> dict:
    """Score the first attempt after a full reset of each environment.
    Telemetry and the optional episode log still cover the complete rollout.

    Args:
        sim: The raw Genesis sim (DeepRacerEnv), not the TorchRL wrapper.
        actor: TensorDict policy module producing an "action" key; run with
            deterministic (mean) actions.
        steps: Rollout length, defaulting to the longest episode guard plus 300.
        obs_transform: Optional callable applied to observations before the
            policy (e.g. the frozen encoder) when the trained policy expects
            derived keys.
        cost_budget: Per-episode cost budget; enables the cost metrics when
            the sim exposes a cost_buf.
        telemetry: Optional ``.parquet`` path — records per-step trajectory
            telemetry for the whole rollout (``analysis.telemetry``) and
            flushes it there; recording failures are printed, never raised
            (an eval must not die over its bookkeeping). The recorder is handed
            ``sim.step_info`` each step, so the row that ends an episode carries
            the state that ended it rather than the respawn behind it.
        telemetry_envs: Record only this many evenly spaced envs (None = all);
            metrics still cover every env.
        teacher_fn: Optional ``obs -> (N, 2)`` callable (e.g. the DAgger
            teacher MLP read on the student's visited states). When given and
            telemetry is on, its per-step mean action and the ``state_key``
            observation are captured into the v2 telemetry columns.
        state_key: Observation group the teacher reads (default ``"state"``);
            recorded as the ``state28`` list column when ``teacher_fn`` runs.
        scenarios: Optional :class:`~deepracer_genesis.crn.ScenarioBank`. When
            given or already attached, each track's cars replay its entries
            in env order, wrapping if needed, independent of prior resets.
        episode_log: Optional list that receives one dict per finished episode
            (env, ordinal, step, return, progress_m, term) — the paired unit an
            A/B compares. Left untouched when None.

    Returns:
        First-attempt metrics with ``episode_rule`` and, for CRN, the bank hash.
    """
    steps = steps or int(torch.as_tensor(sim.max_episode_length).max()) + 300
    n = sim.num_envs
    device = sim.device
    if scenarios is not None:
        sim.attach_scenarios(scenarios)
    bank = getattr(sim, "scenarios", None)
    if bank is not None:
        sim.reset_scenarios()
    ids = torch.arange(n, device=device)
    sim.reset_idx(ids)
    sim._post_physics(ids)

    recorder = None
    if telemetry is not None:
        try:
            from ..analysis.telemetry import TelemetryRecorder, telemetry_env_ids
            recorder = TelemetryRecorder(
                sim, envs=telemetry_env_ids(sim.num_envs, telemetry_envs))
        except Exception as e:                    # noqa: BLE001
            print(f"[telemetry] recorder unavailable ({e}); eval continues")

    use_cost = cost_budget is not None and hasattr(sim, "cost_buf")
    streams = {k: [] for k in ("reward", "done", "progress_delta", "offtrack",
                               "flipped", "timeout", "nonfinite")}
    missing = torch.zeros(n, dtype=torch.bool, device=device)
    costs = [] if use_cost else None
    ep_return = torch.zeros(n, device=device)
    ep_progress = torch.zeros(n, device=device)
    # The restart ordinal each env's CURRENT episode started from: reset_idx
    # increments scenario_ordinal, so the consumed ordinal is (ordinal - 1).
    start_ord = (sim.scenario_ordinal.clone() - 1) if bank is not None else None
    slots = getattr(sim, "_scenario_slots", None) if bank is not None else None
    track_names = getattr(getattr(sim, "track", None), "names", None)
    track_variants = getattr(getattr(sim, "track", None), "variant_idx", None)

    with torch.no_grad():
        for t in range(steps):
            td = sim.get_observations().clone()
            # The teacher label and proprio state are read on the UNTRANSFORMED
            # obs (the raw state the DAgger teacher consumed at training time).
            teacher_actions = state_obs = None
            if recorder is not None and teacher_fn is not None:
                teacher_actions = teacher_fn(td)
                state_obs = td[state_key]
            if obs_transform is not None:
                td = obs_transform(td)
            td = actor(td)
            _, rew, dones, _ = sim.step(td["action"])
            info = sim.step_info
            nonfinite = info.get("nonfinite", missing)
            timeout = info.get("time_out", missing)
            ep_return += rew
            ep_progress += info["progress_delta"]
            if episode_log is not None and bool(dones.any()):
                for j in dones.nonzero(as_tuple=True)[0].tolist():
                    off = bool(info["offtrack"][j])
                    flip = bool(info["flipped"][j])
                    if nonfinite[j]:
                        reason = "nan"
                    elif flip:
                        reason = "flipped"
                    elif off:
                        reason = "off_track"
                    elif timeout[j]:
                        reason = "timeout"
                    else:
                        reason = "none"
                    if start_ord is not None:
                        ord_j = int(start_ord[j])
                        if (slots is not None and track_names is not None
                                and track_variants is not None):
                            tname = track_names[int(track_variants[j])]
                            scen_key: str | int = f"{tname}:{slots[j]}:{ord_j}"
                        else:
                            scen_key = ord_j
                    else:
                        ord_j = -1
                        scen_key = -1
                    episode_log.append({
                        "env": j,
                        "ordinal": ord_j,
                        "scenario": scen_key,
                        "step": t,
                        "return": float(ep_return[j]),
                        "progress_m": float(ep_progress[j]),
                        "term": reason,
                        "halt": off or flip or bool(nonfinite[j]),
                    })
                    ep_return[j] = 0.0
                    ep_progress[j] = 0.0
                    if start_ord is not None:
                        start_ord[j] = sim.scenario_ordinal[j] - 1
            streams["reward"].append(rew.clone())
            streams["done"].append(dones.clone())
            streams["progress_delta"].append(info["progress_delta"])
            streams["offtrack"].append(info["offtrack"])
            streams["flipped"].append(info["flipped"])
            streams["timeout"].append(timeout)
            streams["nonfinite"].append(nonfinite)
            if recorder is not None:
                recorder.step(rew, dones, info["offtrack"] | info["flipped"],
                              info["progress_delta"],
                              teacher_actions=teacher_actions,
                              state=state_obs, snapshot=info)
            if use_cost:
                costs.append(sim.cost_buf.clone())
    if recorder is not None:
        try:
            print(f"[telemetry] {recorder.flush(telemetry)}")
        except Exception as e:                    # noqa: BLE001
            print(f"[telemetry] flush failed ({e}); eval metrics unaffected")

    stacked = {k: torch.stack(v) for k, v in streams.items()}
    laps_target = getattr(sim, "laps_target", None)
    metrics = aggregate_episodes(
        control_dt=sim.dt,
        track_length=sim.track.total_len_env,
        cost=torch.stack(costs) if use_cost else None,
        cost_budget=cost_budget,
        laps_target=laps_target,
        **stacked)
    metrics["episode_rule"] = "first_per_env"
    # The caps this rollout actually ran under: the record's per-track guard
    # must be the sim's own number, not a re-derivation in the report.
    guard = getattr(sim, "episode_time_guard_s", None)
    if guard is not None:
        metrics["episode_time_guard_s"] = float(torch.as_tensor(guard).max())
        metrics["episode_time_guard_steps"] = int(
            torch.as_tensor(sim.max_episode_length).max())
    if laps_target is not None:
        metrics["laps_target"] = int(laps_target)
    if bank is not None:
        # Identifies the exact episode list this eval replayed, so a record's
        # numbers can be re-derived and a comparison's arms checked for the
        # same scenarios (crn.ScenarioBank.digest).
        metrics["scenario_hash"] = bank.digest()
        metrics["scenario_episodes"] = int(bank.episodes)
    return metrics


def aggregate_episodes(
    reward: torch.Tensor,            # (T, N) per-step rewards
    done: torch.Tensor,              # (T, N) bool: episode ended after this step
    progress_delta: torch.Tensor,    # (T, N) meters gained this step
    offtrack: torch.Tensor,          # (T, N) bool: offtrack termination event
    control_dt: float,
    track_length,                    # scalar or (N,): meters per lap (per env)
    cost: torch.Tensor | None = None,    # (T, N) per-step cost
    cost_budget: float | None = None,
    flipped: torch.Tensor | None = None,  # (T, N) bool: flip termination event
    term_reason: torch.Tensor | None = None,  # (T, N) uint8 telemetry.TERM_* codes
    timeout: torch.Tensor | None = None,  # (T, N) bool: time-cap truncation
    laps_target: int | None = None,        # success threshold for clean_completion
    nonfinite: torch.Tensor | None = None,
) -> dict:
    """Score one attempt per environment, through its first terminal step.
    An unfinished attempt contributes observed totals but no completion or halt.

    Args:
        reward: (T, N) per-step rewards.
        done: (T, N) bool; True where the episode ended after this step.
        progress_delta: (T, N) meters gained this step.
        offtrack: (T, N) raw off-track predicate, independent of flips.
        control_dt: Control timestep in seconds.
        track_length (float | np.ndarray): Scalar or (N,): meters per lap (per env).
        cost: Optional (T, N) per-step cost.
        cost_budget: Per-episode budget; adds the violation metrics when
            `cost` is given.
        flipped: Optional (T, N) bool; flip termination event. Without it
            flips cannot be separated, and ``flips``/``flip_rate`` fall back
            to zero events — the same reading ``hpo_prelim.score`` gives a
            stored record that predates the counters.
        term_reason: Optional (T, N) uint8 codes from
            ``analysis.telemetry.term_codes`` — why each step ended its
            episode (``TERM_REASONS``). Adds one flat ``term_<reason>``
            episode count per reason, so a summary can attribute halts
            without opening the parquet. Absent for callers that predate it,
            and no term key is emitted then.
        timeout: Optional (T, N) bool; the time-cap truncation predicate. Adds
            ``timeout_rate`` — an episode that ran out of time is reported as
            a timeout, never folded into ``offtrack_rate`` or ``halt_rate``.
        laps_target: Optional lap target an episode had to complete cleanly.
            Sets ``clean_completion_rate`` to "at least this many clean laps"
            and adds ``laps_completed`` (mean WHOLE laps driven). None keeps
            the historical one-lap clean rule.
        nonfinite: (T, N) forced physics resets. These count as halts even
            without a departure or flip. An existing TERM_NAN code also counts.

    Returns:
        Episode means and terminal rates over all environments. Only completed
        laps contribute to lap time. ``unfinished`` counts window truncations
        separately from simulator timeouts.
    """
    T, N = reward.shape
    if not T or not N:
        raise ValueError("Evaluation needs at least one step and environment")
    device = reward.device
    track_length = torch.as_tensor(track_length, device=device, dtype=torch.float32)
    env = torch.arange(N, device=device)
    finished = done.any(dim=0)
    last = torch.where(finished, done.int().argmax(dim=0), T - 1)
    after = torch.arange(T, device=device)[:, None] > last

    def total(stream: torch.Tensor) -> torch.Tensor:
        # Match the sim's sequential float32 accumulation at lap boundaries.
        result = torch.zeros(N, device=device)
        for step in stream.masked_fill(after, 0):
            result += step
        return result

    returns = total(reward)
    progresses = total(progress_delta)
    lap_counts = progresses / track_length
    completed = finished & (lap_counts >= 1.0)
    times = (last + 1).float() * control_dt

    def terminal(flag: torch.Tensor | None) -> torch.Tensor:
        if flag is None:
            return torch.zeros_like(finished)
        return finished & flag[last, env]

    offs = terminal(offtrack)
    flips = terminal(flipped)
    timeouts = terminal(timeout)
    broken = terminal(nonfinite)
    reasons = None
    if term_reason is not None or nonfinite is not None:
        from deepracer_genesis.analysis import telemetry

        if term_reason is not None:
            reasons = torch.where(finished, term_reason[last, env], telemetry.TERM_NONE)
            broken |= reasons == telemetry.TERM_NAN
            reasons = torch.where(broken, telemetry.TERM_NAN, reasons)
        else:
            codes = telemetry.term_codes(
                offs.cpu(), flips.cpu(), broken.cpu(), timeouts.cpu()
            )
            reasons = torch.as_tensor(codes)
    halts = offs | flips | broken
    metrics = {
        "episodes": N,
        "mean_return": float(returns.mean()),
        "mean_progress_m": float(progresses.mean()),
        "mean_episode_s": float(times.mean()),
        "completion_rate": float(completed.float().mean()),
        "mean_laps": float(lap_counts.mean()),
        "offtrack_rate": float(offs.float().mean()),
        "lap_time_s": (float((times[completed] / lap_counts[completed]).mean())
                       if completed.any() else float("nan")),
        "mean_speed_mps": float((progresses / times).mean()),
    }
    if cost is not None:
        ep_costs = total(cost)
        metrics["mean_cost"] = float(ep_costs.mean())
        if cost_budget is not None:
            metrics["cost_violation_rate"] = float((ep_costs > cost_budget).float().mean())
            metrics["budget_satisfied"] = bool(ep_costs.mean() <= cost_budget)
    metrics["halts"] = int(halts.sum())
    metrics["halt_rate"] = metrics["halts"] / N
    metrics["flips"] = int(flips.sum())
    metrics["flip_rate"] = metrics["flips"] / N
    reached = completed if laps_target is None else (
        finished & (lap_counts >= laps_target - 1e-6)
    )
    metrics["clean_completion_rate"] = float((reached & ~halts).float().mean())
    if reasons is not None:
        for code, name in enumerate(telemetry.TERM_REASONS):
            metrics[f"term_{name}"] = int((reasons == code).sum())
    metrics["unfinished"] = int((~finished).sum())
    metrics["timeout_rate"] = float(timeouts.float().mean())
    metrics["laps_completed"] = float(lap_counts.clamp(min=0.0).floor().mean())
    return metrics


def episode_guard_block(spec: ExperimentSpec, holdout: dict | None = None) -> dict:
    """Describe the episode caps a run evaluated under, per holdout track.

    Reads the caps back off the holdout metrics (the sim's own numbers) rather
    than re-deriving them, so a record can never claim a guard the rollout did
    not run. Returns ``{}`` when the env has no lap target, which is what keeps
    pre-existing records' ``episode_guard`` empty.

    Args:
        spec: The evaluated experiment spec.
        holdout: ``{track: metrics}`` from :func:`evaluate_on_tracks`, or None.

    Returns:
        ``{"laps_target", "v_floor", "time_cap_derived", "per_track": {...}}``,
        with each track's cap in seconds and control steps, or ``{}``.
    """
    env = spec.env
    laps_target = getattr(env, "laps_target", None) if env is not None else None
    if laps_target is None:
        return {}
    v_floor = getattr(env, "v_floor", None)
    per_track = {}
    for track, m in (holdout or {}).items():
        if m.get("episode_time_guard_s") is None:
            continue
        per_track[track] = {
            "time_cap_s": float(m["episode_time_guard_s"]),
            "time_cap_steps": int(m.get("episode_time_guard_steps", 0)),
            "laps_completed": float(m.get("laps_completed", 0.0)),
            "timeout_rate": float(m.get("timeout_rate", 0.0)),
        }
    return {
        "laps_target": int(laps_target),
        "v_floor": float(v_floor) if v_floor is not None else None,
        "time_cap_derived": getattr(env, "episode_length_s", None) is None,
        "per_track": per_track,
    }


# ---------------------------------------------------------------------------
# Out-of-loop per-track holdout evaluation (Part N.3)

def build_single_track_sim(spec: ExperimentSpec, track: str, num_envs: int,
                           view: str = "none") -> DeepRacerEnv:
    """Build a fresh single-track sim for ``track`` under the spec's eval condition.

    A fresh sim per track sidesteps the one-scene-per-process / camera
    superimpose constraint and yields clean per-track metrics. Camera mode
    should call this in its own process (one per track).

    The built sim runs every DR slice the spec leaves nominal at its nominal
    value, and keeps the catalog knobs named in ``spec.eval.keep_dr`` active —
    so a study whose condition IS a randomised knob (e.g. ``direction``) is
    scored under that condition instead of at nominal. The empty default
    reproduces the historical all-nominal holdout exactly.

    Args:
        spec: The experiment spec (its sim_cfg is reused, track overridden,
            DR stripped except ``spec.eval.keep_dr``).
        track: The single track name to evaluate on.
        num_envs: Parallel envs for the eval rollout.
        view: view renderer for this eval sim (``"none"`` default). ``"gui"``
            opens the interactive viewer so you can watch the rollout; it is
            auto-paced to real time when the spec did not already set a positive
            ``realtime_factor`` (else the short rollout flies by too fast to see).

    Returns:
        A built DeepRacerEnv on the spec's backend for exactly ``track``.
    """
    from .._gs import ensure_init
    from ..envs import DeepRacerEnv
    from .builder import Builder
    from .spec import strip_dr

    # The spec-level keep_dr is the single source of the eval condition; it is
    # hashed into the spec id and re-stamped into eval_record.json, so the
    # holdout can never silently differ from what the run declares.
    spec = strip_dr(spec, keep=spec.eval.keep_dr)
    if spec.eval.holdout_laps is not None:
        # same time for every setting: neither the training's episode length nor
        # its pace floor may decide who runs out of time (PROBLEMS.md, P39)
        spec = replace(spec, env=replace(
            spec.env, laps_target=spec.eval.holdout_laps,
            episode_length_s=None, max_laps=None, v_floor=None))
    cfg = Builder(spec).sim_cfg()
    cfg["sim"]["track"] = track
    cfg["sim"]["view"] = view
    if view == "gui" and cfg["sim"].get("realtime_factor", 0) <= 0:
        cfg["sim"]["realtime_factor"] = 1.0    # pace the watch to real time
    ensure_init(cfg["sim"].get("backend", "gpu"))
    return DeepRacerEnv(num_envs=num_envs, env_cfg=cfg)


def evaluate_on_tracks(actor: Callable[[TensorDict], TensorDict],
                       tracks: Sequence[str], *, sim_factory: Callable[[str], DeepRacerEnv],
                       obs_transform: Callable[[TensorDict], TensorDict] | None = None,
                       cost_budget: float | None = None,
                       telemetry_dir: str | None = None,
                       teacher_fn: Callable[[TensorDict], torch.Tensor] | None = None,
                       state_key: str = "state",
                       telemetry_envs: int | None = None,
                       scenarios_seed: int | None = None,
                       scenario_episodes: int = 64,
                       scenario_dir: str | None = None,
                       eval_seed: int | None = None) -> dict:
    """Evaluate ``actor`` on each track INDEPENDENTLY; return {track: metrics}.

    When ``eval_seed`` (or ``scenarios_seed``) is given, RNGs are reseeded per
    track from ``(seed, track)`` before building the sim so results never depend
    on prior training length or track ordering.

    Args:
        actor: Deterministic policy module (see :func:`evaluate_policy`).
        tracks: Track names to evaluate on.
        sim_factory: ``track -> sim`` builder called once per track.
        obs_transform: Optional obs transform applied before the policy.
        cost_budget: Per-episode cost budget (enables cost metrics).
        telemetry_dir: Optional directory for per-track telemetry parquets.
        teacher_fn: Optional DAgger-teacher callable for v2 telemetry capture.
        state_key: Observation group the teacher reads (default ``"state"``).
        telemetry_envs: Envs recorded per track (None = all).
        scenarios_seed: When set, build a CRN scenario bank per track from this
            seed and persist it under ``scenario_dir``; None keeps plain RNG.
        scenario_episodes: Minimum bank size, raised to cover all envs.
        scenario_dir: Directory where per-track banks are written.
        eval_seed: Optional seed used to reseed each holdout track cleanly
            before ``sim_factory(track)`` (defaults to ``scenarios_seed``).

    Returns:
        ``{track: metrics}`` from :func:`evaluate_policy`.
    """
    reseed = eval_seed if eval_seed is not None else scenarios_seed
    out = {}
    for track in tracks:
        if reseed is not None:
            from ..crn import eval_stream_seed
            from ..seeding import seed_everything
            seed_everything(eval_stream_seed(reseed, f"holdout:{track}"))
        sim = sim_factory(track)
        path = (os.path.join(telemetry_dir, f"holdout_{track}.parquet")
                if telemetry_dir else None)
        bank = None
        if scenarios_seed is not None:
            from ..crn import build_scenario_bank
            bank = build_scenario_bank(
                scenarios_seed, max(scenario_episodes, sim.num_envs), sim)
            if scenario_dir:
                bank.save(os.path.join(scenario_dir,
                                       f"holdout_scenarios_{track}_{scenarios_seed}.json"))
        out[track] = evaluate_policy(sim, actor, obs_transform=obs_transform,
                                     cost_budget=cost_budget, telemetry=path,
                                     telemetry_envs=telemetry_envs,
                                     teacher_fn=teacher_fn, state_key=state_key,
                                     scenarios=bank)
    return out
