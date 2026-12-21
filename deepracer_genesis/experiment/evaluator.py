"""Episodic metric aggregation and EvalRecord over torchrl-agnostic (T, N) tensors."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

    from ..envs.deepracer_env import DeepRacerEnv
    from .spec import ExperimentSpec


@dataclass
class EvalRecord:
    """One run's provenance and measurements; the Reporter's input unit.

    Attributes:
        spec_id: Identifier of the experiment spec that produced this run.
        spec: One-way dump of the ExperimentSpec.
        seed: Random seed used for the run.
        group: Run-grouping tag (the runs/<group>/ folder), if set.
        variant: Variant name within the group, if any.
        metrics: Final scalar evaluation metrics.
        train: Training-side stats (steps_per_s, wall_clock_s, ...).
        eval_history: Periodic evals as [{frames, **metrics}] entries.
        onboard_feature_caps: The caps envs/features.py's PerceptionFeatures
            used to build the 22 on-board features this run trained with
            (empty for records written before this field existed — the
            train-time code version is still recoverable from "max_speed"'s
            PRESENCE in ``spec["env"]``: absent means pre-373b5de, a key
            predating any resolved-cap plumbing). Mirrors deploy/
            perception_onnx.py's own ``onboard_feature_caps`` block, so a
            feature-actor export can read this run's own record instead of
            inferring the run's code version from git history.
        determinism: The effective ``DR_DETERMINISTIC`` switch and GPU-kernel
            flags this process trained with (``seeding.determinism_state()``:
            env value, cudnn deterministic/benchmark, TF32 on/off,
            use_deterministic_algorithms + warn_only, torch/CUDA/cuDNN
            versions). Empty for records written before the field existed —
            read as "switch state unknown" when auditing old runs.
        scenario_bank: The CRN scenario bank this run replayed when
            ``spec.crn`` was on: ``{hash, path, episodes, version}`` (empty
            otherwise — "no bank", not "bank with an unknown hash").
        episode_guard: The episode caps this run evaluated under: the lap
            target, the pace floor, whether the time cap was derived, and the
            per-track cap in seconds and whole control steps (empty when no
            lap target was set).
        eval_conditions: The conditions the two eval paths actually ran under —
            ``{"periodic": {"sim", "active_knobs"}, "holdout": {"policy",
            "keep_dr", "active_knobs", "random_direction", "random_start"}}``.
            The holdout block is the auditable answer to "was the study's
            condition active at evaluation?"; records written before the field
            exist load empty, meaning "unknown", not "nominal".
        created_at: Timestamp string set when the record is saved.
    """

    spec_id: str
    spec: dict                      # one-way dump of the ExperimentSpec
    seed: int
    group: str | None
    variant: str | None
    metrics: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)   # steps_per_s, wall_clock_s, ...
    eval_history: list[dict] = field(default_factory=list)  # periodic evals: [{frames, **metrics}]
    holdout: dict[str, dict] = field(default_factory=dict)  # out-of-loop per-track eval: {track: {metrics}}
    onboard_feature_caps: dict = field(default_factory=dict)  # see docstring
    determinism: dict = field(default_factory=dict)  # see docstring
    scenario_bank: dict = field(default_factory=dict)  # {hash, path, episodes, version}
    eval_conditions: dict = field(default_factory=dict)  # see docstring
    episode_guard: dict = field(default_factory=dict)    # see docstring
    created_at: str = ""

    def save(self, run_dir: str) -> str:
        """Write this record as eval_record.json under `run_dir`.

        Args:
            run_dir: Run directory (created if missing).

        Returns:
            Path of the written JSON file.
        """
        os.makedirs(run_dir, exist_ok=True)
        path = os.path.join(run_dir, "eval_record.json")
        payload = dataclasses.asdict(self)
        payload["created_at"] = payload["created_at"] or time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        return path

    @staticmethod
    def load(path: str) -> EvalRecord:
        """Load a record previously written by save().

        Args:
            path: Path to an eval_record.json file (records written before
                the ``ablation_group`` → ``group`` rename load fine, and
                records predating ``determinism`` load with an empty block —
                meaning "switch state unknown", not "switch off").

        Returns:
            The reconstructed EvalRecord.
        """
        with open(path) as f:
            payload = json.load(f)
        if "ablation_group" in payload:              # pre-rename records
            payload["group"] = payload.pop("ablation_group")
        return EvalRecord(**payload)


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
    """Run a deterministic eval rollout on the raw sim, reading exact
    terminal stats from sim.step_info (no collector/autoreset).

    Args:
        sim: The raw Genesis sim (DeepRacerEnv), not the TorchRL wrapper.
        actor: TensorDict policy module producing an "action" key; run with
            deterministic (mean) actions.
        steps: Rollout length; defaults to sim.max_episode_length + 300.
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
            given, the sim replays its entries from ordinal 0, so every arm
            evaluates the identical episode list; when None but the sim already
            carries a bank (the runner attaches one), the ordinal is still
            rewound so an eval never depends on how much training preceded it.
        episode_log: Optional list that receives one dict per finished episode
            (env, ordinal, step, return, progress_m, term) — the paired unit an
            A/B compares. Left untouched when None.

    Returns:
        Scalar metrics dict from aggregate_episodes(), plus ``scenario_hash``
        when a bank drove the rollout.
    """
    steps = steps or int(torch.as_tensor(sim.max_episode_length).max()) + 300
    n = sim.num_envs
    device = sim.device
    if scenarios is not None:
        sim.attach_scenarios(scenarios)
    if getattr(sim, "scenarios", None) is not None:
        sim.reset_scenarios()
    bank = getattr(sim, "scenarios", None)
    sim.reset_idx(torch.arange(n, device=device))
    sim._post_physics(torch.arange(n, device=device))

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
                               "flipped")}
    timeouts = []
    # v3: the four termination predicates per step, apart from `streams` (which
    # feeds aggregate_episodes by name) so the per-episode term_reason counts
    # reach the eval record without the parquet. `time_out`/`nonfinite` are read
    # with .get() because a sim double predating them records neither.
    term = {k: [] for k in ("off_track_raw", "flipped", "nonfinite", "timeout")}
    costs = [] if use_cost else None
    ep_return = torch.zeros(n, device=device)
    ep_progress = torch.zeros(n, device=device)
    # The bank entry each env's CURRENT episode started from: reset_idx
    # increments the ordinal, so the entry consumed is (ordinal - 1).
    start_ord = (sim.scenario_ordinal.clone() - 1) if bank is not None else None
    n_bank = int(bank.episodes) if bank is not None else 0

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
            ep_return += rew
            ep_progress += info["progress_delta"]
            if episode_log is not None and bool(dones.any()):
                for j in dones.nonzero(as_tuple=True)[0].tolist():
                    off = bool(info["offtrack"][j])
                    flip = bool(info["flipped"][j])
                    to = info.get("time_out")
                    timeout = bool(to[j]) if to is not None else False
                    if flip:
                        reason = "flipped"
                    elif off:
                        reason = "off_track"
                    elif timeout:
                        reason = "timeout"
                    else:
                        reason = "none"
                    episode_log.append({
                        "env": j,
                        "ordinal": int(start_ord[j]) if start_ord is not None else -1,
                        "scenario": (int(start_ord[j]) % n_bank
                                     if start_ord is not None else -1),
                        "step": t,
                        "return": float(ep_return[j]),
                        "progress_m": float(ep_progress[j]),
                        "term": reason,
                        "halt": off or flip,
                    })
                    ep_return[j] = 0.0
                    ep_progress[j] = 0.0
                    if start_ord is not None:
                        start_ord[j] = sim.scenario_ordinal[j] - 1
            streams["reward"].append(rew.clone())
            streams["done"].append(dones.clone())
            streams["progress_delta"].append(info["progress_delta"])
            streams["offtrack"].append(info["offtrack"] | info["flipped"])
            streams["flipped"].append(info["flipped"])
            to = info.get("time_out")
            timeouts.append(to if to is not None else torch.zeros(n, dtype=torch.bool,
                                                                  device=device))
            term["off_track_raw"].append(info["offtrack"])
            term["flipped"].append(info["flipped"])
            term["nonfinite"].append(info.get("nonfinite"))
            term["timeout"].append(info.get("time_out"))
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
        term_reason=_term_reason_codes(term, device),
        timeout=torch.stack(timeouts),
        laps_target=laps_target,
        **stacked)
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


def _term_reason_codes(term: dict[str, list], device) -> torch.Tensor | None:
    """Fold the per-step termination predicates into one ``(T, N)`` code tensor.

    Args:
        term: Predicate name -> per-step tensors, entries None where the sim's
            ``step_info`` does not carry that predicate.
        device: Device the codes must land on for :func:`aggregate_episodes`.

    Returns:
        ``(T, N)`` uint8 codes indexing ``telemetry.TERM_REASONS``, or None
        when the two mandatory predicates (geometry exit, flip) are missing —
        an older sim double — which leaves the term counts out of the metrics.
    """
    from ..analysis.telemetry import term_codes

    def _stack(key: str):
        rows = term[key]
        if not rows or any(r is None for r in rows):
            return None
        return torch.stack(rows).detach().cpu().numpy()

    off, flip = _stack("off_track_raw"), _stack("flipped")
    if off is None or flip is None:
        return None
    codes = term_codes(off, flip, _stack("nonfinite"), _stack("timeout"))
    return torch.as_tensor(codes, device=device)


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
) -> dict:
    """Fold per-step streams into scalar metrics, counting only completed
    episodes and deriving laps from cumulative progress / track_length.

    Also emits the S_HPO halt/flip counters (additive keys, 2026-11-20): a
    *halt* is an episode ended by the off-track or flip termination rule —
    under the corrected physical road width this is the "halt at the real
    border" event the safe_recipe scorer counts as ``(offtrack | flipped)``
    on every ``done`` step; a *flip* is an episode ended by the flip rule.

    Also emits ``clean_completion_rate`` (additive key, 2026-11-22): the
    share of episodes that completed ``lap_counts >= 1`` AND ended without a
    halt, the proposal's clean-lap rule (proposal.typ:1418 — "a lap counts
    toward completion only if driven without a halt"; Luna's call: gate on
    clean laps). It reads a halt from the same ``(offtrack | flipped)``-at-
    done vector as ``halts``, so an episode that finishes a lap and then
    halts counts in ``completion_rate`` (kept unchanged for backward compat)
    but never here, and clean_completion_rate <= completion_rate always.

    Args:
        reward: (T, N) per-step rewards.
        done: (T, N) bool; True where the episode ended after this step.
        progress_delta: (T, N) meters gained this step.
        offtrack: (T, N) bool; offtrack termination event. ``evaluate_policy``
            feeds ``info["offtrack"] | info["flipped"]``, as the scorer does;
            a caller passing the raw off-track predicate must pass ``flipped``
            too so halts keep the same meaning.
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
            the historical one-lap clean rule byte-identical.

    Returns:
        Metrics dict: episodes, mean_return, mean_progress_m, mean_episode_s,
        completion_rate, mean_laps, offtrack_rate, lap_time_s, mean_speed_mps
        (+ mean_cost, cost_violation_rate, budget_satisfied when cost is
        given; + halts, halt_rate, flips, flip_rate, clean_completion_rate —
        per-episode counts, their rate over ``episodes``, and the clean-lap
        rate defined above; + term_none/term_nan/term_flipped/term_off_track/
        term_timeout when ``term_reason`` is given, summing to ``episodes``).
        Just {"episodes": 0} when no episode finished inside the window.
    """
    T, N = reward.shape
    device = reward.device
    track_length = torch.as_tensor(track_length, device=device,
                                   dtype=torch.float32).expand(N)
    ep_return = torch.zeros(N, device=device)
    ep_progress = torch.zeros(N, device=device)
    ep_len = torch.zeros(N, device=device)
    ep_cost = torch.zeros(N, device=device)

    returns, progresses, lengths, lap_counts, offs, costs = ([] for _ in range(6))
    halts, flips, terms, timeouts = [], [], [], []

    for t in range(T):
        ep_return += reward[t]
        ep_progress += progress_delta[t]
        ep_len += 1
        if cost is not None:
            ep_cost += cost[t]
        d = done[t]
        if d.any():
            idx = d.nonzero(as_tuple=True)[0]
            returns.append(ep_return[idx])
            progresses.append(ep_progress[idx])
            lengths.append(ep_len[idx])
            lap_counts.append(ep_progress[idx] / track_length[idx])
            offs.append(offtrack[t][idx].float())
            # halt indicator, identical to the scorer's (offtrack | flipped)
            # at done; flip indicator, identical to its flipped at done.
            if flipped is not None:
                fl_t = flipped[t][idx]
                halts.append((offtrack[t][idx] | fl_t).float())
                flips.append(fl_t.float())
            else:
                halts.append(offtrack[t][idx].float())
            if term_reason is not None:
                terms.append(term_reason[t][idx])
            if timeout is not None:
                timeouts.append(timeout[t][idx].float())
            if cost is not None:
                costs.append(ep_cost[idx])
            ep_return[idx] = 0
            ep_progress[idx] = 0
            ep_len[idx] = 0
            if cost is not None:
                ep_cost[idx] = 0

    if not returns:            # no episode finished inside the window
        return {"episodes": 0}

    returns = torch.cat(returns)
    progresses = torch.cat(progresses)
    lengths = torch.cat(lengths)
    lap_counts = torch.cat(lap_counts)
    offs = torch.cat(offs)

    completed = lap_counts >= 1.0
    times = lengths * control_dt
    metrics = {
        "episodes": int(returns.numel()),
        "mean_return": float(returns.mean()),
        "mean_progress_m": float(progresses.mean()),
        "mean_episode_s": float(times.mean()),
        "completion_rate": float(completed.float().mean()),
        "mean_laps": float(lap_counts.mean()),
        "offtrack_rate": float(offs.mean()),
        "lap_time_s": (float((times[completed] / lap_counts[completed]).mean())
                       if completed.any() else float("nan")),
        "mean_speed_mps": float((progresses / times).mean()),
    }
    if cost is not None:
        ep_costs = torch.cat(costs)
        metrics["mean_cost"] = float(ep_costs.mean())
        if cost_budget is not None:
            metrics["cost_violation_rate"] = float((ep_costs > cost_budget).float().mean())
            metrics["budget_satisfied"] = bool(ep_costs.mean() <= cost_budget)
    # S_HPO halt/flip counters and the clean-lap rate, appended last so every
    # pre-existing key keeps its exact position and value in stored records
    # (additive change only).
    episodes = metrics["episodes"]
    ep_halts = torch.cat(halts)            # (episodes,) float; 1 = ended by halt
    metrics["halts"] = int(ep_halts.sum())
    metrics["halt_rate"] = float(metrics["halts"] / episodes)
    metrics["flips"] = int(torch.cat(flips).sum()) if flips else 0
    metrics["flip_rate"] = float(metrics["flips"] / episodes)
    # Clean laps (proposal.typ:1418): completed AND not halted. A subset of
    # `completed` by construction, so the rate is always <= completion_rate.
    # With a lap target the bar is N clean laps (the same progress/track_length
    # quantity the env terminates on); without one it stays the historical 1 lap.
    if laps_target is None:
        clean_completed = completed & (ep_halts == 0)
    else:
        clean_completed = (lap_counts >= float(laps_target) - 1e-6) & (ep_halts == 0)
    metrics["clean_completion_rate"] = float(clean_completed.float().mean())
    # Per-episode termination reasons (schema-v3 telemetry), flat int keys so
    # every consumer that filters metrics by isinstance(int|float) keeps
    # working and the counts still reach MLflow/TensorBoard. Appended last,
    # like the counters above, so no existing key moves.
    if terms:
        from ..analysis.telemetry import TERM_REASONS

        ep_terms = torch.cat(terms)
        for code, name in enumerate(TERM_REASONS):
            metrics[f"term_{name}"] = int((ep_terms == code).sum())
    # Timeout visibility + whole-lap count, appended after every pre-existing
    # key. A timeout is a time-cap truncation; an off-track exit is a halt.
    # They are separate rates and must never be added together into one
    # "failure" number.
    if timeouts:
        ep_timeouts = torch.cat(timeouts)
        metrics["timeout_rate"] = float(ep_timeouts.mean())
    else:
        metrics["timeout_rate"] = 0.0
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
                       scenario_dir: str | None = None) -> dict:
    """Evaluate ``actor`` on each track INDEPENDENTLY; return {track: metrics}.

    Args:
        actor: Deterministic policy module (see :func:`evaluate_policy`).
        tracks: The array of track names to evaluate on (e.g. the real/printed
            holdout tracks).
        sim_factory: ``track -> sim`` builder (e.g. a partial over
            :func:`build_single_track_sim`); called once per track so each gets
            a fresh scene.
        obs_transform: Optional obs transform applied before the policy.
        cost_budget: Per-episode cost budget (enables cost metrics).
        telemetry_dir: Optional directory — records per-step trajectory
            telemetry per track as ``holdout_<track>.parquet``.
        teacher_fn: Optional DAgger-teacher callable threaded to
            :func:`evaluate_policy` for v2 telemetry capture.
        state_key: Observation group the teacher reads (default ``"state"``).
        telemetry_envs: Envs recorded per track (None = all).
        scenarios_seed: When set, build a CRN scenario bank per track from this
            seed (each track's own geometry) and persist it under
            ``scenario_dir``; None keeps the plain RNG path.
        scenario_episodes: Bank length for that per-track replay.
        scenario_dir: Directory the per-track banks are written to.

    Returns:
        ``{track: metrics}`` — per-track metrics from :func:`evaluate_policy`,
        the clean per-track breakdown the aggregate path cannot produce.
    """
    out = {}
    for track in tracks:
        sim = sim_factory(track)
        path = (os.path.join(telemetry_dir, f"holdout_{track}.parquet")
                if telemetry_dir else None)
        bank = None
        if scenarios_seed is not None:
            from ..crn import build_scenario_bank
            bank = build_scenario_bank(scenarios_seed, scenario_episodes, sim)
            if scenario_dir:
                bank.save(os.path.join(scenario_dir,
                                       f"holdout_scenarios_{track}_{scenarios_seed}.json"))
        out[track] = evaluate_policy(sim, actor, obs_transform=obs_transform,
                                     cost_budget=cost_budget, telemetry=path,
                                     telemetry_envs=telemetry_envs,
                                     teacher_fn=teacher_fn, state_key=state_key,
                                     scenarios=bank)
    return out
