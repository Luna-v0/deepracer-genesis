"""rsl-rl execution backend for the experiment API (migration off TorchRL).

Preallocated rollout storage avoids the crash; see MIGRATION_TORCHRL_TO_RSLRL.md.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from deepracer_genesis.algorithms.rsl_rl import learn

from ..physics.limits import MAX_SPEED
from ..seeding import seed_everything
from .evaluator import episode_guard_block, evaluate_policy
from .provenance import capture_provenance
from .records import EvalRecord
from .spec import control_period_s

if TYPE_CHECKING:
    from tensordict import TensorDict

    from ..envs.deepracer_env import DeepRacerEnv
    from .spec import ExperimentSpec

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional MLflow tracking (TensorBoard is always on via rsl_rl's logger).
# Restored from the pre-refactor trainer (e836010): set MLFLOW_TRACKING_URI or
# DRG_MLFLOW=1 to enable; never a hard dependency. A crashed run is closed by
# the next tracker's start, so a long notebook matrix does not leak active runs.

def _maybe_mlflow():
    """The mlflow module iff tracking is configured; never a hard dependency.

    Returns:
        The imported module, or None when tracking is off or mlflow is absent.
    """
    if not (os.environ.get("MLFLOW_TRACKING_URI") or os.environ.get("DRG_MLFLOW")):
        return None
    try:
        import mlflow
        return mlflow
    except ImportError:
        print("[rsl] MLFLOW_TRACKING_URI set but mlflow is not installed")
        return None


def _flatten(d: dict, prefix: str = "") -> dict:
    """Flatten nested dicts into dotted keys for MLflow parameters.

    Args:
        d: The nested mapping.
        prefix: Key prefix used by the recursion.

    Returns:
        A flat ``{key: value}`` mapping.
    """
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


class _MlflowTracker:
    """One MLflow run around a training cell; no-op when tracking is off."""

    def __init__(self, spec: "ExperimentSpec", run_dir: str) -> None:
        """Start a run named from the spec and log its flattened parameters.

        Args:
            spec: The experiment being trained.
            run_dir: Its run directory (for the final artifacts).
        """
        self.mlflow = _maybe_mlflow()
        self.active = False
        self.run_dir = run_dir
        if self.mlflow is None:
            return
        try:
            if self.mlflow.active_run() is not None:
                self.mlflow.end_run()          # close a previous crashed cell
            experiment = (os.environ.get("DRG_MLFLOW_EXPERIMENT")
                          or spec.group or "deepracer-genesis")
            self.mlflow.set_experiment(experiment)
            self.mlflow.start_run(
                run_name=f"{spec.variant or 'run'}-{spec.seed}-{spec.id()}")
            self.mlflow.log_params({k: str(v)[:250]
                                    for k, v in _flatten(spec.to_dict()).items()})
            self.active = True
        except Exception as exc:  # noqa: BLE001 - tracking must never kill a run
            print(f"[rsl] MLflow disabled for this run: {exc}")
            self.mlflow = None
            self.active = False

    def log_eval(self, frames: int, metrics: dict) -> None:
        """Log one periodic-eval metric dict at its frame step.

        Args:
            frames: Env frames consumed so far.
            metrics: The evaluator's metric dict.
        """
        if not self.active or self.mlflow is None:
            return
        try:
            payload = {f"eval.{k}": float(v) for k, v in metrics.items()
                       if isinstance(v, (int, float)) and v == v}
            if payload:
                self.mlflow.log_metrics(payload, step=int(frames))
        except Exception as exc:  # noqa: BLE001 - never kill training
            print(f"[rsl] MLflow logging disabled: {exc}")
            self.active = False

    def log_final(self, record: "EvalRecord") -> None:
        """Log final metrics, holdout metrics and the record, then end the run.

        Args:
            record: The finished run's EvalRecord.
        """
        if not self.active or self.mlflow is None:
            return
        try:
            payload = {f"final.{k}": float(v)
                       for k, v in (record.metrics or {}).items()
                       if isinstance(v, (int, float)) and v == v}
            for track, m in (record.holdout or {}).items():
                if not isinstance(m, dict):
                    continue
                for k, v in m.items():
                    if isinstance(v, (int, float)) and v == v:
                        payload[f"holdout.{track}.{k}"] = float(v)
            if payload:
                self.mlflow.log_metrics(payload)
            for name in ("eval_record.json", "spec.json"):
                path = os.path.join(self.run_dir, name)
                if os.path.isfile(path):
                    self.mlflow.log_artifact(path)
        except Exception as exc:  # noqa: BLE001 - never kill training
            print(f"[rsl] MLflow final logging disabled: {exc}")
        finally:
            try:
                self.mlflow.end_run()
            except Exception:  # noqa: BLE001 - the run is over either way
                pass
            self.active = False

# our PPO-stage hyperparameter names -> rsl-rl algorithm cfg names
_PPO_KEY_MAP = {
    "clip": "clip_param",
    "epochs": "num_learning_epochs",
    "minibatches": "num_mini_batches",
    "gamma": "gamma",
    "gae_lambda": "lam",
    "lr": "learning_rate",
    "entropy_coef": "entropy_coef",
    "max_grad_norm": "max_grad_norm",
    "schedule": "schedule",
    "desired_kl": "desired_kl",
}


def discount_for_horizon(horizon_s: float, control_dt_s: float) -> float:
    """Return the per-decision discount for a time horizon in seconds.

    ``gamma = exp(-control_dt_s / horizon_s)``: the ``T / (1 - gamma)`` horizon
    then stays ``horizon_s`` at any decision rate (2.0 s at 50 Hz is 0.99005).

    Args:
        horizon_s: Discount (or GAE lambda) time horizon in seconds.
        control_dt_s: The decision period in seconds.

    Returns:
        The per-step discount in ``(0, 1)``.
    """
    return math.exp(-control_dt_s / horizon_s)


def rsl_supported(spec: ExperimentSpec) -> bool:
    """True when spec is in the migrated (rsl-rl) scope.

    Excludes cost/Lagrangian, frozen-CNN, and discrete actions (their phases).

    Args:
        spec: The validated experiment spec.

    Returns:
        Whether ``run()`` should dispatch this spec to the rsl-rl backend.
    """
    # feature/camera PPO, symmetric or asymmetric (obs_groups is native), physics
    # + action/image DR (env-side); everything else stays on the TorchRL Trainer.
    e, p = spec.env, spec.policy
    return (
        e.modality in ("feature", "camera")
        and not e.emits_cost
        and spec.encoder.kind == "none"
        and p.actions is None                       # continuous only
    )


def _apply_mlp_cfg(cfg: dict, mlp: dict) -> None:
    """Translate the spec's ``mlp`` dict onto the actor and critic configs.

    Recognized keys (all optional — absent keys keep the cfg defaults, so
    historical spec hashes are unaffected):

    - ``hidden``: tuple of layer widths → ``hidden_dims`` (depth and width
      of the MLP trunk/head).
    - ``activation``: rsl-rl activation name (``"elu"``, ``"relu"``,
      ``"tanh"``, ...) for both nets' MLP layers.
    - ``rnn``: ``{"type": "lstm"|"gru", "hidden": int, "layers": int}`` —
      switches both nets to rsl-rl's ``RNNModel`` (a recurrent trunk in
      front of the MLP head). Feature/vector policies only: upstream
      ``RNNModel`` has no CNN trunk, so ``spec.validate()`` refuses the
      combination with a camera policy.

    Args:
        cfg: The rsl-rl train config being assembled (mutated in place).
        mlp: ``spec.policy.mlp``.
    """
    for net in ("actor", "critic"):
        if mlp.get("hidden"):
            cfg[net]["hidden_dims"] = list(mlp["hidden"])
        if mlp.get("activation"):
            cfg[net]["activation"] = mlp["activation"]
        rnn = mlp.get("rnn")
        if rnn is not None:                 # {} means "LSTM with defaults"
            cfg[net]["class_name"] = "RNNModel"
            cfg[net]["rnn_type"] = rnn.get("type", "lstm")
            cfg[net]["rnn_hidden_dim"] = rnn.get("hidden", 256)
            cfg[net]["rnn_num_layers"] = rnn.get("layers", 1)


def spec_to_train_cfg(spec: ExperimentSpec) -> dict:
    """Translate an ExperimentSpec into an rsl-rl OnPolicyRunner train cfg.

    Args:
        spec: The validated experiment spec.

    Returns:
        The rsl-rl train config (obs_groups, actor/critic nets, PPO algorithm).
    """
    from ..configs.cfgs import get_train_cfg

    # the model class follows the POLICY, not the env: a camera env whose policy
    # reads only vectors (frozen-encoder transfer) needs the MLP model.
    keys = set(spec.policy.actor_keys) | set(spec.policy.critic_keys)
    vision = spec.env.modality == "camera" and "camera" in keys
    cfg = get_train_cfg(vision=vision)
    cfg["obs_groups"] = {"actor": list(spec.policy.actor_keys),
                         "critic": list(spec.policy.critic_keys)}
    _apply_mlp_cfg(cfg, spec.policy.mlp or {})
    if vision and spec.policy.cnn:                    # map the spec's CNN trunk
        c = spec.policy.cnn
        cnn_cfg = {"output_channels": list(c["channels"]),
                   "kernel_size": list(c["kernels"]),
                   "stride": list(c["strides"]),
                   "activation": c.get("activation", "relu"), "flatten": True}
        cfg["actor"]["cnn_cfg"] = cnn_cfg
        if "cnn_cfg" in cfg["critic"]:
            cfg["critic"]["cnn_cfg"] = dict(cnn_cfg)
    if spec.policy.distribution:
        # std_range/learn_std/init_std etc.; std_range arrives as a list from
        # spec round-trips — rsl-rl accepts any sequence.
        cfg["actor"]["distribution_cfg"].update(spec.policy.distribution)
    ppo = spec.algorithm.ppo
    for ours, theirs in _PPO_KEY_MAP.items():
        if ours in ppo:
            cfg["algorithm"][theirs] = ppo[ours]
    if "horizon" in ppo:
        cfg["num_steps_per_env"] = ppo["horizon"]
    # ADR 0005: time horizons in seconds override the per-step gamma / lam at
    # the env's control period, so HPO can search them independently of the
    # decision rate (and a per-rollout period only has to recompute these).
    period = control_period_s(spec.env)
    if ppo.get("horizon_s") is not None:
        cfg["algorithm"]["gamma"] = discount_for_horizon(ppo["horizon_s"], period)
    if ppo.get("lam_horizon_s") is not None:
        cfg["algorithm"]["lam"] = discount_for_horizon(ppo["lam_horizon_s"], period)
    # Custom algorithm (Algo(cls=...)): rsl-rl's OnPolicyRunner resolves
    # cfg["algorithm"]["class_name"] via resolve_callable, which accepts a class
    # OBJECT directly — so the custom class plugs into the SAME runner PPO uses
    # (it must speak algorithms.protocol.RslAlgorithm; spec.validate checks that).
    if spec.algorithm.cls is not None:
        cfg["algorithm"]["class_name"] = spec.algorithm.cls
    return cfg


class _RslActor:
    """Adapt an rsl-rl inference policy to the evaluator's ``actor(td)`` call.

    Attributes:
        policy: rsl-rl inference policy mapping an obs TensorDict to actions.
    """

    def __init__(self, policy: Callable[[TensorDict], torch.Tensor]) -> None:
        self.policy = policy

    def __call__(self, td: TensorDict) -> TensorDict:
        td.set("action", self.policy(td))
        return td


def _telemetry_path(run_dir: str, name: str) -> str:
    """Path of one telemetry parquet inside a run directory.

    Args:
        run_dir: The run directory.
        name: File name, e.g. ``final.parquet``.

    Returns:
        ``<run_dir>/telemetry/<name>``.
    """
    return os.path.join(run_dir, "telemetry", name)


def _writer_of(runner):
    """Resolve the TensorBoard writer a runner logs through.

    rsl-rl keeps it on ``runner.logger.writer``; older/custom runners expose
    ``runner.writer``, so both are tried before giving up.

    Args:
        runner: The OnPolicyRunner whose eval figures/scalars need a writer.

    Returns:
        The writer object, or None when logging is disabled.
    """
    writer = getattr(runner, "writer", None)
    if writer is None:
        writer = getattr(getattr(runner, "logger", None), "writer", None)
    return writer


def _log_track_scalars(runner, record, run_dir: str, step: int,
                       charts: bool = True) -> None:
    """Push the record's per-track ``track/<track>/<tag>`` scalars to TensorBoard.

    The dashboard charts ``track/<track>/`` groups, so the training loop must
    write them or the group never exists in the run's event file.

    Args:
        runner: The OnPolicyRunner holding the writer.
        record: The finished run's ``EvalRecord``.
        run_dir: The run directory (holds ``telemetry/holdout_<track>.parquet``).
        step: Global env-step the scalars belong to.
        charts: Whether to also render the per-track trajectory images; False
            keeps every scalar and skips only the matplotlib work.
    """
    writer = _writer_of(runner)
    if writer is None or not hasattr(writer, "add_scalar"):
        return
    try:
        from ..analysis.tbdash import log_run
        log_run(writer, record, run_name=record.variant or "run",
                track_frames_dir=(os.path.join(run_dir, "telemetry")
                                  if charts else None),
                step=step)
    except Exception as e:       # noqa: BLE001 - charts never kill a run
        print(f"[rsl] track scalars skipped ({type(e).__name__}: {e})")


def _log_eval_figures(runner, parquet_path: str, frames: int,
                      tag: str = "Eval/trajectories") -> None:
    """Render an eval's telemetry into TensorBoard as trajectory figures.

    Pushes one variant-grid figure (every track in the eval, lap lines
    colored by speed) into the runner's writer at the eval's env-step, so
    the Images tab shows driving behavior evolving over training. Fully
    guarded: figure trouble (matplotlib missing, a wandb/neptune writer
    without ``add_figure``, an unreadable parquet) never touches the run.

    Args:
        runner: The OnPolicyRunner whose ``writer`` receives the figure
            (created lazily by ``learn()``; None before the first chunk).
        parquet_path: Telemetry parquet written by the eval just finished.
        frames: Env-step count used as the TensorBoard global step.
        tag: Image tag in TensorBoard.
    """
    writer = _writer_of(runner)
    if writer is None or not hasattr(writer, "add_figure"):
        return
    try:
        from ..analysis.telemetry import load_telemetry
        from ..analysis.trackplots import plot_variant_grid
        fig = plot_variant_grid(load_telemetry(parquet_path),
                                color_by="speed", cols=4)
        writer.add_figure(tag, fig, global_step=frames)
    except Exception as e:       # noqa: BLE001 - charts must never kill a run
        print(f"[rsl] eval figures skipped ({type(e).__name__}: {e})")


def _eval(sim: DeepRacerEnv, policy: Callable[[TensorDict], torch.Tensor],
          telemetry: str | None = None, telemetry_envs: int | None = None,
          scenarios=None) -> dict:
    """Run the eval rollout under inference_mode (rsl-rl taints sim buffers).

    Args:
        sim: The DeepRacer sim to roll out.
        policy: The rsl-rl inference policy.
        telemetry: Optional parquet path for per-step trajectory telemetry
            (see ``analysis.telemetry``).
        telemetry_envs: Envs recorded in that telemetry (None = all).
        scenarios: Optional CRN scenario bank to replay per environment; None
            leaves the eval on the sim's own RNG path.

    Returns:
        The aggregated eval metrics.
    """
    # rsl-rl collection runs under torch.inference_mode(), marking the sim's
    # mutable buffers as inference tensors; eval must too, to update them in place.
    with torch.inference_mode():
        return evaluate_policy(sim, _RslActor(policy), telemetry=telemetry,
                               telemetry_envs=telemetry_envs,
                               scenarios=scenarios)


#: rsl-rl's interval checkpoints (``model_<iter>.pt``); never our named ones
_ITER_CKPT = re.compile(r"model_\d+\.pt")


def _improves(value: float | None, best: float | None) -> bool:
    """Whether an eval value beats the best so far (higher wins, NaN never).

    Args:
        value: This eval's metric (None when the eval saw no episode).
        best: Best value so far (None before the first finite one).

    Returns:
        True for a strict improvement; ties keep the earlier checkpoint.
    """
    if value is None or math.isnan(value):
        return False
    return best is None or value > best


def _save_weights(runner, path: str, **meta) -> None:
    """Save actor/critic weights only (no optimizer — a third of the size).

    Loadable by ``runner.load`` with ``optimizer: False`` (``spec.resume``).

    Args:
        runner: The OnPolicyRunner holding the policy.
        path: Destination ``.pt`` path.
        **meta: Provenance stored under the ``best`` key.
    """
    full = runner.alg.save()
    torch.save({"actor_state_dict": full["actor_state_dict"],
                "critic_state_dict": full["critic_state_dict"],
                "iter": runner.current_learning_iteration,
                "infos": None, "best": meta}, path)


def _sweep_iter_checkpoints(run_dir: str) -> int:
    """Delete rsl-rl's ``model_<iter>.pt`` files from a run dir.

    Args:
        run_dir: The run directory.

    Returns:
        Number of files removed.
    """
    stale = [p for p in Path(run_dir).glob("model_*.pt")
             if _ITER_CKPT.fullmatch(p.name)]
    for p in stale:
        p.unlink(missing_ok=True)
    return len(stale)


class _CheckpointKeeper:
    """Retention policy for a run dir: ``model_best.pt`` + ``model_last.pt``.

    Attributes:
        run_dir: The run directory.
        metric: Higher-is-better eval metric that picks the best checkpoint.
        prune: Sweep ``model_<iter>.pt`` (``keep_checkpoints == "best_last"``).
        best_value: Best metric value so far (None until a finite one).
        best_frames: Env-steps at which the best checkpoint was taken.
        saver: Weights-only save callable (``runner, path, **meta``); defaults
            to :func:`_save_weights` (PPO actor/critic), distillation passes
            its own so ``model_best.pt`` holds student+teacher weights.
    """

    BEST, LAST = "model_best.pt", "model_last.pt"

    def __init__(self, run_dir: str, metric: str, prune: bool,
                 saver: Callable[..., None] | None = None) -> None:
        self.run_dir, self.metric, self.prune = run_dir, metric, prune
        self.best_value: float | None = None
        self.best_frames: int | None = None
        self.saver = saver or _save_weights

    def observe(self, runner, frames: int, metrics: dict) -> None:
        """Save ``model_best.pt`` when this eval improves the metric.

        Args:
            runner: The runner whose current weights were just evaluated.
            frames: Env-steps trained at this eval.
            metrics: The eval's metrics dict.
        """
        value = metrics.get(self.metric)
        if not _improves(value, self.best_value):
            return
        self.best_value, self.best_frames = float(value), frames
        self.saver(runner, os.path.join(self.run_dir, self.BEST),
                   metric=self.metric, value=self.best_value, frames=frames)

    def checkpoint(self, runner) -> None:
        """Replace the interval checkpoints with one resumable ``model_last.pt``.

        Args:
            runner: The runner to save (full state, optimizer included).
        """
        if not self.prune:
            return
        runner.save(os.path.join(self.run_dir, self.LAST))
        _sweep_iter_checkpoints(self.run_dir)

    def finish(self, final_ckpt: str) -> None:
        """Drop ``model_last.pt`` once ``model.pt`` holds the same full state.

        Args:
            final_ckpt: The saved ``model.pt`` path ("" if that save failed).
        """
        if self.prune and final_ckpt:
            _sweep_iter_checkpoints(self.run_dir)
            Path(self.run_dir, self.LAST).unlink(missing_ok=True)

    def summary(self) -> dict:
        """Best-checkpoint provenance for ``EvalRecord.train``.

        Returns:
            ``best_checkpoint`` ("" when none), ``best_metric``,
            ``best_value`` and ``best_frames``.
        """
        path = os.path.join(self.run_dir, self.BEST)
        return {"best_checkpoint": path if self.best_value is not None else "",
                "best_metric": self.metric, "best_value": self.best_value,
                "best_frames": self.best_frames}


def _eval_conditions(spec: ExperimentSpec) -> dict:
    """Describe the conditions each eval path actually runs under.

    Args:
        spec: The experiment spec the run trained with.

    Returns:
        ``{"periodic": {...}, "holdout": {...}}``: the in-loop path reuses the
        training sim (every knob active); the holdout block states the resolved
        policy (``nominal`` or ``condition-aware``), the kept knob names and the
        knobs the rebuilt single-track sim actually activates.
    """
    from .spec import active_knobs, strip_dr

    train_knobs = sorted(knob.name for knob, _ in active_knobs(spec))
    hold_spec = strip_dr(spec, keep=spec.eval.keep_dr)
    hold_knobs = sorted(knob.name for knob, _ in active_knobs(hold_spec))
    holdout = {
        "policy": "nominal" if not spec.eval.keep_dr else "condition-aware",
        "keep_dr": list(spec.eval.keep_dr),
        "active_knobs": hold_knobs,
        "tracks": list(spec.eval.real_tracks),   # empty = the path never ran
    }
    if hold_spec.env is not None:
        holdout["random_direction"] = hold_spec.env.random_direction
        holdout["random_start"] = hold_spec.env.random_start
    return {
        "periodic": {"sim": "training sim", "active_knobs": train_knobs},
        "holdout": holdout,
    }


def _eval_seed(spec: ExperimentSpec) -> int:
    """Return the evaluation seed for ``spec`` (``eval.eval_seed`` or ``spec.seed``)."""
    return spec.seed if spec.eval.eval_seed is None else int(spec.eval.eval_seed)


def _setup_crn(spec: ExperimentSpec, sim: DeepRacerEnv, run_dir: str, *,
               tag: str = "rsl") -> tuple:
    """Build, persist, and attach the CRN bank(s) when ``spec.crn`` is enabled.

    Returns ``(train_bank, eval_bank, crn_meta)``; all empty/None when CRN is off.
    """
    if not spec.crn:
        return None, None, {}
    from ..crn import BANK_FILENAME, SCHEMA_VERSION, build_scenario_bank

    eval_seed = _eval_seed(spec)
    train_bank = build_scenario_bank(spec.seed, int(spec.crn_episodes), sim)
    eval_bank = (
        train_bank
        if eval_seed == spec.seed
        else build_scenario_bank(eval_seed, int(spec.crn_episodes), sim)
    )
    path = os.path.join(run_dir, BANK_FILENAME.format(seed=eval_seed))
    eval_bank.save(path)
    sim.attach_scenarios(train_bank)
    crn_meta = {
        "hash": eval_bank.digest(),
        "path": os.path.abspath(path),
        "episodes": eval_bank.episodes,
        "version": SCHEMA_VERSION,
    }
    print(f"[{tag}] CRN bank {eval_bank.episodes} eps/track hash={crn_meta['hash'][:12]}")
    return train_bank, eval_bank, crn_meta


def _holdout_eval(spec: ExperimentSpec, policy: Callable[[TensorDict], torch.Tensor],
                  runner, run_dir: str, frames: int) -> dict:
    """Per-track holdout eval after training, under the spec's eval condition.

    Reseeds per track from the evaluation seed so holdout starts never depend on
    training length or track list order.

    Args:
        spec: The trained experiment spec.
        policy: The rsl-rl inference policy.
        runner: The runner whose TensorBoard writer receives the figures.
        run_dir: The run directory (telemetry lands under it).
        frames: Env-steps trained; the figures' global step.

    Returns:
        Per-track holdout metrics (empty when disabled or on failure).
    """
    if not spec.eval.real_tracks:
        return {}
    try:
        from .evaluator import build_single_track_sim, evaluate_on_tracks
        eval_seed = _eval_seed(spec)
        with torch.inference_mode():
            view = "gui" if spec.eval.gui else "none"
            holdout = evaluate_on_tracks(
                _RslActor(policy), spec.eval.real_tracks,
                sim_factory=lambda t: build_single_track_sim(
                    spec, t, spec.eval.eval_num_envs, view=view),
                telemetry_dir=os.path.join(run_dir, "telemetry"),
                scenarios_seed=(eval_seed if spec.crn else None),
                scenario_episodes=spec.crn_episodes,
                scenario_dir=run_dir,
                eval_seed=eval_seed)
        if spec.eval.charts:
            for track in spec.eval.real_tracks:
                _log_eval_figures(
                    runner, _telemetry_path(run_dir, f"holdout_{track}.parquet"),
                    frames, tag=f"Holdout/{track}")
        return holdout
    except Exception as e:       # noqa: BLE001 - a lost holdout beats a lost run
        print(f"[rsl] holdout eval skipped ({type(e).__name__}: {e})")
        return {}


def _onboard_feature_caps(sim: DeepRacerEnv) -> dict:
    """The caps envs/features.py's PerceptionFeatures used to build the 22
    on-board features THIS run trained with — stamped into eval_record.json
    so a later feature-actor export can read a run's own record instead of
    inferring its code version from git history (review finding 1,
    2026-10-13-review-speed-caps.md). Mirrors deploy/perception_onnx.py's own
    ``onboard_feature_caps`` card block field-for-field.

    Args:
        sim: The built env; ``sim.cfg["action"]`` is this run's resolved
            action caps (``experiment.spec.action_caps``'s output, the same
            dict ``envs/features.py``'s ``speed_cmd`` reads at every step
            since commit 373b5de).

    Returns:
        ``max_steering_deg``, ``speed_cmd_min_speed_mps`` and
        ``speed_cmd_max_speed_mps`` (all three straight from ``sim.cfg``,
        hence always correct for the code that produced THIS run, by
        construction) plus ``speed_err_norm_mps`` — the one field that is
        NOT read from ``sim.cfg``, because ``features.py``'s speed_err
        normalizer never follows the run cap; it is always the global
        physics constant.
    """
    action = sim.cfg["action"]
    return {
        "max_steering_deg": action["max_steering_deg"],
        "speed_cmd_min_speed_mps": action["min_speed"],
        "speed_cmd_max_speed_mps": action["max_speed"],
        "speed_err_norm_mps": MAX_SPEED,
    }


def _early_stop_hit(eval_history: list[dict], frames: int, cfg: dict) -> bool:
    """Whether a plateau early-stop should fire after the latest eval.

    Stateless patience test over the periodic-eval history: stop once the
    last ``patience`` evals all fail to beat the best value seen before that
    window by ``min_delta``, and never before ``min_steps`` frames.

    Args:
        eval_history: Periodic evals so far, each ``{"frames": …, **metrics}``.
        frames: Env-steps at the eval just appended.
        cfg: ``{"metric", "patience", "min_steps", "min_delta"}``; metric must
            be a key the periodic eval reports (e.g. completion_rate).

    Returns:
        True when the plateau condition holds and the min-steps floor is met.
    """
    metric = cfg["metric"]
    patience = int(cfg["patience"])
    min_steps = int(cfg.get("min_steps", 0))
    min_delta = float(cfg.get("min_delta", 0.0))
    if frames < min_steps:
        return False
    vals = [e[metric] for e in eval_history if e.get(metric) is not None]
    if len(vals) <= patience:
        return False
    best_before = max(vals[:-patience])
    return all(v <= best_before + min_delta for v in vals[-patience:])


def run_rsl(spec: ExperimentSpec, root: str = "runs",
            on_eval: Callable[[int, dict], None] | None = None,
            early_stop: dict | None = None) -> EvalRecord:
    """Train spec via OnPolicyRunner, returning an EvalRecord.

    Runs learn() in eval-cadence chunks so periodic eval + on_eval survive.

    Args:
        spec: The validated experiment spec.
        root: Runs directory under which the run dir is created.
        on_eval: Callback ``on_eval(frames, metrics)`` after each periodic eval;
            raise inside it to stop the run (HPO pruning).
        early_stop: optional plateau config ``{"metric", "patience",
            "min_steps", "min_delta"}``; when set, training breaks gracefully
            once the metric plateaus (best checkpoint already saved), then runs
            the normal final eval + holdout. None disables it.

    Returns:
        The trained run's EvalRecord.
    """
    from rsl_rl.runners import OnPolicyRunner

    from .builder import Builder

    assert spec.env is not None and spec.algorithm is not None
    # P14: apply the recorded seed BEFORE the sim exists — spawn draws, DR
    # draws, and net init all flow from these RNGs. DR_DETERMINISTIC=1 also
    # pins the GPU kernel stack (cudnn deterministic/no-benchmark, TF32 off,
    # warn-only deterministic algorithms — see seeding.apply_determinism);
    # the block it returns records the effective flags into eval_record.json
    # (E34: the switch's state was never written down, so GPU divergence
    # at fixed seed was unattributable).
    det_block = seed_everything(spec.seed)
    provenance = capture_provenance()  # now: the tree may change while we train
    # sim_cfg carries the FULL DR stack (physics + env-side action/image)
    sim = Builder(spec).sim()
    device = str(sim.device)
    run_dir = spec.run_dir(root)
    os.makedirs(run_dir, exist_ok=True)
    # CRN: build and persist the scenario bank BEFORE training, then attach it
    # so training resets and every eval replay per-track episodes. Empty (None)
    # on the default path, which leaves the RNG draws untouched.
    train_bank, crn_bank, crn_meta = _setup_crn(spec, sim, run_dir, tag="rsl")
    tracker = _MlflowTracker(spec, run_dir)

    train_cfg = spec_to_train_cfg(spec)
    horizon = train_cfg["num_steps_per_env"]
    per_iter = spec.env.num_envs * horizon
    total_iters = max(1, spec.total_env_steps // per_iter)
    eval_iters = (max(1, spec.eval_every_steps // per_iter)
                  if spec.eval_every_steps else 0)

    runner = OnPolicyRunner(sim, train_cfg, run_dir, device=device)
    if spec.resume:
        # weights only: load() otherwise restores the optimizer and with it
        # its lr, silently overwriting the one this spec asked for.
        runner.load(spec.resume, load_cfg={"actor": True, "critic": True,
                                           "optimizer": False, "iteration": False,
                                           "rnd": False})
        logger.info("resumed weights from %s (lr %g, schedule %s)", spec.resume,
                    train_cfg["algorithm"]["learning_rate"],
                    train_cfg["algorithm"]["schedule"])

    keeper = _CheckpointKeeper(run_dir, spec.eval.best_metric,
                               prune=spec.eval.keep_checkpoints == "best_last")
    eval_history: list[dict] = []
    early_stopped = False
    t0 = time.perf_counter()
    done_iters = 0
    first = True
    while done_iters < total_iters:
        chunk = min(eval_iters or total_iters, total_iters - done_iters)
        learn(runner, num_learning_iterations=chunk, init_at_random_ep_len=first)
        first = False
        done_iters += chunk
        frames = done_iters * per_iter
        if eval_iters:
            policy = runner.get_inference_policy(device=device)
            tel = _telemetry_path(run_dir, f"eval_{frames:010d}.parquet")
            saved_ord = (
                sim.scenario_ordinal.clone()
                if train_bank is not None and hasattr(sim, "scenario_ordinal")
                else None
            )
            metrics = _eval(sim, policy, telemetry=tel,
                            telemetry_envs=spec.eval.telemetry_envs,
                            scenarios=crn_bank)
            if train_bank is not None:
                sim.attach_scenarios(train_bank)
                if saved_ord is not None:
                    sim.scenario_ordinal.copy_(saved_ord)
            if spec.eval.charts:      # figures are output-only; off by launch
                _log_eval_figures(runner, tel, frames)
            tracker.log_eval(frames, metrics)
            eval_history.append({"frames": frames, **metrics})
            keeper.observe(runner, frames, metrics)
            keeper.checkpoint(runner)        # before on_eval: pruned trials too
            if on_eval is not None:
                on_eval(frames, metrics)     # may raise to prune (HPO)
            if early_stop is not None and _early_stop_hit(
                    eval_history, frames, early_stop):
                logger.info("[early-stop] %s plateaued after %d evals; "
                            "stopping at %d frames", early_stop["metric"],
                            early_stop["patience"], frames)
                early_stopped = True
                break

    wall = time.perf_counter() - t0
    frames = done_iters * per_iter
    policy = runner.get_inference_policy(device=device)
    tel = _telemetry_path(run_dir, "final.parquet")
    metrics = _eval(sim, policy, telemetry=tel, scenarios=crn_bank)
    if spec.eval.charts:
        _log_eval_figures(runner, tel, frames)
    keeper.observe(runner, frames, metrics)
    ckpt = os.path.join(run_dir, "model.pt")
    try:
        runner.save(ckpt)
    except Exception:            # noqa: BLE001 - never lose the run over a save
        ckpt = ""
    keeper.finish(ckpt)

    record = EvalRecord(
        spec_id=spec.id(), spec=spec.to_dict(), seed=spec.seed,
        group=spec.group, variant=spec.variant,
        metrics=metrics, eval_history=eval_history, holdout={},
        onboard_feature_caps=_onboard_feature_caps(sim),
        kind="run_rsl", provenance=provenance,
        determinism=det_block, scenario_bank=crn_meta,
        eval_conditions=_eval_conditions(spec),
        episode_guard=episode_guard_block(spec, {}),
        train={"wall_clock_s": round(wall, 1),
               "total_env_steps": done_iters * per_iter,
               "steps_per_s": round(done_iters * per_iter / max(wall, 1e-9), 1),
               "checkpoint": ckpt, "backend": "rsl_rl",
               "early_stopped": early_stopped, **keeper.summary()},
    )
    # Written BEFORE the holdout: that eval builds a second simulator beside the
    # training one, and at the camera VRAM ceiling the extra context can fail to
    # map (a CUDA OOM aborts the process — not a Python exception the holdout's
    # own guard can catch), which would otherwise lose a finished run's record.
    record.save(run_dir)

    if spec.eval.holdout_best and keeper.best_value is not None:
        # record.metrics above stay those of the last weights
        with torch.inference_mode():      # the normalizer's buffers are such tensors
            runner.load(record.train["best_checkpoint"],
                        load_cfg={"actor": True, "critic": False, "optimizer": False,
                                  "iteration": False, "rnd": False})
        policy = runner.get_inference_policy(device=device)
    record.holdout = _holdout_eval(spec, policy, runner, run_dir, frames)
    record.episode_guard = episode_guard_block(spec, record.holdout)
    record.save(run_dir)

    # per-track scalars (track/<track>/...): the dashboard group only exists in
    # the event file if the training loop writes it
    _log_track_scalars(runner, record, run_dir, step=frames,
                       charts=spec.eval.charts)

    tracker.log_final(record)

    # Part N.4: eval charts (opt-in via EvalConfig.charts; matplotlib optional).
    if spec.eval.charts:
        try:
            from .charts import render_charts
            render_charts(record, run_dir)
        except ImportError:
            pass
    print(f"[rsl] done: {run_dir}  completion={metrics.get('completion_rate', 0):.2f}")
    return record


# ---------------------------------------------------------------------------
# Distillation (teacher -> camera student)
# ---------------------------------------------------------------------------

#: rsl-rl's DAgger-style distillation: student drives, teacher labels the obs.
DISTILL_ALGO = "rsl_rl.algorithms.Distillation"


def distill_train_cfg(
    spec: ExperimentSpec,
    *,
    init_std: float = 0.3,
    lr: float = 3e-4,
    epochs: int = 1,
    gradient_length: int | None = None,
    loss_type: str = "mse",
    max_grad_norm: float = 1.0,
    student_keys: tuple[str, ...] = ("camera",),
    teacher_keys: tuple[str, ...] = ("state",),
) -> dict:
    """Build a DistillationRunner train cfg from a camera spec.

    The student block is the spec's own vision actor (CNNModel, spec.policy.cnn
    applied), the teacher block is the default MLP actor that a feature policy
    saves; ``obs_groups`` splits the one TensorDict into student/teacher sets.

    Args:
        spec: A validated camera-modality experiment spec.
        init_std: Student exploration std (teacher labels whatever it visits).
        lr: Student optimizer learning rate.
        epochs: Learning epochs per rollout.
        gradient_length: Batches per optimizer step; None = ``num_steps_per_env``
            (rsl-rl's default 15 does not divide genesis' 24).
        loss_type: ``"mse"`` or ``"huber"`` on teacher actions.
        max_grad_norm: Gradient clipping for the student.
        student_keys: Observation groups the student reads.
        teacher_keys: Observation groups the teacher reads.

    Returns:
        The train cfg for ``rsl_rl.runners.DistillationRunner``.
    """
    from ..configs.cfgs import get_train_cfg

    cfg = spec_to_train_cfg(spec)            # vision cfg + spec.policy.cnn
    student = dict(cfg["student"] if "student" in cfg else cfg["actor"])
    dist = dict(student.get("distribution_cfg") or {})
    dist.setdefault("class_name", "GaussianDistribution")
    dist["init_std"] = init_std
    student["distribution_cfg"] = dist
    teacher = dict(get_train_cfg(vision=False)["actor"])
    cfg.pop("critic", None)
    cfg["student"] = student
    cfg["teacher"] = teacher
    cfg["obs_groups"] = {"student": list(student_keys),
                        "teacher": list(teacher_keys)}
    cfg["algorithm"] = {
        "class_name": DISTILL_ALGO,
        "learning_rate": lr,
        "num_learning_epochs": epochs,
        "gradient_length": int(gradient_length or cfg["num_steps_per_env"]),
        "loss_type": loss_type,
        "max_grad_norm": max_grad_norm,
        "optimizer": "adam",
    }
    return cfg


def _save_distill_weights(runner, path: str, **meta) -> None:
    """Save student + teacher weights only (loadable as a distillation ckpt).

    Args:
        runner: The DistillationRunner holding the algorithm.
        path: Destination ``.pt`` path.
        **meta: Provenance stored under the ``best`` key.
    """
    full = runner.alg.save()
    torch.save({"student_state_dict": full["student_state_dict"],
                "teacher_state_dict": full["teacher_state_dict"],
                "iter": runner.current_learning_iteration,
                "infos": None, "best": meta}, path)


def _teacher_width(runner) -> int | None:
    """Feature width the loaded teacher expects, or None when it has no norm.

    Args:
        runner: The DistillationRunner whose teacher was just loaded.

    Returns:
        Last dimension of the teacher's obs-normalizer mean (the state width).
    """
    norm = getattr(runner.alg.teacher, "obs_normalizer", None)
    mean = getattr(norm, "_mean", None)
    return None if mean is None else int(mean.shape[-1])


def run_distill(
    spec: ExperimentSpec,
    teacher_ckpt: str,
    root: str = "runs",
    on_eval: Callable[[int, dict], None] | None = None,
    resume: str | None = None,
    early_stop: dict | None = None,
    **distill_kwargs,
) -> EvalRecord:
    """Train a camera student by distillation from a feature/proprio teacher.

    Same chunked learn/eval/holdout/checkpoint loop as :func:`run_rsl`, over a
    ``DistillationRunner``: the student drives the sim, the teacher labels the
    same observations with its action mean, and the loss is MSE on actions.

    Args:
        spec: Camera-modality experiment spec (its reward is unused here).
        teacher_ckpt: A PPO ``model_*.pt`` with ``actor_state_dict``.
        root: Runs directory under which the run dir is created.
        on_eval: Callback ``on_eval(frames, metrics)`` after each periodic eval.
        resume: A distillation checkpoint (``model_last.pt``/``model.pt``) or a
            PPO checkpoint (teacher only) to start from.
        early_stop: optional plateau config (see :func:`run_rsl`); breaks
            gracefully on plateau, then runs the normal final eval + holdout.
        **distill_kwargs (Any): Forwarded to :func:`distill_train_cfg`.

    Returns:
        The trained run's EvalRecord (``train.backend == "rsl_rl.distill"``).

    Raises:
        ValueError: The spec is not camera-modality, or the teacher's feature
            width does not match the sim's ``state`` width (geometry drift).
    """
    from rsl_rl.runners import DistillationRunner

    from .builder import Builder

    if spec.env is None or spec.env.modality != "camera":
        raise ValueError("distillation needs a camera-modality spec")
    assert spec.algorithm is not None
    # DR_DETERMINISTIC=1 pins the kernel stack and is recorded (E34).
    det_block = seed_everything(spec.seed)
    provenance = capture_provenance()  # now: the tree may change while we train
    sim = Builder(spec).sim()
    device = str(sim.device)
    run_dir = spec.run_dir(root)
    os.makedirs(run_dir, exist_ok=True)
    train_bank, crn_bank, crn_meta = _setup_crn(spec, sim, run_dir, tag="distill")
    tracker = _MlflowTracker(spec, run_dir)

    train_cfg = distill_train_cfg(spec, **distill_kwargs)
    horizon = train_cfg["num_steps_per_env"]
    per_iter = spec.env.num_envs * horizon
    total_iters = max(1, spec.total_env_steps // per_iter)
    eval_iters = (max(1, spec.eval_every_steps // per_iter)
                  if spec.eval_every_steps else 0)

    runner = DistillationRunner(sim, train_cfg, run_dir, device=device)
    start_iter = 0
    if resume:
        loaded = torch.load(resume, map_location="cpu", weights_only=False)
        warm = "student_state_dict" in loaded
        # weights only: restoring the optimizer would silently overwrite this
        # spec's lr; iteration only when the ckpt is another distill run.
        runner.load(resume, load_cfg={"student": warm, "teacher": True,
                                      "optimizer": False,
                                      "iteration": warm})
        start_iter = runner.current_learning_iteration
        logger.info("resumed %s from %s (iteration %d, lr %g)",
                    "student+teacher" if warm else "teacher only", resume,
                    start_iter, train_cfg["algorithm"]["learning_rate"])
    else:
        # map_location="cpu" like the resume path above: the teacher ckpt
        # stores CUDA tensors, and a CPU-only host cannot deserialize them
        # onto "cuda". The state-dict copy still lands on the runner device.
        runner.load(teacher_ckpt, map_location="cpu")  # auto: teacher only
    if not runner.alg.teacher_loaded:
        raise ValueError(f"teacher not loaded from {resume or teacher_ckpt}")
    width = _teacher_width(runner)
    state_w = int(sim.get_observations()["state"].shape[-1])
    if width is not None and width != state_w:
        raise ValueError(f"teacher expects {width} features, sim state is "
                         f"{state_w}: the teacher was trained on a different "
                         "geometry/feature version")

    keeper = _CheckpointKeeper(run_dir, spec.eval.best_metric,
                               prune=spec.eval.keep_checkpoints == "best_last",
                               saver=_save_distill_weights)
    eval_history: list[dict] = []
    early_stopped = False
    t0 = time.perf_counter()
    done_iters = start_iter
    first = start_iter == 0
    while done_iters < total_iters:
        chunk = min(eval_iters or total_iters, total_iters - done_iters)
        learn(runner, num_learning_iterations=chunk, init_at_random_ep_len=first)
        first = False
        done_iters += chunk
        frames = done_iters * per_iter
        if eval_iters:
            policy = runner.get_inference_policy(device=device)
            tel = _telemetry_path(run_dir, f"eval_{frames:010d}.parquet")
            saved_ord = (
                sim.scenario_ordinal.clone()
                if train_bank is not None and hasattr(sim, "scenario_ordinal")
                else None
            )
            metrics = _eval(sim, policy, telemetry=tel,
                            telemetry_envs=spec.eval.telemetry_envs,
                            scenarios=crn_bank)
            if train_bank is not None:
                sim.attach_scenarios(train_bank)
                if saved_ord is not None:
                    sim.scenario_ordinal.copy_(saved_ord)
            if spec.eval.charts:      # figures are output-only; off by launch
                _log_eval_figures(runner, tel, frames)
            tracker.log_eval(frames, metrics)
            eval_history.append({"frames": frames, **metrics})
            keeper.observe(runner, frames, metrics)
            keeper.checkpoint(runner)        # resumable before on_eval
            if on_eval is not None:
                on_eval(frames, metrics)
            if early_stop is not None and _early_stop_hit(
                    eval_history, frames, early_stop):
                logger.info("[early-stop] %s plateaued after %d evals; "
                            "stopping at %d frames", early_stop["metric"],
                            early_stop["patience"], frames)
                early_stopped = True
                break

    wall = time.perf_counter() - t0
    frames = done_iters * per_iter
    policy = runner.get_inference_policy(device=device)
    tel = _telemetry_path(run_dir, "final.parquet")
    metrics = _eval(sim, policy, telemetry=tel, scenarios=crn_bank)
    if spec.eval.charts:
        _log_eval_figures(runner, tel, frames)
    keeper.observe(runner, frames, metrics)
    ckpt = os.path.join(run_dir, "model.pt")
    try:
        runner.save(ckpt)
    except Exception:            # noqa: BLE001 - never lose the run over a save
        ckpt = ""
    keeper.finish(ckpt)

    holdout = _holdout_eval(spec, policy, runner, run_dir, frames)

    record = EvalRecord(
        spec_id=spec.id(), spec=spec.to_dict(), seed=spec.seed,
        group=spec.group, variant=spec.variant,
        metrics=metrics, eval_history=eval_history, holdout=holdout,
        onboard_feature_caps=_onboard_feature_caps(sim),
        kind="run_distill", provenance=provenance,
        determinism=det_block, scenario_bank=crn_meta,
        eval_conditions=_eval_conditions(spec),
        episode_guard=episode_guard_block(spec, holdout),
        train={"wall_clock_s": round(wall, 1),
               "total_env_steps": done_iters * per_iter,
               "steps_per_s": round((done_iters - start_iter) * per_iter
                                    / max(wall, 1e-9), 1),
               "checkpoint": ckpt, "backend": "rsl_rl.distill",
               "early_stopped": early_stopped,
               "start_iteration": start_iter,
               "teacher_checkpoint": teacher_ckpt,
               "teacher_width": width,
               "distill": {"init_std": train_cfg["student"]
                           ["distribution_cfg"]["init_std"],
                           **{k: v for k, v in train_cfg["algorithm"].items()
                              if k not in ("class_name", "rnd_cfg",
                                           "symmetry_cfg")}},
               **keeper.summary()},
    )
    record.save(run_dir)

    tracker.log_final(record)

    if spec.eval.charts:
        try:
            from .charts import render_charts
            render_charts(record, run_dir)
        except ImportError:
            pass
    print(f"[distill] done: {run_dir}  "
          f"completion={metrics.get('completion_rate', 0):.2f}")
    return record
