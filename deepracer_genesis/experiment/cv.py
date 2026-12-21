"""Generic K-fold cross-validation and Optuna HPO over frozen experiment specs.

Folds split UNITS (whatever the experiment generalizes over -- tracks, levels,
tasks); seeds split TRAINING RUNS (training variance) -- the two are never
conflated. Holdout units stay out of the CV pool and out of every fold, so they
can never influence hyper-parameter selection; they are read once, in
:meth:`KFoldExperiment.refit`, after the config is frozen.

Two pieces compose the loop (the K-fold protocol and the HPO search are
separate concerns): :class:`KFoldExperiment` plans, runs and refits
conditions x folds x seeds at one frozen hp config and owns the leak guards
and the JSONL ledger; :class:`HPOSearch` wraps ONE such experiment in an
Optuna study -- TPESampler + HyperbandPruner over the folds, persisted to
``<root>/study.db``. One trial draws one config and evaluates every fold with
``trial_seeds``; the study's winner is refit through the experiment with the
full ``seeds``. Nothing here imports from any study repo or names any concrete
unit set: the builder, the run function and the objective are caller callables
and the unit type is a type parameter.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

import numpy as np

from deepracer_genesis.datasets.splits import PRINTED_TRACKS, base_circuit

if TYPE_CHECKING:  # optuna is an extra ("hpo"); tune() imports it lazily
    import optuna

__all__ = [
    "BUDGET_KEYS",
    "DEFAULT_MLP_KEYS",
    "HPOSearch",
    "KFoldExperiment",
    "OBJECTIVE_KEYS",
    "OBJECTIVE_METRIC",
    "OBJECTIVE_VERSION",
    "REWARD_SCALE_PREFIX",
    "SpecLike",
    "assert_no_reserved_units",
    "build_folds",
    "default_finished_record",
    "default_hyperspace",
    "fold_objective",
    "hp_to_kwargs",
    "reward_scale_axes",
    "run_ablation",
    "split_hp",
    "suggest_value",
]

#: The unit type parameter: tracks today, levels/tasks tomorrow. Only hashable
#: units are supported (folds and leak guards are set operations).
U = TypeVar("U", bound=Hashable)

#: Budget fields, never hyper-parameters: they are fixed across every arm so
#: comparisons happen at equal budget, and HPOSearch rejects them in a space.
BUDGET_KEYS = frozenset({"steps", "eval_every"})

#: Hyperspace namespace for reward-shaping weights. ``reward_scale.<term>``
#: entries are split out of the trainer kwargs by :func:`split_hp` and applied
#: to the reward stage's scale overrides, so reward weights are HPO axes like
#: any other — and the objective they are scored on never is.
REWARD_SCALE_PREFIX = "reward_scale."

#: The CV/HPO objective every study maximises: the mean per-unit clean-lap
#: completion rate. Versioned so a definition change is a new identity; the
#: same string is recorded in every spec and refused as a search axis.
OBJECTIVE_METRIC = "clean_completion_rate"
OBJECTIVE_VERSION = f"{OBJECTIVE_METRIC}.v1"

#: Objective/metric names a trial may never tune (a study scored on these
#: would let a trial redefine its own score); metric namespaces are refused by
#: prefix as well.
OBJECTIVE_KEYS = frozenset({
    OBJECTIVE_METRIC,
    "completion_rate",
    "halt_rate",
    "flip_rate",
    "mean_progress_m",
    "mean_return",
    "mean_laps",
    "mean_speed_mps",
    "objective",
    "objective_version",
    "score",
})
_OBJECTIVE_PREFIXES = ("metric.", "eval.", "objective.")

#: Default MLP architecture keys produced by :func:`default_hyperspace` and
#: split out by :func:`hp_to_kwargs`.
DEFAULT_MLP_KEYS: tuple[str, ...] = ("mlp_width", "mlp_depth", "mlp_activation")

_KNOWN_ARCH_KEYS = frozenset({"mlp", "mlp_hidden", *DEFAULT_MLP_KEYS})

_PPO_AXES: dict[str, Any] = {
    "lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
    "entropy_coef": {"type": "float", "low": 1e-3, "high": 1e-2, "log": True},
    "epochs": {"type": "int", "low": 3, "high": 8},
    "minibatches": {"type": "int", "low": 2, "high": 8},
}

_MLP_AXES: dict[str, Any] = {
    "mlp_width": (64, 128, 256, 512),
    "mlp_depth": {"type": "int", "low": 1, "high": 3},
    "mlp_activation": ("relu", "elu", "tanh"),
}

_DISTILL_AXES: dict[str, Any] = {
    "lr": {"type": "float", "low": 5e-5, "high": 1e-3, "log": True},
    "init_std": {"type": "float", "low": 0.1, "high": 0.6},
    "epochs": {"type": "int", "low": 1, "high": 5},
}

_ARCH_HYPERSPACES: dict[str, dict[str, Any]] = {
    "feature": {**_PPO_AXES, **_MLP_AXES},
    "e2e": {**_PPO_AXES, **_MLP_AXES},
    "camera": {**_PPO_AXES, **_MLP_AXES},
    "frozen_cnn": {**_PPO_AXES, **_MLP_AXES},
    "distill": {**_DISTILL_AXES, **_MLP_AXES},
}


def default_hyperspace(
    arch: str,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the default HPO search space for an experiment architecture.

    Includes the pipeline's PPO (or distillation) axes consumed by
    ``stages.py`` plus the MLP axes (``mlp_width``, ``mlp_depth``,
    ``mlp_activation``).

    Args:
        arch: Pipeline architecture name (``"feature"``, ``"e2e"``,
            ``"camera"``, ``"frozen_cnn"``, or ``"distill"``).
        overrides: Optional mapping merged over the defaults; a ``None`` value
            drops that axis, and any non-``None`` entry is validated as an
            ``HPOSearch`` space.

    Returns:
        A fresh ``{name: space}`` dict accepted by :func:`suggest_value` and
        :class:`HPOSearch`.

    Raises:
        ValueError: Unknown ``arch``, a budget key in ``overrides``, or an
            invalid override space entry.
    """
    if arch not in _ARCH_HYPERSPACES:
        raise ValueError(
            f"unknown arch {arch!r}; expected one of {sorted(_ARCH_HYPERSPACES)}"
        )
    space = {
        k: dict(v) if isinstance(v, Mapping) else v
        for k, v in _ARCH_HYPERSPACES[arch].items()
    }
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise ValueError(
                f"overrides must be a mapping or None; got {type(overrides).__name__}"
            )
        bad_budget = BUDGET_KEYS & set(overrides)
        if bad_budget:
            raise ValueError(
                f"budget keys cannot be hyper-parameters: {sorted(bad_budget)}"
            )
        for name, entry in overrides.items():
            if entry is None:
                space.pop(name, None)
            else:
                space[name] = _check_space(name, entry)
    return space


def _positive_int(value: Any, name: str) -> int:
    """Validate and return a positive integer parameter."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1; got {value!r}")  # noqa: TRY004
    out = int(value)
    if out < 1:
        raise ValueError(f"{name} must be >= 1; got {out!r}")
    return out


def hp_to_kwargs(
    trial_params: Mapping[str, Any],
    arch_keys: Iterable[str] = DEFAULT_MLP_KEYS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split sampled trial parameters into stage kwargs and an MLP config dict.

    Separates the architecture keys consumed by policy stages from the
    remaining algorithm/stage kwargs without mutating ``trial_params``.

    Args:
        trial_params: Trial hyperparameter mapping (e.g. ``trial.params`` or
            merged ``base_hp`` + sampled params).
        arch_keys: Parameter names to extract into the MLP dict; must be a
            subset of ``("mlp_width", "mlp_depth", "mlp_activation",
            "mlp_hidden", "mlp")``.

    Returns:
        ``(stage_kwargs, mlp_dict)`` where ``stage_kwargs`` omits ``arch_keys``
        and ``mlp_dict`` has ``{"hidden": tuple[int, ...], "activation": str}``.

    Raises:
        ValueError: Unknown key in ``arch_keys``, non-mapping ``trial_params``,
            or an invalid MLP width, depth, hidden tuple, or activation.
    """
    from .stages import DEFAULT_MLP

    if not isinstance(trial_params, Mapping):
        raise ValueError(  # noqa: TRY004
            f"trial_params must be a mapping; got {type(trial_params).__name__}"
        )
    arch_set = frozenset(arch_keys)
    unknown = sorted(arch_set - _KNOWN_ARCH_KEYS)
    if unknown:
        raise ValueError(
            f"unknown arch_keys {unknown}; expected a subset of "
            f"{sorted(_KNOWN_ARCH_KEYS)}"
        )

    stage_kwargs = {k: v for k, v in trial_params.items() if k not in arch_set}
    mlp_dict: dict[str, Any] = {
        "hidden": tuple(DEFAULT_MLP["hidden"]),
        "activation": str(DEFAULT_MLP["activation"]),
    }

    if "mlp" in arch_set and "mlp" in trial_params:
        base_mlp = trial_params["mlp"]
        if not isinstance(base_mlp, Mapping):
            raise ValueError(f"mlp must be a mapping; got {base_mlp!r}")
        if "hidden" in base_mlp:
            mlp_dict["hidden"] = tuple(
                _positive_int(w, "mlp.hidden") for w in base_mlp["hidden"]
            )
            if not mlp_dict["hidden"]:
                raise ValueError("mlp.hidden must be non-empty")
        if "activation" in base_mlp:
            mlp_dict["activation"] = base_mlp["activation"]

    if "mlp_hidden" in arch_set and "mlp_hidden" in trial_params:
        raw_hidden = trial_params["mlp_hidden"]
        if isinstance(raw_hidden, (str, bytes)) or not isinstance(raw_hidden, Sequence):
            raise ValueError(
                f"mlp_hidden must be a non-empty sequence of ints; got {raw_hidden!r}"
            )
        hidden = tuple(_positive_int(w, "mlp_hidden") for w in raw_hidden)
        if not hidden:
            raise ValueError("mlp_hidden must be non-empty")
        mlp_dict["hidden"] = hidden
    elif ("mlp_width" in arch_set and "mlp_width" in trial_params) or (
        "mlp_depth" in arch_set and "mlp_depth" in trial_params
    ):
        width = (
            _positive_int(trial_params["mlp_width"], "mlp_width")
            if ("mlp_width" in arch_set and "mlp_width" in trial_params)
            else int(mlp_dict["hidden"][0])
        )
        depth = (
            _positive_int(trial_params["mlp_depth"], "mlp_depth")
            if ("mlp_depth" in arch_set and "mlp_depth" in trial_params)
            else len(mlp_dict["hidden"])
        )
        mlp_dict["hidden"] = (width,) * depth

    if "mlp_activation" in arch_set and "mlp_activation" in trial_params:
        mlp_dict["activation"] = trial_params["mlp_activation"]

    act = mlp_dict["activation"]
    if not isinstance(act, str) or not act.strip():
        raise ValueError(f"mlp_activation must be a non-empty string; got {act!r}")
    mlp_dict["activation"] = act.strip()
    return stage_kwargs, mlp_dict


def reward_scale_axes() -> frozenset[str]:
    """Return the searchable reward-weight axes of the built-in shaping.

    Returns:
        One ``reward_scale.<term>`` key per term :func:`envs.rewards.deepracer`
        returns, e.g. ``{"reward_scale.progress", ...}``.
    """
    from ..envs.rewards import REWARD_TERMS

    return frozenset(f"{REWARD_SCALE_PREFIX}{term}" for term in REWARD_TERMS)


def split_hp(
    trial_params: Mapping[str, Any],
    arch_keys: Iterable[str] = DEFAULT_MLP_KEYS,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    """Split sampled parameters into stage kwargs, an MLP config and reward scales.

    A thin wrapper over :func:`hp_to_kwargs` that additionally lifts the
    ``reward_scale.<term>`` entries out of the trainer kwargs, so a builder can
    hand the weights to its reward stage and the rest to its algorithm.

    Args:
        trial_params: Trial hyper-parameter mapping (``base_hp`` merged with
            the sampled values).
        arch_keys: Parameter names to extract into the MLP dict.

    Returns:
        ``(stage_kwargs, mlp_dict, reward_scales)`` where ``stage_kwargs``
        omits both the arch keys and the reward-scale entries.

    Raises:
        ValueError: On a malformed trial mapping or arch keys (see
            :func:`hp_to_kwargs`), or a reward-scale entry with no term name.
    """
    stage, mlp = hp_to_kwargs(trial_params, arch_keys)
    scales: dict[str, float] = {}
    for name in [n for n in stage if n.startswith(REWARD_SCALE_PREFIX)]:
        term = name[len(REWARD_SCALE_PREFIX):]
        if not term:
            raise ValueError(f"reward-scale axis {name!r} has no term name")
        scales[term] = float(stage.pop(name))
    return stage, mlp, scales


def _searchable_axes(base_hp: Mapping[str, Any]) -> frozenset[str]:
    """Return every hyperspace name one experiment may search.

    The whitelist is relational, not a hand-kept list: a sampled axis must be
    something the experiment actually consumes — a ``base_hp`` key (the frozen
    config merged under every sample), a default PPO axis, an MLP key, or a
    ``reward_scale.<term>`` weight of the built-in reward.

    Args:
        base_hp: The experiment's frozen hyper-parameter mapping.

    Returns:
        The set of names accepted as hyperspace entries.
    """
    return (frozenset(_PPO_AXES) | frozenset(_KNOWN_ARCH_KEYS)
            | frozenset(base_hp) | reward_scale_axes())


def _objective_axes(experiment: KFoldExperiment) -> frozenset[str]:
    """Return the objective names a study on ``experiment`` may not search.

    Args:
        experiment: The experiment whose objective version is pinned.

    Returns:
        The metric/objective vocabulary plus the experiment's own objective
        version and its metric root (``"clean_completion_rate.v1"`` ->
        ``"clean_completion_rate"``).
    """
    names = set(OBJECTIVE_KEYS)
    if experiment.objective_version:
        names.add(experiment.objective_version)
        names.add(experiment.objective_version.split(".", 1)[0])
    return frozenset(names)


class SpecLike(Protocol):
    """The spec protocol the CV loop needs: a stable id and a run directory."""

    def id(self) -> str:
        """Return the spec's content-hash identity."""
        ...

    def run_dir(self, root: str = "runs") -> str:
        """Return this spec's run directory under ``root``."""
        ...


def _unit_key(unit: Any) -> Any:
    """Normalize string track units to their base circuit; keep other hashables."""
    return base_circuit(unit) if isinstance(unit, str) else unit


def _reserved_hits(units: Iterable[Any], reserved_keys: set[Any]) -> list[str]:
    """Return sorted string names of units matching ``reserved_keys``."""
    return sorted({str(u) for u in units if _unit_key(u) in reserved_keys})


def assert_no_reserved_units(
    pool: Iterable[U],
    reserved: Iterable[U],
    folds: Iterable[Iterable[U]] = (),
    holdout_units: Iterable[U] = (),
    *,
    allow_reserved_holdout: bool = False,
) -> None:
    """Raise if the pool, any fold, or holdout_units touches a reserved unit.

    String units are compared by canonical base circuit so variants cannot
    slip past exact-name checks.

    Args:
        pool: Units offered to the CV split.
        reserved: Units that must never be trained or selected on.
        folds: Validation folds to check as well (each an iterable of units).
        holdout_units: Holdout units to check unless ``allow_reserved_holdout``.
        allow_reserved_holdout: Permit reserved units in ``holdout_units`` only
            (for a frozen final evaluation); pool and folds stay guarded.

    Raises:
        ValueError: A reserved unit or variant appears in pool, folds, or
            holdout_units.
    """
    reserved_keys = {_unit_key(r) for r in reserved}
    bad = _reserved_hits(pool, reserved_keys)
    if bad:
        raise ValueError(f"CV pool contains reserved units: {bad}")
    for i, fold in enumerate(folds):
        bad = _reserved_hits(fold, reserved_keys)
        if bad:
            raise ValueError(f"fold {i} contains reserved units: {bad}")
    if not allow_reserved_holdout:
        bad = _reserved_hits(holdout_units, reserved_keys)
        if bad:
            raise ValueError(
                f"holdout_units contains reserved units: {bad} "
                "(pass final_evaluation=True only for the final evaluation)"
            )


def build_folds(pool: Sequence[U], n_splits: int = 5,
                seed: int = 0) -> tuple[tuple[U, ...], ...]:
    """Split ``pool`` into ``n_splits`` balanced validation folds.

    Thin wrapper over :func:`sklearn.model_selection.KFold` with
    ``shuffle=True`` and ``random_state=seed``: shuffling is required (input
    order is not a random draw) and the seed fixes the permutation, so folds
    are reproducible across processes. Each unit is validated exactly once;
    training units for a fold are the pool minus it.

    Args:
        pool: Units to split; must exclude reserved/holdout units, no dupes.
        n_splits: Number of folds K (2 <= K <= len(pool)).
        seed: Permutation seed; change it to redraw the split.

    Returns:
        K tuples of validation units, in seeded-permutation order (fold order
        is part of the split's identity, so it is deterministic but not sorted).

    Raises:
        ValueError: K out of range, or an empty/duplicate pool.
    """
    from sklearn.model_selection import KFold

    pool = tuple(pool)
    if not pool:
        raise ValueError("pool is empty")
    if len(set(pool)) != len(pool):
        raise ValueError("pool contains duplicate units")
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if n_splits > len(pool):
        raise ValueError(
            f"n_splits ({n_splits}) exceeds pool size ({len(pool)})")
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return tuple(tuple(pool[i] for i in val) for _, val in splitter.split(pool))


def default_finished_record(run_dir: str) -> Any:
    """Load a finished cell's record, or None when the cell is not finished.

    A cell counts as finished when its run dir holds both ``model.pt`` and
    ``eval_record.json`` (the genesis run layout); the JSON record is returned
    parsed. Override via ``KFoldExperiment.finished_record`` for other layouts.

    Args:
        run_dir: The cell's run directory.

    Returns:
        The parsed eval_record.json dict, or None if unfinished/unreadable.
    """
    d = Path(run_dir)
    if not (d / "model.pt").is_file() or not (d / "eval_record.json").is_file():
        return None
    try:
        return json.loads((d / "eval_record.json").read_text())
    except (OSError, ValueError):
        return None


def fold_objective(record: Any, val_units: Sequence[U]) -> float:
    """Return the mean clean-lap completion rate over a fold's validation units.

    The single implementation of the study objective
    (:data:`OBJECTIVE_VERSION`): ``HPOSearch`` scores every trial with it, and
    a study notebook hands the same callable to its ``KFoldExperiment``.

    Args:
        record: A finished cell's EvalRecord, or its parsed eval_record.json
            dict.
        val_units: Units the cell was evaluated on.

    Returns:
        The mean clean-lap completion rate across the fold.

    Raises:
        ValueError: If a validation unit has no finite clean-lap metric, or
            ``val_units`` is empty.
    """
    holdout = record.get("holdout") if isinstance(record, Mapping) else record.holdout
    values: list[float] = []
    for unit in val_units:
        metrics = (holdout or {}).get(unit)
        if not isinstance(metrics, Mapping):
            raise ValueError(f"record has no holdout metrics for {unit!r}")
        value = metrics.get(OBJECTIVE_METRIC)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(
                f"record has no finite {OBJECTIVE_METRIC} for {unit!r}")
        values.append(float(value))
    if not values:
        raise ValueError("fold objective needs at least one validation unit")
    return float(np.mean(values))


def suggest_value(trial: optuna.Trial, name: str, space: Any) -> Any:
    """Draw one hyper-parameter from a space object, range dict or choices.

    Args:
        trial: The Optuna trial drawing the value.
        name: Hyper-parameter name.
        space: A ``randomization.spaces`` object with ``suggest(trial, name)``,
            a ``{"type": "float"|"int", "low", "high", "log"?}`` range dict, or
            a non-empty sequence of categorical choices.

    Returns:
        The suggested value.

    Raises:
        ValueError: The space has an unrecognized shape.
    """
    if callable(getattr(space, "suggest", None)):
        return space.suggest(trial, name)
    if isinstance(space, Mapping) and space.get("type") in ("float", "int"):
        fn = trial.suggest_float if space["type"] == "float" else trial.suggest_int
        return fn(name, space["low"], space["high"], log=space.get("log", False))
    if isinstance(space, (tuple, list, set, frozenset)):
        return trial.suggest_categorical(name, list(space))
    raise ValueError(f"unrecognized hyperspace entry for {name!r}: {space!r}")


def _admits(space: Any, value: Any) -> bool:
    """Whether a frozen baseline value is legal inside one hyperspace entry.

    Optuna aborts a study whose enqueued value falls outside the declared
    range/choices, so baseline keys are enqueued only where the space admits
    them; everything else is dropped silently.

    Args:
        space: A hyperspace entry (space object, range dict or choices).
        value: The frozen base_hp value for that key.

    Returns:
        True when ``value`` may be enqueued for this entry.
    """
    if isinstance(space, Mapping):
        if space.get("type") == "int":
            return isinstance(value, int) and space["low"] <= value <= space["high"]
        if space.get("type") == "float":
            return (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and space["low"] <= value <= space["high"])
        return False
    if isinstance(space, (tuple, list, set, frozenset)):
        return value in space
    lo, hi = getattr(space, "lo", None), getattr(space, "hi", None)
    if lo is not None and hi is not None:
        if isinstance(lo, int) and isinstance(hi, int) and not isinstance(value, bool):
            return isinstance(value, int) and lo <= value <= hi
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and lo <= value <= hi)
    values = getattr(space, "values", None)
    if values is not None:
        return value in values
    return False


def _check_space(name: str, space: Any) -> Any:
    """Normalize and validate one hyperspace entry at construction time.

    Args:
        name: Hyper-parameter name (for error messages).
        space: The declared entry.

    Returns:
        The entry, unchanged (space objects are shared, dicts/tuples copied).

    Raises:
        ValueError: The entry is neither a space object, a valid range dict,
            nor a non-empty sequence of choices.
    """
    if callable(getattr(space, "suggest", None)):
        return space
    if isinstance(space, Mapping):
        spec = dict(space)
        if (spec.get("type") not in ("float", "int")
                or "low" not in spec or "high" not in spec):
            raise ValueError(
                f"hyperspace[{name!r}] range spec needs type float/int and low/high")
        return spec
    if isinstance(space, (tuple, list, set, frozenset)):
        choices = tuple(space)
        if not choices:
            raise ValueError(f"hyperspace[{name!r}] values must be non-empty")
        return choices
    raise ValueError(f"unrecognized hyperspace entry for {name!r}: {space!r}")


@dataclass
class KFoldExperiment(Generic[U]):
    """K-fold CV of one frozen hp config over units, with seeds for run variance.

    Plans conditions x folds x seeds at the single frozen ``base_hp``; run()
    never tunes (the Optuna search lives in :class:`HPOSearch`) and refit()
    retrains a winner on the full pool, evaluating only on ``holdout_units``.
    The builder receives both the train and the validation units for each cell
    and must encode them into the returned spec -- the loop then guards the
    spec's identity, run dir and (via ``train_units_of``) its training units.

    Attributes:
        pool: CV unit pool; must exclude reserved and holdout units.
        conditions: Ablation arms; any objects with a unique ``.name`` str.
        builder: ``(condition, seed, hp, train_units, val_units, steps,
            eval_every) -> spec`` returning a :class:`SpecLike`.
        run_fn: ``(spec, root) -> record``; trains and evaluates one spec.
        objective: ``(record, val_units) -> float | None``; None marks a cell
            without a usable validation score.
        root: Output root; run dirs are ``spec.run_dir(root)``, the ledger is
            ``root/cv_ledger.jsonl``.
        steps: Fixed budget of env steps per cell (never a hyper-parameter).
        holdout_units: Fixed final-eval units, read only in refit.
        folds: Validation folds; auto-built from pool when None.
        n_splits: K used when folds is auto-built.
        fold_seed: Permutation seed for auto-built folds; also the HPOSearch
            TPE sampler seed.
        base_hp: Frozen hp for every planned cell.
        seeds: Training seeds, replicated identically in every condition.
        eval_every: In-loop eval cadence; defaults to ``steps // 6``.
        early_stop: Opaque plateau rule the caller may bind into run_fn.
        objective_version: Versioned name of the objective this experiment
            maximises (e.g. ``"clean_completion_rate.v1"``); recorded in every
            spec the builder makes, and refused as an HPO axis.
        reserved_units: Units that must never enter pool, folds or training
            (generalizes the printed/real-world exclusion; holdout_units are
            reserved for training implicitly).
        final_evaluation: Explicit opt-in allowing reserved circuits in
            ``holdout_units`` for the final evaluation; pool and folds remain
            strictly guarded.
        finished_record: ``(run_dir) -> record | None`` resume probe; defaults
            to :func:`default_finished_record`.
        train_units_of: Optional ``(spec) -> iterable of units`` leak-guard
            extractor; when set, every built spec is checked to train only on
            pool units and never on reserved/holdout units.
    """

    pool: tuple[U, ...]
    conditions: tuple[Any, ...]
    builder: Callable[..., SpecLike]
    run_fn: Callable[[SpecLike, str], Any]
    objective: Callable[[Any, tuple[U, ...]], float | None]
    root: str
    steps: int
    holdout_units: tuple[U, ...]
    folds: tuple[tuple[U, ...], ...] | None = None
    n_splits: int = 5
    fold_seed: int = 0
    base_hp: dict = field(default_factory=dict)
    seeds: tuple[int, ...] = (0,)
    eval_every: int | None = None
    early_stop: dict | None = None
    objective_version: str | None = None
    reserved_units: tuple[U, ...] = ()
    final_evaluation: bool = False
    finished_record: Callable[[str], Any] | None = None
    train_units_of: Callable[[SpecLike], Iterable[U]] | None = None

    def _effective_reserved(self) -> set[Any]:
        """Return caller-supplied reserved units plus the printed circuits."""
        return set(self.reserved_units) | set(PRINTED_TRACKS)

    def __post_init__(self) -> None:
        """Validate the pool, folds, conditions, budget and holdout up front.

        Raises:
            ValueError: Any invariant fails (empty/duplicate pool, reserved
                unit in the pool or holdout, holdout empty or overlapping the
                pool, bad conditions/seeds/steps, invalid folds).
            TypeError: builder/run_fn/objective is not callable.
        """
        self.pool = tuple(self.pool)
        self.conditions = tuple(self.conditions)
        self.seeds = tuple(self.seeds)
        self.holdout_units = tuple(self.holdout_units)
        self.reserved_units = tuple(self.reserved_units)
        self.final_evaluation = bool(self.final_evaluation)
        self.base_hp = dict(self.base_hp)
        for fname in ("builder", "run_fn", "objective"):
            if not callable(getattr(self, fname)):
                raise TypeError(f"{fname} must be callable")
        if not self.holdout_units:
            raise ValueError("holdout_units is empty: refit would evaluate on nothing")
        assert_no_reserved_units(
            self.pool,
            self._effective_reserved(),
            holdout_units=self.holdout_units,
            allow_reserved_holdout=self.final_evaluation,
        )
        holdout_keys = {_unit_key(u) for u in self.holdout_units}
        if _reserved_hits(self.pool, holdout_keys):
            raise ValueError("holdout_units must be disjoint from the CV pool")
        if not self.pool:
            raise ValueError("pool is empty")
        if len(set(self.pool)) != len(self.pool):
            raise ValueError("pool contains duplicate units")
        if not self.conditions:
            raise ValueError("conditions is empty")
        names = [getattr(c, "name", None) for c in self.conditions]
        if any(not isinstance(n, str) for n in names) or len(set(names)) != len(names):
            raise ValueError("each condition needs a unique string .name")
        if not self.seeds:
            raise ValueError("seeds is empty")
        if self.objective_version is not None and (
                not isinstance(self.objective_version, str)
                or not self.objective_version.strip()):
            raise ValueError(
                "objective_version is a versioned non-empty name (e.g. "
                f"'clean_completion_rate.v1') or None; got "
                f"{self.objective_version!r}")
        if self.eval_every is None:
            self.eval_every = self.steps // 6
        if self.steps <= 0 or self.eval_every < 0:
            raise ValueError("steps must be > 0 and eval_every >= 0")
        if self.finished_record is None:
            self.finished_record = default_finished_record
        if self.folds is None:
            self.folds = build_folds(self.pool, self.n_splits, self.fold_seed)
        else:
            self.folds = tuple(tuple(f) for f in self.folds)
            self._validate_folds()

    def _validate_folds(self) -> None:
        """Check supplied folds are disjoint, cover the pool exactly, hold no reserved unit.

        Raises:
            ValueError: Folds overlap, miss or add units, hold a reserved or
                holdout unit, or there are fewer than 2 folds.
        """
        assert self.folds is not None
        assert_no_reserved_units(
            self.pool,
            self._effective_reserved() | set(self.holdout_units),
            self.folds,
        )
        flat = [u for f in self.folds for u in f]
        if len(set(flat)) != len(flat):
            raise ValueError("folds overlap: a unit appears in more than one fold")
        if set(flat) != set(self.pool):
            raise ValueError(
                "folds must cover the pool exactly (every unit validated once)")
        if len(self.folds) < 2:
            raise ValueError("need at least 2 folds")

    def _train_units(self, fold: tuple[U, ...]) -> tuple[U, ...]:
        """Return the pool minus one validation fold, in pool order.

        Args:
            fold: The validation units held out for this cell.

        Returns:
            The training units for the cell.
        """
        held = set(fold)
        return tuple(u for u in self.pool if u not in held)

    def _build_spec(self, condition: Any, seed: int, hp: Mapping,
                    train_units: tuple[U, ...], val_units: tuple[U, ...]) -> SpecLike:
        """Build one cell's spec via the builder and guard identity + leaks.

        Args:
            condition: The ablation arm being built.
            seed: Training seed.
            hp: Frozen or sampled hyper-parameters.
            train_units: Units the spec must train on (pool minus fold, or the
                full pool for refit).
            val_units: Units the spec must evaluate on (the fold for CV, the
                holdout for refit).

        Returns:
            The validated spec.

        Raises:
            TypeError: The builder returned something without id()/run_dir().
            ValueError: With ``train_units_of`` set, the spec trains on a
                reserved, holdout or out-of-pool unit.
        """
        spec = self.builder(condition, seed, dict(hp), tuple(train_units),
                            tuple(val_units), self.steps, self.eval_every)
        if not (callable(getattr(spec, "id", None))
                and callable(getattr(spec, "run_dir", None))):
            raise TypeError(
                "builder must return a spec with id() and run_dir(root) methods")
        if self.train_units_of is not None:
            trained = tuple(self.train_units_of(spec))
            disallowed = self._effective_reserved() | set(self.holdout_units)
            forbidden = _reserved_hits(trained, {_unit_key(u) for u in disallowed})
            if forbidden:
                raise ValueError(f"builder trains on reserved units: {forbidden}")
            if not set(trained) <= set(self.pool):
                raise ValueError("builder trains on units outside the CV pool")
        return spec

    def _one_cell(self, condition: Any, seed: int, hp: Mapping, fi: int,
                  fold: tuple[U, ...], ci: int | None):
        """Build one CV cell's ledger row and spec, marking builder failures blocked.

        Args:
            condition: The ablation arm.
            seed: Training seed.
            hp: Hyper-parameters for the cell.
            fi: Fold index.
            fold: Validation units for the fold.
            ci: Config index (None for the frozen-config grid).

        Yields:
            A single ``(row, spec)`` pair; spec is None when the cell is
            blocked by a builder failure (the plan survives it).
        """
        train = self._train_units(fold)
        row: dict = {
            "mode": "cv", "condition": condition.name, "config": ci, "hp": dict(hp),
            "fold": fi, "seed": seed, "train_units": train, "val_units": tuple(fold),
            "steps": self.steps, "status": "planned",
        }
        try:
            spec = self._build_spec(condition, seed, hp, train, fold)
        except Exception as e:  # noqa: BLE001 - a blocked cell must not kill the plan
            row.update(status="blocked", reason=f"{type(e).__name__}: {str(e)[:300]}")
            yield row, None
            return
        row.update(spec_id=spec.id(), run_dir=spec.run_dir(self.root))
        yield row, spec

    def _cells(self):
        """Yield ``(row, spec)`` for every frozen-config cell.

        Yields:
            Tuples of a JSON-able ledger row and its spec (or None when the
            cell is blocked), one per condition x fold x seed.
        """
        assert self.folds is not None
        hp = dict(self.base_hp)
        for condition in self.conditions:
            for fi, fold in enumerate(self.folds):
                for seed in self.seeds:
                    yield from self._one_cell(condition, seed, hp, fi, fold, None)

    def plan(self) -> list[dict]:
        """Return the dry-run grid plan without training.

        Returns:
            One row per condition x fold x seed with spec_id and run_dir
            (status ``planned``, or ``blocked`` with a reason).
        """
        return [row for row, _ in self._cells()]

    def _ledger(self, row: Mapping) -> None:
        """Append one outcome row to the JSONL ledger under root.

        Args:
            row: The outcome dict to record (must be JSON-serializable).
        """
        Path(self.root).mkdir(parents=True, exist_ok=True)
        with open(Path(self.root) / "cv_ledger.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def _score(self, record: Any, val_units: tuple[U, ...]) -> float | None:
        """Apply the objective to one record, tolerating a failed objective.

        Args:
            record: What run_fn or finished_record returned.
            val_units: The units the record was evaluated on.

        Returns:
            The objective value, or None when the record yields no score.
        """
        if record is None:
            return None
        try:
            return self.objective(record, tuple(val_units))
        except Exception:  # noqa: BLE001 - a bad record scores None, never kills
            return None

    def run(self, dry_run: bool = True) -> list[dict]:
        """Execute the frozen-config plan, resuming finished cells by run dir.

        Never tunes: the Optuna search lives in :class:`HPOSearch`, and its
        winner is applied afterwards through :meth:`refit`.

        Args:
            dry_run: True returns the plan without training (the safe default).

        Returns:
            One outcome row per cell with status planned/done/skipped/blocked
            or an exception name; finished rows carry the validation objective.
        """
        if dry_run:
            return self.plan()
        finished_record = self.finished_record
        assert finished_record is not None
        outcomes = []
        for row, spec in self._cells():
            if row["status"] == "blocked" or spec is None:
                self._ledger(row)
                outcomes.append(row)
                continue
            record = finished_record(row["run_dir"])
            if record is not None:
                row["status"] = "skipped"
                row["objective"] = self._score(record, row["val_units"])
                self._ledger(row)
                outcomes.append(row)
                continue
            try:
                record = self.run_fn(spec, self.root)
                row["status"] = "done"
                row["objective"] = self._score(record, row["val_units"])
            except Exception as e:  # noqa: BLE001 - record the failure, keep going
                row["status"] = type(e).__name__
                row["reason"] = str(e)[:2000]
            self._ledger(row)
            outcomes.append(row)
        return outcomes

    def refit(
        self,
        best_hp: Mapping,
        *,
        dry_run: bool = False,
        final_evaluation: bool | None = None,
    ) -> list[dict]:
        """Retrain on the full pool and evaluate ONLY on the fixed holdout units.

        Args:
            best_hp: The frozen hyper-parameters (the Optuna study's winner
                merged over base_hp, or the arm's frozen config).
            dry_run: True returns the refit plan without training or ledgering.
            final_evaluation: Explicit opt-in allowing reserved circuits in
                ``holdout_units``; None inherits ``self.final_evaluation``.

        Returns:
            One outcome row per condition x seed, evaluated on holdout_units.

        Raises:
            ValueError: If ``holdout_units`` touches a reserved circuit without
                ``final_evaluation=True``.
        """
        allow = (
            self.final_evaluation
            if final_evaluation is None
            else bool(final_evaluation)
        )
        assert_no_reserved_units(
            self.pool,
            self._effective_reserved(),
            holdout_units=self.holdout_units,
            allow_reserved_holdout=allow,
        )
        outcomes = []
        assert self.finished_record is not None
        for condition in self.conditions:
            for seed in self.seeds:
                row: dict = {
                    "mode": "refit", "condition": condition.name, "config": None,
                    "hp": dict(best_hp), "fold": None, "seed": seed,
                    "train_units": self.pool, "val_units": self.holdout_units,
                    "steps": self.steps, "status": "planned",
                }
                try:
                    spec = self._build_spec(condition, seed, best_hp,
                                            self.pool, self.holdout_units)
                except Exception as e:  # noqa: BLE001
                    row.update(status="blocked",
                               reason=f"{type(e).__name__}: {str(e)[:300]}")
                    self._ledger(row)
                    outcomes.append(row)
                    continue
                row.update(spec_id=spec.id(), run_dir=spec.run_dir(self.root))
                if dry_run:
                    outcomes.append(row)
                    continue
                record = self.finished_record(row["run_dir"])
                if record is not None:
                    row["status"] = "skipped"
                    row["objective"] = self._score(record, row["val_units"])
                    self._ledger(row)
                    outcomes.append(row)
                    continue
                try:
                    record = self.run_fn(spec, self.root)
                    row["status"] = "done"
                    row["objective"] = self._score(record, row["val_units"])
                except Exception as e:  # noqa: BLE001
                    row["status"] = type(e).__name__
                    row["reason"] = str(e)[:2000]
                self._ledger(row)
                outcomes.append(row)
        return outcomes


@dataclass
class HPOSearch(Generic[U]):
    """Optuna TPE + Hyperband search over ONE KFoldExperiment's hyperspace.

    Each trial draws one config and evaluates every fold with ``trial_seeds``
    (one seed per fold by default); Hyperband prunes on the running fold mean.
    The persisted study is the selector: ``best_params`` is the winner, refit
    afterwards through the experiment with its full ``seeds``.

    Attributes:
        experiment: The KFoldExperiment to search; exactly one condition.
        hyperspace: ``{name: space}`` where a space is a
            ``randomization.spaces`` object (``suggest(trial, name)``), a
            ``{"type", "low", "high", "log"?}`` range dict, or a non-empty
            sequence of categorical choices; budget keys are rejected, and so
            is every name outside the experiment's whitelist (its ``base_hp``
            keys, the PPO axes, the MLP keys and ``reward_scale.<term>``).
        n_trials: Optuna trials per tune() call (resume adds more).
        trial_seeds: Seeds per fold during the search; the winner is refit
            with the experiment's full ``seeds``.
        study_name: Optuna study name; defaults to the condition name.
        storage: Optuna storage URL; defaults to ``sqlite:///<root>/study.db``.
    """

    experiment: KFoldExperiment[U]
    hyperspace: dict
    n_trials: int = 20
    trial_seeds: tuple[int, ...] = (0,)
    study_name: str | None = None
    storage: str | None = None

    def __post_init__(self) -> None:
        """Validate the wrapped experiment, the trial budget and the space.

        Raises:
            TypeError: experiment is not a KFoldExperiment.
            ValueError: Not exactly one condition, n_trials < 1, empty
                trial_seeds, a budget key in the space, an objective/metric
                key in the space, a name the experiment does not consume, or
                a malformed entry.
        """
        if not isinstance(self.experiment, KFoldExperiment):
            raise TypeError("experiment must be a KFoldExperiment")
        if len(self.experiment.conditions) != 1:
            raise ValueError(
                "HPOSearch searches hp for a single condition; pass one")
        self.trial_seeds = tuple(self.trial_seeds)
        self.hyperspace = {k: _check_space(k, v)
                           for k, v in dict(self.hyperspace).items()}
        if self.n_trials < 1:
            raise ValueError(f"n_trials must be >= 1, got {self.n_trials}")
        if not self.trial_seeds:
            raise ValueError("trial_seeds is empty")
        bad = BUDGET_KEYS & set(self.hyperspace)
        if bad:
            raise ValueError(f"budget keys cannot be hyper-parameters: {sorted(bad)}")
        objective = _objective_axes(self.experiment)
        refused = sorted(name for name in self.hyperspace
                         if name in objective
                         or name.startswith(_OBJECTIVE_PREFIXES))
        if refused:
            raise ValueError(
                f"the objective is scored, never sampled: {refused} name(s) "
                "the study objective or an evaluation metric, and it is a "
                "pinned constant recorded in the spec "
                f"(OBJECTIVE_VERSION={OBJECTIVE_VERSION!r})")
        allowed = _searchable_axes(self.experiment.base_hp)
        unknown = sorted(set(self.hyperspace) - allowed)
        if unknown:
            raise ValueError(
                f"hyperspace key(s) {unknown} are not axes this experiment "
                "consumes; searchable axes are its base_hp keys, the PPO "
                "axes, the MLP keys and reward_scale.<term> "
                f"({sorted(allowed)})")

    def plan(self) -> list[dict]:
        """Return the dry-run search plan without creating a study.

        Returns:
            A single descriptive Optuna row (mode/condition/n_trials/status)
            instead of a cell grid.
        """
        return [{"mode": "optuna",
                 "condition": self.experiment.conditions[0].name,
                 "n_trials": self.n_trials, "status": "planned"}]

    def tune(self) -> optuna.Study:
        """Run the Optuna search for the single condition over every fold.

        One trial draws one config and evaluates every fold with
        ``trial_seeds``; the running fold mean is reported after each fold and
        Hyperband may prune the trial early. The frozen ``base_hp`` restricted
        to the search keys (and admitted by each entry's range/choices) is
        enqueued as trial 0 of a fresh study; an existing study is resumed
        as-is (``load_if_exists``), so the baseline is never enqueued twice.
        A failed training run (RuntimeError) marks the trial FAILED and the
        search moves on; builder/leak ValueErrors still surface.

        Returns:
            The Optuna study (direction maximize; resume-safe).

        Raises:
            ImportError: optuna is not installed (``uv sync --extra hpo``).
        """
        try:
            import optuna
        except ImportError as e:  # pragma: no cover - env-dependent
            raise ImportError(
                "HPOSearch.tune needs optuna: install the 'hpo' extra "
                "(uv sync --extra hpo)") from e
        exp = self.experiment
        assert exp.folds is not None
        folds = exp.folds
        condition = exp.conditions[0]
        storage = self.storage
        if storage is None:
            Path(exp.root).mkdir(parents=True, exist_ok=True)
            storage = f"sqlite:///{Path(exp.root) / 'study.db'}"
        study = optuna.create_study(
            study_name=self.study_name or condition.name,
            storage=storage,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=exp.fold_seed),
            pruner=optuna.pruners.HyperbandPruner(
                min_resource=1, max_resource=len(folds), reduction_factor=3),
            load_if_exists=True,
        )
        baseline = {k: exp.base_hp[k] for k, space in self.hyperspace.items()
                    if k in exp.base_hp and _admits(space, exp.base_hp[k])}
        if not study.trials and not study.user_attrs.get("baseline_enqueued"):
            study.set_user_attr("baseline_enqueued", True)
            study.set_user_attr("baseline", baseline)
            study.enqueue_trial(baseline)

        def objective(trial: optuna.Trial) -> float:
            """Evaluate one sampled config on every fold; prune on fold means."""
            finished_record = exp.finished_record
            assert finished_record is not None
            suggested = {name: suggest_value(trial, name, space)
                         for name, space in self.hyperspace.items()}
            hp = {**exp.base_hp, **suggested}
            fold_means = []
            for fi, fold in enumerate(folds):
                vals = []
                for seed in self.trial_seeds:
                    spec = exp._build_spec(condition, seed, hp,
                                           exp._train_units(fold), fold)
                    run_dir = spec.run_dir(exp.root)
                    record = finished_record(run_dir)
                    if record is None:
                        record = exp.run_fn(spec, exp.root)
                    val = exp.objective(record, tuple(fold))
                    if val is None:
                        raise RuntimeError(
                            f"trial {trial.number} fold {fi} seed {seed}: "
                            "no usable validation objective")
                    vals.append(float(val))
                fold_means.append(float(np.mean(vals)))
                trial.report(float(np.mean(fold_means)), fi)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(fold_means))

        study.optimize(objective, n_trials=self.n_trials, catch=(RuntimeError,))
        return study


def run_ablation(conditions: Iterable[Any],
                 build: Callable[..., KFoldExperiment],
                 hyperspace: Mapping | None = None, *,
                 n_trials: int = 20,
                 trial_seeds: Sequence[int] | None = None,
                 dry_run: bool = True,
                 refit: bool = False,
                 run_grid: bool = True,
                 **kwargs) -> list[dict]:
    """Run one K-fold experiment (and optionally one HPO search) per condition.

    ``build`` receives the individual condition, never the whole list. With
    ``hyperspace`` set and ``dry_run=False``, each condition is searched with
    :class:`HPOSearch` and, when ``refit=True``, the winner is refit on the
    holdout through the experiment.

    Args:
        conditions: Ablation arms (each with a ``.name``).
        build: ``(condition, **kwargs) -> KFoldExperiment`` for that arm.
        hyperspace: Optional search space forwarded to HPOSearch.
        n_trials: Optuna trials per condition when searching.
        trial_seeds: Seeds per fold during the search; defaults to the
            experiment's first seed.
        dry_run: True plans without training or creating studies.
        refit: True refits each study winner on the holdout (needs a search).
        run_grid: True (default) trains the frozen-config grid before searching;
            False keeps the grid a plan table and trains only the search's trial
            cells plus the winner refit (the tuned-study protocol).
        **kwargs: Forwarded verbatim to ``build``.

    Returns:
        One row per condition with name, status, cell counts, artifacts and,
        when searched, best_params/best_value/n_trials_total.
    """
    rows = []
    known = {"planned", "done", "skipped", "blocked", "n/a"}
    for condition in conditions:
        experiment = build(condition, **kwargs)
        row: dict = {"name": getattr(condition, "name", str(condition))}
        if dry_run:
            outcomes = experiment.plan()
            row["status"] = "planned"
        else:
            outcomes = experiment.run(dry_run=False) if run_grid else []
            statuses = [o.get("status") for o in outcomes]
            row["status"] = "error" if any(s not in known for s in statuses) else "done"
            if hyperspace is not None:
                search = HPOSearch(
                    experiment, dict(hyperspace), n_trials=n_trials,
                    trial_seeds=tuple(trial_seeds or experiment.seeds[:1]))
                study = search.tune()
                completed = [t for t in study.trials
                             if t.state.name == "COMPLETE"]
                row["n_trials_total"] = len(study.trials)
                if completed:
                    row["best_params"] = study.best_params
                    row["best_value"] = study.best_value
                    if refit:
                        outcomes = outcomes + experiment.refit(
                            {**experiment.base_hp, **study.best_params},
                            dry_run=False)
        row["n_cells"] = len(outcomes)
        row["blocked"] = sum(o.get("status") == "blocked" for o in outcomes)
        row["artifacts"] = sorted({o["run_dir"] for o in outcomes
                                   if o.get("run_dir")})
        rows.append(row)
    return rows
