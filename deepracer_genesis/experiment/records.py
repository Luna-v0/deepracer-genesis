"""The run record: the one eval_record.json format every run writes.

Needs neither a spec nor the simulator. Format: docs/reference/run-record.md.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RECORD_NAME = "eval_record.json"


@dataclass
class EvalRecord:
    """One run's provenance and measurements; the Reporter's input unit.

    Attributes:
        spec_id: Identifier of the experiment spec that produced this run
            (empty when the run had no spec).
        spec: One-way dump of the ExperimentSpec (empty when there was none).
        seed: Random seed used for the run; None when it was not recorded.
        group: Run-grouping tag (the runs/<group>/ folder), if set.
        variant: Variant name within the group, if any.
        metrics: Final scalar evaluation metrics.
        train: Training-side stats (steps_per_s, wall_clock_s, ...).
        eval_history: Periodic evals as [{frames, **metrics}] entries.
        holdout: Out-of-loop eval per held-out track: {track: {metrics}}.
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
        kind: Name of the code that wrote the record, e.g. "run_rsl" or
            "train_cnn"; empty for records written before the field existed.
        provenance: What ``capture_provenance()`` returned when the run
            started; empty for records written before the field existed.
        extra: Anything else worth keeping. ``load()`` also puts top-level
            keys it does not know here.
    """

    spec_id: str = ""
    spec: dict = field(default_factory=dict)
    seed: int | None = None
    group: str | None = None
    variant: str | None = None
    metrics: dict = field(default_factory=dict)
    train: dict = field(default_factory=dict)
    eval_history: list[dict] = field(default_factory=list)
    holdout: dict[str, dict] = field(default_factory=dict)
    onboard_feature_caps: dict = field(default_factory=dict)
    determinism: dict = field(default_factory=dict)
    scenario_bank: dict = field(default_factory=dict)
    eval_conditions: dict = field(default_factory=dict)
    episode_guard: dict = field(default_factory=dict)
    created_at: str = ""
    kind: str = ""
    provenance: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    def save(self, run_dir: str | Path) -> str:
        """Write this record as eval_record.json under `run_dir`.

        Args:
            run_dir: Run directory (created if missing).

        Returns:
            Path of the written JSON file.
        """
        os.makedirs(run_dir, exist_ok=True)
        path = os.path.join(run_dir, RECORD_NAME)
        payload = dataclasses.asdict(self)
        payload["created_at"] = payload["created_at"] or time.strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        text = json.dumps(payload, indent=2, default=_to_builtin)
        # Write beside the target, then rename: a rename is atomic, so a killed
        # run leaves the old record or the new one, never half of one.
        partial = f"{path}.{os.getpid()}.tmp"
        with open(partial, "w") as f:
            f.write(text)
        os.replace(partial, path)
        return path

    @staticmethod
    def load(path: str | Path) -> EvalRecord:
        """Load any eval_record.json, whichever version or program wrote it.

        A missing or null key gets its default; an unknown key is kept in `extra`.

        Args:
            path: Path to an eval_record.json file.

        Returns:
            The reconstructed EvalRecord.

        Raises:
            ValueError: If the file is not a JSON object.
        """
        with open(path) as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"{path} does not hold a JSON object")
        if "ablation_group" in payload:  # pre-rename records
            payload["group"] = payload.pop("ablation_group")
        names = {f.name for f in dataclasses.fields(EvalRecord)}
        known = {k: v for k, v in payload.items() if k in names and v is not None}
        unknown = {k: v for k, v in payload.items() if k not in names}
        record = EvalRecord(**known)
        record.extra = {**unknown, **record.extra}
        return record


def write_run_record(
    run_dir: str | Path,
    *,
    kind: str,
    group: str,
    variant: str,
    seed: int,
    metrics: dict,
    provenance: dict,
    holdout: dict[str, dict] | None = None,
    extra: dict | None = None,
) -> str:
    """Write eval_record.json for a run that has no ExperimentSpec.

    `provenance` is required so that it is captured at the start, not here.

    Args:
        run_dir: Run directory (created if missing).
        kind: Name of the script or notebook writing the record.
        group: Study or campaign the run belongs to.
        variant: Arm of the study, shared by all its seeds.
        seed: Random seed of the run.
        metrics: Final scalar metrics, by name.
        provenance: What `capture_provenance()` returned when the run started.
        holdout: Metrics per held-out track: {track: {metric: value}}.
        extra: Anything else worth keeping, such as hyperparameters.

    Returns:
        Path of the written JSON file.
    """
    record = EvalRecord(
        seed=seed,
        group=group,
        variant=variant,
        metrics=metrics,
        holdout=holdout or {},
        kind=kind,
        provenance=provenance,
        extra=extra or {},
    )
    return record.save(run_dir)


def _to_builtin(value: Any) -> Any:
    """Let json write numpy and torch values, which all have tolist()."""
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
