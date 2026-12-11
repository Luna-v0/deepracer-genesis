"""Gradio dashboard over eval runs: is the model learning, and what breaks?

Public surface lives in :mod:`.app`: the pure data layer (``list_runs``,
``load_run``, ``track_table``, ``runs_table``, ``compare_data``), the scope
layer the MODELS tab drives (``run_study``, ``study_rows``, ``subset_rows``,
``selection_iqm``, ``status_payload``, ``halt_track_view``,
``sample_halts``, ``learning_curve_series``, ``trajectory_checkpoints``,
``trajectory_payload``, ``trajectory_figure``, ``trajectory_steps``,
``trajectory_steps_figure``, ``holdout_payload``,
``holdout_outcomes``, ``holdout_figure``, ``checkpoint_compare``,
``checkpoint_compare_figure``), the condition comparison layer
(``run_index``, ``condition_summary``, ``best_k_rows``, ``select_rows``,
``run_choices``) and the ``build_app`` Blocks factory; launch with
``python -m deepracer_genesis.dash.app --root runs --port 8329``.
Exports resolve lazily so ``python -m`` does not double-import the module.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import (
        DEFAULT_BEST_K,
        DEFAULT_PORT,
        DEFAULT_TOP_K,
        RunRef,
        RunRow,
        best_k_rows,
        build_app,
        checkpoint_compare,
        checkpoint_compare_figure,
        checkpoint_tracks,
        compare_data,
        condition_summary,
        halt_track_view,
        holdout_figure,
        holdout_outcomes,
        holdout_payload,
        learning_curve_series,
        list_runs,
        load_run,
        run_choices,
        run_index,
        run_study,
        runs_table,
        sample_episodes,
        sample_halts,
        select_rows,
        selection_iqm,
        status_payload,
        study_rows,
        subset_rows,
        track_table,
        trajectory_checkpoints,
        trajectory_figure,
        trajectory_payload,
        trajectory_steps,
        trajectory_steps_figure,
    )

__all__ = [
    "DEFAULT_BEST_K",
    "DEFAULT_PORT",
    "DEFAULT_TOP_K",
    "RunRef",
    "RunRow",
    "best_k_rows",
    "build_app",
    "checkpoint_compare",
    "checkpoint_compare_figure",
    "checkpoint_tracks",
    "compare_data",
    "condition_summary",
    "halt_track_view",
    "holdout_figure",
    "holdout_outcomes",
    "holdout_payload",
    "learning_curve_series",
    "list_runs",
    "load_run",
    "run_choices",
    "run_index",
    "run_study",
    "runs_table",
    "sample_episodes",
    "sample_halts",
    "select_rows",
    "selection_iqm",
    "status_payload",
    "study_rows",
    "subset_rows",
    "track_table",
    "trajectory_checkpoints",
    "trajectory_figure",
    "trajectory_payload",
    "trajectory_steps",
    "trajectory_steps_figure",
]


def __getattr__(name: str) -> Any:
    """Resolve a public name from .app on first access (lazy re-export)."""
    if name in __all__:
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
