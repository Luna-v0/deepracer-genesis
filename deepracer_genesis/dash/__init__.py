"""Gradio dashboard over eval runs (one screen per evaluation track).

Public surface lives in :mod:`.app`: the pure data layer (``list_runs``,
``load_run``, ``track_table``, ``runs_table``, ``compare_data``) and the
``build_app`` Blocks factory; launch with
``python -m deepracer_genesis.dash.app --root runs --port 8329``.
Exports resolve lazily so ``python -m`` does not double-import the module.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import (
        DEFAULT_PORT,
        RunRef,
        build_app,
        compare_data,
        list_runs,
        load_run,
        runs_table,
        track_table,
    )

__all__ = [
    "DEFAULT_PORT",
    "RunRef",
    "build_app",
    "compare_data",
    "list_runs",
    "load_run",
    "runs_table",
    "track_table",
]


def __getattr__(name: str) -> Any:
    """Resolve a public name from .app on first access (lazy re-export)."""
    if name in __all__:
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
