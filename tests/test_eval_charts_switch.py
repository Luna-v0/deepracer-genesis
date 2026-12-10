"""Evaluation charts switch: on by default, off draws nothing.

The switch is output-only: a charts-off run must still write its eval record,
telemetry, metrics and checkpoints, and must not create ``charts/``. These
tests cover the spec record/round-trip and a bounded real CPU run each way.
"""

import os

import pytest

from deepracer_genesis.experiment import (
    PPO,
    Evaluation,
    FeatureEnvironment,
    VectorPolicy,
    run,
)


def _pipeline(charts: bool):
    """Build a tiny feature pipeline whose eval figures are switched by ``charts``.

    Args:
        charts: Value for ``Evaluation.charts``.

    Returns:
        A build target that ``run`` can build and train on CPU.
    """
    return (FeatureEnvironment(num_envs=2, backend="cpu", tracks=("reinvent_base",))
            >> VectorPolicy() >> PPO() >> Evaluation(charts=charts))


def _spec(charts: bool):
    """Build the same tiny spec twice (charts on/off) for identity checks.

    Args:
        charts: Value for ``Evaluation.charts``.

    Returns:
        The built, validated experiment spec.
    """
    return _pipeline(charts).build(seed=7, total_env_steps=96,
                                   eval_every_steps=96)


def _fake_eval(sim, actor, **kwargs):
    """Return deterministic eval metrics without rolling the sim out.

    Args:
        sim: The eval sim (unused).
        actor: The inference policy (unused).
        **kwargs: Eval options (unused).

    Returns:
        A realistic metric dict so the run loop, keeper and record all run.
    """
    return {"completion_rate": 0.5, "clean_completion_rate": 0.4,
            "lap_time_s": 20.0, "mean_progress_m": 10.0,
            "offtrack_rate": 0.1, "mean_speed_mps": 1.0}


def _run(tmp_path, monkeypatch, charts: bool):
    """Run one 96-step CPU cell with eval figures counted, not drawn.

    Args:
        tmp_path: Pytest's run root.
        monkeypatch: Pytest monkeypatch fixture.
        charts: Value for ``Evaluation.charts``.

    Returns:
        ``(record, run_dir, figure_calls)`` for the finished cell.
    """
    import deepracer_genesis.experiment.rsl_backend as rsl

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(rsl, "evaluate_policy", _fake_eval)
    figure_calls = []

    def count_figures(*args, **kwargs):
        """Record one figure attempt without invoking matplotlib.

        Args:
            *args: Positional args of ``_log_eval_figures``.
            **kwargs: Keyword args of ``_log_eval_figures``.
        """
        figure_calls.append((args, kwargs))

    monkeypatch.setattr(rsl, "_log_eval_figures", count_figures)
    record = run(_pipeline(charts), root=str(tmp_path), total_env_steps=96,
                 eval_every_steps=96, seed=3, group="charts",
                 variant="on" if charts else "off")
    run_dir = os.path.dirname(record.train["checkpoint"])
    return record, run_dir, figure_calls


# ------------------------------------------------------------------ the flag
def test_eval_charts_defaults_to_the_current_behaviour():
    spec = (FeatureEnvironment(num_envs=2, backend="cpu")
            >> VectorPolicy()).build()
    assert spec.eval.charts is True


def test_eval_charts_round_trips_through_the_spec_record():
    from deepracer_genesis.deploy.onnx import spec_from_record

    off = _spec(False)
    assert off.eval.charts is False
    dump = off.to_dict()
    assert dump["eval"]["charts"] is False
    back = spec_from_record({"spec": dump, "seed": off.seed, "group": None,
                             "variant": None})
    assert back.eval.charts is False


def test_charts_switch_keeps_the_run_dir_identity():
    """Toggling pictures must not mint a new spec id — resumed cells still match."""
    on, off = _spec(True), _spec(False)
    assert on.id() == off.id()
    assert on.run_dir("runs") == off.run_dir("runs")


# ----------------------------------------------------------------- run paths
@pytest.mark.smoke
def test_charts_false_run_has_a_record_and_no_charts_dir(tmp_path, monkeypatch):
    record, run_dir, figure_calls = _run(tmp_path, monkeypatch, charts=False)
    assert record.eval_history, "the periodic eval did not run"
    assert record.spec["eval"]["charts"] is False
    assert os.path.isfile(os.path.join(run_dir, "eval_record.json"))
    assert os.path.isfile(os.path.join(run_dir, "model.pt"))
    assert record.train["total_env_steps"] == 96
    assert record.metrics["completion_rate"] == 0.5
    assert figure_calls == []
    assert not os.path.exists(os.path.join(run_dir, "charts"))


@pytest.mark.smoke
def test_charts_true_run_still_draws(tmp_path, monkeypatch):
    record, run_dir, figure_calls = _run(tmp_path, monkeypatch, charts=True)
    assert record.spec["eval"]["charts"] is True
    assert figure_calls, "periodic/final eval figures were not attempted"
    charts_dir = os.path.join(run_dir, "charts")
    assert os.path.isdir(charts_dir)
    assert any(name.endswith(".png") for name in os.listdir(charts_dir))
