"""CPU tests for experiment.cv: folds, leak guards, ledger, refit, Optuna search.

No GPU and no sim: a frozen stub spec plus stubbed builder/run_fn/objective
exercise the plan/run/refit logic of KFoldExperiment and the tune() study of
HPOSearch against synthetic units. Optuna studies run against a temporary
sqlite store under tmp_path -- never a real runs/ tree.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import optuna
import pytest

from deepracer_genesis.experiment import cv

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── synthetic units + stub spec / builder / run_fn / objective ──────────────

HOLDOUT = ("h0", "h1")


def _pool(n=12):
    return tuple(f"t{i}" for i in range(n))


@dataclass(frozen=True)
class _Eval:
    val_units: tuple = ()


@dataclass(frozen=True)
class _Env:
    train_units: tuple = ()


@dataclass(frozen=True)
class _Spec:
    env: _Env
    eval: _Eval
    name: str = ""
    seed: int = 0
    hp: tuple = ()
    group: str = "cv"
    variant: str = "run"

    def id(self):
        payload = repr((self.name, self.env.train_units,
                        self.eval.val_units, self.seed, self.hp))
        return hashlib.sha1(payload.encode()).hexdigest()[:16]

    def run_dir(self, root="runs"):
        # mirrors ExperimentSpec.run_dir: <root>/<group>/<variant>-<seed>-<id>
        return (f"{root}/{self.group or 'default'}/"
                f"{self.variant or 'run'}-{self.seed}-{self.id()}")


@dataclass(frozen=True)
class _Space:
    """A minimal stand-in for randomization.spaces objects (suggest verb)."""

    lo: float
    hi: float

    def suggest(self, trial, name):
        return trial.suggest_float(name, self.lo, self.hi)


def _cond(name):
    return SimpleNamespace(name=name)


def _builder(condition, seed, hp, train_units, val_units, steps, eval_every):
    return _Spec(env=_Env(train_units=tuple(train_units)),
                 eval=_Eval(val_units=tuple(val_units)),
                 name=condition.name, seed=seed, hp=tuple(sorted(hp.items())),
                 group="cv", variant=condition.name)


def _make_run_fn(calls, value_fn=None):
    def run_fn(spec, root):
        calls.append(spec)
        val = value_fn(spec) if value_fn else 0.8
        return {"holdout": {u: {"score": val} for u in spec.eval.val_units}}
    return run_fn


def _objective(record, val_units):
    holdout = (record.get("holdout") if isinstance(record, dict)
               else getattr(record, "holdout", None)) or {}
    vals = [holdout[u]["score"] for u in val_units if u in holdout]
    return float(sum(vals) / len(vals)) if vals else None


def _experiment(tmp_path, **kw):
    calls = []
    defaults: dict[str, Any] = {
        "pool": _pool(), "conditions": (_cond("none"),), "builder": _builder,
        "run_fn": _make_run_fn(calls), "objective": _objective,
        "root": str(tmp_path), "steps": 1000, "holdout_units": HOLDOUT,
        "n_splits": 5, "seeds": (0, 1),
        "train_units_of": lambda spec: spec.env.train_units,
    }
    defaults.update(kw)
    exp = cv.KFoldExperiment(**defaults)
    return exp, calls


def _ledger_rows(tmp_path):
    path = Path(tmp_path) / "cv_ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _fake_finish(row, score=0.7):
    """Mark a planned cell finished on disk (genesis run-dir shape)."""
    d = Path(row["run_dir"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.pt").write_bytes(b"x")
    (d / "eval_record.json").write_text(json.dumps(
        {"holdout": {u: {"score": score} for u in row["val_units"]}}))


# ── build_folds ─────────────────────────────────────────────────────────────


def test_folds_disjoint_covering_deterministic():
    pool = _pool(12)
    folds = cv.build_folds(pool, n_splits=5, seed=0)
    assert len(folds) == 5
    flat = [u for f in folds for u in f]
    assert sorted(flat) == sorted(pool)          # covering
    assert len(set(flat)) == len(flat)           # disjoint, each validated once
    sizes = sorted(len(f) for f in folds)
    assert sizes[-1] - sizes[0] <= 1             # balanced round-robin deal
    assert folds == cv.build_folds(pool, 5, 0)   # deterministic
    assert cv.build_folds(pool, 5, 1) != folds   # seed redraws the split


def test_folds_match_the_sklearn_kfold_partition():
    # sklearn.model_selection.KFold(5, shuffle=True, random_state=0) over
    # t0..t11 yields exactly these sorted validation blocks; the numpy
    # permutation + array_split here is bit-identical without the dependency.
    expected = (("t11", "t4", "t6"), ("t10", "t2", "t8"),
                ("t1", "t7"), ("t3", "t9"), ("t0", "t5"))
    folds = cv.build_folds(_pool(12), 5, 0)
    assert tuple(tuple(sorted(f)) for f in folds) == expected


def test_folds_reject_bad_k_and_pool():
    pool = _pool(6)
    for k in (0, 1, 7):
        with pytest.raises(ValueError):
            cv.build_folds(pool, n_splits=k)
    with pytest.raises(ValueError):
        cv.build_folds((), n_splits=2)
    with pytest.raises(ValueError):
        cv.build_folds(("a", "a", "b"), n_splits=2)


def test_assert_no_reserved_units():
    cv.assert_no_reserved_units(_pool(), HOLDOUT)          # clean pool passes
    with pytest.raises(ValueError, match="reserved"):
        cv.assert_no_reserved_units(("h0", "t0"), HOLDOUT)
    with pytest.raises(ValueError, match="reserved"):
        cv.assert_no_reserved_units(("t0",), HOLDOUT, folds=(("h1",),))
    with pytest.raises(ValueError, match="holdout_units"):
        cv.assert_no_reserved_units(("t0",), HOLDOUT, holdout_units=("h0",))
    # explicit opt-in allows reserved holdout while still guarding pool & folds
    cv.assert_no_reserved_units(
        ("t0",), HOLDOUT, holdout_units=("h0",), allow_reserved_holdout=True
    )
    # string track variants are caught alongside exact names
    with pytest.raises(ValueError, match="reserved"):
        cv.assert_no_reserved_units(
            ("reinvent_base_w090", "Monaco"), ("reinvent_base",)
        )
    with pytest.raises(ValueError, match="reserved"):
        cv.assert_no_reserved_units(("reInvent2019_wide", "Monaco"), ("reinvent_base",))
    with pytest.raises(ValueError, match="holdout_units"):
        cv.assert_no_reserved_units(
            ("Monaco",), ("reinvent_base",), holdout_units=("reinvent_base_dusk",)
        )


def test_holdout_units_refuses_reserved_circuits_unless_final_evaluation(tmp_path):
    with pytest.raises(ValueError, match="final_evaluation"):
        _experiment(tmp_path, holdout_units=("r0",), reserved_units=("r0",))
    with pytest.raises(ValueError, match="final_evaluation"):
        _experiment(tmp_path, holdout_units=("reinvent_base", "Oval_track", "di_track"))
    with pytest.raises(ValueError, match="final_evaluation"):
        _experiment(tmp_path, holdout_units=("reInvent2019_wide_mirrored",))
    with pytest.raises(ValueError, match="final_evaluation"):
        _experiment(tmp_path, holdout_units=("Oval_track_n7",))

    # explicit final_evaluation=True permits reserved holdout_units and refit
    exp, calls = _experiment(
        tmp_path,
        holdout_units=("reinvent_base", "Oval_track", "di_track"),
        reserved_units=("reinvent_base", "Oval_track", "di_track"),
        final_evaluation=True,
    )
    outcomes = exp.refit({"lr": 0.9}, dry_run=False)
    assert len(outcomes) == 2 and all(o["status"] == "done" for o in outcomes)
    assert len(calls) == 2

    # final_evaluation=True NEVER allows reserved circuits in pool or folds
    with pytest.raises(ValueError, match="reserved"):
        _experiment(
            tmp_path,
            pool=_pool() + ("reinvent_base_n0",),
            holdout_units=("reinvent_base",),
            final_evaluation=True,
        )


def test_refit_checks_reserved_holdout_units_and_final_evaluation_flag(tmp_path):
    exp, _ = _experiment(tmp_path)
    # even if holdout_units is later mutated to a reserved circuit, refit refuses
    exp.holdout_units = ("reinvent_base",)
    with pytest.raises(ValueError, match="final_evaluation"):
        exp.refit({"lr": 0.9}, dry_run=True)
    with pytest.raises(ValueError, match="final_evaluation"):
        exp.refit({"lr": 0.9}, dry_run=False)
    # passing final_evaluation=True explicitly unblocks final refit
    rows = exp.refit({"lr": 0.9}, dry_run=True, final_evaluation=True)
    assert len(rows) == 2 and all(r["val_units"] == ("reinvent_base",) for r in rows)

    # explicit final_evaluation=False overrides an experiment-level opt-in
    exp2, _ = _experiment(
        tmp_path,
        holdout_units=("di_track",),
        final_evaluation=True,
    )
    with pytest.raises(ValueError, match="final_evaluation"):
        exp2.refit({"lr": 0.9}, dry_run=True, final_evaluation=False)


def test_leaky_builder_variant_of_reserved_circuit_is_blocked(tmp_path):
    def leaky_variant_builder(condition, seed, hp, train_units, val_units, steps, ev):
        return _Spec(
            env=_Env(train_units=tuple(train_units) + ("reinvent_base_dusk",)),
            eval=_Eval(val_units), name=condition.name, seed=seed,
        )

    exp = cv.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=leaky_variant_builder,
        run_fn=_make_run_fn([]), objective=_objective, root=str(tmp_path),
        steps=100, holdout_units=HOLDOUT, n_splits=3, seeds=(0,),
        train_units_of=lambda spec: spec.env.train_units,
    )
    rows = exp.plan()
    assert all(r["status"] == "blocked" and "reserved" in r["reason"] for r in rows)


def test_no_holdout_in_any_fold_or_train_set(tmp_path):
    exp, _ = _experiment(tmp_path)
    for row in exp.plan():
        assert not (set(row["val_units"]) & set(HOLDOUT))
        assert not (set(row["train_units"]) & set(HOLDOUT))
        assert set(row["train_units"]) == set(exp.pool) - set(row["val_units"])


# ── KFoldExperiment validation ──────────────────────────────────────────────


def test_experiment_folds_autobuilt_and_supplied_validated(tmp_path):
    exp, _ = _experiment(tmp_path)
    assert exp.folds == cv.build_folds(exp.pool, exp.n_splits, exp.fold_seed)
    with pytest.raises(ValueError, match="overlap"):
        _experiment(tmp_path, folds=(("t0", "t1"), ("t1", "t2"), ("t3", "t4")),
                    pool=_pool(5))
    with pytest.raises(ValueError, match="cover"):
        _experiment(tmp_path, folds=(("t0",), ("t1",)), pool=_pool(5))
    with pytest.raises(ValueError, match="reserved"):
        _experiment(tmp_path, folds=(("t0", "h0"), ("t1", "t2")))
    with pytest.raises(ValueError, match="at least 2"):
        _experiment(tmp_path, folds=(tuple(_pool()),))


def test_grid_plan_count(tmp_path):
    exp, _ = _experiment(tmp_path,
                         conditions=(_cond("a"), _cond("b"), _cond("c")))
    rows = exp.plan()
    assert len(rows) == 3 * 5 * 2          # conditions x folds x seeds
    assert all(r["mode"] == "cv" and r["config"] is None for r in rows)
    assert all(r["status"] == "planned" for r in rows)


def test_holdout_and_reserved_pool_guards(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        _experiment(tmp_path, pool=_pool() + ("h0",), reserved_units=HOLDOUT)
    with pytest.raises(ValueError, match="disjoint"):
        _experiment(tmp_path, holdout_units=("t0",))
    with pytest.raises(ValueError, match="disjoint"):
        _experiment(
            tmp_path,
            pool=_pool() + ("Monaco_building",),
            holdout_units=("Monaco",),
        )
    with pytest.raises(ValueError, match="empty"):
        _experiment(tmp_path, holdout_units=())


def test_conditions_and_budget_validated(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        _experiment(tmp_path, conditions=())
    with pytest.raises(ValueError, match="unique"):
        _experiment(tmp_path, conditions=(_cond("a"), _cond("a")))
    with pytest.raises(ValueError, match="name"):
        _experiment(tmp_path, conditions=(SimpleNamespace(),))
    with pytest.raises(ValueError, match="seeds"):
        _experiment(tmp_path, seeds=())
    with pytest.raises(ValueError, match="steps"):
        _experiment(tmp_path, steps=0)
    with pytest.raises(TypeError, match="callable"):
        _experiment(tmp_path, objective="clean_completion")


def test_eval_every_defaults_to_steps_div_6(tmp_path):
    exp, _ = _experiment(tmp_path, steps=1200)
    assert exp.eval_every == 200
    exp2, _ = _experiment(tmp_path, steps=1200, eval_every=50)
    assert exp2.eval_every == 50


# ── leak guard: blocked cells ───────────────────────────────────────────────


def test_leaky_builder_blocks_cells_and_never_trains(tmp_path):
    def leaky_builder(condition, seed, hp, train_units, val_units, steps, ev):
        return _Spec(env=_Env(train_units=tuple(train_units) + ("h0",)),
                     eval=_Eval(val_units), name=condition.name, seed=seed)
    calls = []
    exp = cv.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=leaky_builder,
        run_fn=_make_run_fn(calls), objective=_objective, root=str(tmp_path),
        steps=100, holdout_units=HOLDOUT, n_splits=3, seeds=(0,),
        train_units_of=lambda spec: spec.env.train_units)
    rows = exp.plan()
    assert all(r["status"] == "blocked" and "reserved" in r["reason"]
               for r in rows)
    outcomes = exp.run(dry_run=False)
    assert all(o["status"] == "blocked" for o in outcomes)
    assert calls == []                       # a blocked cell never trains
    assert len(_ledger_rows(tmp_path)) == len(outcomes)  # blocked rows ledgered


def test_out_of_pool_builder_blocks(tmp_path):
    def outsider(condition, seed, hp, train_units, val_units, steps, ev):
        return _Spec(env=_Env(train_units=("zzz",)), eval=_Eval(val_units),
                     name=condition.name, seed=seed)
    exp = cv.KFoldExperiment(
        pool=_pool(), conditions=(_cond("none"),), builder=outsider,
        run_fn=_make_run_fn([]), objective=_objective, root=str(tmp_path),
        steps=100, holdout_units=HOLDOUT, n_splits=3, seeds=(0,),
        train_units_of=lambda spec: spec.env.train_units)
    rows = exp.plan()
    assert all(r["status"] == "blocked" and "outside" in r["reason"]
               for r in rows)


def test_builder_must_return_spec_like(tmp_path):
    exp = cv.KFoldExperiment(
        pool=_pool(4), conditions=(_cond("none"),),
        builder=lambda *a: object(), run_fn=_make_run_fn([]),
        objective=_objective, root=str(tmp_path), steps=100,
        holdout_units=HOLDOUT, n_splits=2, seeds=(0,))
    rows = exp.plan()
    assert all(r["status"] == "blocked" and "TypeError" in r["reason"]
               for r in rows)


# ── run dirs, ledger, resume, dry-run ───────────────────────────────────────


def test_run_dirs_unique_and_match_spec(tmp_path):
    exp, _ = _experiment(tmp_path, conditions=(_cond("none"), _cond("dr")))
    dirs = []
    for row, spec in exp._cells():
        assert spec is not None
        assert row["run_dir"] == spec.run_dir(exp.root)
        assert row["run_dir"].startswith(f"{exp.root}/cv/")
        assert row["run_dir"].endswith(f"-{row['seed']}-{spec.id()}")
        dirs.append(row["run_dir"])
    assert len(set(dirs)) == len(dirs)       # unique run dirs across the grid


def test_dry_run_writes_nothing(tmp_path):
    exp, calls = _experiment(tmp_path)
    rows = exp.run(dry_run=True)
    assert calls == []
    assert all(r["status"] == "planned" for r in rows)
    assert not (tmp_path / "cv_ledger.jsonl").exists()
    assert not (tmp_path / "study.db").exists()
    assert list(tmp_path.iterdir()) == []


def test_run_never_tunes_and_ledgers_every_row(tmp_path):
    exp, calls = _experiment(tmp_path, base_hp={"lr": 0.3})
    outcomes = exp.run(dry_run=False)
    assert all(o["mode"] == "cv" and o["status"] == "done" for o in outcomes)
    assert not (tmp_path / "study.db").exists()   # no tuning state anywhere
    assert calls and all(dict(s.hp)["lr"] == 0.3 for s in calls)
    assert all(o["objective"] == pytest.approx(0.8) for o in outcomes)
    rows = _ledger_rows(tmp_path)
    assert len(rows) == len(outcomes)             # one ledger row per cell
    assert [(r["seed"], r["fold"]) for r in rows] == \
           [(o["seed"], o["fold"]) for o in outcomes]
    assert {"mode", "condition", "hp", "fold", "seed", "train_units",
            "val_units", "steps", "status", "spec_id", "run_dir",
            "objective"} <= set(rows[0])


def test_resume_skips_finished_dirs(tmp_path):
    exp, calls = _experiment(tmp_path, n_splits=3, seeds=(0,))
    rows = exp.plan()
    assert len(rows) == 3
    for row in rows[:2]:
        _fake_finish(row, score=0.7)
    outcomes = exp.run(dry_run=False)
    statuses = [o["status"] for o in outcomes]
    assert statuses.count("skipped") == 2
    assert statuses.count("done") == 1
    assert len(calls) == 1                 # run_fn only for the unfinished cell
    skipped = [o for o in outcomes if o["status"] == "skipped"]
    assert all(o["objective"] == pytest.approx(0.7) for o in skipped)
    assert [r["status"] for r in _ledger_rows(tmp_path)] == statuses


def test_failed_cell_is_ledgered_and_loop_continues(tmp_path):
    def flaky(spec, root):
        if spec.seed == 0:
            raise RuntimeError("sim exploded")
        return {"holdout": {u: {"score": 0.5} for u in spec.eval.val_units}}

    exp, _ = _experiment(tmp_path, n_splits=3, seeds=(0, 1))
    exp.run_fn = flaky
    outcomes = exp.run(dry_run=False)
    assert [o["status"] for o in outcomes] == ["RuntimeError", "done"] * 3
    assert "sim exploded" in outcomes[0]["reason"]
    assert len(_ledger_rows(tmp_path)) == 6


# ── refit ───────────────────────────────────────────────────────────────────


def test_refit_dry_run_touches_only_holdout(tmp_path):
    exp, calls = _experiment(tmp_path)
    rows = exp.refit({"lr": 0.9}, dry_run=True)
    assert len(rows) == 1 * 2                     # conditions x seeds
    assert all(r["mode"] == "refit" and r["fold"] is None for r in rows)
    assert all(tuple(r["val_units"]) == HOLDOUT for r in rows)
    assert all(tuple(r["train_units"]) == exp.pool for r in rows)
    assert calls == []
    assert not (tmp_path / "cv_ledger.jsonl").exists()   # dry-run writes nothing


def test_refit_trains_full_pool_evaluates_only_holdout(tmp_path):
    exp, calls = _experiment(tmp_path)
    outcomes = exp.refit({"lr": 0.9}, dry_run=False)
    assert all(o["mode"] == "refit" and o["status"] == "done" for o in outcomes)
    assert len(calls) == 2
    for spec in calls:
        assert set(spec.env.train_units) == set(exp.pool)
        assert set(spec.eval.val_units) == set(HOLDOUT)
    refit_rows = [r for r in _ledger_rows(tmp_path) if r["mode"] == "refit"]
    assert len(refit_rows) == 2
    assert {r["seed"] for r in refit_rows} == {0, 1}


# ── HPOSearch validation ────────────────────────────────────────────────────


def test_search_requires_kfold_experiment():
    with pytest.raises(TypeError, match="KFoldExperiment"):
        cv.HPOSearch(object(), hyperspace={"lr": (0.1, 0.9)})


def test_search_requires_single_condition(tmp_path):
    exp, _ = _experiment(tmp_path, conditions=(_cond("a"), _cond("b")))
    with pytest.raises(ValueError, match="single condition"):
        cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)})


def test_search_budget_validation(tmp_path):
    exp, _ = _experiment(tmp_path)
    with pytest.raises(ValueError, match="n_trials"):
        cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=0)
    with pytest.raises(ValueError, match="trial_seeds"):
        cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, trial_seeds=())


def test_budget_keys_rejected_in_hyperspace(tmp_path):
    exp, _ = _experiment(tmp_path)
    for key in ("steps", "eval_every"):
        with pytest.raises(ValueError, match="budget"):
            cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9), key: (10, 100)})


def test_hyperspace_entry_validation(tmp_path):
    exp, _ = _experiment(tmp_path)
    with pytest.raises(ValueError, match="range spec"):
        cv.HPOSearch(exp, hyperspace={"lr": {"type": "float", "low": 0.1}})
    with pytest.raises(ValueError, match="range spec"):
        cv.HPOSearch(exp, hyperspace={"lr": {"type": "str", "low": 0, "high": 1}})
    with pytest.raises(ValueError, match="non-empty"):
        cv.HPOSearch(exp, hyperspace={"minibatches": ()})
    with pytest.raises(ValueError, match="unrecognized"):
        cv.HPOSearch(exp, hyperspace={"lr": 0.3})
    # space objects with a suggest() verb are accepted as-is
    search = cv.HPOSearch(exp, hyperspace={"lr": _Space(1e-4, 1e-2)})
    assert isinstance(search.hyperspace["lr"], _Space)


def test_suggest_value_typed_ranges_and_categoricals():
    study = optuna.create_study()
    trial = study.ask()
    f = cv.suggest_value(trial, "lr",
                         {"type": "float", "low": 1e-4, "high": 1e-2, "log": True})
    assert 1e-4 <= f <= 1e-2
    i = cv.suggest_value(trial, "epochs", {"type": "int", "low": 3, "high": 8})
    assert isinstance(i, int) and 3 <= i <= 8
    c = cv.suggest_value(trial, "minibatches", (1, 2, 4, 8))
    assert c in (1, 2, 4, 8)
    s = cv.suggest_value(trial, "space_lr", _Space(0.01, 0.02))
    assert 0.01 <= s <= 0.02
    with pytest.raises(ValueError, match="unrecognized"):
        cv.suggest_value(trial, "bad", 0.5)


def test_search_plan_is_one_optuna_row(tmp_path):
    exp, calls = _experiment(tmp_path)
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=7)
    rows = search.plan()
    assert rows == [{"mode": "optuna", "condition": "none",
                     "n_trials": 7, "status": "planned"}]
    assert calls == []                          # nothing trained
    assert not (tmp_path / "study.db").exists()  # planning never creates a study
    assert len(exp.plan()) == 1 * 5 * 2          # the grid plans independently


# ── Optuna study (HPOSearch.tune) ───────────────────────────────────────────


def test_tune_runs_n_trials_and_enqueues_base(tmp_path):
    exp, calls = _experiment(tmp_path, base_hp={"lr": 0.1, "clip": 0.2})
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=6)
    study = search.tune()
    assert len(study.trials) == 6
    assert study.study_name == "none"          # defaults to the condition name
    assert study.trials[0].params == {"lr": 0.1}  # base_hp restricted to keys
    assert (tmp_path / "study.db").exists()    # default sqlite under root
    assert calls and all(s.seed == 0 for s in calls)   # one trial seed per fold
    for spec in calls:
        assert set(spec.eval.val_units) <= set(exp.pool)
        assert not (set(spec.eval.val_units) & set(HOLDOUT))
        # leak guard: search trains on pool-minus-fold, never the whole pool
        assert set(spec.env.train_units) == \
               set(exp.pool) - set(spec.eval.val_units)


def test_tune_baseline_outside_choices_is_not_enqueued(tmp_path):
    # Optuna aborts a study whose enqueued value is outside the choices;
    # the engine must drop such keys instead of crashing the search.
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.5})
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=3)
    study = search.tune()
    assert len(study.trials) == 3
    assert all(t.params["lr"] in (0.1, 0.9) for t in study.trials)


def test_tune_best_params_selects_best_mean(tmp_path):
    calls = []
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1})
    exp.run_fn = _make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"])
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=12)
    study = search.tune()
    assert study.best_params["lr"] == 0.9
    assert study.best_value == pytest.approx(0.9)


def test_tune_prunes_low_performers(tmp_path):
    calls = []
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1})
    exp.run_fn = _make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"])
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=16)
    study = search.tune()
    states = [t.state for t in study.trials]
    assert optuna.trial.TrialState.PRUNED in states
    assert optuna.trial.TrialState.COMPLETE in states
    assert len(calls) < 16 * 5                 # pruning cuts training


def test_tune_runtime_error_fails_trial_and_search_continues(tmp_path):
    def broken(spec, root):
        raise RuntimeError("no usable checkpoint")
    exp, _ = _experiment(tmp_path)
    exp.run_fn = broken
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=2)
    study = search.tune()
    assert len(study.trials) == 2
    assert all(t.state == optuna.trial.TrialState.FAIL for t in study.trials)


def test_tune_resumes_existing_study(tmp_path):
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1})
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=2)
    s1 = search.tune()
    assert len(s1.trials) == 2
    s2 = search.tune()   # load_if_exists: same study, more trials, no re-enqueue
    assert s2.study_name == s1.study_name
    assert len(s2.trials) == 4
    assert s2.trials[0].params == {"lr": 0.1}


def test_study_name_and_storage_overrides(tmp_path):
    exp, _ = _experiment(tmp_path)
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=1,
                          study_name="custom_study",
                          storage=f"sqlite:///{tmp_path / 'custom.db'}")
    study = search.tune()
    assert study.study_name == "custom_study"
    assert (tmp_path / "custom.db").exists()
    assert not (tmp_path / "study.db").exists()  # the default store stays unused


def test_tune_then_refit_uses_full_seeds_and_holdout(tmp_path):
    calls = []
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1})
    exp.run_fn = _make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"])
    search = cv.HPOSearch(exp, hyperspace={"lr": (0.1, 0.9)}, n_trials=8)
    study = search.tune()
    outcomes = exp.refit({**exp.base_hp, **study.best_params}, dry_run=False)
    assert all(o["mode"] == "refit" for o in outcomes)
    assert len(outcomes) == 2                  # 1 condition x the FULL seed set
    assert {o["seed"] for o in outcomes} == {0, 1}
    assert all(dict(o["hp"])["lr"] == 0.9 for o in outcomes)
    for spec in calls[:-2]:                    # search: trial_seeds only
        assert spec.seed == 0
        assert set(spec.env.train_units) == \
               set(exp.pool) - set(spec.eval.val_units)
        assert not (set(spec.eval.val_units) & set(HOLDOUT))
    for spec in calls[-2:]:                    # refit: full pool, holdout eval
        assert set(spec.env.train_units) == set(exp.pool)
        assert set(spec.eval.val_units) == set(HOLDOUT)
    refit_rows = [r for r in _ledger_rows(tmp_path) if r["mode"] == "refit"]
    assert len(refit_rows) == 2


def test_tune_float_range_end_to_end(tmp_path):
    exp, _ = _experiment(tmp_path, base_hp={})
    search = cv.HPOSearch(exp, n_trials=3,
                          hyperspace={"lr": {"type": "float", "low": 1e-4,
                                             "high": 1e-2, "log": True}})
    study = search.tune()
    assert len(study.trials) == 3
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            assert 1e-4 <= t.params["lr"] <= 1e-2


def test_tune_space_object_end_to_end(tmp_path):
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.005})
    search = cv.HPOSearch(exp, n_trials=3, hyperspace={"lr": _Space(1e-3, 1e-2)})
    study = search.tune()
    assert study.trials[0].params == {"lr": 0.005}   # baseline admitted by lo/hi
    for t in study.trials[1:]:
        if t.state == optuna.trial.TrialState.COMPLETE:
            assert 1e-3 <= t.params["lr"] <= 1e-2


# ── run_ablation ────────────────────────────────────────────────────────────


def test_run_ablation_passes_single_condition_and_dry_runs(tmp_path):
    seen = []

    def build(condition, **kwargs):
        seen.append(condition)
        exp, _ = _experiment(tmp_path, conditions=(condition,),
                             n_splits=3, seeds=(0,), **kwargs)
        return exp

    conditions = [_cond("none"), _cond("physics"), _cond("actuators")]
    rows = cv.run_ablation(conditions, build, dry_run=True)
    assert seen == conditions          # each single condition, in order, once
    assert [r["name"] for r in rows] == ["none", "physics", "actuators"]
    assert all(r["status"] == "planned" for r in rows)
    assert all(r["n_cells"] == 3 for r in rows)      # 1 cond x 3 folds x 1 seed
    assert not (tmp_path / "cv_ledger.jsonl").exists()


def test_run_ablation_searches_and_refits(tmp_path):
    calls = []

    def build(condition, **kwargs):
        exp, _ = _experiment(tmp_path, conditions=(condition,),
                             base_hp={"lr": 0.1}, n_splits=3, seeds=(0, 1))
        exp.run_fn = _make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"])
        return exp

    rows = cv.run_ablation([_cond("none")], build, {"lr": (0.1, 0.9)},
                           n_trials=4, dry_run=False, refit=True)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "done"
    assert row["best_params"] == {"lr": 0.9}
    assert row["best_value"] == pytest.approx(0.9)
    assert row["n_trials_total"] == 4
    assert row["n_cells"] == 6 + 2   # frozen CV grid (3 folds x 2 seeds) + refit
    ledger = _ledger_rows(tmp_path)
    assert [r for r in ledger if r["mode"] == "refit"]
    for spec in calls[-2:]:                  # refit cells: holdout-only eval
        assert set(spec.eval.val_units) == set(HOLDOUT)
    assert (tmp_path / "study.db").exists()


def test_run_ablation_run_grid_false_skips_frozen_grid(tmp_path):
    calls = []

    def build(condition, **kwargs):
        exp, _ = _experiment(tmp_path, conditions=(condition,),
                             base_hp={"lr": 0.1}, n_splits=3, seeds=(0, 1))
        exp.run_fn = _make_run_fn(calls, value_fn=lambda s: dict(s.hp)["lr"])
        return exp

    rows = cv.run_ablation([_cond("none")], build, {"lr": (0.1, 0.9)},
                           n_trials=4, trial_seeds=(0,), dry_run=False,
                           refit=True, run_grid=False)
    row = rows[0]
    assert row["status"] == "done"
    assert row["best_params"] == {"lr": 0.9}
    assert row["n_trials_total"] == 4
    # the frozen grid never ran: only the winner refit is outcomed/ledgered
    assert row["n_cells"] == 2               # 1 cond x 2 refit seeds, no grid
    ledger = _ledger_rows(tmp_path)
    assert ledger and all(r["mode"] == "refit" for r in ledger)
    # the grid's seed-1 baseline cells were never trained (trial 0 draws only
    # trial_seeds=(0,)); a default run_grid=True launch trains them
    trained = {(dict(s.hp)["lr"], s.seed) for s in calls}
    assert (0.1, 1) not in trained
    for spec in calls[-2:]:                  # refit cells: holdout-only eval
        assert set(spec.eval.val_units) == set(HOLDOUT)


# ── reward axes are searchable; the objective never is ─────────────────────


def test_reward_scale_axes_are_searchable(tmp_path):
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1})
    search = cv.HPOSearch(exp, n_trials=2,
                          hyperspace={"reward_scale.progress": (1.0, 20.0)})
    assert set(search.hyperspace) == {"reward_scale.progress"}


def test_objective_and_metric_keys_are_refused(tmp_path):
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1},
                         objective_version=cv.OBJECTIVE_VERSION)
    for name in ("clean_completion_rate", cv.OBJECTIVE_VERSION,
                 "completion_rate", "eval.clean_completion_rate",
                 "metric.score"):
        with pytest.raises(ValueError, match="objective is scored"):
            cv.HPOSearch(exp, hyperspace={name: (0.0, 1.0)})


def test_unknown_axes_are_refused(tmp_path):
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1})
    # a name the trainer never consumes (a typo would silently do nothing)
    with pytest.raises(ValueError, match="not axes"):
        cv.HPOSearch(exp, hyperspace={"weight_decay": (0.0, 1.0)})
    # a reward-scale axis that is not a term of the built-in reward
    with pytest.raises(ValueError, match="not axes"):
        cv.HPOSearch(exp, hyperspace={"reward_scale.nonsense": (0.0, 1.0)})


def test_budget_keys_stay_refused(tmp_path):
    exp, _ = _experiment(tmp_path, base_hp={"lr": 0.1})
    with pytest.raises(ValueError, match="budget keys"):
        cv.HPOSearch(exp, hyperspace={"steps": (1, 2)})


def test_split_hp_lifts_reward_scales_out_of_the_trainer_kwargs():
    stage, mlp, scales = cv.split_hp({
        "lr": 0.1, "mlp_width": 64, "mlp_depth": 2, "mlp_activation": "relu",
        "reward_scale.progress": 5.0, "reward_scale.action_rate": 0.1,
    })
    assert stage == {"lr": 0.1}
    assert mlp == {"hidden": (64, 64), "activation": "relu"}
    assert scales == {"progress": 5.0, "action_rate": 0.1}


def test_fold_objective_is_the_clean_completion_mean():
    record = {"holdout": {"a": {"clean_completion_rate": 0.5},
                          "b": {"clean_completion_rate": 0.9}}}
    assert cv.fold_objective(record, ("a", "b")) == pytest.approx(0.7)
    with pytest.raises(ValueError, match="holdout metrics"):
        cv.fold_objective({"holdout": {}}, ("a",))
    with pytest.raises(ValueError, match="no finite"):
        cv.fold_objective({"holdout": {"a": {"completion_rate": 1.0}}}, ("a",))
    with pytest.raises(ValueError, match="at least one"):
        cv.fold_objective(record, ())


def test_objective_version_must_be_a_versioned_name(tmp_path):
    with pytest.raises(ValueError, match="objective_version"):
        _experiment(tmp_path, objective_version="  ")
