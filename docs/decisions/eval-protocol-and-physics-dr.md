# Evaluation protocol and physics domain randomisation

Date: 2026-12-09
Status: proposed (campaign held pending the decisions in "What must be fixed")
Scope: `deepracer-genesis` (library) and `deepracer-studies` (`dr_ablation_l1`)

This note records what was measured and decided while preparing the DR ablation
campaign: how evaluation currently behaves, what it contradicts in the proposal,
and which of three routes makes physics domain randomisation usable at
evaluation. Numbers are measured on an RTX 4060 Ti 16 GB unless stated.

---

## 1. What the campaign is

- 19 conditions: `none` plus 18 one-knob arms, built **in the notebook** from the
  catalogue (`Knob.target`, `Knob.wide`, `Knob.requires`, `arm_for`,
  `arm_reason`). The library holds knob metadata and the spec; the grid is an
  experiment decision and lives in `feature.ipynb`.
- Every condition gets its own Optuna study: HPO trials x 5 folds x 5 seeds, at
  15M steps, no refit (the study's best trial is the model).
- HPO objective: `clean_completion_rate.v1`, computed by `fold_objective`
  (library). It is recorded in every spec and is **structurally forbidden** from
  entering the search space; reward shaping weights are searchable
  (`reward_scale.*`).
- At 20 trials this is 19 x 20 x 5 x 5 = **9,500 training runs**.

## 2. Where the wall clock goes

Measured on a real 2M-step run, eval every 500k:

| component | seconds per 500k cycle |
|---|---|
| training | 3.3 |
| evaluation (rollouts + metrics) | 13.9 |
| matplotlib figures | 9.1 |

So 88% of a run is not training, and a third is drawing figures nobody reads
until later. Consequences:

- figures belong **outside** the training loop (records only during training);
- one evaluation is ~1.4M env-steps (12 tracks x ~64 episodes x ~1,800 steps),
  i.e. ~2.8x a 500k training window, at ~0.65x the step rate because tracks are
  looped sequentially rather than batched;
- intermediate evaluations should be cheaper (e.g. 4 tracks x 32 episodes) and
  the full 12 x 64 protocol reserved for the final measurement.

Concurrency: 2.2x only when **staggered** (2 offset workers beat 4 aligned).
Higher `num_envs` is a loss in the real shape because eval cost scales with it.

## 3. How evaluation currently behaves (audited, file:line)

Two separate paths:

**(A) In-loop periodic/final eval** - `rsl_backend.py:397-419`, called at
`:739`/`:761` on the training sim itself.

- tracks: training variant set, fixed per env (`track.py:367`);
- physics DR: drawn once at build (`base_env.py:542-554`);
- per-episode DR (width, obs noise, asym, direction): resampled every reset
  (`base_env.py:907-934`);
- spawn: fresh random waypoint every episode (`track.py:536-564`).

**(B) Out-of-loop holdout** (produces the CV/HPO number) -
`rsl_backend.py:546-586` -> `evaluator.py:514-569`, one fresh sim per track.
`build_single_track_sim` calls `strip_dr(spec, keep=spec.eval.keep_dr)`
(`evaluator.py:514`): every DR slice is reset to nominal (`obs_dr`, where
physics lives, `action_dr`, `obs_noise`, `random_direction`), then the catalogue
knobs named in `EvalConfig.keep_dr` are written back at their spec values. With
the empty default the holdout is all-nominal; a study whose condition IS a
randomised knob names it (``keep_dr=("direction",)``) and the holdout keeps that
knob active. `random_start` is spawn policy, not DR, so spawns are still drawn
fresh per episode.

`fold_objective` (`cv.py:458-490`) reads
`record["holdout"][unit]["clean_completion_rate"]` - so **the objective is
measured under the spec's eval condition**: all-nominal by default, the study's
own condition when `eval.keep_dr` names its knobs, on held-out tracks, with
random starts.

### Defects found

1. **Cells are unpaired.** `crn` defaults to `False` (`spec.py:802`) and no
   ablation builder sets it. The library's own docs measure the cost of not
   pairing: a 0.33x variance ratio when paired. `proposal.typ:108` claims a
   shared bank; the code does not deliver one.
2. **No "set wide" evaluation — fixed 2026-12-10.** `strip_dr` used to have no
   bypass, so a knob was never active at evaluation and a treatment that only
   helps under randomisation was scored where the treatment was absent (already
   known: `fulldr_hpo.py:226` excludes `throttle_scale` for this reason).
   `EvalConfig.keep_dr` now keeps the named catalogue knobs active in the
   holdout; it is hashed into the spec id and stamped into `eval_record.json`
   as `eval_conditions.holdout`, so the condition a run evaluated under is
   auditable.
3. **The denominator is not fixed.** `evaluate_policy` autoresets
   (`evaluator.py:166`), so completed episodes >= num envs and grow with the
   halt rate. `eval_episodes` is accepted (`spec.py:737`) and **never read**.
4. **CRN replays one scenario per env.** With `crn=True` the bank is rewound to
   ordinal 0 and every env reads the same indices - 64 envs replay one episode.
   A per-env offset is required.
5. **Static physics draws are not in the bank** (`crn.py:299-301`), so physics is
   paired only if the build-time RNG is seeded identically before each build.
6. **`run_distill` hardcodes `crn_bank = None`** (`rsl_backend.py:946-947`), so
   the distillation arms cannot use CRN at all.

### Outside reference points

- AWS DeepRacer service: fixed track, fixed direction, fixed start, `seed=0`,
  10 trials; randomisation only for object avoidance or explicit simapp flags.
- Balaji et al. 2020 (arXiv 1911.01562): "naive" evaluation = fixed start, no
  randomisation (i.e. our holdout); the perturbed protocol is the reported one.
- Isaac Lab / Genesis: fresh env from the same config, explicitly seeded, one
  episode per env.

## 4. Physics DR: three routes tested

Physics (friction, mass, COM, gains, armature) is applied once per run from
`__init__`, because `randomization/physics.py` documents that per-reset setters
"sporadically fault even on genesis 1.2.3".

| route | result | cost | verdict |
|---|---|---|---|
| **3. per-reset setters** | **works**: 0 faults in 1,000 reset events on genesis **1.3.2** | 4.12 ms per call (64 envs); armature excluded at 191 ms | **chosen** |
| 2. multi-body fleet (M cars, env bound per body) | works, identities verified distinct | 2.7-4.8x step cost, ~10 files, **feature-only** (camera attaches to one body) | dropped |
| 1. build per draw | works, reproducible digests | 9.16 s per (draw, track); M=8 x 12 tracks = ~15 min | kept as end-of-campaign cross-check |

Route 3 probe details: read-back confirmed friction/mass/COM/gains/armature all
differ from nominal and survive the following step (0 clobber events); the fault
was an allocator bug fixed by the 1.2.3 -> 1.3.2 upgrade. Minimal change:

```python
# envs/base_env.py, reset_idx, after car.reset_pose(qpos, env_ids)
if self.cfg["rand"]["randomize"]:
    randomize_physics(self, env_ids)
```

`randomize_armature` stays at build time (full mass-matrix recompute).

### Where physics DR belongs

- **Evaluation: per episode.** That is what makes "unseen car" a real test, and
  at 64 envs / few resets the cost is noise.
- **Training: keep per-run.** With 4,096 envs and a 429-step episode, ~9.5 envs
  reset every step, so a fixed ~4 ms call would land on nearly every step and
  slow training ~1.7x. Per-run already gives 4,096 distinct cars per run.
- Exposure through a config flag (`physics_per_episode`), **recorded in the
  spec**, so a run states which mode produced it.

## 5. What must be fixed before launching 9,500 runs

1. `crn=True`, bank keyed on an **eval seed**, **per-env offset** so envs get
   distinct entries; physics draws included in the bank.
2. Fixed episode count per env (`eval_episodes` wired up, not dead).
3. **Wide-condition evaluation** (`eval.keep_dr`): the same knob stays active
   for every arm, so the matrix claim is scored under the study's condition,
   not only at nominal.
4. `run_distill` passing a bank instead of `crn_bank = None`.
5. Physics per episode at evaluation via the flag above; armature documented as
   fixed per run.

## 6. Protocol this implies

| stage | tracks | DR | purpose |
|---|---|---|---|
| search | fold's train tracks | training DR | train |
| selection | fold's validation tracks | fixed bank | pick the trial |
| report | printed / never-seen tracks | symmetric DR, shared bank | the number in the thesis |

Selection and reporting must stay separate: evaluating the reported result on
the same fold that chose the trial makes it optimistic by construction.

## 7. Perception data collection (decided 2026-12-10)

The perception CNN predicts **features**, so its targets are the simulator's
ground truth, not the policy's actions. Policy noise during collection therefore
cannot corrupt a label; it only decides which states are visited. Collection
uses noise on the **policy input** (the feature vector the MLP consumes) and/or
on its output, so the car departs the ideal line and the CNN sees near-edge and
recovery frames with exact labels. The noise setting is not recorded as a
correctness field, though a note in the corpus metadata helps reproducibility.

This is distinct from the distillation arms, where the label *is* the teacher's
action and the rule is: noise what you execute, label with the clean action.

Whether policy-level noise helps the final controller is an HPO-with-DR
question, tested at the policy level, not in the perception dataset.

## 8. Open design questions

- Should physics resample per episode during training once the cost is measured
  in a real 2M-step run at 4,096 envs? (Probe measured the call, not the loop.)
- Which knobs belong in the evaluation DR set: the full catalogue, the compact
  set, or per-architecture? The choice defines what "generalises" means.
- Batch evaluation across tracks (one scene, envs split by variant) rather than
  one sim per track. The multi-track scene already exists for training
  (`variant_idx`), so this is reuse, not new capability.
