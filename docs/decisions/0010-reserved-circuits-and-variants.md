# 0010 — Reserved circuits, variant grouping, and holdout guards

- Status: proposed
- Date: 2026-12-21

## Context

The dissertation reserves three printed circuits (`reinvent_base`, `Oval_track`,
and `di_track`) for the physical car comparison: no policy, perception CNN, or
teacher may train or be selected on them. Exact-name checks leaked variants
into training and selection:

- `TrackDataset()` defaulted to all 300 registered tracks, stripping only exact
  `PRINTED_TRACKS` strings; 11 `reinvent_base_*` zoo/noise variants, 4
  `reInvent2019_wide*` copies, and `Oval_track_n7` entered `train`/`test`, and
  over half of test tracks shared a base circuit with `train`.
- `perception/dataset.py` included `reinvent_base_v2` and `Oval_track_v2` in
  `TRAINING_TRACKS`.
- `experiment/cv.py:assert_no_reserved_units` checked `pool` and `folds` by
  exact equality, leaving `holdout_units` and variant names unguarded; study
  notebooks passed `PRINTED_TRACKS` as `holdout_units` during ablation runs.
- `experiment/report.py:spec_axes` checked only legacy DR fields, collapsing
  modern DR arms into `dr_profile="none"` in grouped tables.

## Decision

1. **Pure base-circuit resolver (`datasets/splits.py`).** Add
   `base_circuit(name)` and `is_reserved_circuit(name)`. The function strips
   dataset (`_vN`), noise/clone (`_nN`, `_nNcM`), width (`_wNNN`), zoo style
   (palette/field/barrier), direction (`_cw`/`_ccw`), scenery (`_building`/
   `_f1`), `_wide`, and `_mirrored` suffixes, and applies two geometry-verified
   aliases:
   - `reInvent2019_wide` → `reinvent_base` (Procrustes 0.029, rigid RMS
     0.194 m, 100% of waypoints within 0.30 m aligned / 0.50 m unaligned;
     widened road copy of `reinvent_base`).
   - `2024_reinvent_champ` → `2022_summit_speedway` (Procrustes 0.010, rigid
     RMS 0.034 m; reused centerline).
2. **Leak-free `TrackDataset` (`datasets/splits.py`).** Default `names=None` to
   `ORIGINAL_TRACKS`, raise `ValueError` if any reserved circuit/variant or
   holdout-circuit variant would enter `train`/`test`, and group variants by
   `base_circuit` so copies stay on one side. Single-member circuit groups hash
   by their own name so explicit distinct-circuit callers keep unchanged splits.
3. **Clean perception split (`perception/dataset.py`).** Remove
   `reinvent_base_v2` and `Oval_track_v2` from `DATASET_TRACKS` and
   `TRAINING_TRACKS`, and filter `TRAINING_TRACKS` with `is_reserved_circuit`.
4. **CV holdout guard (`experiment/cv.py`).** Compare string units by
   `base_circuit` in `assert_no_reserved_units` and `KFoldExperiment`, and
   refuse reserved circuits (including `PRINTED_TRACKS` and their variants) in
   `holdout_units` and `refit()` unless `final_evaluation=True` is explicitly
   passed. `pool`, `folds`, and `train_units_of` never accept reserved units.
5. **Catalog-driven `dr_profile` (`experiment/report.py`).** Derive
   `dr_profile` from `experiment.spec.active_knobs` as the sorted `"+"`-joined
   active catalog knob names (or `"none"`).
6. **Protocol choices left untouched (open for review).** `build_folds` and the
   59-track CV pool are not altered. Near-copies (`Virtual_May19_Train_track`,
   `lab_twin_stadium`, `2022_summit_speedway_mini`, `Mexico_track`,
   `reInvent2019_track`) are not silently aliased, and `_open`/`_pro` circuit
   families (11/16 split across the 59-track folds; 6/16 split in `dr_split.json`;
   6 `_open`/`_pro` plus `2022_summit_speedway`/`_mini` split in
   `perception/dataset.py`) are measured rather than silently regrouped.

## Alternatives

- **Runtime geometric clustering inside `TrackDataset` / `cv.py`.** Rejected:
  needs route files on disk, breaks purity on unregistered or synthetic names,
  and couples generic CV guards to track assets.
- **Silently filtering reserved variants from explicit `TrackDataset(names=...)`
  calls.** Rejected: hides caller leakage (such as `demo_zoo()` variants of
  `reinvent_base`) instead of failing fast.
- **Collapsing `_open`/`_pro` or near-copies in `base_circuit` / `build_folds`.**
  Rejected: changes the 59-track CV protocol and explicit-name splits without
  author sign-off.
- **Coarse DR buckets (`observation`/`dynamics`/`task`) in `spec_axes`.**
  Rejected: still averages distinct one-knob DR arms in the same group together.

## Consequences

- Any caller passing reserved circuits or variants for training (including
  `CameraZoo` on `demo_zoo()` variants of `reinvent_base`) now raises
  `ValueError`.
- Study notebooks that wire `PRINTED_TRACKS` into `KFoldExperiment.holdout_units`
  now raise `ValueError` unless they switch to non-reserved validation tracks or
  explicitly pass `final_evaluation=True` for the frozen final evaluation.
- Near-copy exclusions (especially `lab_twin_stadium` and
  `Virtual_May19_Train_track`) and `_open`/`_pro` group-CV remain explicit
  protocol decisions to resolve before final runs.
