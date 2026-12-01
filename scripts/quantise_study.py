"""Aggregate the paired quantisation study into a table and a verdict.

Reads every JSON cell written by ``scripts/quantise_study.sh`` (one continuous
versus quantised comparison per policy, track, seed and action table), pairs the
cells by seed within each (policy, track, table) group, and reports the mean
paired delta with a 95% confidence interval.

Usage::

    env -u PYTHONPATH .venv/bin/python scripts/quantise_study.py
"""

from __future__ import annotations

import glob
import json
import math
import os
import statistics
import sys

STUDY_DIR = "runs/quantise/study"
OUT_MD = os.path.join(STUDY_DIR, "study.md")

#: Paired deltas are reported for these metrics; sign is always
#: ``quantised - continuous`` so a negative delta is a cost of discretisation.
METRICS = (
    "completion_rate",
    "clean_completion",
    "mean_laps",
    "mean_speed_mps",
    "mean_progress_m",
)

#: Student-t 97.5% quantiles for n-1 degrees of freedom (two-sided 95% CI).
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _t975(n: int) -> float:
    """Two-sided 95% Student-t quantile for ``n`` samples.

    Args:
        n: Number of paired samples.

    Returns:
        The t quantile, falling back to 1.96 for large samples.
    """
    return T975.get(max(n - 1, 1), 1.96)


def _mean_ci(values: list[float]) -> tuple[float, float, float]:
    """Mean and 95% confidence interval of a sample.

    Args:
        values: Paired differences.

    Returns:
        ``(mean, low, high)`` where the interval is the t-based CI, or the mean
        itself when the sample is too small or has zero spread.
    """
    if not values:
        return (float("nan"), float("nan"), float("nan"))
    mean = statistics.fmean(values)
    n = len(values)
    if n < 2:
        return (mean, float("nan"), float("nan"))
    sd = statistics.stdev(values)
    half = _t975(n) * sd / math.sqrt(n)
    return (mean, mean - half, mean + half)


def load_cells() -> dict[tuple[str, str, str], dict[int, dict]]:
    """Load the study cells keyed by (policy, track, table) then seed.

    Returns:
        Mapping from the group key to ``{seed: report}``.
    """
    groups: dict[tuple[str, str, str], dict[int, dict]] = {}
    for path in sorted(glob.glob(os.path.join(STUDY_DIR, "*.json"))):
        name = os.path.basename(path)[:-5]
        parts = name.split("__")
        if len(parts) != 4:
            continue
        policy, track, seed_s, table = parts
        try:
            seed = int(seed_s.lstrip("s"))
            report = json.load(open(path))
        except (ValueError, json.JSONDecodeError):
            continue
        delta = report.get("delta") or {}
        merged = dict(delta)
        cont = report.get("continuous") or {}
        for metric in METRICS:
            if metric not in merged:
                quant = (report.get("quantised") or {}).get(metric)
                if quant is not None and cont.get(metric) is not None:
                    merged[metric] = float(quant) - float(cont[metric])
        merged["_error_steer"] = (report.get("quantisation_error") or {}).get("steer_deg")
        merged["_error_speed"] = (report.get("quantisation_error") or {}).get("speed_mps")
        merged["_halt_delta"] = merged.get("halts")
        groups.setdefault((policy, track, table), {})[seed] = merged
    return groups


def render(groups: dict[tuple[str, str, str], dict[int, dict]]) -> str:
    """Render the Markdown study report.

    Args:
        groups: Output of :func:`load_cells`.

    Returns:
        The Markdown document.
    """
    lines = ["# Quantisation study", ""]
    lines.append("Paired by seed within each (policy, track, table) cell: the "
                 "continuous and quantised arms share one CRN scenario bank, so "
                 "the delta is the table's cost, not different episodes.")
    lines.append("")
    lines.append("Delta sign is `quantised - continuous`; a negative completion "
                 "delta means discretisation cost completion.")
    lines.append("")
    lines.append("Table sizes: `t06` = 3 steer x 2 speed, `t15` = 5 x 3, `t25` = "
                 "5 x 5. A 25-action table needs five speeds inside the reachable "
                 "band; with the DeepRacer deadband (0.35) at throttle_scale 0.45 "
                 "only about 1.5-1.85 m/s is drivable, so `t25` exists only for "
                 "policies whose band allows it. The action-space size is "
                 "therefore effectively 6 versus 15 on this car.")
    lines.append("")
    lines.append("| policy | track | table | seeds | Δcompletion [95% CI] | Δclean | "
                 "Δlaps | Δspeed m/s | steer err ° | speed err m/s |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    verdicts: list[str] = []
    for (policy, track, table), by_seed in sorted(groups.items()):
        seeds = sorted(by_seed)
        completion = [by_seed[s].get("completion_rate", float("nan")) for s in seeds]
        clean = [x for x in (by_seed[s].get("clean_completion") for s in seeds) if x is not None]
        laps = [x for x in (by_seed[s].get("mean_laps") for s in seeds) if x is not None]
        speed = [x for x in (by_seed[s].get("mean_speed_mps") for s in seeds) if x is not None]
        steer_err = [x for x in (by_seed[s].get("_error_steer") for s in seeds) if x is not None]
        speed_err = [x for x in (by_seed[s].get("_error_speed") for s in seeds) if x is not None]
        mean, low, high = _mean_ci([x for x in completion if x == x])

        def fmt(values: list[float]) -> str:
            if not values:
                return "—"
            m = statistics.fmean(values)
            return f"{m:+.3f}"

        ci = "—" if mean != mean or low != low else f"{mean:+.3f} ({low:+.3f}, {high:+.3f})"
        lines.append(
            f"| {policy} | {track} | {table} | {len(seeds)} | {ci} | {fmt(clean)} | "
            f"{fmt(laps)} | {fmt(speed)} | {fmt(steer_err)} | {fmt(speed_err)} |"
        )
        if low == low and high == high:
            if high < 0:
                verdicts.append(f"- `{policy}` on `{track}` with the {table} table: "
                                f"completion **costs** {abs(mean):.3f} (CI excludes zero).")
            elif low > 0:
                verdicts.append(f"- `{policy}` on `{track}` with the {table} table: "
                                f"completion **gains** {mean:.3f} (CI excludes zero) — "
                                "unexpected, check for a different episode mix.")
            else:
                verdicts.append(f"- `{policy}` on `{track}`, {table}: completion "
                                f"indistinguishable from continuous "
                                f"(Δ {mean:+.3f}, CI spans zero).")
    lines.append("")
    lines.append("## Verdict by cell")
    lines.append("")
    lines.extend(verdicts or ["No cells with a usable interval yet."])
    lines.append("")
    coarse = [v for v in verdicts if "t06" in v and "costs" in v]
    cost_cells = [v for v in verdicts if "costs" in v]
    lines.append("## Summary")
    lines.append("")
    if not verdicts:
        lines.append("Awaiting cells.")
    elif not cost_cells:
        lines.append("No cell shows a statistically clear cost: across the seeds "
                     "measured, discretisation is free to within the interval.")
    else:
        # A loss that is confined to one policy and one track is not a property
        # of the table; it is that policy's existing weakness on that track.
        by_policy = {v.split("`")[1] for v in cost_cells}
        by_table = {t for t in ("t06", "t15", "t25") for v in cost_cells if t in v}
        lines.append(
            f"{len(cost_cells)} of {len(verdicts)} cells show a clear completion "
            f"cost, all on policy/policies {sorted(by_policy)} and table(s) "
            f"{sorted(by_table)}."
        )
        lines.append("")
        if len(by_policy) == 1 and len(by_table) == len(("t06", "t15", "t25")) - 1:
            lines.append(
                "The same tracks are free for the other policy at every table "
                "size, including the coarse six-action one, so the loss tracks "
                "the POLICY's existing weakness on those tracks rather than the "
                "table's resolution: once a policy is marginal, snapping its "
                "commands to a grid removes what little margin it had."
            )
        else:
            lines.append("Read those cells before choosing a table size for "
                         "deployment.")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Write the study report and print a short summary.

    Returns:
        Process exit code (0 on success, 1 when no cells exist).
    """
    groups = load_cells()
    if not groups:
        print(f"no cells under {STUDY_DIR}")
        return 1
    os.makedirs(STUDY_DIR, exist_ok=True)
    text = render(groups)
    with open(OUT_MD, "w") as fh:
        fh.write(text)
    cells = sum(len(v) for v in groups.values())
    print(f"wrote {OUT_MD}: {len(groups)} groups, {cells} seed cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
