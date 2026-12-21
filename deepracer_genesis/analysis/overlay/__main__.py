"""Command line: ``render`` a logged run, or ``fit`` a session's camera pose."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from deepracer_genesis.analysis.overlay.calibration import SessionCalibration
from deepracer_genesis.analysis.overlay.calibration import fit_mount
from deepracer_genesis.analysis.overlay.heads import load_layout
from deepracer_genesis.analysis.overlay.render import render_run


def _render(args: argparse.Namespace) -> None:
    session = (SessionCalibration.load(args.session) if args.session
               else SessionCalibration.default())
    layout = load_layout(args.schema) if args.schema else None
    written = render_run(args.run, args.out, session, layout=layout,
                         frames=args.frames, video=args.video, width=args.width)
    print(f"wrote {len(written)} files to {args.out}")


def _fit(args: argparse.Namespace) -> None:
    with args.points.open(newline="") as handle:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
    fit = fit_mount([(r["u"], r["v"]) for r in rows],
                    [(r["ahead_m"], r["left_m"]) for r in rows])
    session = replace(
        SessionCalibration.default(), pitch_deg=fit.pitch_deg, height_m=fit.height_m,
        status="fitted", rms_px=fit.rms_px, note=f"{len(rows)} points, {args.points}")
    if args.half_width:
        session = replace(session, half_width_m=args.half_width)
    session.save(args.out)
    print(f"pitch {fit.pitch_deg:.2f} deg, height {fit.height_m * 100:.1f} cm, "
          f"yaw {fit.yaw_deg:+.1f} deg, rms {fit.rms_px:.1f} px")
    print("per point px:", " ".join(f"{r:.1f}" for r in fit.residuals_px))


def main(argv: list[str] | None = None) -> None:
    """Parses the command line and runs the chosen command."""
    parser = argparse.ArgumentParser(
        prog="python -m deepracer_genesis.analysis.overlay")
    commands = parser.add_subparsers(required=True)

    render = commands.add_parser("render", help="draw a logged run")
    render.add_argument("run", type=Path, help="folder with perception.csv and frames/")
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--session", type=Path, help="session JSON written by 'fit'")
    render.add_argument("--schema", type=Path, help="the CNN's perception_schema.json")
    render.add_argument("--frames", type=int, nargs="*", default=[],
                        help="frame numbers to write (default: all)")
    render.add_argument("--video", action="store_true", help="one mp4 instead of PNGs")
    render.add_argument("--width", type=int, default=960)
    render.set_defaults(action=_render)

    fit = commands.add_parser("fit", help="fit camera pitch and height")
    fit.add_argument("points", type=Path, help="CSV with columns u,v,ahead_m,left_m")
    fit.add_argument("--out", type=Path, required=True, help="session JSON to write")
    fit.add_argument("--half-width", type=float, help="lane half-width in metres")
    fit.set_defaults(action=_fit)

    args = parser.parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
