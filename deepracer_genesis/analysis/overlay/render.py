"""Render a logged run (frames + perception.csv), or live frames one at a time."""

from __future__ import annotations

import csv
import json
import math
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from deepracer_genesis.analysis.overlay import draw
from deepracer_genesis.analysis.overlay.calibration import SessionCalibration
from deepracer_genesis.analysis.overlay.checks import warnings_for
from deepracer_genesis.analysis.overlay.heads import Belief
from deepracer_genesis.analysis.overlay.heads import Channel
from deepracer_genesis.analysis.overlay.heads import decode_output

HISTORY_S = 3.0
#: Frames farther apart than this are not compared for jumps.
RECENT_S = 0.3
#: No channel moving more than FROZEN_SPAN over this many frames means the CNN
#: is stuck. A parked car's camera noise alone moved the December runs by 0.004.
FROZEN_FRAMES = 11
FROZEN_SPAN = 1e-3
STRIP_HEIGHT = 48


@dataclass(frozen=True)
class LoggedFrame:
    """One row of a run.

    Attributes:
        index: Frame number.
        time_s: Capture time in seconds.
        image_path: Path of the frame.
        output: Raw CNN output vector.
        steer: Commanded steering in -1..1, + left; None if not logged.
    """

    index: int
    time_s: float
    image_path: Path
    output: tuple[float, ...]
    steer: float | None = None


def load_run(run_dir: Path) -> list[LoggedFrame]:
    """Reads ``perception.csv`` and pairs its rows with ``frames/f_NNNNNN.jpg``."""
    run_dir = Path(run_dir)
    with (run_dir / "perception.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    frames = []
    for row in rows:
        index = int(row["frame_idx"])
        frames.append(LoggedFrame(
            index=index, time_s=int(row["t_ns"]) / 1e9,
            image_path=run_dir / "frames" / f"f_{index:06d}.jpg",
            output=tuple(json.loads(row["cnn_json"])),
            steer=float(row["cmd_steer"]) if row.get("cmd_steer") else None))
    return frames


def _sided(value: float, unit: str, digits: int = 0) -> str:
    """Formats a signed value as a magnitude plus L (positive) or R."""
    size = f"{abs(value):.{digits}f}"
    if float(size) == 0:
        return f"{size} {unit}"
    return f"{size} {unit} {'L' if value > 0 else 'R'}"


def _readings(belief: Belief, steer: float | None) -> list[tuple[str, str]]:
    """Formats the numbers shown in the telemetry strip, for this CNN type."""
    shown = []
    if belief.lateral_m is not None:
        shown.append(("off centre", _sided(belief.lateral_m * 100, "cm")))
    if belief.heading_rad is not None:
        shown.append(("pointing", _sided(math.degrees(belief.heading_rad), "deg")))
    if belief.waypoints_xy is not None:
        steps = np.linalg.norm(np.diff(belief.waypoints_xy, axis=0), axis=1)
        shown.append(("path length", f"{steps.sum():.1f} of 2.5 m"))
    if belief.ray_hit is not None:
        shown.append(("rays hit", f"{int(belief.ray_hit.sum())}/{len(belief.ray_hit)}"))
    if belief.speed_mps is not None:
        shown.append(("CNN speed", f"{belief.speed_mps:.1f} m/s"))
    if belief.yaw_rate_radps is not None:
        shown.append(("CNN turning", _sided(belief.yaw_rate_radps, "rad/s", 1)))
    if steer is not None:
        shown.append(("steer sent", _sided(steer * 100, "%")))
    return shown


class OverlayRenderer:
    """Draws beliefs on successive frames, remembering the recent past."""

    def __init__(self, session: SessionCalibration | None = None,
                 width: int = 960) -> None:
        """Prepares the camera for one session and output size.

        Args:
            session: Camera pose and lane width; None uses the measured car.
            width: Output image width in pixels.
        """
        self.session = session or SessionCalibration.default()
        self.camera = self.session.camera().resized(width)
        self._history: deque[tuple[float, float]] = deque()
        self._previous: tuple[float, Belief] | None = None
        self._outputs: deque[tuple[float, ...]] = deque(maxlen=FROZEN_FRAMES)

    def _caveat(self) -> str | None:
        if self.session.status == "fitted":
            return None
        if self.session.status == "estimated":
            return "camera pose ESTIMATED: positions approximate"
        return "camera NOT FITTED to this session: positions unreliable"

    def _frozen(self, output: Sequence[float] | None) -> bool:
        if output is None:
            self._outputs.clear()
            return False
        self._outputs.append(tuple(output))
        return (len(self._outputs) == FROZEN_FRAMES
                and float(np.ptp(self._outputs, axis=0).max()) < FROZEN_SPAN)

    def render(self, frame: np.ndarray, belief: Belief, time_s: float, *,
               steer: float | None = None, output: Sequence[float] | None = None,
               label: str = "") -> tuple[np.ndarray, dict]:
        """Draws one frame; call it in time order.

        Args:
            frame: BGR camera frame, any size with the camera's aspect ratio.
            belief: Decoded CNN output for this frame.
            time_s: Capture time, for the jump check and the steering plot.
            steer: Commanded steering in -1..1, + left.
            output: Raw CNN output, only to notice a frozen network.
            label: Small text identifying the frame.

        Returns:
            The annotated image with the strip below, and a JSON-ready record.
        """
        camera = self.camera
        image = cv2.resize(frame, (camera.width, camera.height),
                           interpolation=cv2.INTER_LINEAR)
        recent = (self._previous[1] if self._previous
                  and 0 <= time_s - self._previous[0] <= RECENT_S else None)
        warnings = warnings_for(belief, camera, recent)
        if self._frozen(output):
            warnings.insert(0, "CNN OUTPUT FROZEN")
        self._previous = (time_s, belief)
        if steer is not None:
            self._history.append((time_s, steer))
        while self._history and time_s - self._history[0][0] > HISTORY_S:
            self._history.popleft()

        if belief.mask is not None:
            draw.paint_mask(image, belief)
        else:
            draw.distance_ticks(image, camera)
        if belief.path_xy is not None:
            draw.lane(image, camera, belief)
        if belief.ray_xy is not None:
            draw.scan(image, camera, belief)
        draw.legend(image, belief)
        # A mask is drawn in the image itself, so no camera pose is involved.
        caveat = None if belief.mask is not None else self._caveat()
        draw.notices(image, warnings, caveat, label)
        height = round(STRIP_HEIGHT * camera.width / 640 / 2) * 2
        strip = draw.strip(camera.width, height, _readings(belief, steer), steer,
                           [(time_s - t, value) for t, value in self._history],
                           HISTORY_S)
        return np.vstack([image, strip]), self._record(belief, warnings, time_s, steer)

    def _record(self, belief: Belief, warnings: list[str], time_s: float,
                steer: float | None) -> dict:
        def listed(points: np.ndarray | None) -> list | None:
            return None if points is None else np.round(points, 4).tolist()

        return {
            "time_s": time_s, "kind": belief.kind, "warnings": warnings,
            "calibration": self.session.status, "steer": steer,
            "lateral_m": belief.lateral_m, "heading_rad": belief.heading_rad,
            "speed_mps": belief.speed_mps, "yaw_rate_radps": belief.yaw_rate_radps,
            "waypoints_xy_m": listed(belief.waypoints_xy),
            "ray_xy_m": listed(belief.ray_xy),
            "ray_hit": None if belief.ray_hit is None else belief.ray_hit.tolist(),
        }


def render_frames(run_dir: Path, session: SessionCalibration,
                  layout: Sequence[Channel] | None = None,
                  width: int = 960) -> Iterator[tuple[int, np.ndarray, dict]]:
    """Yields ``(frame index, image, record)`` for every readable frame of a run."""
    renderer = OverlayRenderer(session, width)
    run_name = Path(run_dir).resolve().name
    for logged in load_run(run_dir):
        frame = cv2.imread(str(logged.image_path))
        if frame is None:
            continue
        belief = decode_output(logged.output, session.half_width_m, layout)
        image, record = renderer.render(frame, belief, logged.time_s,
                                        steer=logged.steer, output=logged.output,
                                        label=f"{run_name} #{logged.index}")
        yield logged.index, image, record


def _median_fps(run_dir: Path) -> float:
    gaps = np.diff([logged.time_s for logged in load_run(run_dir)])
    return float(1 / np.median(gaps)) if len(gaps) else 15.0


def render_run(run_dir: Path, out_dir: Path, session: SessionCalibration, *,
               layout: Sequence[Channel] | None = None, frames: Sequence[int] = (),
               video: bool = False, width: int = 960) -> list[Path]:
    """Renders a run to PNGs or one mp4, plus ``<run>.json`` with one record a frame.

    Args:
        run_dir: Folder holding ``perception.csv`` and ``frames/``.
        out_dir: Where to write; created if missing.
        session: Camera pose and lane width.
        layout: CNN output layout; None infers it from the output length.
        frames: Frame indices to write; empty writes them all.
        video: Write an mp4 instead of PNGs.
        width: Output width in pixels.

    Returns:
        The files written.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted, records, written = set(frames), {}, []
    writer = None
    if video:
        # Imported here so drawing alone needs only numpy and OpenCV.
        from imageio import get_writer
        path = out_dir / f"{run_dir.name}.mp4"
        writer = get_writer(path, fps=_median_fps(run_dir), codec="libx264",
                            quality=6, macro_block_size=2)
        written.append(path)
    try:
        # Every frame is rendered, so jumps and history match the full run.
        for index, image, record in render_frames(run_dir, session, layout, width):
            if wanted and index not in wanted:
                continue
            records[index] = record
            if writer is not None:
                writer.append_data(image[:, :, ::-1])
            else:
                path = out_dir / f"{run_dir.name}_f{index:06d}.png"
                cv2.imwrite(str(path), image)
                written.append(path)
    finally:
        if writer is not None:
            writer.close()
    summary = out_dir / f"{run_dir.name}.json"
    summary.write_text(json.dumps(records, indent=1) + "\n")
    return [*written, summary]
