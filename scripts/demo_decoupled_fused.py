"""Run the fused decoupled graph on recorded frames, with no ROS in the loop.

Replays a camera sequence through the graph exactly as the node would
(preprocess -> stack -> fused graph -> clip), prints the action it emits and
plots that action over the sequence.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from export_decoupled_fused import (  # noqa: E402
    ACTION_OUTPUT,
    CARRIED_OUTPUT,
    ONBOARD_FEATURES,
    PERCEPTION_INPUT,
    STATE_INPUT,
    _import_dr_onnx,
    verify_against_chain,
)

# resolve dr_onnx (the node's preprocess/stacking/assembler) before importing it
_import_dr_onnx()

from dr_onnx.actions import clip_action  # noqa: E402
from dr_onnx.preprocess import preprocess  # noqa: E402
from dr_onnx.stacking import FrameStacker  # noqa: E402

DEFAULT_MODEL = os.path.join(REPO_ROOT, "runs", "export", "decoupled_fused",
                             "fused_decoupled.onnx")
DEFAULT_SOURCE = os.path.join(REPO_ROOT, "logs", "validation_hetero",
                              "onboard_env0.mp4")


def _read_frames(source: str, count: int, start: int = 0):
    """Yield up to ``count`` uint8 frames from a video file or an image.

    Args:
        source: Path to a video (``.mp4``/``.avi``) or a single image.
        count: Maximum number of frames to read.
        start: Frames to skip before the first returned one.

    Yields:
        ``(index, frame)`` with frame as HWC uint8 BGR.

    Raises:
        FileNotFoundError: If ``source`` does not exist.
        RuntimeError: If the source yields no decodable frame.
    """
    if not os.path.isfile(source):
        raise FileNotFoundError(source)
    if source.lower().endswith((".png", ".jpg", ".jpeg")):
        image = cv2.imread(source)
        if image is None:
            raise RuntimeError(f"{source} decoded to nothing")
        yield 0, image
        return

    capture = cv2.VideoCapture(source)
    index = 0
    emitted = 0
    try:
        while emitted < count:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= start:
                yield index, frame
                emitted += 1
            index += 1
    finally:
        capture.release()
    if emitted == 0:
        raise RuntimeError(f"{source} yielded no decodable frame")


def _load_card(model: str):
    """Load the model card beside ``model`` when present."""
    path = os.path.join(os.path.dirname(os.path.abspath(model)),
                        "model_card.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def _physical(action, max_speed: float):
    """Normalized ``[steer, speed]`` to ``(steer_deg, speed_mps)``.

    Mirrors the car's navigation node: clip first, then the linear rescale into
    the trained caps. ``max_speed`` must be the trained cap, not the hardware
    maximum, or the car runs the policy at a speed it never saw.

    Args:
        action: Any 2-element sequence of normalized action values.
        max_speed: Trained speed cap in m/s.

    Returns:
        ``(steer_deg, speed_mps)``.
    """
    values = np.atleast_1d(np.asarray(action, dtype=np.float64))
    clipped = clip_action(values)
    steer_deg = float(clipped[0]) * 30.0
    speed_mps = 0.1 + (float(clipped[1]) + 1.0) * 0.5 * (max_speed - 0.1)
    return steer_deg, speed_mps


def drive(model: str, source: str, *, frames: int = 40, start: int = 0,
          max_speed: float | None = None, chain_dir: str | None = None) -> dict:
    """Run the fused graph over a frame sequence and collect its actions.

    Args:
        model: The fused ``.onnx``.
        source: Video or single image to read frames from.
        frames: How many frames to play.
        start: Frames to skip at the head of the source.
        max_speed: Trained speed cap for the physical mapping; read from the
            card when None, else the hardware 4.0 m/s.
        chain_dir: Optional two-graph chain directory to cross-check against.

    Returns:
        ``{"actions", "steer_deg", "speed_mps", "buffers", "max_speed",
        "source", "model", "chain"}``.
    """
    import onnxruntime as ort

    card = _load_card(model)
    if max_speed is None:
        max_speed = (card or {}).get("action_space", {}).get("max_speed_mps")
        max_speed = 4.0 if max_speed is None else float(max_speed)

    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    cam_shape = tuple(int(d) for d in session.get_inputs()[0].shape)
    stack_depth = cam_shape[1] // 3
    height, width = cam_shape[2], cam_shape[3]

    stacker = FrameStacker(stack_depth)
    carried = np.zeros((1, ONBOARD_FEATURES), np.float32)
    stacks, actions, buffers = [], [], []
    for index, frame in _read_frames(source, frames, start):
        # the node's exact per-frame sequence: BGR -> RGB, resize, /255, NCHW,
        # then push onto the channel stack (oldest first, primed on frame 1)
        stacks.append(stacker.push(preprocess(frame, "bgr8",
                                             resolution=(width, height))))
        action, carried = session.run(
            [ACTION_OUTPUT, CARRIED_OUTPUT],
            {PERCEPTION_INPUT: stacks[-1], STATE_INPUT: carried})
        actions.append(action[0])
        buffers.append(carried[0].copy())
        steer_deg, speed_mps = _physical(action[0], max_speed)
        if len(actions) == 1 or len(actions) % 10 == 0:
            print(f"frame {index:>4}  raw action {np.round(action[0], 4)}  "
                  f"clip {np.round(clip_action(action[0]), 3)}  "
                  f"steer {steer_deg:+6.2f} deg  speed {speed_mps:5.2f} m/s  "
                  f"speed_err {carried[0, 4]:+.3f}")

    actions = np.asarray(actions)
    result = {
        "model": os.path.abspath(model),
        "source": os.path.abspath(source),
        "max_speed": max_speed,
        "actions": actions,
        "steer_deg": np.asarray([_physical(a, max_speed)[0] for a in actions]),
        "speed_mps": np.asarray([_physical(a, max_speed)[1] for a in actions]),
        "buffers": np.asarray(buffers),
        "chain": None,
    }
    if chain_dir:
        result["chain"] = verify_against_chain(
            model, (os.path.join(chain_dir, "perception", "perception.onnx"),
                    os.path.join(chain_dir, "policy", "actor.onnx")),
            stacks)
    return result


def plot(result: dict, out_path: str) -> str:
    """Draw the action over the frame sequence and save it as a PNG.

    Both panels are in action units, with the usable `[-1, 1]` band shaded: the
    graph's RAW mean (dotted) and the applied command after the clip (solid) sit
    on one axis so the reader can see both. Physical units would not work on one
    axis here — the raw mean reaches ±10 while the servo range is ±1.

    Args:
        result: The dict :func:`drive` returned.
        out_path: Destination PNG.

    Returns:
        The path written.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(len(result["actions"]))
    raw = result["actions"]
    applied = np.clip(raw, -1.0, 1.0)
    labels = ("steering", "speed")
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True,
                                constrained_layout=True)
    for axis, channel, name in ((axes[0], 0, labels[0]),
                                (axes[1], 1, labels[1])):
        axis.axhspan(-1, 1, color="#4a7c59", alpha=0.10)
        axis.axhline(1.0, color="#666", lw=0.7, ls="--")
        axis.axhline(-1.0, color="#666", lw=0.7, ls="--")
        axis.plot(x, raw[:, channel], color="#c1440e", lw=1.0, ls=":",
                  label="raw mean (graph output)")
        axis.plot(x, applied[:, channel], color="#1f4e79", lw=1.8,
                  label="applied after clip")
        axis.set_ylabel(f"{name} (action)")
        axis.legend(fontsize=7, loc="lower right")
        axis.grid(alpha=0.25, lw=0.6)
        axis.tick_params(labelsize=8)
    axes[0].set_title(
        f"fused decoupled policy, {len(x)} frames of "
        f"{os.path.basename(result['source'])} — shaded band = the usable "
        f"[-1, 1] (±30° / {result['max_speed']:.1f} m/s at the clip)",
        fontsize=8)
    axes[1].set_xlabel("frame")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return os.path.abspath(out_path)


def main(argv=None) -> dict:
    """CLI: replay frames through the fused graph, print the action, plot it.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        The :func:`drive` result, with ``plot`` added.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="video or image to read frames from")
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-speed", type=float, default=None,
                        help="trained speed cap for the physical mapping")
    parser.add_argument("--chain-dir", default=None,
                        help="chain/ directory of the two-graph baseline to "
                             "cross-check against")
    parser.add_argument("--plot", default=None,
                        help="PNG path for the action plot")
    args = parser.parse_args(argv)

    result = drive(args.model, args.source, frames=args.frames,
                   start=args.start, max_speed=args.max_speed,
                   chain_dir=args.chain_dir)
    out = args.plot or os.path.join(
        os.path.dirname(os.path.abspath(args.model)), "demo_action.png")
    result["plot"] = plot(result, out)

    print(f"\nmodel   {result['model']}")
    print(f"source  {result['source']}  ({len(result['actions'])} frames)")
    print(f"speed cap {result['max_speed']:.2f} m/s")
    print("steering deg  min %+.2f  max %+.2f  mean %+.2f" % (
        result["steer_deg"].min(), result["steer_deg"].max(),
        result["steer_deg"].mean()))
    print("speed m/s     min %5.2f  max %5.2f  mean %5.2f" % (
        result["speed_mps"].min(), result["speed_mps"].max(),
        result["speed_mps"].mean()))
    outside = float(np.mean(np.abs(result["actions"]) > 1.0))
    print(f"raw |action| > 1 on {100 * outside:.0f}% of the entries "
          f"(the clip is what the car sees; the raw mean is the graph's output)")
    if result["chain"]:
        print("vs the two-graph chain: action max_abs "
              f"{result['chain']['action']['max_abs']:.3e}, carried state "
              f"max_abs {result['chain']['carried_state']['max_abs']:.3e}")
    print(f"plot    {result['plot']}")
    return result


if __name__ == "__main__":
    main()
