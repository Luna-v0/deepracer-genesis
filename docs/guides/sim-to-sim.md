# Moving a policy between simulators and onto the car

One policy, three places to run it: here, the community Gazebo stack, and a
physical DeepRacer. This page is the pipeline between them — what travels, what
has to be re-established on the other side, and how to check that it landed
intact.

The short version: **the model file is the portable part; the contract around it
is not.** Every failure we have hit moving a policy between stacks came from the
contract — input name, frame stack, control rate, action range, topic namespace —
not from the weights.

## What the export contains

`run()` writes an export directory per run:

| file | what it is |
|---|---|
| `policy.onnx` | the graph: `FRONT_FACING_CAMERA (1, 3k, H, 120×160) → action (1, 2)` |
| `model_card.json` | provenance: k, sensor, action space, training spec hash |
| `model_metadata.json` | the DeepRacer-side contract: sensor, action space, steering/speed ranges |
| `<run>.tar.gz` | the three above, ready to copy |

The observation is one RGB camera frame, float32 in `[0, 1]`, NCHW, with `k`
frames stacked along the channels. The action is two clipped values in
`[-1, 1]`: steering, then speed. That much is identical everywhere.

## Step 1 — verify the graph before moving it

```python
import onnxruntime as ort
sess = ort.InferenceSession("export/policy.onnx",
                            providers=["CPUExecutionProvider"])
for i in sess.get_inputs():
    print("input ", i.name, i.shape, i.type)
for o in sess.get_outputs():
    print("output", o.name, o.shape, o.type)
```

Expected: one image input whose channel count is a multiple of 3, and one
`(1, 2)` output. If the channel count is not a multiple of 3, the frame stack
was baked in wrongly and the receiving stack will feed it garbage.

`k = channels / 3` must equal the `frame_stack` in `model_card.json`. This is the
single most common porting break: a k=4 policy fed k=1 frames still runs, and
still returns an action, and that action is wrong.

## Step 2 — into the Gazebo stack

The community Gazebo simulator (DRfC / `deepracer-simapp`) speaks ROS 1 and
expects OpenVINO IR, not ONNX. Two routes:

**A. Through the sim's own inference path.** Convert to IR and drop the model
where the simulator's inference node looks for it:

```bash
mo --input_model export/policy.onnx --input_shape "[1,12,120,160]" \
   --output_dir export_ir/
```

Then load it with the simulator's model selection. The stack applies *its* own
preprocessing (its camera is 640×480 downscaled to 160×120 at 15 Hz), so the
frames reaching the network differ from training frames even when the shapes
match. Expect a behaviour gap and measure it rather than assuming it away.

**B. Bypass the sim's inference entirely.** Run the export yourself and publish
actuator commands straight to the simulated car — the route used to verify the
actuator loops:

```python
# inside the sim container, with Gazebo running
pub_steer  = rospy.Publisher(
    "/racecar/left_steering_hinge_position_controller/command", Float64, queue_size=1)
pub_wheel  = rospy.Publisher(
    "/racecar/left_rear_wheel_velocity_controller/command", Float64, queue_size=1)

# the car's wheels are 0.047 m radius: rad/s = m/s / 0.047
pub_wheel.publish(Float64(speed_mps / 0.047))
pub_steer.publish(Float64(steer_rad))
```

This is the honest way to compare *policy* behaviour across simulators, because
it removes the other stack's inference path from the comparison. It also means
you are responsible for the car's low-level behaviour.

Whichever route: reset the car to the start line before every trial. A car left
spinning or flung off the track silently produces plausible-looking numbers in
every subsequent run — we have the sweep to prove it.

## Step 3 — onto the physical car

The car runs ROS 2 Foxy with the stock `deepracer_interfaces_pkg`. The node in
`dr-onnx` replaces the stock inference node and keeps the same topics, services
and message types:

| direction | topic / service | type |
|---|---|---|
| in | `/sensor_fusion_pkg/sensor_msg` | `EvoSensorMsg` |
| out | `/inference_pkg/rl_results` | `InferResultsArray` |
| service | `load_model` | `artifact_path, task_type, pre_process_type, action_space_type → error` |
| service | `inference_state` | `start, task_type → error` |

```bash
# on the car, inside the colcon overlay
source /opt/ros/foxy/setup.bash
ros2 run inference_pkg inference_node --ros-args \
  -p backend:=openvino -p device:=CPU \
  -p model_path:=/opt/aws/deepracer/artifacts/policy.onnx
```

`backend:=openvino` on the car (OpenVINO 2021.x); `backend:=onnxruntime` on any
host without it. The node reads `k` from the graph and cross-checks the card, and
refuses a graph that disagrees.

## The contract, side by side

| dimension | this stack | Gazebo stack | the car |
|---|---|---|---|
| observation | 160×120 RGB float `[0,1]`, k stacked | 640×480 rendered, downscaled, k=1 by default | same camera topic as the sim's stack |
| control rate | 20 ms default, **70 ms** on the car recipe | 15 Hz (66.7 ms) | measured 62–124 ms |
| action range | `[-1,1]` → ±30°, 0.1–4.0 m/s | same envelope, discrete recipe by default | same envelope, `throttle_scale` caps it |
| off-track | centre + 0.10 m margin | all four wheels outside the polygon | sensor-fusion + navigation rule |
| request to load | `run()` | model selection in the console | `load_model` service |

Read the numbers, not the table: the control rate differs by up to 6× between
the default here and the car, and the frame stack spans 60 ms here against
~200 ms in a 15 Hz stack. A policy that is fine at one and not the other is
telling you something about latency, not about the weights.

## Verification checklist

Before believing any cross-stack result:

1. `k` from the graph equals `frame_stack` in the card, and the receiving stack
   feeds exactly that many frames.
2. The same frame through both paths returns actions within float tolerance.
   (The fused export was verified at 3e-05; anything above 1e-3 is a different
   pipeline, not a different engine.)
3. The receiving stack's preprocessing matches: channel order (RGB vs BGR),
   `[0,1]` vs `[0,255]`, and any crop.
4. The decision period is what the policy was trained for; if not, say so
   explicitly rather than comparing scores.
5. The car is reset between trials, and a nominal-car control run is recorded
   first.

## Known traps

- **Relative topic names.** The node publishes `rl_results` relative to its
  namespace; without `__ns:=/inference_pkg` it lands on `/rl_results` and looks
  dead to anything watching the stock path.
- **`pre_process_type`.** The node accepts the stock field but always applies
  the Genesis RGB pipeline, and warns when a different one is requested.
- **Backend default.** `openvino` is the car default; on a workstation the load
  fails with `error_code: 1` unless `backend:=onnxruntime` is passed.
- **Speed scale.** The car's `throttle_scale` caps achievable speed; a policy
  asking for more saturates and understeers. See
  [Car calibration](../reference/calibration.md).
