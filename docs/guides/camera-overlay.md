# Camera overlay: what the CNN believes

`deepracer_genesis.analysis.overlay` draws a perception CNN's output on the real
camera frame it saw. It needs only numpy and OpenCV (genesis-world already brings
OpenCV); writing an mp4 also uses `imageio`.

```bash
python -m deepracer_genesis.analysis.overlay render RUN --out OUT --session session.json
python -m deepracer_genesis.analysis.overlay render RUN --out OUT --frames 0 60 180
python -m deepracer_genesis.analysis.overlay render RUN --out OUT --video
```

`RUN` is a `--diag` capture: `perception.csv` plus `frames/f_000000.jpg` and so on.
Each call also writes `RUN.json`, with the decoded geometry and warnings per frame.

## What is drawn

| CNN | Drawing |
|-----|---------|
| 6 or 7 channels (state) | Lane edges and centreline, built from lateral offset, heading and curvature. Two metres long without `curv@3m`, three with it. |
| 14 channels (waypoints) | The six waypoints and the line through them, plus lane edges when the shape could be a road. |
| 37 or 39 channels (scan) | Where the 16 rays end. Filled: the CNN sees a lane edge there. Ring: it says there is none within 2 m. Neighbouring hits are joined. |
| Segmentation | The paint mask with its outline (`decode_mask`, Python only). |

The layout is chosen by output count. Pass `--schema perception_schema.json` when the
count is ambiguous: `perception_union7` has 7 outputs but ends in `corner_kappa`.

Ticks on the left are metres ahead of the lens. The strip below shows the CNN's own
numbers, the steering that was sent, and its last 3 seconds (up is left).

## Warnings

| Text | Meaning |
|------|---------|
| `CAR OFF TRACK` | The CNN places the car beyond the lane edge. |
| `IMPOSSIBLE ROAD SHAPE` | Waypoints bunch up or turn tighter than a 0.57 m radius. |
| `PATH OFF FRAME` | Under 30 % of the predicted path lands inside the image. |
| `JUMPED` | The prediction moved over 0.4 m, on average, since the last frame. |
| `SCAN OUT OF RANGE`, `NO EDGE SEEN` | A range is over 1.1 times the 2 m bound; no ray hits. |
| `CNN OUTPUT FROZEN` | No output channel moved more than 0.001 over 11 frames. |

These limits are hand-picked for display. No warning does not mean the CNN is right.

## Fit the camera for each session

A few degrees of pitch or 2 cm of height moves the drawing by many pixels. Until a
session is fitted, the image says `NOT FITTED` or `ESTIMATED`.

1. Put the car on the floor and tape at least 6 marks, 0.3 to 1.5 m ahead of the point
   right below the lens and up to 0.2 m to each side.
2. Save one full-size frame and read each mark's pixel in an image viewer.
3. Write `points.csv` (left is positive, metres):

    ```text
    u,v,ahead_m,left_m
    320,306,0.40,0.00
    ```

4. Fit, and check the error of each point. One large value is a misread mark.

    ```bash
    python -m deepracer_genesis.analysis.overlay fit points.csv --out session.json
    ```

The fit also absorbs the car not being square to the tape. The JSON can be written by
hand too; missing fields keep the values in `measurements.py`:

```json
{"pitch_deg": 11.5, "height_m": 0.154, "half_width_m": 0.35, "status": "estimated"}
```

`half_width_m` turns the CNN's lateral offset (in half-widths) into metres and spaces
the lane edges, so measure it if the mat is not the usual 0.70 m between line centres.

## From Python

```python
from deepracer_genesis.analysis.overlay import OverlayRenderer
from deepracer_genesis.analysis.overlay import SessionCalibration
from deepracer_genesis.analysis.overlay import decode_output

session = SessionCalibration.load("session.json")
renderer = OverlayRenderer(session)          # keep one per stream
belief = decode_output(cnn_output, session.half_width_m)
image, record = renderer.render(frame_bgr, belief, time_s, steer=steer)
```

## Limits

- The floor is assumed flat and the car level. Roll is not modelled, and pitch changes
  under braking or on wrinkled mats shift the drawing.
- There is no ground truth in the picture: compare the drawing with the painted lines.
- The lens coefficients apply to the angle from the optical axis (OpenCV's `fisheye`
  model). Applied to its tangent they lose 6 degrees of horizontal view.
