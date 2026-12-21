# Camera waypoints ahead pilot

## Decision rule

The primary measure is mean absolute car-frame lateral error at 0.5, 1.0,
1.5 and 2.0 m along the road centre. Average the four distances and frames
within each held-out track, then weight the 12 tracks equally. Compare
each waypoint arm with ST and compare W8 and W6 with W4. Call an
improvement meaningful if all three matched seeds improve the primary
measure, the mean improvement is at least 10%, and a paired 95% bootstrap
interval for the improvement lies above zero. Resample tracks jointly
for every seed and arm. The interval reflects track variation.

Require the proposed improvement to stay within 3 degrees of the other
arm's heading MAE and within 5 percentage points of its bend accuracy
and impossible shape rate. Prefer W4 if W8 and W6 show no meaningful
improvement over it. If both qualify, prefer the lower mean error and
report their paired difference. Apply the same comparison with ST before
claiming any waypoint arm improves on the stock state.

A distance is useful for this pilot if every seed's track-macro MAE at
that distance is at most 10 cm and its track-macro 90th-percentile
absolute error is at most 20 cm. These are exploratory tolerances for a
roughly 1 m wide simulated road. Choose the longest contiguous run of
passing distances from 0.5 m. A 2 m label in the training set does not
make it a useful prediction at 2 m.

Use the change in chord angle from 0.5–1.0 m to 1.5–2.0 m for bend
direction. Changes within ±10 degrees count as straight. Report per-class
recall and a diagnostic on frames where those chords turn at least 30
degrees. A shape is flagged if any chord between successive common
points is shorter than 0.25 m or longer than 0.55 m, consecutive chords
turn more than 60 degrees, non-adjacent chords cross, or any point is
nonfinite. Score lateral error on flagged shapes too. Test this criterion
on exact route labels to measure its false flags. It checks the four
common points, with a supplemental check on W6 through 3 m.

## Shared setup

Use the corpus v1 split verbatim. Draw 768 valid four-frame stacks per
training track and 500 per held-out track, with fixed sampling before
training. Stacks stay within one episode and contain contiguous steps.
The validation tracks are unused. Recover simulator parts from randomized
flat colors, then use the original real-look painter and camera jitter.
Use the same four-convolution trunk, 128-unit hidden layer, batch size
128, Adam, cosine schedule, horizontal flips and seeds 0, 1 and 2.
Keep the last weights. Use a 60-second smoke and a single sequential
59-minute full-run cap, with 5,000 steps in each full run. Record any
incomplete runs.

Labels use stored x, y, yaw and progress with the route polylines. Infer
driving direction from yaw relative to the route tangent and stored
heading error. Project the car to a nearby centreline segment and sample
forward by arc length in that direction. W4 uses four points every 0.50 m
to 2 m, W8 eight every 0.25 m to 2 m, and W6 six every 0.50 m to 3 m.
All three divide the coordinates by 2 m in the network targets. ST uses
the seven stock channels and their existing scale. Each arm minimizes
mean squared error across its output channels.

## Decoding and real checks

All waypoint heads directly provide the four common points. Estimate
their heading at the projection by extrapolating the first two common
chord angles back from their midpoints. A waypoint list never directly
observes the heading at the projection. ST supplies heading directly and
estimates a path by integrating curvature from the projected lateral
offset. Hold the 1 m curvature to 1 m and interpolate toward the 3 m
curvature. Convert its normalized lateral offset using the median
training-track half-width. The ST state does not determine a unique road
ahead, and its integration enforces plausible spacing by construction.

Run the 39 original left/right-labelled frames from the real-look report
and their horizontal mirrors as a descriptive check. Their bend labels
are visual judgements. Metric point and heading ground truth are
unavailable. Run the three lab photo poses as recorded, using eight stacks
per pose and median outputs. Score the measured headings. Use the
centred local straight as an illustration of the lateral error that the
heading would imply through 2 m. The full lab centreline was not measured.
Neither real check enters the held-out decision rule.
