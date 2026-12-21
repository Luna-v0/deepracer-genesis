# 0013 — Real-car fisheye lens remap

- Status: **proposed**
- Date: 2026-12-21

## Context

The 2026-12-21 refit (`reports/2026-12-21_camera_refit/REPORT.md`) fits the
car's lens at 640x480 as `r = f (t + k1 t^3)` (`f = 510 +- 15 px`,
`k1 = -0.12 +- 0.02`, 76 x 55.5 deg). The simulator renders a pinhole of at
most 52 deg vertical, so every training frame is narrower than the car's and
lacks barrel bias (the old distortion knob is zero-mean and smears edges).

## Decision

Add pure-torch `randomization/car_lens.py` (`apply_car_lens`,
`build_lens_grid`, `min_render_fov_deg`) in Genesis's picture-plane convention
(pixel centres `(u + 0.5, v + 0.5)`, principal point `(W/2, H/2)`,
`align_corners=False`). Out-of-frame lookups raise instead of smearing; shrinks
(`H_in > H_out`) warp up to 2x and area-downsample.

Expose opt-in `car_lens` (nominal `f`, `k1 <= 0`, optional `render_scale >= 1`,
e.g. 1.5x) plus per-episode ranges `car_lens_f_range` (`485..535` px) and
`car_lens_k1_range` (`-0.15..-0.09`, always barrel) on
`DomainRandomizationCamera` / `ObsDRSpec`:

- Off by default (`None`): bit-identical frames, hashes, and CRN banks.
- Replaces crop zoom (`camera_fov_range`, `crop`) and zero-mean `distortion`.
- `ExperimentSpec.validate` computes the minimum render FOV from worst-case
  `(f_min, k1_min)` (69.8 deg nominal; 80.7 deg for `(485, -0.15)`).
- `strip_dr` keeps nominal `car_lens` and strips only the per-episode ranges.
- `crn.py` adds a 4th conditional draw block; `_CameraRenderer` caches the grid
  and rebuilds only resetting envs' rows. `measurements.py` adds the refit
  values without moving October defaults until a checkerboard settles them.

## CPU cost per 1,024 pictures (3-channel fp32, `CUDA_VISIBLE_DEVICES=-1`)

| Operation (output 160x120) | Median (ms) | Notes |
|---|---:|---|
| 1x remap (`160x120 -> 160x120`, cached grid) | 53.5–57.3 | ~55 us/frame |
| 1.5x remap + area (`240x180 -> 160x120`, cached) | 237.9–270.7 | ~250 us/frame |
| Grid build, fixed (1 shared) / 1,024 per-env (1x) | 4.9 / 481.8 | ~0.47 ms/reset |
| Grid build, 1,024 per-env (1.5x `240x180`) | 1056.0 | ~1.03 ms/reset |

## GPU cost (RTX 4060 Ti, Madrona, 512 cars, 160x120, 4 frames, 2026-12-21)

| Setting | env-steps/s | GPU memory |
|---|---:|---:|
| off, 52 deg | 26,854 | 3.9 GB |
| fixed lens, 70 deg | 26,146 | 4.3 GB |
| drawn per episode, 82 deg | 25,292 | 4.7 GB |
| drawn per episode, 1.5x render | 16,993 | 6.3 GB |

## Still to measure

- Madrona batch-render throughput and VRAM delta at 1.5x (`240x180`) and
  70–82 deg FOV vs 1x (`160x120`) at 52 deg across 64–1,024 envs.
- CUDA `grid_sample` + `area` wall time, per-reset partial grid rebuild cost
  under real episode reset rates, and end-to-end PPO env-steps/s.
