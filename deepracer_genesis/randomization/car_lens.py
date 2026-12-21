"""Real-car fisheye lens remap from a rendered pinhole frame (pure torch).

Convention: optical frame (x right, y down, z ahead), pixel centres at
(u + 0.5, v + 0.5) on [0, W] x [0, H], principal point at (W/2, H/2), matching
Genesis's Camera intrinsics and ``grid_sample(..., align_corners=False)``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

#: Reference frame height/width (px) at which focal length ``f`` is expressed.
REF_HEIGHT: float = 480.0
REF_WIDTH: float = 640.0

#: 2026-12-21 camera refit nominal parameters and recommended per-episode ranges.
NOMINAL_F_PX: float = 510.0
NOMINAL_K1: float = -0.12
DEFAULT_F_RANGE: tuple[float, float] = (485.0, 535.0)
DEFAULT_K1_RANGE: tuple[float, float] = (-0.15, -0.09)

_MAX_GRID_CACHE = 16
_NEWTON_ITERS = 7
_EDGE_TOL = 1e-6


@dataclass
class _GridEntry:
    """One cached precomputed sampling grid and the parameters that built it."""

    grid: torch.Tensor
    f_val: float | torch.Tensor
    k1_val: float | torch.Tensor
    f_id: int | None = None
    f_ver: int | None = None
    k1_id: int | None = None
    k1_ver: int | None = None


_GRID_CACHE: OrderedDict[tuple, _GridEntry] = OrderedDict()
_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0}


def clear_lens_grid_cache() -> None:
    """Clear the cached sampling grids and reset cache hit/miss counters."""
    _GRID_CACHE.clear()
    _CACHE_STATS["hits"] = 0
    _CACHE_STATS["misses"] = 0


def lens_grid_cache_stats() -> dict[str, int]:
    """Return a copy of the sampling-grid cache hit/miss counters."""
    return dict(_CACHE_STATS)


def _solve_ray_angle(
    r_norm: torch.Tensor,
    k1: torch.Tensor,
) -> torch.Tensor:
    """Invert ``t + k1 * t^3 = r_norm`` for ray angle ``t`` in radians.

    Args:
        r_norm: Normalized pixel radius ``r_ref / f`` (non-negative float).
        k1: Radial distortion coefficient broadcastable to ``r_norm``.

    Returns:
        Ray angle ``t`` in radians, same shape and dtype as ``r_norm``.

    Raises:
        ValueError: If ``r_norm`` exceeds the lens polynomial's monotonic range
            (fold-back when ``k1 < 0``) or maps to a ray angle ``>= pi/2``.
    """
    neg = k1 < 0.0
    # For k1 < 0, g(t) = t + k1 * t^3 peaks at t_turn = sqrt(-1 / (3 k1))
    # with g_max = (2/3) * t_turn; beyond that the polynomial folds back.
    safe_neg_k1 = torch.where(neg, k1, torch.full_like(k1, -1e-12))
    t_turn = torch.sqrt(-1.0 / (3.0 * safe_neg_k1))
    g_max = (2.0 / 3.0) * t_turn
    if bool((neg & (r_norm >= g_max * (1.0 - 1e-6))).any()):
        raise ValueError(
            "car lens polynomial folds back before the frame corner: "
            "decrease |k1| or increase f"
        )

    upper = torch.where(neg, t_turn, torch.full_like(t_turn, math.pi / 2.0))
    t = torch.minimum(r_norm, upper * 0.999)
    for _ in range(_NEWTON_ITERS):
        t2 = t * t
        g = t * (1.0 + k1 * t2) - r_norm
        dg = (1.0 + 3.0 * k1 * t2).clamp(min=1e-6)
        t = (t - g / dg).clamp(min=0.0)
        t = torch.minimum(t, upper)

    if bool((t >= (math.pi / 2.0 - 1e-5)).any()):
        raise ValueError(
            "car lens requires a ray angle >= 90 deg, which no pinhole render can cover"
        )
    return t


def min_render_fov_deg(
    f_px: float,
    k1: float,
    *,
    aspect: float = REF_WIDTH / REF_HEIGHT,
) -> float:
    """Compute the minimum pinhole vertical FOV (deg) covering the full frame.

    Evaluated at the continuous frame corners ``(+-aspect * 240, +-240)`` so
    every output resolution at that aspect ratio stays inside the render.

    Args:
        f_px: Focal length in pixels at 640x480 (must be > 0).
        k1: Cubic radial coefficient in ``r = f * (t + k1 * t^3)``.
        aspect: Output width-to-height ratio (default 4/3).

    Returns:
        Minimum vertical pinhole FOV in degrees.

    Raises:
        ValueError: If ``f_px <= 0``, ``aspect <= 0``, parameters are
            non-finite, or the lens folds back / exceeds 90 deg at the corner.
    """
    if not (math.isfinite(f_px) and f_px > 0.0):
        raise ValueError(f"f_px must be finite and > 0; got {f_px!r}")
    if not math.isfinite(k1):
        raise ValueError(f"k1 must be finite; got {k1!r}")
    if not (math.isfinite(aspect) and aspect > 0.0):
        raise ValueError(f"aspect must be finite and > 0; got {aspect!r}")

    dy = 0.5 * REF_HEIGHT
    dx = dy * aspect
    r_corner = math.hypot(dx, dy)
    t = float(
        _solve_ray_angle(
            torch.tensor(r_corner / f_px, dtype=torch.float64),
            torch.tensor(k1, dtype=torch.float64),
        ).item()
    )
    tan_t = math.tan(t)
    # At the corner dx/dy == aspect, so |x_cam|/aspect == |y_cam| = (dy/r)*tan(t).
    tan_half_v = (dy / r_corner) * tan_t
    return 2.0 * math.degrees(math.atan(tan_half_v))


def work_hw_for(
    in_hw: tuple[int, int],
    out_hw: tuple[int, int],
) -> tuple[int, int]:
    """Choose the warp grid resolution that antialiases shrinking outputs.

    When shrinking (``in_hw > out_hw``), warping up to 2x ``out_hw`` then area
    downsampling preserves centre sharpness while antialiasing the shrink.

    Args:
        in_hw: Input pinhole image ``(H_in, W_in)``.
        out_hw: Desired output ``(H_out, W_out)``.

    Returns:
        Working warp size ``(work_h, work_w)``.
    """
    in_h, in_w = in_hw
    out_h, out_w = out_hw
    work_h = min(in_h, 2 * out_h) if in_h > out_h else out_h
    work_w = min(in_w, 2 * out_w) if in_w > out_w else out_w
    return work_h, work_w


def _as_batch_param(
    val: float | torch.Tensor,
    name: str,
) -> tuple[torch.Tensor, bool]:
    """Normalize a scalar or 1D ``(B,)`` lens parameter to a 1D float64 tensor."""
    if isinstance(val, torch.Tensor):
        if val.ndim == 0:
            t = val.detach().to(dtype=torch.float64).reshape(1)
            return t, True
        if val.ndim == 1:
            return val.detach().to(dtype=torch.float64), False
        raise ValueError(f"{name} must be a scalar or 1D (B,) tensor; got shape {tuple(val.shape)}")
    t = torch.tensor([float(val)], dtype=torch.float64)
    return t, True


def build_lens_grid(
    in_hw: tuple[int, int],
    out_hw: tuple[int, int],
    render_fov_deg: float,
    f: float | torch.Tensor,
    k1: float | torch.Tensor,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the ``grid_sample`` grid mapping pinhole frames through the lens.

    Pixel centres lie at ``(u + 0.5, v + 0.5)`` with principal point
    ``(W/2, H/2)`` and ``align_corners=False``.

    Args:
        in_hw: Rendered pinhole frame ``(H_in, W_in)``.
        out_hw: Target lens image ``(H_out, W_out)``.
        render_fov_deg: Vertical FOV of the pinhole render in degrees.
        f: Focal length(s) in pixels at 640x480 (scalar or ``(B,)`` tensor).
        k1: Radial coefficient(s) (scalar or ``(B,)`` tensor; negative = barrel).
        device: Torch device for the returned grid.
        dtype: Floating dtype for the returned grid.

    Returns:
        Sampling grid of shape ``(B, work_h, work_w, 2)`` (``B = 1`` when both
        ``f`` and ``k1`` are scalars) in ``[-1, 1]``.

    Raises:
        ValueError: If parameters are invalid or any output pixel would sample
            outside the rendered pinhole image.
    """
    in_h, in_w = int(in_hw[0]), int(in_hw[1])
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    if in_h <= 0 or in_w <= 0 or out_h <= 0 or out_w <= 0:
        raise ValueError(f"image dimensions must be positive; got in={in_hw}, out={out_hw}")
    if not (math.isfinite(render_fov_deg) and 0.0 < render_fov_deg < 180.0):
        raise ValueError(f"render_fov_deg must be in (0, 180); got {render_fov_deg!r}")

    f_t, f_scalar = _as_batch_param(f, "f")
    k1_t, k1_scalar = _as_batch_param(k1, "k1")
    if not f_scalar and not k1_scalar and f_t.shape[0] != k1_t.shape[0]:
        raise ValueError(
            f"f and k1 batch sizes must match; got {f_t.shape[0]} and {k1_t.shape[0]}"
        )
    batch = 1 if (f_scalar and k1_scalar) else max(f_t.shape[0], k1_t.shape[0])
    dev = torch.device(device)
    f_t = f_t.to(device=dev).expand(batch)
    k1_t = k1_t.to(device=dev).expand(batch)

    if bool((~torch.isfinite(f_t) | (f_t <= 0.0)).any()):
        raise ValueError("car lens focal length f must be finite and > 0")
    if bool((~torch.isfinite(k1_t)).any()):
        raise ValueError("car lens k1 must be finite")

    work_h, work_w = work_hw_for((in_h, in_w), (out_h, out_w))
    calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    f_b = f_t.to(dtype=calc_dtype).view(batch, 1, 1)
    k1_b = k1_t.to(dtype=calc_dtype).view(batch, 1, 1)

    # Pixel centres expressed in 640x480 reference pixels with square pixels
    # (exact image centre at (W/2, H/2) -> exact 4-way quadrant symmetry).
    scale_ref = REF_HEIGHT / float(work_h)
    dv = ((torch.arange(work_h, device=dev, dtype=calc_dtype) + 0.5) - 0.5 * work_h) * scale_ref
    du = ((torch.arange(work_w, device=dev, dtype=calc_dtype) + 0.5) - 0.5 * work_w) * scale_ref

    # Solve only the top-left quadrant and mirror to all four quadrants (4x less work).
    qh = (work_h + 1) // 2
    qw = (work_w + 1) // 2
    gy_q, gx_q = torch.meshgrid(dv[:qh], du[:qw], indexing="ij")
    r_q = torch.hypot(gx_q, gy_q)
    t_q = _solve_ray_angle(r_q.unsqueeze(0) / f_b, k1_b)
    safe_r_q = r_q.clamp(min=1e-12).unsqueeze(0)
    rg_q = torch.where(r_q.unsqueeze(0) > 1e-12, torch.tan(t_q) / safe_r_q, 1.0 / f_b)

    rg_h = torch.cat([rg_q, rg_q[:, : work_h // 2].flip(1)], dim=1)
    radial_gain = torch.cat([rg_h, rg_h[:, :, : work_w // 2].flip(2)], dim=2)

    x_cam = du.view(1, 1, work_w) * radial_gain
    y_cam = dv.view(1, work_h, 1) * radial_gain

    tan_half_v = math.tan(math.radians(render_fov_deg) / 2.0)
    aspect_in = float(in_w) / float(in_h)
    gx = x_cam / (aspect_in * tan_half_v)
    gy = y_cam / tan_half_v

    max_x = float(gx.abs().max().item())
    max_y = float(gy.abs().max().item())
    if max_x > 1.0 + _EDGE_TOL or max_y > 1.0 + _EDGE_TOL:
        req_tan = max(
            float(y_cam.abs().max().item()),
            float(x_cam.abs().max().item()) / aspect_in,
        )
        req_fov = 2.0 * math.degrees(math.atan(req_tan))
        raise ValueError(
            f"render_fov_deg={render_fov_deg:.2f} deg is too narrow for car lens "
            f"(f_min={float(f_t.min().item()):.1f}, k1_min={float(k1_t.min().item()):.3f}): "
            f"output pixels reach ({max_x:.4f}, {max_y:.4f}) > 1.0 in pinhole NDC; "
            f"need at least {req_fov:.2f} deg vertical FOV"
        )

    return torch.stack((gx, gy), dim=-1).to(dtype=dtype).contiguous()


def _get_cached_grid(
    in_hw: tuple[int, int],
    out_hw: tuple[int, int],
    render_fov_deg: float,
    f: float | torch.Tensor,
    k1: float | torch.Tensor,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a precomputed sampling grid, rebuilding only when inputs change."""
    f_is_tensor = isinstance(f, torch.Tensor) and f.ndim > 0
    k1_is_tensor = isinstance(k1, torch.Tensor) and k1.ndim > 0
    if not f_is_tensor and not k1_is_tensor:
        fv = float(f.item()) if isinstance(f, torch.Tensor) else float(f)
        kv = float(k1.item()) if isinstance(k1, torch.Tensor) else float(k1)
        key = ("scalar", in_hw, out_hw, float(render_fov_deg), fv, kv, str(device), dtype)
        entry = _GRID_CACHE.get(key)
        if entry is not None:
            _GRID_CACHE.move_to_end(key)
            _CACHE_STATS["hits"] += 1
            return entry.grid
        _CACHE_STATS["misses"] += 1
        grid = build_lens_grid(
            in_hw, out_hw, render_fov_deg, fv, kv, device=device, dtype=dtype
        )
        _GRID_CACHE[key] = _GridEntry(grid=grid, f_val=fv, k1_val=kv)
    else:
        key = ("batch", in_hw, out_hw, float(render_fov_deg), batch, str(device), dtype)
        entry = _GRID_CACHE.get(key)
        f_id = id(f) if isinstance(f, torch.Tensor) else None
        f_ver = getattr(f, "_version", None) if isinstance(f, torch.Tensor) else None
        k1_id = id(k1) if isinstance(k1, torch.Tensor) else None
        k1_ver = getattr(k1, "_version", None) if isinstance(k1, torch.Tensor) else None
        if entry is not None:
            same_obj = (
                f_id is not None and f_id == entry.f_id and f_ver == entry.f_ver
                and k1_id is not None and k1_id == entry.k1_id and k1_ver == entry.k1_ver
            )
            if same_obj:
                _GRID_CACHE.move_to_end(key)
                _CACHE_STATS["hits"] += 1
                return entry.grid
            f_t, _ = _as_batch_param(f, "f")
            k1_t, _ = _as_batch_param(k1, "k1")
            f_cmp = f_t.to(device=device).expand(batch)
            k1_cmp = k1_t.to(device=device).expand(batch)
            if (
                isinstance(entry.f_val, torch.Tensor)
                and isinstance(entry.k1_val, torch.Tensor)
                and torch.equal(f_cmp, entry.f_val)
                and torch.equal(k1_cmp, entry.k1_val)
            ):
                entry.f_id, entry.f_ver = f_id, f_ver
                entry.k1_id, entry.k1_ver = k1_id, k1_ver
                _GRID_CACHE.move_to_end(key)
                _CACHE_STATS["hits"] += 1
                return entry.grid
        _CACHE_STATS["misses"] += 1
        grid = build_lens_grid(
            in_hw, out_hw, render_fov_deg, f, k1, device=device, dtype=dtype
        )
        f_t, _ = _as_batch_param(f, "f")
        k1_t, _ = _as_batch_param(k1, "k1")
        _GRID_CACHE[key] = _GridEntry(
            grid=grid,
            f_val=f_t.to(device=device).expand(batch).clone(),
            k1_val=k1_t.to(device=device).expand(batch).clone(),
            f_id=f_id,
            f_ver=f_ver,
            k1_id=k1_id,
            k1_ver=k1_ver,
        )

    while len(_GRID_CACHE) > _MAX_GRID_CACHE:
        _GRID_CACHE.popitem(last=False)
    return _GRID_CACHE[key].grid


def apply_car_lens(
    img: torch.Tensor,
    render_fov_deg: float,
    f: float | torch.Tensor = NOMINAL_F_PX,
    k1: float | torch.Tensor = NOMINAL_K1,
    *,
    out_hw: tuple[int, int] | None = None,
    grid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Remap pinhole frames ``(B, C, H, W)`` through the car's fisheye lens.

    Reuses a precomputed sampling grid when parameters do not change, refuses
    out-of-frame lookups instead of smearing edges, and antialiases shrinks.

    Args:
        img: Pinhole float image batch ``(B, C, H, W)``.
        render_fov_deg: Vertical FOV of ``img`` in degrees.
        f: Focal length(s) in pixels at 640x480 (scalar or ``(B,)`` tensor).
        k1: Radial distortion coefficient(s) (scalar or ``(B,)`` tensor).
        out_hw: Output ``(H_out, W_out)``; defaults to ``(H, W)`` of ``img``.
        grid: Optional precomputed grid from :func:`build_lens_grid`.

    Returns:
        Lens-remapped tensor of shape ``(B, C, H_out, W_out)``.

    Raises:
        ValueError: If ``img`` is not 4D, batch sizes mismatch, or any output
            pixel would sample outside ``img``.
    """
    if img.ndim != 4:
        raise ValueError(f"img must have shape (B, C, H, W); got {tuple(img.shape)}")
    batch, _, in_h, in_w = img.shape
    out_h, out_w = (in_h, in_w) if out_hw is None else (int(out_hw[0]), int(out_hw[1]))
    work_h, work_w = work_hw_for((in_h, in_w), (out_h, out_w))

    if grid is None:
        if isinstance(f, torch.Tensor) and f.ndim == 1 and f.shape[0] != batch:
            raise ValueError(f"f length {f.shape[0]} does not match batch size {batch}")
        if isinstance(k1, torch.Tensor) and k1.ndim == 1 and k1.shape[0] != batch:
            raise ValueError(f"k1 length {k1.shape[0]} does not match batch size {batch}")
        grid = _get_cached_grid(
            (in_h, in_w), (out_h, out_w), render_fov_deg, f, k1,
            batch, img.device, img.dtype,
        )
    else:
        if grid.shape[1:] != (work_h, work_w, 2) or grid.shape[0] not in (1, batch):
            raise ValueError(
                f"grid shape {tuple(grid.shape)} incompatible with batch={batch}, "
                f"work_hw={(work_h, work_w)}"
            )

    if grid.shape[0] == 1 and batch > 1:
        grid = grid.expand(batch, -1, -1, -1)

    src = (
        F.interpolate(img, size=(work_h, work_w), mode="area")
        if (in_h > work_h or in_w > work_w)
        else img
    )
    warped = F.grid_sample(
        src, grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    if (work_h, work_w) != (out_h, out_w):
        return F.interpolate(warped, size=(out_h, out_w), mode="area")
    return warped
