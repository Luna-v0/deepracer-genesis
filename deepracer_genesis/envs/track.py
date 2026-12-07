"""Track registry: waypoint geometry and mesh paths for DeepRacer tracks."""

import math
import os
from collections.abc import Sequence

import numpy as np
import torch

from deepracer_genesis import ASSETS_DIR

# name -> (mesh, route npy, optional field-overlay mesh) relative to assets/.
# The overlay replaces ground submeshes whose alpha-textured materials the
# Madrona batch renderer renders transparent (background bleed-through).
TRACKS = {
    "reinvent_base": ("tracks/reinvent/reinvent_base.dae", "routes/reinvent_base.npy",
                      "tracks/reinvent/field.dae"),
    "reInvent2019_track": ("tracks/reInvent2019_track/reInvent2019_track.dae",
                           "routes/reInvent2019_track.npy", None),
    "2022_reinvent_champ": ("tracks/2022_reinvent_champ/2022_reinvent_champ.dae",
                            "routes/2022_reinvent_champ.npy", None),
}

# generated tracks (official routes with procedural meshes, custom-designed
# tracks) are discovered on import — see tools/track_builder.py
_GENERATED = os.path.join(ASSETS_DIR, "tracks", "generated")
if os.path.isdir(_GENERATED):
    for _name in sorted(os.listdir(_GENERATED)):
        _d = os.path.join(_GENERATED, _name)
        if os.path.exists(os.path.join(_d, "route.npy")) and _name not in TRACKS:
            _rel = os.path.relpath(_d, ASSETS_DIR)
            TRACKS[_name] = (f"{_rel}/track.obj", f"{_rel}/route.npy", None)

# A segment shorter than this has no usable direction (see load_route).
_MIN_SEG_M = 1e-3


def load_route(path: str) -> np.ndarray:
    """Load a route ``.npy``, dropping the closing repeat and degenerate waypoints.

    A waypoint coincident with its successor has no direction to face.

    Args:
        path: Path to a route ``.npy`` of ``[cx, cy, ix, iy, ox, oy]`` rows.

    Returns:
        The ``(W, 6)`` float32 waypoint array after both drops.
    """
    wps = np.load(path).astype(np.float32)
    # AWS routes commonly repeat the first waypoint at the end; drop it.
    if np.allclose(wps[0, :2], wps[-1, :2], atol=1e-6):
        wps = wps[:-1]
    # 54 of the 62 shipped routes also repeat one mid-loop, and a zero-length
    # segment has no direction: arctan2(0, 0) poisons yaw, then curvature.
    step = np.roll(wps[:, :2], -1, axis=0) - wps[:, :2]
    return wps[np.linalg.norm(step, axis=1) >= _MIN_SEG_M]


def route_half_width(route: np.ndarray) -> np.ndarray:
    """Physical half track width per waypoint, in metres (numpy, for tooling).

    Mean distance from the centre waypoint to the inner and to the outer border
    polyline. Use this instead of ``0.5 * |outer[i] - inner[i]|``: in a corner
    those two border points are not opposite each other, and that formula reads
    up to 2.5x too wide (China_track 0.837 m against a real 0.330 m).

    Args:
        route: ``(W, 6)`` array of ``[cx, cy, ix, iy, ox, oy]`` rows.

    Returns:
        ``(W,)`` half width per waypoint.
    """
    centre, inner, outer = route[:, 0:2], route[:, 2:4], route[:, 4:6]

    def dist_to_poly(points, poly):
        ab = np.roll(poly, -1, axis=0) - poly
        ap = points[:, None, :] - poly[None, :, :]
        t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0.0, 1.0)
        proj = poly[None] + t[..., None] * ab[None]
        return np.linalg.norm(points[:, None, :] - proj, axis=-1).min(axis=1)

    hw = 0.5 * (dist_to_poly(centre, inner) + dist_to_poly(centre, outer))
    # Where a tight bend folds the inner border over itself (centreline radius
    # below half the road width) the nearest-point distance dips for a few
    # waypoints before the geometry recovers: red_star_open 0.49 against 0.53,
    # thunder_hill_open 0.51 against 0.53. The road is locally constant width,
    # so take a small window maximum -- it repairs the dip and does not move a
    # good waypoint (China/Oval/New_York stay within 4 mm of constant).
    return np.maximum.reduce([np.roll(hw, k) for k in range(-2, 3)])


#: Default locality window (border segments per side) for route_half_width_local.
#: Sized from measurement (scripts/compare_width_definitions.py): the globally
#: nearest border segment lags/leads the waypoint index by at most 7 on the 14
#: eval tracks and 11 over all 299 shipped routes, while a different arm of a
#: hairpin or crossing is O(W/2) indices away. 11 therefore keeps every shipped
#: route bit-identical to the whole-polyline minimum and still excludes other arms.
LOCAL_WIDTH_WINDOW = 11


def route_half_width_local(route: np.ndarray, window: int | None = LOCAL_WIDTH_WINDOW) -> np.ndarray:
    """Physical half width per waypoint from the LOCAL border segments (numpy).

    Like :func:`route_half_width`, but each side's distance is the minimum over
    the border segments within ``window`` indices of the waypoint (circular), so
    a different stretch of road that comes close in space cannot shrink the
    width; the same +/-2 window maximum repairs the tight-bend fold dip.

    Args:
        route: ``(W, 6)`` array of ``[cx, cy, ix, iy, ox, oy]`` rows.
        window: Border segments per side around each waypoint; ``None`` or
            >= W searches the whole polyline (equals route_half_width).

    Returns:
        ``(W,)`` half width per waypoint, in metres.
    """
    centre, inner, outer = route[:, 0:2], route[:, 2:4], route[:, 4:6]
    hw = 0.5 * (_np_local_polyline_dist(centre, inner, window)
                + _np_local_polyline_dist(centre, outer, window))
    return np.maximum.reduce([np.roll(hw, k) for k in range(-2, 3)])


def _np_local_polyline_dist(points: np.ndarray, poly: np.ndarray,
                            window: int | None) -> np.ndarray:
    """Distance to the nearest closed-polyline segment within +/-window indices."""
    ab = np.roll(poly, -1, axis=0) - poly
    ap = points[:, None, :] - poly[None, :, :]
    t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0.0, 1.0)
    proj = poly[None] + t[..., None] * ab[None]
    d = np.linalg.norm(points[:, None, :] - proj, axis=-1)
    if window is not None:
        W = len(poly)
        idx = np.arange(W)
        gap = np.abs(idx[None, :] - idx[:, None])
        gap = np.minimum(gap, W - gap)
        d = np.where(gap <= window, d, np.inf)
    return d.min(axis=1)


def _point_polyline_dist(points: torch.Tensor, poly: torch.Tensor) -> torch.Tensor:
    """Distance from each point ``(P, 2)`` to the closed polyline through ``poly`` ``(Q, 2)``."""
    ab = torch.roll(poly, -1, dims=0) - poly
    ap = points[:, None, :] - poly[None, :, :]
    t = ((ap * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)[None]).clamp(0.0, 1.0)
    proj = poly[None] + t[..., None] * ab[None]
    return (points[:, None, :] - proj).norm(dim=-1).min(dim=1).values


def _local_side_dist(points: torch.Tensor, poly: torch.Tensor,
                     window: int | None) -> torch.Tensor:
    """Distance to the nearest border segment within +/-window indices of each point.

    Same per-segment distance math as :func:`_point_polyline_dist`, restricted
    to a circular index window; ``window=None`` (or >= W) searches the whole
    polyline. When the whole-polyline nearest segment lies inside the window
    the result equals _point_polyline_dist exactly.
    """
    ab = torch.roll(poly, -1, dims=0) - poly
    ap = points[:, None, :] - poly[None, :, :]
    t = ((ap * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)[None]).clamp(0.0, 1.0)
    proj = poly[None] + t[..., None] * ab[None]
    d = (points[:, None, :] - proj).norm(dim=-1)
    if window is not None:
        W = poly.shape[0]
        idx = torch.arange(W, device=poly.device)
        gap = (idx[None, :] - idx[:, None]).abs()
        gap = torch.minimum(gap, W - gap)
        d = torch.where(gap <= window, d, torch.inf)
    return d.min(dim=1).values


class Track:
    """Per-variant track geometry container (centerline + derived quantities).

    A plain geometry holder: :class:`MultiTrack` reads these tensors to build
    its padded batched view and owns all the actual queries (localize /
    lookahead / spawn). ``Track`` carries no query methods of its own.

    Attributes:
        name: track identifier used to look up assets.
        mesh_path: filesystem path to the track mesh.
        field_path: path to the field-overlay mesh, or None.
        obj_path: OBJ mesh path for renderers that can't read DAE.
        device: torch device holding the geometry tensors.
        center: centerline waypoint positions.
        half_width: half of the track width at each waypoint.
        n_wps: number of waypoints.
        tangent: unit vector along the driving direction per waypoint.
        normal: left normal of the tangent per waypoint.
        track_yaw: heading of the centerline per waypoint.
        cum_len: cumulative arclength at each waypoint.
        total_len: total centerline length.
        curvature: signed curvature per waypoint (legacy segment definition
            unless vertex_curvature is set).
        half_width_true: whole-polyline physical half width, fold-dip repaired.
        half_width_local: local-window physical half width, fold-dip repaired;
            the source of half_width (bit-identical to half_width_true on all
            shipped routes).
        width_window: locality window in border-segment indices; None searches
            the whole polyline (the pre-follow-up definition).
        vertex_curvature: whether curvature uses the opt-in vertex-centred
            definition (default False keeps the legacy array bit-identical).
    """

    def __init__(self, name: str, device: torch.device | str, *,
                 vertex_curvature: bool = False,
                 width_window: int | None = LOCAL_WIDTH_WINDOW):
        """Load the route for ``name`` and derive the geometry tensors."""
        mesh_rel, route_rel, field_rel = TRACKS[name]
        self.name = name
        self.mesh_path = os.path.join(ASSETS_DIR, mesh_rel)
        self.field_path = os.path.join(ASSETS_DIR, field_rel) if field_rel else None
        # OBJ conversion (same geometry/textures) for renderers that can't read DAE (Nyx);
        # generated tracks are OBJ already
        if self.mesh_path.endswith(".obj"):
            self.obj_path = self.mesh_path
        else:
            base = os.path.basename(mesh_rel).rsplit(".", 1)[0]
            self.obj_path = os.path.join(os.path.dirname(self.mesh_path), "obj", base + ".obj")
        self.device = device

        wps = load_route(os.path.join(ASSETS_DIR, route_rel))

        center = torch.tensor(wps[:, 0:2], device=device)
        inner = torch.tensor(wps[:, 2:4], device=device)
        outer = torch.tensor(wps[:, 4:6], device=device)

        self.center = center                                   # (W, 2)
        # Road half width. The old rulebook formula, half the distance between the
        # outer and inner border points *of the same index*, is only right where
        # those three points are collinear on the normal; in a corner they are not,
        # so it reads up to 2.5x too wide (China_track 0.837 m against a real
        # 0.330 m). It feeds the reward (centered, off_track), the observation
        # (lateral/half_width) and the termination, so the computed width has to be
        # the physical one: the distance from the centre to each border polyline.
        # Verified against a ray-cast of the centreline normal: <= 7 mm on the 11
        # eval tracks where that ray reaches a border (<= 13 mm on H_track).
        self.half_width_rule = 0.5 * (outer - inner).norm(dim=1)    # (W,), kept for tools/tests
        self.half_width_true = 0.5 * (_point_polyline_dist(center, inner)
                                      + _point_polyline_dist(center, outer))
        # Locality guard (2026-11-15 follow-up): the whole-polyline minimum above
        # is right wherever the road does not come near itself, but on a track
        # whose two borders approach each other (a tight hairpin, a crossing) it
        # can pick the OTHER stretch and under-report the width. half_width_local
        # minimizes over the border segments within width_window indices of the
        # waypoint instead. The window covers the measured index drift (<=7 on the
        # 14 eval tracks, <=11 over all shipped routes), so on every shipped route
        # it is bit-identical to half_width_true; it only diverges where a far
        # stretch would otherwise win. See scripts/compare_width_definitions.py.
        self.width_window = width_window
        self.half_width_local = 0.5 * (_local_side_dist(center, inner, width_window)
                                       + _local_side_dist(center, outer, width_window))
        # A tight bend (centreline radius below half the road width) folds the
        # inner border over itself, and the nearest-point distance dips for a few
        # waypoints (red_star_open 0.49 against 0.53, thunder_hill 0.51 against
        # 0.53). The road is locally constant width, so take a window maximum.
        self.half_width_true = torch.stack([torch.roll(self.half_width_true, k)
                                            for k in range(-2, 3)]).max(dim=0).values
        self.half_width_local = torch.stack([torch.roll(self.half_width_local, k)
                                             for k in range(-2, 3)]).max(dim=0).values
        # Default switches to the local (robust) definition; on every shipped
        # route it equals the whole-polyline value bit-for-bit (tests pin this).
        self.half_width = self.half_width_local                 # (W,)
        # Termination reads its own copy so a caller can widen the rulebook without
        # moving the halt line (track_width_scale, evaluation protocols).
        self.half_width_term = self.half_width
        self.n_wps = center.shape[0]

        nxt = torch.roll(center, -1, dims=0)
        seg = nxt - center
        seg_len = seg.norm(dim=1).clamp(min=1e-6)
        self.tangent = seg / seg_len[:, None]                  # (W, 2), points along driving direction
        # left normal of the tangent: positive lateral offset = left of center
        self.normal = torch.stack([-self.tangent[:, 1], self.tangent[:, 0]], dim=1)
        self.track_yaw = torch.atan2(self.tangent[:, 1], self.tangent[:, 0])
        self.cum_len = torch.cat([torch.zeros(1, device=device), seg_len.cumsum(0)[:-1]])  # (W,)
        self.total_len = seg_len.sum()
        # signed curvature per waypoint: d(yaw)/ds in waypoint order
        # (+ = left turn when driving in waypoint order)
        dyaw = torch.remainder(torch.roll(self.track_yaw, -1) - self.track_yaw
                               + math.pi, 2 * math.pi) - math.pi
        self.curvature = dyaw / seg_len                        # (W,)
        self.vertex_curvature = bool(vertex_curvature)
        if vertex_curvature:
            # Opt-in vertex-centred curvature (2026-11-15 follow-up, default OFF).
            # The legacy line above divides the turn at vertex i+1 by segment i's
            # length and reports it for segment i, which over-permits speed where
            # waypoint spacing varies (p95 speed error 0.74-1.97 m/s, always
            # permissive). The vertex-centred definition assigns the turn at
            # vertex i to the road around vertex i: wrap(yaw[i]-yaw[i-1]) over the
            # mean of the two segments meeting there. Opt-in only — flipping it
            # changes every trained checkpoint's speed limits and the exported
            # ONNX graph, so the default path stays bit-identical (tests pin it).
            dyaw_v = torch.remainder(self.track_yaw - torch.roll(self.track_yaw, 1)
                                     + math.pi, 2 * math.pi) - math.pi
            self.curvature = dyaw_v / (0.5 * (torch.roll(seg_len, 1) + seg_len))


def grid_offsets(n_variants: int, spacing: float,
                 device: torch.device | str) -> torch.Tensor:
    """World-XY offset per variant on a near-square grid (Part O tiling).

    Zero/degenerate spacing yields all-zero offsets (no tiling).

    Args:
        n_variants: Number of track variants.
        spacing: Metres between tiles; <=0 disables tiling.
        device: Torch device for the returned tensor.

    Returns:
        A ``(n_variants, 2)`` tensor of per-variant world-XY offsets.
    """
    if spacing <= 0 or n_variants <= 1:
        return torch.zeros(n_variants, 2, device=device)
    cols = int(math.ceil(math.sqrt(n_variants)))
    idx = torch.arange(n_variants, device=device)
    col = (idx % cols).float()
    row = torch.div(idx, cols, rounding_mode="floor").float()
    return torch.stack([col * spacing, row * spacing], dim=1)


def balanced_variant_mapping(n_variants: int, n_envs: int,
                             device: torch.device | str) -> torch.Tensor:
    """Map variants to envs in contiguous blocks, matching Genesis morph assignment."""
    if n_envs >= n_variants:
        base, extra = divmod(n_envs, n_variants)
        sizes = [base + 1] * extra + [base] * (n_variants - extra)
        return torch.repeat_interleave(
            torch.arange(n_variants, device=device),
            torch.tensor(sizes, device=device))
    return torch.arange(n_envs, device=device)


class MultiTrack:
    """Batched geometry queries across per-env track variants, padded to a common length.

    Attributes:
        tracks: per-variant Track objects.
        names: track names in variant order.
        device: torch device holding the geometry tensors.
        variant_idx: per-env variant assignment.
        center: padded centerline positions per variant.
        tangent: padded driving-direction tangents per variant.
        normal: padded left normals per variant.
        track_yaw: padded centerline headings per variant.
        cum_len: padded cumulative arclengths per variant.
        curvature: padded signed curvature per variant.
        half_width: padded half track widths per variant.
        half_width_local: padded local-window half widths per variant.
        n_wps_v: waypoint count per variant.
        total_len_v: total length per variant.
        mesh_paths: mesh path per variant.
        obj_paths: OBJ mesh path per variant.
        total_len_env: total track length per env.
        n_wps_env: waypoint count per env.
    """

    def __init__(self, names: Sequence[str], num_envs: int,
                 device: torch.device | str, grid_spacing: float = 0.0, *,
                 vertex_curvature: bool = False,
                 width_window: int | None = LOCAL_WIDTH_WINDOW):
        """Build the padded batched view over the named track variants."""
        self.tracks = [Track(n, device, vertex_curvature=vertex_curvature,
                             width_window=width_window) for n in names]
        self.names = list(names)
        self.device = device
        self.variant_idx = balanced_variant_mapping(len(self.tracks), num_envs, device)  # (N,)

        W = max(t.n_wps for t in self.tracks)
        V = len(self.tracks)

        # Part O spatial tiling: each variant is translated to its own world
        # tile so a camera env sees only its home track. Applied to ABSOLUTE
        # fields only (waypoint centers below, spawn positions in spawn_pose);
        # tangent/normal/half_width/cum_len/curvature are local/differential and
        # therefore offset-invariant. grid_spacing=0 -> all-zero -> no tiling.
        self.grid_spacing = grid_spacing
        self.variant_offset = grid_offsets(V, grid_spacing, device)   # (V, 2)

        def pad(attr, fill):
            """Copy each variant's ``attr`` tensor into the padded (V, W, ...) batch."""
            out = torch.full((V, W, *getattr(self.tracks[0], attr).shape[1:]), fill, device=device)
            for v, t in enumerate(self.tracks):
                out[v, : t.n_wps] = getattr(t, attr)
            return out

        self.center = pad("center", float("inf"))         # (V, W, 2)
        # translate each variant's real waypoints onto its tile (padding stays
        # +inf: inf + finite = inf, and localize relies on +inf padding to never
        # win the nearest-waypoint argmin)
        for v, t in enumerate(self.tracks):
            self.center[v, : t.n_wps] += self.variant_offset[v]
        self.tangent = pad("tangent", 0.0)
        self.normal = pad("normal", 0.0)
        self.track_yaw = pad("track_yaw", 0.0)
        self.cum_len = pad("cum_len", float("inf"))   # +inf pad keeps rows sorted
        self.curvature = pad("curvature", 0.0)
        self.half_width = pad("half_width", 1.0)
        self.half_width_term = pad("half_width_term", 1.0)
        self.half_width_local = pad("half_width_local", 1.0)
        self.n_wps_v = torch.tensor([t.n_wps for t in self.tracks], device=device)
        self.total_len_v = torch.stack([t.total_len for t in self.tracks])
        self.mesh_paths = [t.mesh_path for t in self.tracks]
        self.obj_paths = [t.obj_path for t in self.tracks]

        # per-env views
        self._ev = self.variant_idx
        self.total_len_env = self.total_len_v[self._ev]     # (N,)
        self.n_wps_env = self.n_wps_v[self._ev]

    @property
    def total_len(self):
        """Per-env track length ``(N,)``; broadcastable for the env's lap wrap."""
        return self.total_len_env

    def localize(self, pos_xy: torch.Tensor,
                 envs_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Localize each env's position against its own variant's centerline.

        Nearest-waypoint search over the tile-offset centers; at a track pinch
        the nearest waypoint by distance can sit far away in waypoint index,
        so the localized arclength can jump (see :func:`rules.lap_progress`).

        Args:
            pos_xy: ``(N, 2)`` world-frame positions to localize.
            envs_idx: Optional subset of env indices; None means all, in order.

        Returns:
            Per-env dict with keys ``wp_idx``, ``lateral``, ``half_width``,
            ``half_width_term``, ``half_width_local``, ``progress_m`` (wrapped
            arclength) and ``track_yaw``.
        """
        ev = self._ev if envs_idx is None else self._ev[envs_idx]
        C = self.center[ev]                                  # (N, W, 2)
        d = (C - pos_xy[:, None, :]).norm(dim=2)
        wp_idx = d.argmin(dim=1)
        ar = torch.arange(len(ev), device=self.device)
        c = C[ar, wp_idx]
        t = self.tangent[ev, wp_idx]
        n = self.normal[ev, wp_idx]
        rel = pos_xy - c
        lateral = (rel * n).sum(dim=1)
        along = (rel * t).sum(dim=1)
        L = self.total_len_v[ev]
        progress_m = torch.remainder(self.cum_len[ev, wp_idx] + along, L)
        return {
            "wp_idx": wp_idx,
            "lateral": lateral,
            "half_width": self.half_width[ev, wp_idx],
            "half_width_term": self.half_width_term[ev, wp_idx],
            "half_width_local": self.half_width_local[ev, wp_idx],
            "progress_m": progress_m,
            "track_yaw": self.track_yaw[ev, wp_idx],
        }

    def lookahead(self, wp_idx: torch.Tensor, k: int, stride: int = 2,
                  dir_sign: torch.Tensor | None = None) -> torch.Tensor:
        """Indices of the k upcoming waypoints per env, (N, k); `dir_sign` (N,) of +/-1 reverses walk direction.

        CAUTION: index-based, so the horizon in meters is k*stride*spacing and
        waypoint spacing varies ~48x across tracks (P1) — feature code uses
        the arclength-based :meth:`lookahead_points_m` instead.
        """
        offs = torch.arange(1, k + 1, device=self.device) * stride
        offs = offs[None, :]
        if dir_sign is not None:
            offs = offs * dir_sign[:, None].long()
        return torch.remainder(wp_idx[:, None] + offs, self.n_wps_env[:, None])

    def lookahead_points_m(self, progress_m, distances, dir_sign=None):
        """Centerline points at fixed arclengths ahead, interpolated, (N, H, 2).

        Same searchsorted-on-``cum_len`` pattern as :meth:`curvature_ahead`,
        so the horizon in meters is track-independent (the P1 fix). Points are
        linearly interpolated along the waypoint tangent, which also bridges
        coarse segments (e.g. ``Straight_track``'s 5.7 m closing hop).

        Args:
            progress_m (torch.Tensor): (N,) current arc position of each env.
            distances (Sequence[float] | torch.Tensor): (H,) meters ahead (in each env's own driving direction)
                at which to sample.
            dir_sign (torch.Tensor | None): (N,) of +/-1; reversed envs sample backwards along the
                waypoint order.

        Returns:
            (N, H, 2) world-frame centerline points.
        """
        d = torch.as_tensor(distances, device=self.device, dtype=progress_m.dtype)
        sign = torch.ones_like(progress_m) if dir_sign is None else dir_sign
        s = torch.remainder(progress_m[:, None] + sign[:, None] * d[None, :],
                            self.total_len_env[:, None])       # (N, H)
        rows = self.cum_len[self._ev]                           # (N, W), inf-padded
        idx = (torch.searchsorted(rows, s.contiguous()) - 1).clamp(min=0)
        idx = torch.minimum(idx, (self.n_wps_env[:, None] - 1).long())
        ev = self._ev[:, None].expand_as(idx)
        along = (s - torch.gather(rows, 1, idx)).unsqueeze(-1)  # (N, H, 1)
        return self.center[ev, idx] + self.tangent[ev, idx] * along

    def curvature_ahead(self, progress_m, distances, dir_sign=None):
        """Signed track curvature sampled at fixed arclengths ahead.

        Args:
            progress_m (torch.Tensor): (N,) current arc position of each env.
            distances (Sequence[float] | torch.Tensor): (H,) meters ahead (in each env's own
                driving direction) at which to probe.
            dir_sign (torch.Tensor | None): (N,) of +/-1; reversed envs probe backwards along the
                waypoint order and see the curvature sign flipped.

        Returns:
            (N, H) curvature in 1/m, signed in the env's own driving frame
            (+ = the road bends left, from the driver's perspective).
        """
        d = torch.as_tensor(distances, device=self.device, dtype=progress_m.dtype)
        sign = torch.ones_like(progress_m) if dir_sign is None else dir_sign
        s = torch.remainder(progress_m[:, None] + sign[:, None] * d[None, :],
                            self.total_len_env[:, None])       # (N, H)
        rows = self.cum_len[self._ev]                           # (N, W), inf-padded
        idx = (torch.searchsorted(rows, s.contiguous()) - 1).clamp(min=0)
        idx = torch.minimum(idx, (self.n_wps_env[:, None] - 1).long())
        k = torch.gather(self.curvature[self._ev], 1, idx)      # (N, H)
        return k * sign[:, None]

    def lookahead_points(self, la_idx: torch.Tensor) -> torch.Tensor:
        """World-frame centerline points at the given waypoint indices.

        Args:
            la_idx: ``(N, K)`` per-env waypoint indices (e.g. from
                :meth:`lookahead`).

        Returns:
            The ``(N, K, 2)`` centerline points, tile offsets included.
        """
        ev = self._ev[:, None].expand_as(la_idx)
        return self.center[ev, la_idx]                       # (N, K, 2)

    def spawn_pose(self, env_ids: torch.Tensor, random_start: bool,
                   lateral_noise: float = 0.0,
                   yaw_noise: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a spawn pose on the centerline for each of ``env_ids``.

        Args:
            env_ids: ``(n,)`` indices of the envs to spawn.
            random_start: Sample a uniform random waypoint each; False spawns
                every env at waypoint 0.
            lateral_noise: Max metres of uniform lateral jitter off the
                centerline.
            yaw_noise: Max radians of uniform heading jitter off the track yaw.

        Returns:
            ``(pos, yaw)``: the ``(n, 2)`` world-frame spawn positions (tile
            offset included) and the ``(n,)`` spawn headings.
        """
        ev = self._ev[env_ids]
        n = len(env_ids)
        if random_start:
            wp = (torch.rand(n, device=self.device) * self.n_wps_v[ev]).long()
        else:
            wp = torch.zeros(n, dtype=torch.long, device=self.device)
        c = self.center[ev, wp]
        nml = self.normal[ev, wp]
        lat = (torch.rand(n, device=self.device) * 2 - 1) * lateral_noise
        pos = c + nml * lat[:, None]
        yaw = self.track_yaw[ev, wp] + (torch.rand(n, device=self.device) * 2 - 1) * yaw_noise
        return pos, yaw
