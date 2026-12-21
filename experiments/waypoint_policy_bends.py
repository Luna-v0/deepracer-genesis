"""Measure tight bends using geometry confined to the evaluation scorer."""

from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from deepracer_genesis.envs.track import MultiTrack

RADIUS_M = 1.5
GRID_M = 0.05
HALF_CHORD_M = 0.20
SIDES = ("left", "right")


def signed_bend_ids(center: np.ndarray) -> np.ndarray:
    """Label same-sign circular runs with circumradius strictly under 1.5 m."""
    # Rebuild arclength from the un-tiled track points in float64. Three
    # interpolated points on the polyline define the local circumcircle.
    closed = np.concatenate((center, center[:1])).astype(np.float64)
    stations = np.r_[0.0, np.linalg.norm(np.diff(closed, axis=0), axis=1).cumsum()]
    length = stations[-1]
    grid = np.linspace(0.0, length, ceil(length / GRID_M), endpoint=False)
    query = (grid[:, None] + [-HALF_CHORD_M, 0.0, HALF_CHORD_M]) % length
    x, y = (np.interp(query, stations, col) for col in closed.T)
    points = np.stack((x, y), axis=-1)
    a = points[:, 1] - points[:, 0]
    b = points[:, 2] - points[:, 1]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denom *= np.linalg.norm(a + b, axis=1)
    kappa = np.divide(2 * cross, denom, out=np.zeros_like(cross), where=denom > 0)
    side = np.where(np.abs(kappa) > 1 / RADIUS_M, np.sign(kappa), 0).astype(int)

    starts = (side != 0) & (side != np.roll(side, 1))
    ids = starts.cumsum()
    # The opening fragment of a run spanning station zero shares the final ID.
    ids[ids == 0] = max(1, ids[-1])
    return ids * side


class BendScorer:
    """Accumulate active first-episode visits and elapsed-step speed by side."""

    def __init__(self, track: MultiTrack, max_step_m: float) -> None:
        tables = [signed_bend_ids(t.center.cpu().numpy()) for t in track.tracks]
        device = track.device
        padded = np.zeros((len(tables), max(map(len, tables))), dtype=np.int64)
        for index, table in enumerate(tables):
            padded[index, : len(table)] = table
        self.ids = torch.as_tensor(padded, device=device)
        self.variant = track.variant_idx
        self.cells = torch.tensor([len(t) for t in tables], device=device)[self.variant]
        self.length = track.total_len_env.double()
        self.cell_width = self.length / self.cells
        self.max_step_m = max_step_m
        self.offsets = torch.arange(
            ceil(max_step_m / self.cell_width.min().item()) + 2, device=device
        )
        self.previous = torch.zeros_like(self.variant)
        self.passages = torch.zeros(
            (len(self.variant), len(SIDES)), dtype=torch.long, device=device
        )
        self.exits = torch.zeros_like(self.passages)
        self.step_equivalents = torch.zeros_like(self.passages, dtype=torch.float64)
        self.speed_sum = torch.zeros_like(self.step_equivalents)
        self.nonfinite = torch.zeros((), dtype=torch.long, device=device)

    def observe(
        self, station: torch.Tensor, active: torch.Tensor, info: dict[str, torch.Tensor]
    ) -> None:
        start = station.double().remainder(self.length) / self.cell_width
        half = self.length / 2
        delta = (info["progress_m"].double() - station + half) % self.length - half
        # A discontinuous localization or terminal exit cannot establish an
        # arclength path. Attribute that step to the pre-action station.
        delta = torch.where(
            (delta.abs() <= self.max_step_m) & ~info["offtrack"], delta, 0.0
        )
        travel = delta / self.cell_width
        end = start + travel
        walk = torch.where(delta < 0, -1, 1)
        index = start.floor().long()[:, None] + walk[:, None] * self.offsets
        lo = torch.maximum(start.minimum(end)[:, None], index)
        hi = torch.minimum(start.maximum(end)[:, None], index + 1)
        scale = torch.where(travel == 0, 1.0, travel.abs())
        shares = (hi - lo).clamp_min(0) / scale[:, None]
        shares = torch.where((travel == 0)[:, None], self.offsets == 0, shares)
        crosses = shares > 0
        bend = self.ids[self.variant[:, None], index % self.cells[:, None]]
        bend = bend * info["dir_sign"].long()[:, None]

        before = torch.cat((self.previous[:, None], bend[:, :-1]), dim=1)
        # At an exact boundary a reverse step can touch its starting cell
        # without traversing any part of it.
        before[:, 1:] = torch.where(
            crosses[:, :-1], before[:, 1:], self.previous[:, None]
        )
        entered = crosses & (bend != before)
        in_side = torch.stack((bend > 0, bend < 0), dim=2) & active[:, None, None]
        self.passages += (in_side & entered[:, :, None]).sum(dim=1)
        self.exits += in_side[:, 0] & info["offtrack"][:, None]
        time = (in_side * shares[:, :, None]).sum(dim=1)
        self.step_equivalents += time
        self.speed_sum += torch.where(time > 0, time * info["v_forward"][:, None], 0.0)
        self.nonfinite += (active & info["nonfinite"]).sum()
        last = torch.where(crosses, self.offsets, 0).amax(dim=1, keepdim=True)
        self.previous = bend.gather(1, last).squeeze(1)

    def record(self) -> dict:
        if self.nonfinite.item():
            raise RuntimeError("A first episode triggered the nonfinite-state guard")
        return {
            "sides": list(SIDES),
            "passages": self.passages.tolist(),
            "exits": self.exits.tolist(),
            "step_equivalents": self.step_equivalents.tolist(),
            "forward_speed_sum": self.speed_sum.tolist(),
        }
