"""Common random numbers (CRN): a replayable, per-track scenario bank.

Each environment on track T has a 0-based per-track slot and restart counter k;
its k-th episode is keyed by (seed, T, slot, k) in track-local coordinates.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

#: ``action_dr`` knobs that shape the wheel-speed target over time (ADR 0012).
START_STOP_KNOBS = (
    "throttle_accel_limit",
    "throttle_decel_limit",
    "throttle_start_delay_s",
)

#: Per-episode car-lens DR knobs (ADR 0013).
CAR_LENS_KNOBS = (
    "car_lens_f_range",
    "car_lens_k1_range",
)

#: Bumped whenever the draw order or schema changes; v1 mixed tracks with baked
#: tile offsets and no per-env slot, so v2 refuses v1 files cleanly.
SCHEMA_VERSION = 2

#: File name a bank is persisted under, beside its run's ``eval_record.json``.
BANK_FILENAME = "scenarios_{seed}.json"


def _track_tag(track: str) -> int:
    """Return a stable 32-bit integer tag for a track name."""
    digest = hashlib.sha256(track.encode()).digest()
    return int.from_bytes(digest[:4], "little")


def eval_stream_seed(seed: int, stream: str) -> int:
    """Return a deterministic 32-bit seed for one named evaluation RNG stream.

    Args:
        seed: Evaluation seed.
        stream: Stream label (e.g. ``"actuation_timing"`` or ``"holdout:Monaco"``).

    Returns:
        An unsigned 32-bit integer independent of Python hash randomization.
    """
    payload = f"{SCHEMA_VERSION}:{int(seed)}:{stream}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _seed_sequence(
    seed: int, track: str, env_slot: int, episode: int
) -> np.random.SeedSequence:
    """Return an independent SeedSequence for one ``(seed, track, slot, k)``."""
    return np.random.SeedSequence([
        SCHEMA_VERSION,
        int(seed) & 0xFFFFFFFF,
        _track_tag(track),
        int(env_slot),
        int(episode),
    ])


@dataclass(frozen=True)
class Scenario:
    """One replayable episode in track-local coordinates.

    Attributes:
        episode: Per-env restart counter ``k`` (0 = first episode, 1 = first restart).
        track: Track name the episode belongs to.
        track_index: Index of ``track`` in the bank's track tuple.
        waypoint: Centerline waypoint index the spawn sits on.
        pos_x: Track-local spawn x in metres (tile offset added at spawn).
        pos_y: Track-local spawn y in metres (tile offset added at spawn).
        yaw: Spawn heading in radians, direction flip already applied.
        direction: ``+1`` follows waypoint order, ``-1`` drives it reversed.
        dr: Per-episode DR vector, ``None`` where a knob is inactive.
        env_slot: 0-based index of this environment among those on ``track``.
    """

    episode: int
    track: str
    track_index: int
    waypoint: int
    pos_x: float
    pos_y: float
    yaw: float
    direction: int
    dr: dict
    env_slot: int = 0


@dataclass(frozen=True)
class ScenarioBank:
    """A deterministic, versioned, per-track bank of :class:`Scenario`.

    Attributes:
        seed: Seed the bank was generated from.
        episodes: Materialized entries per track.
        tracks: Track names covered by the bank, in variant order.
        entries: Materialized scenarios across all tracks.
        version: :data:`SCHEMA_VERSION` at generation time.
        env_sig: Hashable signature of the env config that shaped the draws.
    """

    seed: int
    episodes: int
    tracks: tuple
    entries: tuple
    version: int = SCHEMA_VERSION
    env_sig: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        index = {
            (e.track, int(e.env_slot), int(e.episode)): e for e in self.entries
        }
        object.__setattr__(self, "_by_key", index)

    def scenario(
        self,
        track: str,
        env_slot: int,
        episode: int,
        *,
        track_geom=None,
    ) -> Scenario:
        """Return the ``episode``-th scenario for ``env_slot`` on ``track``.

        Returns the materialized entry when present, or generates the identical
        scenario past the materialized prefix when ``track_geom`` is supplied.

        Args:
            track: Track name the environment is pinned to.
            env_slot: 0-based environment index on ``track``.
            episode: 0-based restart counter ``k`` for that environment.
            track_geom: Optional ``MultiTrack`` providing geometry for ``k``
                beyond the materialized prefix.

        Returns:
            The :class:`Scenario` for ``(track, env_slot, episode)``.

        Raises:
            ValueError: If ``track`` is not covered by this bank.
            KeyError: If the entry is beyond the materialized prefix and
                ``track_geom`` or ``env_sig`` is unavailable.
        """
        if track not in self.tracks:
            raise ValueError(
                f"track {track!r} is not in scenario bank tracks {list(self.tracks)}"
            )
        key = (track, int(env_slot), int(episode))
        hit = self._by_key.get(key)
        if hit is not None:
            return hit
        if track_geom is None or not self.env_sig:
            raise KeyError(
                f"scenario {key} is beyond the materialized bank ({self.episodes} "
                "per track) and no track geometry was provided to generate it"
            )
        geom_ti = list(track_geom.names).index(track)
        return _resolve_from_sig(
            self.seed,
            track,
            int(env_slot),
            int(episode),
            self.env_sig,
            track_geom,
            geom_ti,
        )

    def entry(self, ordinal: int) -> Scenario:
        """Return an entry by flat index on a single-track bank.

        Args:
            ordinal: 0-based flat entry index (wraps modulo ``len(entries)``).

        Returns:
            The :class:`Scenario` at ``ordinal % len(entries)``.

        Raises:
            ValueError: If called on a multi-track bank (use :meth:`scenario`).
        """
        if len(self.tracks) != 1:
            raise ValueError(
                "multi-track banks must be indexed with bank.scenario(track, slot, k)"
            )
        return self.entries[int(ordinal) % len(self.entries)]

    def to_dict(self) -> dict:
        """Return a JSON-safe dict dump used for persistence and hashing."""
        return {
            "version": self.version,
            "seed": int(self.seed),
            "episodes": int(self.episodes),
            "tracks": list(self.tracks),
            "env_sig": self.env_sig,
            "entries": [dict(e.__dict__) for e in self.entries],
        }

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonical bank dump."""
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def save(self, path: str) -> str:
        """Persist the bank as pretty-printed JSON and return the written path."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path

    @staticmethod
    def load(path: str) -> ScenarioBank:
        """Load a scenario bank written by :meth:`save`.

        Args:
            path: Path to a ``scenarios_<seed>.json`` file.

        Returns:
            The reconstructed :class:`ScenarioBank`.

        Raises:
            ValueError: If the file's schema version is not :data:`SCHEMA_VERSION`
                or the payload is malformed.
        """
        with open(path) as f:
            payload = json.load(f)
        ver = payload.get("version")
        if isinstance(ver, bool) or not isinstance(ver, int) or ver != SCHEMA_VERSION:
            raise ValueError(
                f"{path} is scenario schema v{ver}; this code requires "
                f"v{SCHEMA_VERSION} (v1 banks mixed tracks with baked tile "
                "offsets and cannot be replayed per track; regenerate the bank)"
            )
        try:
            tracks = tuple(payload["tracks"])
            raw_entries = payload["entries"]
            if any("env_slot" not in e for e in raw_entries):
                raise KeyError("env_slot")
            entries = tuple(Scenario(**e) for e in raw_entries)
            seed = int(payload["seed"])
            episodes = int(payload["episodes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"{path} is not a valid v{SCHEMA_VERSION} scenario bank: {exc}"
            ) from exc
        if any(e.track not in tracks for e in entries):
            raise ValueError(
                f"{path} contains a scenario whose track is not in {list(tracks)}"
            )
        return ScenarioBank(
            seed=seed,
            episodes=episodes,
            tracks=tracks,
            entries=entries,
            version=ver,
            env_sig=dict(payload.get("env_sig") or {}),
        )


def _draws(
    seed: int,
    track: str,
    env_slot: int,
    episode: int,
    *,
    random_start: bool,
    random_direction: bool | float,
    lateral_noise: float,
    yaw_noise: float,
    width_range: tuple,
    steer_asym: dict | None,
    latency_range: tuple | None,
    obs_noise_range: tuple | None = None,
    steer_curve_dr: dict | None = None,
    throttle_mps_range: tuple | None = None,
    throttle_deadband_range: tuple | None = None,
    start_stop: dict | None = None,
    car_lens_dr: dict | None = None,
) -> dict:
    """Draw one ``(track, env_slot, episode)`` tuple's spawn and DR values."""
    g = np.random.Generator(
        np.random.PCG64(_seed_sequence(seed, track, env_slot, episode))
    )
    u = g.random(12)
    wp_frac = float(u[1]) if random_start else 0.0
    lat = (2.0 * u[2] - 1.0) * float(lateral_noise)
    yaw = (2.0 * u[3] - 1.0) * float(yaw_noise)
    flip_p = (
        (0.5 if random_direction else 0.0)
        if isinstance(random_direction, bool)
        else float(random_direction)
    )
    direction = -1 if (flip_p > 0.0 and u[4] < flip_p) else 1
    lo, hi = width_range
    dr: dict = {"track_width_scale": float(lo + (hi - lo) * u[5])}
    if steer_asym is not None:
        rlo, rhi = steer_asym["ratio_range"]
        # Log-uniform, matching randomization.steer_asym.sample_steer_asym.
        ratio = float(np.exp(np.log(rlo) + (np.log(rhi) - np.log(rlo)) * u[6]))
        trim = float(steer_asym["trim"]) * (2.0 * u[7] - 1.0)
        symmetric = bool(u[8] < steer_asym["symmetric_frac"])
        if symmetric:
            ratio, trim = 1.0, 0.0
        dr.update({"steer_ratio": ratio, "steer_trim": trim})
    else:
        dr.update({"steer_ratio": None, "steer_trim": None})
    if latency_range is not None:
        llo, lhi = latency_range
        dr["latency_ms"] = float(llo + (lhi - llo) * u[9])
    else:
        dr["latency_ms"] = None
    if obs_noise_range is not None:
        olo, ohi = obs_noise_range
        dr["obs_noise"] = float(olo + (ohi - olo) * u[10])
    if (
        steer_curve_dr is not None
        or throttle_mps_range is not None
        or throttle_deadband_range is not None
    ):
        u2 = g.random(5)
        if steer_curve_dr is not None:
            l0, l1 = steer_curve_dr["left_gain"]
            r0, r1 = steer_curve_dr["right_gain"]
            o0, o1 = steer_curve_dr["offset_deg"]
            dr["steer_curve_left_gain"] = float(l0 + (l1 - l0) * u2[0])
            dr["steer_curve_right_gain"] = float(r0 + (r1 - r0) * u2[1])
            dr["steer_curve_offset_deg"] = float(o0 + (o1 - o0) * u2[2])
        if throttle_mps_range is not None:
            m0, m1 = throttle_mps_range
            dr["throttle_mps"] = float(m0 + (m1 - m0) * u2[3])
        if throttle_deadband_range is not None:
            d0, d1 = throttle_deadband_range
            dr["throttle_deadband"] = float(d0 + (d1 - d0) * u2[4])
    if start_stop:
        # a third block, drawn only when a start/stop knob is set, so every
        # older bank keeps its draws (ADR 0012)
        u3 = g.random(len(START_STOP_KNOBS))
        for i, name in enumerate(START_STOP_KNOBS):
            if name in start_stop:
                lo, hi = start_stop[name]
                dr[name] = float(lo + (hi - lo) * u3[i])
    if car_lens_dr:
        # a fourth block, drawn only when a car-lens range is set, so every
        # older bank keeps its draws (ADR 0013)
        u4 = g.random(2)
        if "f" in car_lens_dr:
            f0, f1 = car_lens_dr["f"]
            dr["car_lens_f"] = float(f0 + (f1 - f0) * u4[0])
        if "k1" in car_lens_dr:
            k0, k1 = car_lens_dr["k1"]
            dr["car_lens_k1"] = float(k0 + (k1 - k0) * u4[1])
    return {
        "wp_frac": wp_frac,
        "lateral_m": lat,
        "yaw_off_rad": yaw,
        "direction": direction,
        "dr": dr,
    }


def _obs_noise_cfg(env_cfg: dict) -> tuple[float, float] | None:
    """Return active ``(lo, hi)`` obs-noise range from ``env_cfg``, or None."""
    raw = (env_cfg.get("obs") or {}).get("obs_noise", 0.0)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        lo, hi = float(raw[0]), float(raw[1])
        return (lo, hi) if hi > 0.0 else None
    val = float(raw)
    return (val, val) if val > 0.0 else None


def _steer_asym_cfg(env_cfg: dict) -> dict | None:
    """Extract active steering-asymmetry knobs from ``env_cfg``, or None."""
    dr = env_cfg.get("action_dr", {}) or {}
    ratio = dr.get("steer_asym_ratio_range")
    trim = float(dr.get("steer_asym_trim") or 0.0)
    if not ratio and trim <= 0:
        return None
    return {
        "ratio_range": list(ratio) if ratio else [1.0, 1.0],
        "trim": trim,
        "symmetric_frac": float(dr.get("steer_asym_symmetric_frac") or 0.0),
    }


def _steer_curve_dr_cfg(env_cfg: dict) -> dict | None:
    """Extract active per-episode steer-curve DR bounds from ``env_cfg``, or None."""
    dr = env_cfg.get("action_dr", {}) or {}
    if not dr.get("steer_curve"):
        return None
    left = dr.get("steer_curve_left_gain")
    right = dr.get("steer_curve_right_gain")
    off = dr.get("steer_curve_offset_deg")
    if left is None and right is None and off is None:
        return None
    return {
        "left_gain": [float(left[0]), float(left[1])] if left is not None else [1.0, 1.0],
        "right_gain": [float(right[0]), float(right[1])] if right is not None else [1.0, 1.0],
        "offset_deg": [float(off[0]), float(off[1])] if off is not None else [0.0, 0.0],
    }


def _throttle_range_cfg(env_cfg: dict, key: str) -> tuple[float, float] | None:
    """Return active per-episode throttle DR ``(lo, hi)`` range, or None."""
    dr = env_cfg.get("action_dr", {}) or {}
    if not dr.get("throttle_scale"):
        return None
    raw = dr.get(key)
    return (float(raw[0]), float(raw[1])) if raw is not None else None


def _car_lens_dr_cfg(env_cfg: dict) -> dict | None:
    """Extract active per-episode car-lens DR ranges from ``env_cfg``, or None."""
    vis = env_cfg.get("vision") or {}
    if not vis.get("car_lens"):
        return None
    f_rng = vis.get("car_lens_f_range")
    k1_rng = vis.get("car_lens_k1_range")
    if f_rng is None and k1_rng is None:
        return None
    out: dict[str, list[float]] = {}
    if f_rng is not None:
        out["f"] = [float(f_rng[0]), float(f_rng[1])]
    if k1_rng is not None:
        out["k1"] = [float(k1_rng[0]), float(k1_rng[1])]
    return out


def _latency_range(env_cfg: dict) -> tuple[float, float] | None:
    """Return the active per-episode latency range in ms, or None."""
    dr = env_cfg.get("action_dr", {}) or {}
    lat = dr.get("latency_ms")
    jitter = float(dr.get("latency_jitter_ms") or 0.0)
    drop = float(dr.get("decision_drop") or 0.0)
    if lat is None and not jitter and not drop:
        return None
    if lat is None:
        return (0.0, 0.0)
    if isinstance(lat, (int, float)):
        return (float(lat), float(lat))
    return (float(lat[0]), float(lat[1]))


def _local_center(track_geom, ti: int, wp: int):
    """Return track-local centerline position (tile offset removed)."""
    tracks_objs = getattr(track_geom, "tracks", None)
    if tracks_objs is not None:
        return tracks_objs[ti].center[wp]
    center = track_geom.center[ti, wp]
    variant_offset = getattr(track_geom, "variant_offset", None)
    if variant_offset is not None:
        return center - variant_offset[ti]
    return center


def _resolve_from_sig(
    seed: int,
    track: str,
    env_slot: int,
    episode: int,
    env_sig: dict,
    track_geom,
    ti: int,
) -> Scenario:
    """Resolve one ``(track, env_slot, episode)`` scenario against track geometry."""
    spawn = env_sig["spawn"]
    raw_dir = spawn["random_direction"]
    rand_dir = raw_dir if isinstance(raw_dir, bool) else float(raw_dir)
    width_range = tuple(env_sig.get("track_width_scale", (1.0, 1.0)))
    asym = env_sig.get("steer_asym")
    lat = env_sig.get("latency_ms")
    lat_range = tuple(lat) if lat is not None else None
    noise = env_sig.get("obs_noise")
    noise_range = tuple(noise) if noise is not None else None
    curve_dr = env_sig.get("steer_curve_dr")
    mps = env_sig.get("throttle_mps_per_unit")
    mps_range = tuple(mps) if mps is not None else None
    db = env_sig.get("throttle_deadband_range")
    db_range = tuple(db) if db is not None else None
    start_stop = {k: tuple(v) for k, v in (env_sig.get("start_stop") or {}).items()}
    car_lens_dr = {
        k: tuple(v) for k, v in (env_sig.get("car_lens_dr") or {}).items()
    }

    d = _draws(
        seed,
        track,
        env_slot,
        episode,
        random_start=bool(spawn["random_start"]),
        random_direction=rand_dir,
        lateral_noise=float(spawn["spawn_lateral_noise"]),
        yaw_noise=float(spawn["spawn_yaw_noise"]),
        width_range=width_range,
        steer_asym=asym,
        latency_range=lat_range,
        obs_noise_range=noise_range,
        steer_curve_dr=curve_dr,
        throttle_mps_range=mps_range,
        throttle_deadband_range=db_range,
        start_stop=start_stop or None,
        car_lens_dr=car_lens_dr or None,
    )
    n_wps = int(track_geom.n_wps_v[ti])
    wp = min(int(d["wp_frac"] * n_wps), n_wps - 1)
    center = _local_center(track_geom, ti, wp)
    normal = track_geom.normal[ti, wp]
    pos = center + normal * d["lateral_m"]
    yaw = float(track_geom.track_yaw[ti, wp]) + float(d["yaw_off_rad"])
    if d["direction"] < 0:
        yaw += math.pi
    return Scenario(
        episode=int(episode),
        track=track,
        track_index=int(ti),
        waypoint=wp,
        pos_x=float(pos[0]),
        pos_y=float(pos[1]),
        yaw=yaw,
        direction=int(d["direction"]),
        dr=dict(d["dr"]),
        env_slot=int(env_slot),
    )


def build_scenario_bank(seed: int, episodes: int, env) -> ScenarioBank:
    """Materialize a per-track scenario bank for ``env``'s config and geometry.

    Each track gets at least ``max(episodes, envs_on_track)`` entries in
    track-local coordinates, ordered by ``(episode, env_slot)``.

    Args:
        seed: Evaluation or experiment seed.
        episodes: Minimum entries materialized per track (must be >= 1).
        env: A built ``DeepRacerEnv`` (or stub with ``cfg`` and ``track``).

    Returns:
        The generated :class:`ScenarioBank`.

    Raises:
        ValueError: If ``episodes < 1`` or ``env`` has no tracks.
    """
    if int(episodes) < 1:
        raise ValueError(f"episodes must be >= 1; got {episodes}")
    cfg = env.cfg
    spawn = cfg["spawn"]
    rand = cfg["rand"]
    tracks = tuple(env.track.names)
    if not tracks:
        raise ValueError("env has no tracks")
    width_range = tuple(rand.get("track_width_scale", (1.0, 1.0)))
    asym = _steer_asym_cfg(cfg)
    lat_range = _latency_range(cfg)
    noise_range = _obs_noise_cfg(cfg)
    curve_dr = _steer_curve_dr_cfg(cfg)
    mps_range = _throttle_range_cfg(cfg, "throttle_mps_per_unit")
    db_range = _throttle_range_cfg(cfg, "throttle_deadband_range")
    start_stop = {
        k: list(r) for k in START_STOP_KNOBS
        if (r := _throttle_range_cfg(cfg, k)) is not None
    }
    car_lens_dr = _car_lens_dr_cfg(cfg)
    env_sig: dict = {
        "spawn": {
            k: spawn[k]
            for k in (
                "random_start",
                "random_direction",
                "spawn_lateral_noise",
                "spawn_yaw_noise",
                "spawn_height",
            )
        },
        "track_width_scale": list(width_range),
        "steer_asym": asym,
        "latency_ms": list(lat_range) if lat_range is not None else None,
    }
    if noise_range is not None:
        env_sig["obs_noise"] = list(noise_range)
    if curve_dr is not None:
        env_sig["steer_curve_dr"] = curve_dr
    if mps_range is not None:
        env_sig["throttle_mps_per_unit"] = list(mps_range)
    if db_range is not None:
        env_sig["throttle_deadband_range"] = list(db_range)
    if start_stop:
        env_sig["start_stop"] = start_stop
    if car_lens_dr:
        env_sig["car_lens_dr"] = car_lens_dr

    variant_idx = getattr(env.track, "variant_idx", None)
    if variant_idx is not None:
        per_track_slots = [
            max(int((variant_idx == ti).sum()), 1) for ti in range(len(tracks))
        ]
    elif len(tracks) == 1 and hasattr(env, "num_envs"):
        per_track_slots = [max(int(env.num_envs), 1)]
    else:
        per_track_slots = [int(episodes)] * len(tracks)

    per_track = max(int(episodes), max(per_track_slots))
    entries = []
    for ti, name in enumerate(tracks):
        slots = per_track_slots[ti]
        for idx in range(per_track):
            ep, slot = divmod(idx, slots)
            entries.append(
                _resolve_from_sig(seed, name, slot, ep, env_sig, env.track, ti)
            )
    return ScenarioBank(
        seed=int(seed),
        episodes=per_track,
        tracks=tracks,
        entries=tuple(entries),
        env_sig=env_sig,
    )


def policy_stream_seed(seed: int) -> int:
    """Return a 32-bit policy-stream seed disjoint from env streams."""
    return (int(seed) ^ 0x9E3779B1) & 0xFFFFFFFF


__all__ = [
    "BANK_FILENAME",
    "SCHEMA_VERSION",
    "Scenario",
    "ScenarioBank",
    "build_scenario_bank",
    "eval_stream_seed",
    "policy_stream_seed",
]
