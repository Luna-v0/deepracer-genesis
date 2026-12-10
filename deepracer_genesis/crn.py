"""Common random numbers (CRN): a replayable, versioned scenario bank.

The problem this solves: :func:`~deepracer_genesis.seeding.seed_everything`
pins ONE process-wide RNG stream, so every consumer -- net init, the policy's
action sampling, the env's spawn draws -- pulls from the same sequence. Two
arms of an A/B given the same ``spec.seed`` therefore diverge on the first
policy draw and their subsequent spawn poses and DR draws come from different
places: "paired by seed" pairs a LABEL, not an episode.

The split this module implements:

* the **environment stream** (start pose, direction, per-episode DR vector) is
  drawn from ``SeedSequence([SCHEMA_VERSION, seed, episode])`` -- one
  independent generator per episode index, never touched by policy sampling;
* the **policy stream** stays the ordinary torch RNG the trainer samples from.

Because the env stream is keyed by ``(seed, episode)`` and materialized up
front, a comparison can REPLAY the exact same episodes in both arms and
persist them beside the run (``scenarios_<seed>.json``) for audit.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

#: Bumped whenever the per-episode draw order or the entry schema changes; it
#: is part of every entry's seed sequence, so a bank from an older version is
#: detectably different rather than silently re-interpreted.
SCHEMA_VERSION = 1

#: File name a bank is persisted under, beside its run's ``eval_record.json``.
BANK_FILENAME = "scenarios_{seed}.json"


def _seed_sequence(seed: int, episode: int) -> np.random.SeedSequence:
    """Independent, reproducible seed for one ``(seed, episode)`` pair.

    Args:
        seed: Experiment seed.
        episode: Per-env episode ordinal.

    Returns:
        A SeedSequence keyed by the schema version, the seed and the ordinal,
        so adding a bank entry never shifts an existing episode's draws.
    """
    return np.random.SeedSequence([SCHEMA_VERSION, int(seed) & 0xFFFFFFFF, int(episode)])


@dataclass(frozen=True)
class Scenario:
    """One replayable episode: where the car starts and how the world is drawn.

    Attributes:
        episode: Episode ordinal this entry was generated for.
        track: Track name the episode is pinned to.
        track_index: Index into the env's track variant list.
        waypoint: Centerline waypoint index the spawn sits on.
        pos_x: World-frame spawn x (metres, tile offset included).
        pos_y: World-frame spawn y (metres, tile offset included).
        yaw: Spawn heading in radians, direction flip already applied.
        direction: ``+1`` follows waypoint order, ``-1`` drives it reversed.
        dr: Per-episode DR vector, ``None`` where the knob is inactive.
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


@dataclass(frozen=True)
class ScenarioBank:
    """A deterministic, versioned list of :class:`Scenario` for one seed.

    Attributes:
        seed: Seed the bank was generated from.
        version: :data:`SCHEMA_VERSION` at generation time.
        episodes: Number of entries; ordinals index modulo this length.
        tracks: Track names the bank covers, in variant order.
        entries: The per-episode scenarios, in ordinal order.
        env_sig: Hashable signature of the env config that shaped the draws.
    """

    seed: int
    episodes: int
    tracks: tuple
    entries: tuple
    version: int = SCHEMA_VERSION
    env_sig: dict = field(default_factory=dict)

    def entry(self, ordinal: int) -> Scenario:
        """Return the scenario an episode ordinal replays (wraps at ``episodes``).

        Args:
            ordinal: The env's per-episode ordinal (0-based).

        Returns:
            The :class:`Scenario` at ``ordinal % len(entries)``.
        """
        return self.entries[int(ordinal) % self.episodes]

    def to_dict(self) -> dict:
        """JSON-shaped dump used for persistence and hashing.

        Returns:
            ``{version, seed, episodes, tracks, env_sig, entries}`` as plain
            Python values.
        """
        return {
            "version": self.version,
            "seed": int(self.seed),
            "episodes": int(self.episodes),
            "tracks": list(self.tracks),
            "env_sig": self.env_sig,
            "entries": [dict(e.__dict__) for e in self.entries],
        }

    def digest(self) -> str:
        """SHA-256 over the canonical dump; this is what ``eval_record`` stores.

        Returns:
            Hex digest that changes if ANY entry, seed, version or env knob
            changes.
        """
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def save(self, path: str) -> str:
        """Persist the bank as JSON (pretty-printed; it is an audit artifact).

        Args:
            path: Destination path (parent directories are created).

        Returns:
            The written path.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path

    @staticmethod
    def load(path: str) -> "ScenarioBank":
        """Load a bank written by :meth:`save`.

        Args:
            path: Path to a ``scenarios_<seed>.json`` file.

        Returns:
            The reconstructed bank (entries as :class:`Scenario` objects).

        Raises:
            ValueError: If the file's schema version is not :data:`SCHEMA_VERSION`.
        """
        with open(path) as f:
            payload = json.load(f)
        if int(payload.get("version", 0)) != SCHEMA_VERSION:
            raise ValueError(
                f"{path} is scenario schema v{payload.get('version')}; this "
                f"code reads v{SCHEMA_VERSION} (regenerate the bank)")
        entries = tuple(Scenario(**e) for e in payload["entries"])
        return ScenarioBank(seed=int(payload["seed"]),
                            episodes=int(payload["episodes"]),
                            tracks=tuple(payload["tracks"]),
                            entries=entries, version=int(payload["version"]),
                            env_sig=dict(payload.get("env_sig") or {}))


def _draws(seed: int, episode: int, *, random_start: bool,
           random_direction: bool | float,
           lateral_noise: float, yaw_noise: float, n_tracks: int,
           width_range: tuple, steer_asym: dict | None,
           latency_range: tuple | None,
           obs_noise_range: tuple | None = None) -> dict:
    """Draw one episode's uniforms and DR values from its own generator.

    Args:
        seed: Experiment seed.
        episode: Episode ordinal.
        random_start: Draw a uniform waypoint fraction (else waypoint 0).
        random_direction: ``bool`` (``True`` -> 0.5) or flip probability in ``[0, 1]``.
        lateral_noise: Max metres of uniform lateral jitter.
        yaw_noise: Max radians of uniform heading jitter.
        n_tracks: Number of track variants to pick among.
        width_range: ``(lo, hi)`` track-width scale range.
        steer_asym: Steering-asymmetry knobs, or None when inactive.
        latency_range: ``(lo, hi)`` per-episode latency in ms, or None.
        obs_noise_range: Optional ``(lo, hi)`` per-episode obs-noise std range.

    Returns:
        Dict of raw draws: the waypoint fraction, lateral/yaw offsets, the
        track index, direction, and the resolved DR vector.
    """
    g = np.random.Generator(np.random.PCG64(_seed_sequence(seed, episode)))
    u = g.random(12)
    track_index = int(u[0] * n_tracks) if n_tracks > 1 else 0
    wp_frac = float(u[1]) if random_start else 0.0
    lat = (2.0 * u[2] - 1.0) * float(lateral_noise)
    yaw = (2.0 * u[3] - 1.0) * float(yaw_noise)
    flip_p = ((0.5 if random_direction else 0.0)
              if isinstance(random_direction, bool) else float(random_direction))
    direction = -1 if (flip_p > 0.0 and u[4] < flip_p) else 1
    lo, hi = width_range
    dr: dict = {"track_width_scale": float(lo + (hi - lo) * u[5])}
    if steer_asym is not None:
        rlo, rhi = steer_asym["ratio_range"]
        # log-uniform, exactly as randomization.steer_asym.sample_steer_asym
        # draws it, so a banked ratio means the same pull as a live draw
        ratio = float(np.exp(np.log(rlo) + (np.log(rhi) - np.log(rlo)) * u[6]))
        trim = float(steer_asym["trim"]) * (2.0 * u[7] - 1.0)
        symmetric = bool(u[8] < steer_asym["symmetric_frac"])
        # A symmetric draw pins gains at 1 and trim at 0, keeping the frac's
        # meaning identical to the live sampler.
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
    return {"track_index": track_index, "wp_frac": wp_frac, "lateral_m": lat,
            "yaw_off_rad": yaw, "direction": direction, "dr": dr}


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
    """Extract the active steering-asymmetry knobs from an env config.

    Args:
        env_cfg: The nested env config (``action_dr`` section).

    Returns:
        ``{"ratio_range", "trim", "symmetric_frac"}`` when the per-episode
        asymmetry is active, else None (matching ``base_env``'s own switch).
    """
    dr = env_cfg.get("action_dr", {}) or {}
    ratio = dr.get("steer_asym_ratio_range")
    trim = float(dr.get("steer_asym_trim") or 0.0)
    if not ratio and trim <= 0:
        return None
    return {"ratio_range": (tuple(ratio) if ratio else (1.0, 1.0)),
            "trim": trim,
            "symmetric_frac": float(dr.get("steer_asym_symmetric_frac") or 0.0)}


def _latency_range(env_cfg: dict) -> tuple | None:
    """The per-episode latency range the env draws from, or None when inactive.

    Args:
        env_cfg: The nested env config (``action_dr`` section).

    Returns:
        ``(lo, hi)`` in milliseconds when timing DR is active, else None.
    """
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


def build_scenario_bank(seed: int, episodes: int, env) -> ScenarioBank:
    """Materialize the scenario bank for ``env``'s current config and geometry.

    The start pose is resolved against the live track geometry (centerline
    waypoint, normal offset, heading), so the persisted JSON holds actual
    world-frame poses a different process can replay -- not just uniforms.
    Camera-only appearance DR is NOT banked (it is drawn on the render path);
    the vector-path per-episode DR (track width, steering asymmetry, actuation
    latency) and the spawn pose/direction are.

    Args:
        seed: Experiment seed.
        episodes: Number of entries to generate (must be >= 1).
        env: A built ``DeepRacerEnv`` (its ``cfg`` and ``track`` geometry are
            read; nothing is stepped).

    Returns:
        The generated :class:`ScenarioBank`.

    Raises:
        ValueError: If ``episodes`` is not positive or the env has no track.
    """
    if int(episodes) < 1:
        raise ValueError(f"episodes must be >= 1; got {episodes}")
    cfg = env.cfg
    spawn = cfg["spawn"]
    rand = cfg["rand"]
    tracks = list(env.track.names)
    n_tracks = len(tracks)
    width_range = tuple(rand.get("track_width_scale", (1.0, 1.0)))
    asym = _steer_asym_cfg(cfg)
    lat_range = _latency_range(cfg)
    noise_range = _obs_noise_cfg(cfg)
    raw_dir = spawn["random_direction"]
    rand_dir = raw_dir if isinstance(raw_dir, bool) else float(raw_dir)
    entries = []
    for episode in range(int(episodes)):
        d = _draws(seed, episode,
                   random_start=bool(spawn["random_start"]),
                   random_direction=rand_dir,
                   lateral_noise=float(spawn["spawn_lateral_noise"]),
                   yaw_noise=float(spawn["spawn_yaw_noise"]),
                   n_tracks=n_tracks, width_range=width_range,
                   steer_asym=asym, latency_range=lat_range,
                   obs_noise_range=noise_range)
        ti = d["track_index"]
        n_wps = int(env.track.n_wps_v[ti])
        wp = min(int(d["wp_frac"] * n_wps), n_wps - 1)
        center = env.track.center[ti, wp]
        normal = env.track.normal[ti, wp]
        pos = center + normal * d["lateral_m"]
        yaw = float(env.track.track_yaw[ti, wp]) + float(d["yaw_off_rad"])
        if d["direction"] < 0:
            yaw += 3.141592653589793
        entries.append(Scenario(
            episode=episode, track=tracks[ti], track_index=ti, waypoint=wp,
            pos_x=float(pos[0]), pos_y=float(pos[1]), yaw=yaw,
            direction=int(d["direction"]), dr=dict(d["dr"])))
    env_sig: dict = {
        "spawn": {k: spawn[k] for k in
                  ("random_start", "random_direction",
                   "spawn_lateral_noise", "spawn_yaw_noise",
                   "spawn_height")},
        "track_width_scale": list(width_range),
        "steer_asym": asym, "latency_ms": lat_range,
    }
    if noise_range is not None:
        env_sig["obs_noise"] = list(noise_range)
    return ScenarioBank(
        seed=int(seed), episodes=int(episodes), tracks=tuple(tracks),
        entries=tuple(entries),
        env_sig=env_sig)


def policy_stream_seed(seed: int) -> int:
    """Seed for the policy stream, disjoint from every env stream's key space.

    Env streams are keyed by ``SeedSequence([SCHEMA_VERSION, seed, episode])``;
    XOR-ing a fixed tag keeps the policy stream out of that family, so turning
    CRN on does not hand the policy the same numbers an env episode drew.

    Args:
        seed: Experiment seed.

    Returns:
        A 32-bit seed for the policy/torch RNG.
    """
    return (int(seed) ^ 0x9E3779B1) & 0xFFFFFFFF


__all__ = ["BANK_FILENAME", "SCHEMA_VERSION", "Scenario", "ScenarioBank",
           "build_scenario_bank", "policy_stream_seed"]
