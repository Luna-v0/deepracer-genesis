"""Check first-attempt halt and flip counters against the scorer predicates."""

import math
from dataclasses import dataclass, field

import torch

from deepracer_genesis.experiment.evaluator import aggregate_episodes
from deepracer_genesis.experiment.spec import EvalConfig

L = 10.0   # track length used throughout
# additive keys trailing the 2026-11-20 legacy golden values; the clean-lap
# rate (2026-11-22) joins them so the byte-identical guards below keep
# comparing only the pre-existing metrics.
NEW_KEYS = ("halts", "halt_rate", "flips", "flip_rate", "clean_completion_rate",
            "timeout_rate", "laps_completed", "unfinished")


def _streams(T: int, N: int, ends, halt_at=(), flip_at=()) -> dict:
    """Build evaluator-shaped streams: env i finishes one episode at ends[i].

    Args:
        T: Rollout steps.
        N: Parallel environments.
        ends: Per-env terminal step (None = env never finishes).
        halt_at: Env indices ended by the off-track predicate.
        flip_at: Env indices ended by the flip predicate.

    Returns:
        Separate off-track and flip flags, as in evaluate_policy.
    """
    reward = torch.zeros(T, N)
    progress = torch.zeros(T, N)
    done = torch.zeros(T, N, dtype=torch.bool)
    off = torch.zeros(T, N, dtype=torch.bool)
    flip = torch.zeros(T, N, dtype=torch.bool)
    for i, t in enumerate(ends):
        if t is None:
            continue
        done[t, i] = True
        progress[t, i] = L          # exactly one lap
        if i in halt_at:
            off[t, i] = True
        if i in flip_at:
            flip[t, i] = True
    return dict(reward=reward, done=done, progress_delta=progress,
                offtrack=off, control_dt=0.02, track_length=L,
                flipped=flip)


# ---------------------------------------------------------------- counters

def test_halt_flip_counters_synthetic():
    s = _streams(10, 4, ends=[3, 4, 5, 6], halt_at={0, 2}, flip_at={1})
    m = aggregate_episodes(**s)
    assert m["episodes"] == 4
    assert m["halts"] == 3                     # envs 0, 1 (flip), 2
    assert m["flips"] == 1
    assert m["halt_rate"] == 3 / 4
    assert m["flip_rate"] == 1 / 4
    # every env finished exactly one lap, so completion is all episodes;
    # only env 3 is a CLEAN lap (halt-free) -> clean rate 1/4
    assert m["completion_rate"] == 1.0
    assert m["clean_completion_rate"] == 1 / 4


def test_halts_cover_flips_under_the_or_rule():
    # a flip-only episode is a halt too: (offtrack | flipped) at done
    s = _streams(8, 2, ends=[3, 6], halt_at=set(), flip_at={1})
    m = aggregate_episodes(**s)
    assert (m["halts"], m["flips"]) == (1, 1)
    assert m["halt_rate"] == m["flip_rate"] == 0.5
    assert m["offtrack_rate"] == 0


def test_flipped_stream_absent_zeroes_flip_counters():
    # A legacy caller with only the merged flag cannot separate flips.
    s = _streams(10, 4, ends=[3, 4, 5, 6], halt_at={0, 2}, flip_at={1})
    legacy = {k: v for k, v in s.items() if k != "flipped"}
    legacy["offtrack"] = s["offtrack"] | s["flipped"]
    m = aggregate_episodes(**legacy)
    assert m["halts"] == 3 and m["offtrack_rate"] == 0.75
    assert m["flips"] == 0 and m["flip_rate"] == 0.0


# ---------------------------------------------------------------- parity

def test_scorer_predicates_on_first_terminals():
    T, N = 12, 3
    ends = {0: [2, 9], 1: [4], 2: []}          # env 0 restarts, then is idle
    done = torch.zeros(T, N, dtype=torch.bool)
    off = torch.zeros(T, N, dtype=torch.bool)
    flip = torch.zeros(T, N, dtype=torch.bool)
    prog = torch.zeros(T, N)
    for i, es in ends.items():
        for t in es:
            done[t, i] = True
            prog[t, i] = L
    off[2, 0] = True      # env 0 ep 1: halt
    flip[4, 1] = True     # env 1 ep 1: flip (halt too)
    off[9, 0] = True      # env 0 ep 2: halt

    # --- aggregate fed exactly as evaluate_policy feeds it ---
    m = aggregate_episodes(reward=torch.zeros(T, N), done=done,
                           progress_delta=prog, offtrack=off,
                           control_dt=0.02, track_length=L, flipped=flip)
    assert m["episodes"] == N and m["unfinished"] == 1
    assert m["halts"] == 2
    assert m["flips"] == 1


def test_counters_only_on_finished_episodes():
    # done mid-window episodes are counted; the unfinished trailing
    # remainder of a rollout never adds a phantom halt (offs are indexed at
    # the done step only, as in the scorer)
    s = _streams(10, 2, ends=[4, None])
    s["offtrack"][9, 1] = True         # off track at the last step, no done
    m = aggregate_episodes(**s)
    assert m["episodes"] == 2 and m["unfinished"] == 1
    assert m["halts"] == m["flips"] == 0


# ------------------------------------------------- additivity regression

# Golden values captured 2026-11-20 from the PRE-change aggregate_episodes
# (same venv, CPU) on the deterministic seed-7 streams built by _legacy_
# fixtures below. Any drift in the pre-existing keys fails these asserts.
_LEGACY_PLAIN = {
    "episodes": 5,
    "mean_return": -2.459514856338501,
    "mean_progress_m": 17.309001922607422,
    "mean_episode_s": 0.3999999761581421,
    "completion_rate": 0.800000011920929,
    "mean_laps": 1.7309000492095947,
    "offtrack_rate": 0.6000000238418579,
    "lap_time_s": 0.22448121011257172,
    "mean_speed_mps": 44.78945541381836,
}
_LEGACY_COST = dict(_LEGACY_PLAIN, mean_cost=2.0568363666534424,
                    cost_violation_rate=0.800000011920929,
                    budget_satisfied=False)
_LEGACY_PER_ENV = dict(_LEGACY_PLAIN, lap_time_s=0.20575733482837677,
                       mean_laps=1.9651174545288086)


def _legacy_fixtures():
    """Rebuild the seed-7 streams the golden values were captured from."""
    torch.manual_seed(7)
    T, N = 40, 6
    reward = torch.randn(T, N)
    progress = torch.rand(T, N)
    done = torch.zeros(T, N, dtype=torch.bool)
    off = torch.zeros(T, N, dtype=torch.bool)
    flip = torch.zeros(T, N, dtype=torch.bool)
    ends = [(i * 7 + 5) for i in range(N) if i * 7 + 5 < T]
    for i, t in enumerate(ends):
        done[t, i] = True
        if i % 3 == 0:
            off[t, i] = True
        if i % 4 == 1:
            flip[t, i] = True
        progress[t, i] = L * (1.0 if i % 5 else 0.3)
    cost = torch.rand(T, N) * 0.2
    # The legacy goldens describe only the five finished columns. Generate
    # the same six-column random draws before selecting those five attempts.
    base = {
        "reward": reward[:, :5],
        "done": done[:, :5],
        "progress_delta": progress[:, :5],
        "offtrack": (off | flip)[:, :5],
        "control_dt": 0.02,
        "track_length": L,
    }
    return base, cost[:, :5], flip[:, :5]


def test_existing_metrics_byte_identical_no_flipped_arg():
    base, cost, _ = _legacy_fixtures()
    m = aggregate_episodes(**base)
    old = {k: v for k, v in m.items() if k not in NEW_KEYS}
    assert old == _LEGACY_PLAIN
    # stored-record key order: the new counters must trail every old key
    assert list(m)[:len(_LEGACY_PLAIN)] == list(_LEGACY_PLAIN)

    m_c = aggregate_episodes(**base, cost=cost, cost_budget=0.9)
    old_c = {k: v for k, v in m_c.items() if k not in NEW_KEYS}
    assert old_c == _LEGACY_COST
    assert list(m_c)[:len(_LEGACY_COST)] == list(_LEGACY_COST)


def test_existing_metrics_byte_identical_with_flipped_arg():
    base, _, flip = _legacy_fixtures()
    m = aggregate_episodes(**base, flipped=flip)
    old = {k: v for k, v in m.items() if k not in NEW_KEYS}
    assert old == _LEGACY_PLAIN                 # flipping stream changes nothing old
    per_env = dict(base, track_length=torch.rand(5) * 5 + 5)
    m_p = aggregate_episodes(**per_env)
    old_p = {k: v for k, v in m_p.items() if k not in NEW_KEYS}
    assert old_p == _LEGACY_PER_ENV


def test_new_counters_match_the_synthetic_streams():
    base, _, flip = _legacy_fixtures()
    m = aggregate_episodes(**base, flipped=flip)
    assert m["halts"] == 3 and m["flips"] == 1
    assert math.isclose(m["halt_rate"], 0.6) and math.isclose(m["flip_rate"], 0.2)


def test_no_finished_episode_has_no_halts():
    s = dict(reward=torch.zeros(3, 2), done=torch.zeros(3, 2, dtype=torch.bool),
             progress_delta=torch.zeros(3, 2),
             offtrack=torch.zeros(3, 2, dtype=torch.bool),
             flipped=torch.zeros(3, 2, dtype=torch.bool),
             control_dt=0.02, track_length=L)
    m = aggregate_episodes(**s)
    assert m["unfinished"] == m["episodes"] == 2
    assert m["halts"] == m["flips"] == 0


# ------------------------------------------------------ evaluate_policy wiring

def test_evaluate_policy_forwards_the_flipped_stream():
    """The counters flow from sim.step_info through evaluate_policy.

    A tiny fake sim (no genesis) ends env 0 by a flip and env 1 by an
    off-track halt on the first step; evaluate_policy must forward
    step_info["flipped"] so the metrics carry halts/flips.
    """
    from deepracer_genesis.experiment.evaluator import evaluate_policy

    T = 2

    class _FakeTrack:
        total_len_env = torch.tensor([L, L])

    class _FakeSim:
        num_envs = 2
        device = torch.device("cpu")
        dt = 0.02
        max_episode_length = 1
        track = _FakeTrack()

        def __init__(self):
            self.t = 0

        def reset_idx(self, ids):
            pass

        def _post_physics(self, ids=None):
            pass

        def get_observations(self):
            return _Obs()

        def step(self, action):
            self.t += 1
            done = torch.tensor([self.t == 1, self.t == 1])
            off = torch.tensor([False, self.t == 1])
            flip = torch.tensor([self.t == 1, False])
            self.step_info = {
                "progress_delta": torch.tensor([L, L]) if self.t == 1
                else torch.zeros(2),
                "offtrack": off, "flipped": flip,
            }
            return _Obs(), torch.zeros(2), done, {}

    class _Obs:
        def clone(self):
            return self

        def __getitem__(self, key):
            return torch.zeros(2, 2)

    m = evaluate_policy(_FakeSim(),  # pyright: ignore[reportArgumentType]
                        lambda td: {"action": torch.zeros(2, 2)}, steps=T)
    assert m["episodes"] == 2
    assert m["halts"] == 2          # flip OR halt — scorer halt rule
    assert m["offtrack_rate"] == 0.5
    assert m["flips"] == 1
    assert m["completion_rate"] == 1.0
    # both episodes finished their lap and ended by a halt: the post-lap
    # halts lower the clean rate to 0.0 while completion_rate stays 1.0
    assert m["clean_completion_rate"] == 0.0


# ------------------------------------------------------ holdout wiring (N.3)

class _CounterTrack:
    """Fake track exposing the per-env lap length aggregate_episodes divides by.

    Attributes:
        total_len_env: One-lap length for each of the two envs, in meters.
    """

    total_len_env = torch.tensor([L, L])


class _CounterSim:
    """Two-env CPU sim double: env 0 halts by flip, env 1 by off-track.

    Attributes:
        num_envs: Two parallel fake cars.
        device: CPU, so the test needs no GPU.
        dt: Control timestep in seconds.
        max_episode_length: Read by evaluate_policy's default window.
        track: Fake track carrying the per-env lap length.
    """

    num_envs = 2
    device = torch.device("cpu")
    dt = 0.02
    max_episode_length = 1

    def __init__(self, track: str = "fake"):
        """Create a fresh double positioned before its first step.

        Args:
            track: Name of the fake track this instance stands for.
        """
        self.track_name = track
        self.track = _CounterTrack()
        self.t = 0

    def reset_idx(self, ids):
        """No-op reset: the double always starts in its only state."""

    def _post_physics(self, ids=None):
        """No-op post-physics hook evaluate_policy calls after the reset."""

    def get_observations(self):
        """Return a placeholder observation the fake actor ignores."""
        return torch.zeros(2, 2)

    def step(self, action):
        """End both episodes on step 1; env 0 flips, env 1 leaves the road.

        Args:
            action: Ignored action tensor.

        Returns:
            ``(obs, reward, done, info)`` shaped as DeepRacerEnv returns.
        """
        self.t += 1
        end = self.t == 1
        self.step_info = {
            "progress_delta": torch.tensor([L, L]) if end else torch.zeros(2),
            "offtrack": torch.tensor([False, end]),
            "flipped": torch.tensor([end, False]),
        }
        return (torch.zeros(2, 2), torch.zeros(2),
                torch.tensor([end, end]), {})


def test_holdout_metrics_carry_halt_flip_counts():
    """evaluate_on_tracks must carry halts/flips in every per-track dict.

    The holdout section of an EvalRecord is what the S_HPO objective scores
    per track, so the counters have to survive the whole per-track path
    (sim_factory -> evaluate_policy -> aggregate_episodes), not only the
    aggregate call the other tests pin.
    """
    from deepracer_genesis.experiment.evaluator import evaluate_on_tracks

    tracks = ("track_a", "track_b")
    holdout = evaluate_on_tracks(
        lambda td: {"action": torch.zeros(2, 2)}, tracks,
        sim_factory=lambda track: _CounterSim(track))  # pyright: ignore[reportArgumentType]
    assert set(holdout) == set(tracks)
    for track, m in holdout.items():
        assert m["episodes"] == 2, track
        assert m["halts"] == 2, track          # flip OR off-track, scorer rule
        assert m["flips"] == 1, track
        assert m["halt_rate"] == 1.0, track
        assert m["flip_rate"] == 0.5, track


# ------------------------------------------- visualize.rollout_video wiring

def test_rollout_video_forwards_the_flipped_stream(monkeypatch, tmp_path,
                                                   capsys):
    """rollout_video must hand sim.step_info["flipped"] to aggregate_episodes.

    A fake nominal sim (no genesis, CPU) ends env 0 by a flip and env 1 by
    an off-track halt on the first step only. With the flipped stream
    omitted the printed counters stay at zero; threaded through, the same
    rollout reports halts=2 and flips=1.
    """
    from deepracer_genesis.experiment import builder, evaluator, visualize

    @dataclass
    class _Env:
        """Minimal EnvSpec stand-in: the DR knobs strip_dr clears, plus tracks.

        Attributes:
            tracks: The single fake track the rollout records.
            obs_noise: Non-zero so strip_dr has something to clear.
            random_direction: On, for the same reason.
        """

        tracks: tuple = ("fake",)
        obs_noise: float | None = 0.05
        random_direction: bool = True

    @dataclass
    class _Spec:
        """Minimal ExperimentSpec stand-in for rollout_video's nominal path.

        Attributes:
            env: The fake EnvSpec.
            obs_dr: Replaced by strip_dr with the real empty ObsDRSpec.
            action_dr: Replaced by strip_dr with the real empty ActionDRSpec.
            eval: The real EvalConfig shape; its empty keep_dr is the nominal
                rollout condition strip_dr reads.
        """

        env: _Env = field(default_factory=_Env)
        obs_dr: object = None
        action_dr: object = None
        eval: object = field(default_factory=EvalConfig)

        def run_dir(self, root):
            return str(tmp_path)

        def validate(self):
            pass

    class _Track:
        total_len_env = torch.tensor([L, L])

    class _Sim:
        num_envs = 2
        device = torch.device("cpu")
        dt = 0.02
        vision = False
        track = _Track()

        def __init__(self):
            self.t = 0

        def reset_idx(self, ids):
            pass

        def _post_physics(self, ids=None):
            pass

        def get_observations(self):
            return torch.zeros(2)

        def step(self, action):
            self.t += 1
            end = self.t == 1
            self.step_info = {
                "progress_delta": torch.tensor([L, L]) if end else torch.zeros(2),
                "offtrack": torch.tensor([False, end]),
                "flipped": torch.tensor([end, False]),
            }
            return (torch.zeros(2), torch.zeros(2),
                    torch.tensor([end, end]), {})

        def render_spectator(self):
            return torch.zeros(2, 2, 3, dtype=torch.uint8)

    class _Builder:
        def __init__(self, spec):
            self.spec = spec

        def sim(self, extra_cfg=None):
            return _Sim()

    captured: dict = {}
    real_aggregate = evaluator.aggregate_episodes

    def _spy(**kwargs):
        metric = real_aggregate(**kwargs)
        captured.update(metric)
        captured["kwargs"] = sorted(kwargs)
        return metric

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"")
    monkeypatch.setattr(visualize, "build", lambda target, **kw: _Spec())
    monkeypatch.setattr(visualize, "replace", lambda spec, **kw: spec)
    monkeypatch.setattr(visualize, "_rsl_actor",
                        lambda spec, path, sim: (lambda td: {"action": td}))
    monkeypatch.setattr(builder, "Builder", _Builder)
    monkeypatch.setattr(evaluator, "aggregate_episodes", _spy)

    import imageio.v2 as imageio
    monkeypatch.setattr(imageio, "mimsave", lambda *a, **k: None)

    visualize.rollout_video("fake", root=str(tmp_path), ckpt=str(ckpt),
                            steps=2)
    printed = capsys.readouterr().out
    assert "flips=1" in printed and "flip_rate=0.5" in printed
    assert "flipped" in captured["kwargs"]     # the stream reached the counters
    assert captured["halts"] == 2              # flip OR halt at done
    assert captured["offtrack_rate"] == 0.5
    assert captured["flips"] == 1


def test_nonfinite_after_lap_is_a_halt_even_without_flip_or_departure():
    from deepracer_genesis.analysis import telemetry

    s = _streams(3, 4, ends=[1, 1, 1, 1], halt_at={2}, flip_at={1, 2})
    reason = torch.zeros(3, 4, dtype=torch.uint8)
    reason[1] = torch.tensor([
        telemetry.TERM_NAN, telemetry.TERM_FLIPPED, telemetry.TERM_NAN,
        telemetry.TERM_TIMEOUT,
    ])
    reason[2, 3] = telemetry.TERM_NAN
    s["done"][2, 3] = True  # later physics failure must not change the first lap
    m = aggregate_episodes(**s, term_reason=reason)
    assert m["halts"] == 3
    assert m["term_nan"] == 2
    assert m["completion_rate"] == 1
    assert m["clean_completion_rate"] == 0.25
    assert m["offtrack_rate"] == 0.25
    assert m["flip_rate"] == 0.5
    assert m["halt_rate"] == 0.75


def test_nonfinite_in_policy_metrics_and_episode_log():
    from deepracer_genesis.experiment.evaluator import evaluate_policy

    class Sim(_CounterSim):
        def step(self, action):
            result = super().step(action)
            self.step_info["nonfinite"] = self.step_info["offtrack"]
            self.step_info["offtrack"] = torch.zeros(2, dtype=torch.bool)
            return result

    log = []
    m = evaluate_policy(Sim(), lambda td: {"action": td}, steps=2, episode_log=log)
    assert m["term_nan"] == m["flips"] == 1
    assert m["halts"] == 2
    assert m["offtrack_rate"] == m["clean_completion_rate"] == 0
    assert [(e["term"], e["halt"]) for e in log] == [("flipped", True), ("nan", True)]
