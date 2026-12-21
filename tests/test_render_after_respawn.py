"""A respawned car's first observation shows its new pose, not the last episode's.

Genesis renders at most once per physics step unless told otherwise, and a
respawn moves the car without stepping. The fakes below keep that cache.
"""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from genesis.engine.sensors.camera import BaseCameraSensor

from deepracer_genesis.envs.features import PerceptionFeatures
from deepracer_genesis.envs.renderers import (
    MadronaRenderer,
    NyxRenderer,
    RasterizerObsRenderer,
)
from deepracer_genesis.envs.vision_env import VisionDeepRacerEnv
from deepracer_genesis.experiment import PPO, CameraEnvironment, VectorPolicy
from deepracer_genesis.experiment.builder import Builder

N_ENVS, HEIGHT, WIDTH, STACK = 3, 4, 6, 4
RESPAWNED = torch.tensor([1])


class _World:
    """A clock and one grey level per car, standing in for its pose."""

    def __init__(self):
        self.t = 0
        self.level = torch.zeros(N_ENVS, dtype=torch.uint8)
        self.renders = 0

    def step(self):
        self.t += 1
        self.level += 1

    def draw(self):
        self.renders += 1
        return self.level.view(-1, 1, 1, 1).repeat(1, HEIGHT, WIDTH, 3)


class _CachingCamera:
    """``Camera.render`` as Genesis caches it: once per ``scene.t``."""

    def __init__(self, world):
        self.world, self.t, self.frame = world, -1, None

    def move_to_attach(self):
        pass

    def render(self, rgb=True, force_render=False):
        if force_render or self.t < self.world.t:
            self.frame, self.t = self.world.draw(), self.world.t
        return (self.frame,)


class _CachingSensor:
    """A camera sensor running Genesis's own staleness check over fake pixels."""

    def __init__(self, world):
        self.world, self.frame = world, None
        self._link, self._stale = None, True
        self._manager = SimpleNamespace(_sim=SimpleNamespace(scene=world))
        self._shared_metadata = SimpleNamespace(last_render_timestep=-1, sensors=[self])
        self.visual_t, self.visual_level = -1, None

    def update_visual_states(self, force_render=False):
        if force_render or self.visual_t < self.world.t:
            self.visual_t, self.visual_level = self.world.t, self.world.level.clone()

    def _render_current_state(self):
        self.update_visual_states()
        live, self.world.level = self.world.level, self.visual_level
        self.frame = self.world.draw()
        self.world.level = live

    def read(self):
        BaseCameraSensor._ensure_rendered_for_current_state(self)
        return SimpleNamespace(rgb=self.frame)


def _env(renderer_cls, **image_aug):
    """Build the real camera observation path over a fake world, without Genesis."""
    world = _World()
    renderer = renderer_cls()
    if renderer_cls is NyxRenderer:
        renderer.nyx_cam = _CachingSensor(world)
        world.visualizer = renderer.nyx_cam
    else:
        renderer.cam = _CachingCamera(world)
    renderer.rg_swap, renderer.world_color_s = False, 0.0
    renderer._zoom, renderer._pixel_noise = None, 0.0
    renderer._camera_res = renderer.policy_res = (WIDTH, HEIGHT)
    env = object.__new__(VisionDeepRacerEnv)
    env.num_envs, env.device, env.dt = N_ENVS, torch.device("cpu"), 0.02
    env.image_aug, env.renderer, env.scene = image_aug, renderer, world
    env._init_obs_buffers(
        {"vision": {"camera_res": (WIDTH, HEIGHT), "frame_stack": STACK}}
    )
    env._observe_camera()
    return env, world


def _step(env, world):
    world.step()
    env._observe_camera()


def _respawn(env, world, level=200):
    """Move the respawned car without stepping, as ``reset_idx`` does."""
    world.level[RESPAWNED] = level
    env._reset_obs_dr(RESPAWNED)
    env._observe_camera(RESPAWNED)


def _levels(env):
    """Grey level of every stack slot, oldest first, per env."""
    return (env.camera_stack[:, ::3, 0, 0] * 255).round().int().tolist()


ALL = pytest.mark.parametrize(
    "renderer_cls", [MadronaRenderer, RasterizerObsRenderer, NyxRenderer]
)


@ALL
def test_a_respawned_stack_holds_the_new_pose_in_every_slot(renderer_cls):
    env, world = _env(renderer_cls)
    for _ in range(5):
        _step(env, world)
    _respawn(env, world)
    assert _levels(env) == [[2, 3, 4, 5], [200] * STACK, [2, 3, 4, 5]]
    _step(env, world)
    assert _levels(env) == [[3, 4, 5, 6], [200, 200, 200, 201], [3, 4, 5, 6]]


@ALL
def test_a_step_without_a_respawn_renders_once(renderer_cls):
    env, world = _env(renderer_cls)
    before = world.renders
    for _ in range(5):
        _step(env, world)
    assert world.renders == before + 5
    _respawn(env, world)
    assert world.renders == before + 6


@ALL
def test_camera_latency_restarts_from_the_new_pose_and_keeps_other_delays(renderer_cls):
    env, world = _env(renderer_cls, latency_steps=2)
    for _ in range(6):
        _step(env, world)
    _respawn(env, world)
    assert _levels(env) == [[1, 2, 3, 4], [200] * STACK, [1, 2, 3, 4]]
    _step(env, world)
    _step(env, world)
    _step(env, world)
    assert _levels(env) == [[4, 5, 6, 7], [200, 200, 200, 201], [4, 5, 6, 7]]


@ALL
def test_a_respawn_ends_its_own_stall_only(renderer_cls):
    env, world = _env(renderer_cls, camera_stall_p=1e-9, camera_stall_dur=(1.0, 1.0))
    _step(env, world)
    stall = env._camera_stall
    stall._active[:], stall._remaining[:] = True, 1.0
    stall._frozen = env.obs_image_buf.clone()
    for _ in range(5):
        _step(env, world)
    _respawn(env, world)
    assert _levels(env) == [[1] * STACK, [200] * STACK, [1] * STACK]


def test_the_cpu_sim_observes_the_respawned_scene():
    """Real rasterizer: the car body used to be drawn at its pre-reset pose."""
    torch.manual_seed(0)
    spec = (
        CameraEnvironment(
            backend="cpu",
            num_envs=2,
            tracks=("reinvent_base",),
            feature_set=PerceptionFeatures,
            frame_stack=STACK,
        )
        >> VectorPolicy(keys=("state",))
        >> PPO()
    ).build(seed=0)
    sim = Builder(spec).sim()
    sim.step(torch.zeros(2, 2))
    everyone = torch.arange(2)
    sim.reset_idx(everyone)
    sim._post_physics(everyone)

    sim.renderer.cam.move_to_attach()
    fresh = sim.renderer.cam.render(rgb=True, force_render=True)[0]
    fresh = sim.renderer._as_batch(fresh, sim).float().div(255.0).permute(0, 3, 1, 2)
    assert torch.equal(sim.camera_stack, fresh.repeat(1, STACK, 1, 1))


# A subprocess, as in test_sim_calibration_smoke.py: Genesis takes one backend
# per process and the test above has already chosen the CPU.
_MADRONA_SCRIPT = """
import sys
import torch
from deepracer_genesis.experiment import PPO, CameraEnvironment, VectorPolicy
from deepracer_genesis.experiment.builder import Builder
from deepracer_genesis.envs.features import PerceptionFeatures

if not torch.cuda.is_available():
    print("SKIP:no-cuda")
    sys.exit(0)
torch.manual_seed(0)
spec = (CameraEnvironment(num_envs=4, tracks=("reinvent_base",), frame_stack=4,
                          feature_set=PerceptionFeatures)
        >> VectorPolicy(keys=("state",)) >> PPO()).build(seed=0)
sim = Builder(spec).sim()
for _ in range(5):
    sim.step(torch.zeros(4, 2, device=sim.device))
stack = sim.camera_stack.clone()
respawned = torch.tensor([1, 3], device=sim.device)
sim.reset_idx(respawned)
sim._post_physics(respawned)
fresh = sim.renderer.cam.render(rgb=True, force_render=True)[0]
fresh = fresh.float().div(255.0).permute(0, 3, 1, 2)
assert torch.equal(sim.camera_stack[[1, 3]], fresh[[1, 3]].repeat(1, 4, 1, 1))
assert torch.equal(sim.camera_stack[[0, 2]], stack[[0, 2]])
assert not torch.allclose(sim.camera_stack[1], stack[1], atol=0.02)
print("OK")
"""


def test_the_madrona_sim_observes_the_respawned_pose():
    done = subprocess.run(
        [sys.executable, "-c", _MADRONA_SCRIPT],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if "SKIP:no-cuda" in done.stdout:
        pytest.skip("Madrona needs CUDA")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    assert "OK" in done.stdout
