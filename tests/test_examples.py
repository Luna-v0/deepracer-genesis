"""Every reference example is a runnable Experiment class (no sim, no registry).

Guards the examples package against API drift without coupling to the exact
structure of any one example.
"""

import examples
from deepracer_genesis.experiment import Experiment, run
from deepracer_genesis.experiment.spec import ExperimentSpec


def test_examples_are_experiment_subclasses():
    for cls in examples.EXAMPLES:
        assert isinstance(cls, type) and issubclass(cls, Experiment)


def test_every_example_builds_a_valid_spec():
    for cls in examples.EXAMPLES:
        spec = run(cls, build_only=True)      # run dispatches the class directly
        assert isinstance(spec, ExperimentSpec)
        spec.validate()


def test_examples_blend_the_axes():
    """The set should span backends, modalities, renderers, and algorithms."""
    specs = [run(cls, build_only=True) for cls in examples.EXAMPLES]
    backends = {s.env.backend for s in specs}
    modalities = {s.env.modality for s in specs}
    renders = {s.env.render for s in specs}
    def _algo(s):
        if s.algorithm.cls is not None:
            return s.algorithm.cls.__name__
        return "PPOLagrangian" if s.algorithm.lagrangian.get("budget") else "PPO"
    algos = {_algo(s) for s in specs}
    views = {s.env.view for s in specs}
    assert {"cpu", "gpu"} <= backends
    assert {"feature", "camera"} <= modalities
    assert {"madrona", "nyx"} <= renders
    # PPOLagrangian left the set with the safe_rl examples (their TorchRL
    # backend was removed); the reference set is plain PPO until the
    # rsl-rl Lagrangian lands
    assert {"PPO"} <= algos
    assert "gui" in views


#: content hashes of the reference examples, captured 2026-10-13 against the
#: index (pre camera-geometry / steering_sq / camera-routing change) and
#: confirmed identical on the working tree by the review. A new spec field must
#: stay hash-exempt while unset, or every existing run dir loses its id.
#: final_d1's RECORDED id (75f935de3139) is not pinned: it is not reproducible
#: even at the index, because PPO schedule/desired_kl and the top-level resume
#: field were added after it trained and are not hash-exempt (pre-existing).
EXAMPLE_IDS = {
    "FeatureCpu": "625b26e02fc1",
    "FeatureGpuDr": "9ac1d72ac483",
    "CameraCpu": "3e4213f4a9b0",
    "CameraMadronaDr": "d73ce8c481eb",
    "CameraNyx": "adeca900f598",
    "WatchLiveFeature": "fcf9fff681d0",
    "WatchLiveCamera": "6dfb59ff5653",
}


def test_example_spec_ids_are_pinned():
    ids = {cls.__name__: run(cls, build_only=True).id() for cls in examples.EXAMPLES}
    assert ids == EXAMPLE_IDS
