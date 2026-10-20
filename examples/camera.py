"""Camera (vision) examples: Madrona batch renderer and the Nyx path tracer.

Same structure as the feature examples, but the env renders an onboard RGB
camera and the policy is asymmetric — the actor sees pixels, the critic also
sees privileged state (the vision-mode privileged critic).

Run one::

    python examples/camera.py                              # runs CameraMadronaDr
    python -m deepracer_genesis.experiment examples.camera:CameraNyx
"""

from deepracer_genesis.experiment import (
    PPO,
    AsymmetricCameraPolicy,
    CameraEnvironment,
    DomainRandomizationActions,
    DomainRandomizationCamera,
    DomainRandomizationPhysics,
    DomainRandomizationTrackAppearance,
    Evaluation,
    Experiment,
)

# Car-calibrated values (the 2026-10-16/17 car sessions). Each note says what
# was measured, when and how, or that the value is a choice or a placeholder;
# docs/reference/calibration.md has the full provenance and the sources.

#: Steering asymmetry: the user reported the car pulls ~1.5x to one side
#: (2026-10-17 ~13:30; method not recorded, side not stated). The range is a
#: choice: both sides, 1.7 for margin (the asym-cal_t7s5 training range).
STEER_ASYM_RATIO = (1.0 / 1.7, 1.7)
#: Steering trim: NOT measured (car-straight runs pending). Placeholder: the
#: +/-0.12 of the scratch wrapper that trained asym-cal_t7s5.
STEER_ASYM_TRIM = 0.12
#: Camera height: the car's lens is 13.5 cm above the floor (hand-measured,
#: 2026-10-16, an input to the FOV fit); the sim's camera_link is ~16 cm at
#: spawn (read off the built scene, 2026-10-17). Derived delta, -2.5 cm.
CAMERA_HEIGHT_DELTA_M = -0.025
#: Throttle scale: the stock node's law throttle = scale * (-1.2x^2 + 2.2x)
#: matched the car's logged throttle exactly (R05, 2026-10-16). 0.45 is a
#: choice: the --throttle of R05b, the only full 30 s run that day (10-17 runs
#: used 0.50-0.80 per model). m/s per throttle is not measured.
THROTTLE_SCALE = 0.45
#: Static friction: on the track mat a sent throttle of 0.35 stalls the car
#: and 0.45 drives it (measured before 2026-10-16; R05 that day agrees).
THROTTLE_DEADBAND = 0.35
#: Camera stalls: >= 1 s command-stream pauses in 8 of 10 runs on 2026-10-16
#: (stock node; runs table R07-R17), ~0.06/s by a rough count; 1 of 26 fast-
#: node runs on 10-17 (~0.001/s). 0.1/s is a choice, not a fit.
CAMERA_STALL_P = 0.1
#: Stall length: >= 1 s measured, but the drive watchdog cut every stall at
#: 1.0 s, so the true length is unknown; the 1.5 s upper bound is a choice.
CAMERA_STALL_DUR = (1.0, 1.5)


class CameraCpu(Experiment):
    """End-to-end vision with NO GPU at all — the CPU rasterizer (Part M).

    Blends: backend="cpu" + camera obs + the asymmetric camera policy. The
    whole camera pipeline (per-env rasterizer obs → CNN → PPO) runs on pure
    CPU, measured at ~90 env-steps/s with 4 envs — about 30× slower than
    Madrona training on a GPU. Use it to debug the camera pipeline, run CI,
    or poke at observations on a laptop; use Madrona for real runs. A tiny
    step budget keeps this a minutes-scale smoke, not a training run.

    Rasterizer quirk: unlike Madrona/Nyx (per-env worlds), the raster
    cameras see ALL envs' cars — with several envs on one track the obs
    contain ghost cars that physics ignores. Harmless for smoke-testing;
    one more reason real training belongs on Madrona.
    """

    total_env_steps = 20_000
    eval_every_steps = 0
    group = "examples"
    variant = "camera_cpu"

    def pipeline(self):
        return (
            CameraEnvironment(backend="cpu", resolution=(160, 120),
                              num_envs=4, frame_stack=1)
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
        )


class CameraMadronaDr(Experiment):
    """End-to-end vision on the Madrona batch renderer with the FULL DR stack.

    Blends: GPU + camera(render="madrona") + appearance/camera/physics/action
    DR + an asymmetric camera policy (actor=pixels, critic=pixels+state).
    """

    total_env_steps = 10_000_000
    eval_every_steps = 2_000_000
    group = "examples"
    variant = "camera_madrona_dr"

    def pipeline(self):
        return (
            # 64 envs + 8 minibatches: the default 4-frame stack quadruples
            # rollout-storage obs (24 x N x 12 x 120 x 160 f32) and each PPO
            # minibatch indexes a dense copy — 128 envs / 4 minibatches OOMs
            # an 8 GB GPU next to Genesis. Also set
            # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (see __main__).
            CameraEnvironment(render="madrona", resolution=(160, 120), num_envs=64)
            >> DomainRandomizationTrackAppearance(strength=0.6)     # world-color remap
            >> DomainRandomizationCamera(brightness=(0.7, 1.3), hue=0.05, blur=0.3,
                                         camera_jitter=True)         # image + mount DR
            >> DomainRandomizationPhysics()                         # dynamics DR
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
            >> DomainRandomizationActions(steer_noise=0.02, speed_noise=0.05,
                                          delay_steps=1)             # actuation DR
            >> PPO(minibatches=8)
        )


class CameraNyx(Experiment):
    """End-to-end vision on the Nyx path tracer (photorealistic, slower).

    Blends: GPU + camera(render="nyx", single track) + light camera DR + charts.
    Nyx is single-track per process, so no heterogeneous track list here.
    """

    total_env_steps = 5_000_000
    eval_every_steps = 1_000_000
    group = "examples"
    variant = "camera_nyx"

    def pipeline(self):
        return (
            CameraEnvironment(render="nyx", resolution=(160, 120), num_envs=64)
            >> DomainRandomizationCamera(brightness=(0.8, 1.2), hue=0.03)
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
            >> Evaluation(charts=True)                              # Part N charts
        )


class CameraZoo(Experiment):
    """CameraMadronaDr's DR stack on the track zoo, with a train/test split.

    The zoo is the scene-level half of domain randomization: pre-compiled
    track variants (shapes, widths, palettes, fields, walls), one per world
    tile, each env living on its own instance. ``compile_zoo`` only BAKES —
    it registers the variants as ordinary tracks, so from here on everything
    is plain track names: ``TrackDataset`` splits them deterministically,
    training sees ``split.train``, and ``Evaluation(real_tracks=...)`` runs
    per-track holdout eval on the UNSEEN variants plus the printed track.
    (Already-installed tracks need no compile at all —
    ``deepracer_genesis.tracks.names()/generated()`` lists them directly.)
    """

    total_env_steps = 10_000_000
    eval_every_steps = 2_000_000
    group = "examples"
    variant = "camera_zoo"

    def pipeline(self):
        from deepracer_genesis.datasets.splits import TrackDataset
        from deepracer_genesis.tools.zoo import compile_zoo, demo_zoo

        # demo_zoo: 6 local reinvent variants (widths/palettes/fields/walls —
        # no network). For the real library swap in a manifest, e.g.:
        #   from examples.zoos import full_dr; names = compile_zoo(full_dr)
        names = compile_zoo(demo_zoo())
        # deterministic split: reinvent_base (the printed track) is held out
        # of BOTH train and test — final-eval only; test = unseen variants
        split = TrackDataset(names=names, holdout=("reinvent_base",),
                             test_fraction=0.2, seed=0)
        return (
            CameraEnvironment(render="madrona", resolution=(160, 120),
                              num_envs=64, tracks=split.train)
            >> DomainRandomizationTrackAppearance(strength=0.6)
            >> DomainRandomizationCamera(brightness=(0.7, 1.3), hue=0.05,
                                         blur=0.3, camera_jitter=True)
            >> DomainRandomizationPhysics()
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
            >> DomainRandomizationActions(steer_noise=0.02, speed_noise=0.05,
                                          delay_steps=1)
            >> PPO(minibatches=8)
            >> Evaluation(real_tracks=tuple(split.test) + tuple(split.holdout),
                          charts=True)
        )


class CameraMaxDr(Experiment):
    """EVERY camera-compatible DR knob, maxed to its catalog-suggested range.

    The world half comes from the zoo (per-env tracks incl. width variants —
    which IS camera-mode track-width DR; the ``track_width`` knob itself is
    feature-only and ``validate()`` would refuse it here). The obs half is
    every ``randomization/catalog.py`` image/visual/actuation knob at its
    suggested space. Deliberately absent: ``env_map`` (Nyx-only — the
    compatibility matrix refuses it under Madrona rather than letting it
    silently do nothing).
    """

    total_env_steps = 10_000_000
    eval_every_steps = 2_000_000
    group = "examples"
    variant = "camera_max_dr"

    def pipeline(self):
        from deepracer_genesis.tools.zoo import compile_zoo, demo_zoo

        tracks = compile_zoo(demo_zoo())
        return (
            # random_direction: coin-flip the driving direction each episode —
            # the per-episode geometry DR the tracks themselves can't provide
            CameraEnvironment(render="madrona", resolution=(160, 120),
                              num_envs=64, tracks=tracks,
                              random_direction=True)
            >> DomainRandomizationTrackAppearance(strength=0.6)
            >> DomainRandomizationCamera(
                # photometric (catalog-suggested ranges)
                brightness=(0.7, 1.3), contrast=(0.7, 1.3),
                saturation=(0.7, 1.3), hue=0.1, gamma=(0.7, 1.5),
                white_balance=0.1, vignette=0.4,
                # geometric / lens
                distortion=0.15, crop=0.2, blur=0.5,
                # sensor noise + occlusion
                shot_noise=0.05, noise=0.05, cutout=0.5,
                # temporal (stateful): pipeline delay + dropped frames
                latency_steps=2, frame_drop=0.1,
                # render-path noise + per-env mount jitter (per run)
                pixel_noise=0.05,
                camera_jitter={"pitch_deg": 2.0, "pos_m": 0.01})
            >> DomainRandomizationPhysics()      # defaults ARE the full stack
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
            >> DomainRandomizationActions(steer_noise=0.05, speed_noise=0.05,
                                          delay_steps=3)
            >> PPO(minibatches=8)
        )


class CameraCarCalibrated(Experiment):
    """The cal_t7 recipe (downstream deepracer-studies' winning camera
    calibration, 2026-10-16/17) PLUS the 2026-10-17 car-pull/throttle/stall
    calibration knobs, at their measured values — ready for the next
    car-calibrated training (on Colab; this example trains a smaller batch).

    cal_t7 = the calibrated camera (vertical FOV 38-52 deg centred on the
    measured ~43.6-47 deg, pitch 12.3 deg, 110 ms decisions) + the t007 PPO
    hyperparameters from the prelim camera HPO. This repo-native version
    drops two downstream-only pieces that live in deepracer-studies, not
    here: the ``PPOLiveStd`` algorithm class and the ``reward_speed_target``
    custom reward (the built-in ``deepracer`` default reward is used
    instead) — everything else matches ``train_night.night_spec`` for the
    ``cal_t7sN`` variants.

    New this round (not yet run on the car): steering asymmetry covering the
    measured ~1.5x pull, the stock throttle curve + deadband, the camera
    mount lowered to the measured 13.5 cm, and camera stall events at the
    observed rate. See docs/reference/calibration.md for every value's
    source (what was measured, when, how, and which values are choices).
    """

    total_env_steps = 10_000_000
    eval_every_steps = 2_000_000
    group = "examples"
    variant = "camera_car_calibrated"

    def pipeline(self):
        return (
            # cal_t7: 512 envs / 16 minibatches on Colab; 64 / 4 here so this
            # example fits an 8 GB GPU (see CameraMadronaDr's note above).
            # Camera (measured 2026-10-16, one taped-grid frame, pinhole +
            # fisheye fits): vertical FOV 43.6 +/-1 deg centre-equivalent
            # (47.2 edge to edge), pitch 12.3 +/-0.3 deg down. fov=52 is the
            # render the 38-52 crop range needs (hi <= fov).
            # Timing: at the node while driving the frame interval was
            # 92-124 ms median (2026-10-16); 110 ms is a choice, the centre of
            # 80-140 ms. docs/reference/calibration.md#camera
            CameraEnvironment(render="madrona", resolution=(160, 120), num_envs=64,
                              fov=52.0, camera_tilt_deg=12.3, frame_stack=2,
                              tracks=("reinvent_base",), random_direction=True,
                              control_dt_s=0.11, frame_interval_s=0.11)
            >> DomainRandomizationTrackAppearance(strength=0.6)
            >> DomainRandomizationCamera(
                brightness=(0.7, 1.3), hue=0.05, blur=0.3,
                # distortion stays symmetric (today's knob): the car needs a
                # barrel BIAS (k0 ~ 0.25) this library does not expose yet —
                # out of scope for this round, left for a later pass. The
                # car's lens fit (k1 -0.157, k2 -0.058, 2026-10-16) maps to
                # k ~ 0.29 in this library's model (k > 0 = barrel).
                distortion=0.15,
                # pitch +/-3 deg and the 38-52 deg FOV crop range are choices
                # around the measured 12.3 deg / 43.6 deg (see above)
                camera_jitter={"pitch_deg": 3.0, "pos_m": 0.005,
                               "fov_deg": (38.0, 52.0)},
                # camera mount height: sim ~16 cm -> measured car 13.5 cm
                camera_mount_height_m=CAMERA_HEIGHT_DELTA_M,
                # camera stalls (node-path behaviour): observation freezes,
                # decisions continue on the stale frame
                camera_stall_p=CAMERA_STALL_P, camera_stall_dur=CAMERA_STALL_DUR,
            )
            >> DomainRandomizationPhysics()
            >> AsymmetricCameraPolicy(actor_keys=("camera",),
                                      critic_keys=("camera", "state"))
            >> DomainRandomizationActions(
                steer_noise=0.02, speed_noise=0.05,
                # timing: cal_t7's centred latency + jitter (already existed).
                # 30-90 ms is ADR 0005's placeholder (the car's node callback
                # measured 65 ms median, 2026-10-16); +/-15 ms and 10 % are
                # choices that spread actuations over ~80-140 ms
                latency_ms=(30.0, 90.0), latency_jitter_ms=15.0, decision_drop=0.10,
                # steering asymmetry: covers the measured ~1.5x pull both ways
                steer_asym_ratio_range=STEER_ASYM_RATIO, steer_asym_trim=STEER_ASYM_TRIM,
                steer_asym_symmetric_frac=0.2,
                # stock throttle curve + static-friction deadband (measured)
                throttle_scale=THROTTLE_SCALE, throttle_deadband=THROTTLE_DEADBAND,
            )
            # t007 of the prelim camera HPO (held-out 1.024)
            >> PPO(lr=0.00010136372903995223, desired_kl=0.007886040108132325,
                   entropy_coef=0.0037043988141726974, epochs=4,
                   clip=0.18613320513186274, minibatches=4, horizon=24,
                   horizon_s=7.347253845976498, lam_horizon_s=2.7405694401770733)
        )


if __name__ == "__main__":
    import os
    # Must be set before CUDA init: the stacked-obs copies fragment the
    # allocator on 8 GB GPUs without expandable segments.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    CameraMadronaDr().run()
