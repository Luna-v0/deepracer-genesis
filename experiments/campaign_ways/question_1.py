"""Question 1: which way learns to drive best from pictures? The whole campaign, top to bottom.

Every computer runs this file; the list at the end says what comes before and after it.
"""

from __future__ import annotations

from pathlib import Path

from deepracer_genesis.campaign.definition import Campaign
from deepracer_genesis.campaign.definition import Method
from deepracer_genesis.campaign.pick import Fixed
from deepracer_genesis.campaign.pick import Pick
from deepracer_genesis.campaign.plan import EarlyStop
from deepracer_genesis.campaign.report import show_status
from deepracer_genesis.campaign.worker import run_worker
from deepracer_genesis.experiment import PPO
from deepracer_genesis.experiment import CameraEnvironment
from deepracer_genesis.experiment import DomainRandomizationActions
from deepracer_genesis.experiment import DomainRandomizationCamera
from deepracer_genesis.experiment import FeatureEnvironment
from deepracer_genesis.experiment import Pipeline
from deepracer_genesis.experiment import RewardShaping
from deepracer_genesis.measurements import real_steer_curve
from experiments.camera_mount import Mount
from experiments.campaign_ways import copying as copying_way
from experiments.campaign_ways import driver_with_reader as driver_way
from experiments.campaign_ways import end_to_end as end_to_end_way
from experiments.campaign_ways import road_reader as reader_way
from experiments.campaign_ways.database import DATABASE
from experiments.campaign_ways.stages import CommandSpread
from experiments.campaign_ways.stages import CopyTeacher
from experiments.campaign_ways.stages import DomainRandomizationStart
from experiments.campaign_ways.stages import DriverPolicy
from experiments.campaign_ways.stages import LearnFromPictures
from experiments.campaign_ways.stages import ReadRoad
from experiments.campaign_ways.stages import RecordedPictures
from experiments.campaign_ways.stages import RoadReader
from experiments.campaign_ways.stages import SentCommands
from experiments.campaign_ways.stages import SlowerActor
from experiments.feature_match.policy_inputs import RoadSetFeatures
from experiments.named_sets.settings import SCALED_ENDS
from experiments.named_sets.settings import WHOLE_CURVE
from experiments.places import PICTURE_COMPUTERS
from experiments.road_reward import standard_reward
from experiments.speed_step.settings import TRAINING_TRACKS
from experiments.teacher_copying import BlindOracleFeatures

# ---- What all ways share -------------------------------------------------------------------

SPEED_LIMIT = 2.0  # m/s
DECISION_S = 0.07  # time between two decisions
OUR_MOUNT = Mount(height_m=0.135, tilt_deg=12.3)  # our car's lens, by ruler

# True: all programs run with very short trainings on 12 tracks, about 3 hours, to see that
# everything works on all computers. The drivers learn nothing; files and studies have own names.
REHEARSAL = False
SHORTER = 50 if REHEARSAL else 1  # every training is so many times shorter
NAME = "question_1_rehearsal" if REHEARSAL else "question_1"

# How a car pulls to one side; every simulator of the campaign follows this line.
# SCALED_ENDS: only the middle of the steering moves, full left and full right stay possible.
# WHOLE_CURVE: all angles move, the cars until 1 January. The wheel photos of 4 January decide.
PULL = SCALED_ENDS
# Degrees of the pull in DYNAMICS-SMALL and in DYNAMICS.
SMALL_PULL, WIDE_PULL = {
    SCALED_ENDS: ((-1.25, 2.25), (-3.0, 4.0)),
    WHOLE_CURVE: ((-2.0, 3.0), (-3.0, 6.0)),
}[PULL]

# Teachers, readers and reading errors from ``prepare.py``; copy the folder to every computer.
# Raise the number by hand when CAR, TEACHER, RECORDING_DRIVER or BEST_READER changes.
PREPARED = Path("logs/campaign_ways", f"{'rehearsal' if REHEARSAL else 'prepared'}_1_{PULL}")

START = DomainRandomizationStart(place=True, sideways_m=0.15, heading_rad=0.3, direction=0.5)
REWARD = RewardShaping(fn=standard_reward, crash_penalty=-10.0)  # reward S

# BASIC: our own car, always the same. Only the start is random.
BASIC = DomainRandomizationActions(
    steer_curve=real_steer_curve(),
    steer_curve_left_gain=(1.0, 1.0),
    steer_curve_right_gain=(1.0, 1.0),
    steer_curve_offset_deg=(0.0, 0.0),
    throttle_scale=1.0,
    throttle_mps_per_unit=(2.2, 2.2),
    throttle_deadband_range=(0.34, 0.34),
    throttle_accel_limit=(0.4, 0.4),
    throttle_decel_limit=(1.1, 1.1),
    throttle_start_delay_s=(0.6, 0.6),
)
# DYNAMICS-SMALL: every lap has another car, drawn from narrow ranges around ours.
DYNAMICS_SMALL = DomainRandomizationActions(
    steer_curve=real_steer_curve(),
    steer_curve_left_gain=(0.9, 1.1),
    steer_curve_right_gain=(0.9, 1.1),
    steer_curve_offset_deg=SMALL_PULL,
    throttle_scale=1.0,
    throttle_mps_per_unit=(1.95, 2.45),
    throttle_deadband_range=(0.31, 0.37),
    throttle_accel_limit=(0.35, 0.45),
    throttle_decel_limit=(0.95, 1.25),
    throttle_start_delay_s=(0.55, 0.65),
    latency_ms=(90.0, 150.0),
)
# DYNAMICS: twice as wide. Nobody learns on it; the final drivers are tested on it.
DYNAMICS = DomainRandomizationActions(
    steer_curve=real_steer_curve(),
    steer_curve_left_gain=(0.8, 1.2),
    steer_curve_right_gain=(0.8, 1.2),
    steer_curve_offset_deg=WIDE_PULL,
    throttle_scale=1.0,
    throttle_mps_per_unit=(1.7, 2.7),
    throttle_deadband_range=(0.28, 0.40),
    throttle_accel_limit=(0.3, 0.5),
    throttle_decel_limit=(0.8, 1.4),
    throttle_start_delay_s=(0.5, 0.7),
    latency_ms=(60.0, 180.0),
)

# ---- Open questions of the owner; each line holds the recommendation -------------------------

CAR = DYNAMICS_SMALL  # or BASIC, where copying and the decoupled driver were equal at 99 %
DENSE = (512,)  # size: the original DeepRacer network; or (256, 256), or (128,) * 4
# 4: every setting is trained on all 4 groups (owner, 1 January). 2 is shorter: after 2 groups a
# try ends if its better score is below the median of the finished tries (PLAN.md, section 7).
LEAST_TRAININGS = 4
TRIES = 2 if REHEARSAL else 24  # middle version; the full one has 40
HALF_TRIES = 3 if REHEARSAL else 12  # for each half of way 3

# ---- The parts of the chains -----------------------------------------------------------------

# The conv layers of the original network. ELU, because our network went blind with ReLU.
CNN = {
    "channels": (32, 64, 64), "kernels": (8, 4, 3), "strides": (4, 2, 1), "activation": "elu"
}
ACTOR = {"hidden": DENSE, "activation": "relu"}
SMALL = {"hidden": (256, 256), "activation": "relu"}  # critics and teachers


def camera(cars: int) -> Pipeline:
    """Build the simulator with pictures: our car's camera, no random looks.

    Args:
        cars: Cars of one training.

    Returns:
        The first stages of a chain.
    """
    return (
        CameraEnvironment(
            num_envs=cars,
            resolution=(160, 120),
            fov=82.0,
            frame_stack=4,
            camera_tilt_deg=OUR_MOUNT.tilt_setting_deg,
            max_speed=SPEED_LIMIT,
            control_dt_s=DECISION_S,
            episode_length_s=30.0,
        )
        >> DomainRandomizationCamera(
            car_lens={"f": 510.0, "k1": -0.12, "render_scale": 2.0},
            camera_mount_height_m=OUR_MOUNT.height_change_m,
        )
        >> START
        >> CAR
        >> REWARD
        >> SentCommands(remembered=4)
    )


def learn_by_reward(entropy: float, change: float) -> PPO:
    """Build PPO with the values of the older studies, except for two searched ones.

    Args:
        entropy: How much random commands are rewarded.
        change: How much one update may change the policy (KL); the learning rate follows it.

    Returns:
        The stage.
    """
    return PPO(
        clip=0.21731100810039858,
        epochs=6,
        minibatches=8,
        lr=0.0002489930946898371,
        horizon=24,
        horizon_s=5.6136076611515335,
        lam_horizon_s=0.30997976331699006,
        max_grad_norm=1.0,
        desired_kl=change,
        entropy_coef=entropy,
    )


# ---- Way 1: end-to-end -----------------------------------------------------------------------


def end_to_end(pick: Pick) -> Pipeline:
    """Build the driver that learns everything by reward, from pictures to commands.

    Args:
        pick: Chooses the settings that the search varies.

    Returns:
        The experiment.
    """
    return (
        camera(cars=256)
        >> DriverPolicy(
            actor_sees=("camera", "sent_commands"), cnn=CNN, mlp=ACTOR,
            critic_sees=("sent_commands", "true_values"), critic_mlp=SMALL,
        )
        >> learn_by_reward(
            entropy=pick.between("entropy", 0.0001, 0.005, log=True),
            change=pick.between("change_per_update", 0.003, 0.02, log=True),
        )
        >> CommandSpread(start=0.2, least=pick.between("least_spread", 0.02, 0.15, log=True))
        >> SlowerActor(share=pick.between("actor_rate_share", 0.03, 1.0, log=True))
    )


BY_REWARD_FIRST = {
    "entropy": 0.001, "change_per_update": 0.01, "least_spread": 0.05, "actor_rate_share": 0.1
}

# ---- Way 2: copying --------------------------------------------------------------------------


def exact_driver(feature_set: type, inputs: str) -> Pipeline:
    """Build a policy that gets the road from the simulator; it learns fast and is only a tool.

    Args:
        feature_set: Calculates what it sees.
        inputs: The name of this in the simulator.

    Returns:
        The experiment; nothing in it is searched.
    """
    return (
        FeatureEnvironment(
            num_envs=256,
            feature_set=feature_set,
            feature_params={"arm": "A4", "inputs": inputs},
            max_speed=SPEED_LIMIT,
            control_dt_s=DECISION_S,
            episode_length_s=30.0,
        )
        >> START
        >> CAR
        >> REWARD
        >> DriverPolicy(
            actor_sees=("state",), mlp=SMALL,
            critic_sees=("state", "true_values"), critic_mlp=SMALL,
        )
        >> learn_by_reward(entropy=0.001, change=0.01)
        >> CommandSpread(start=0.2, least=0.05)
    )


# Sees the exact road up to 9 m ahead, but not which car it drives.
TEACHER = exact_driver(BlindOracleFeatures, "oracle-blind")


def copying(pick: Pick) -> Pipeline:
    """Build the driver that copies the teacher; one network from pictures to commands.

    Args:
        pick: Chooses the settings that the search varies.

    Returns:
        The experiment.
    """
    return (
        camera(cars=64)
        >> DriverPolicy(actor_sees=("camera", "sent_commands"), cnn=CNN, mlp=ACTOR)
        >> CopyTeacher(
            teacher=TEACHER,
            prepared=PREPARED,
            lr=pick.between("learning_rate", 0.0001, 0.001, log=True),
            steps_per_learning_step=pick.one_of("steps_per_learning_step", 6, 12, 24),
            passes=pick.whole_number("passes", 1, 4),
            spread=pick.between("spread_while_driving", 0.05, 0.5, log=True),
            least_clean=0.0 if REHEARSAL else 0.9,
        )
    )


COPYING_FIRST = {
    "learning_rate": 0.0003, "steps_per_learning_step": 6, "passes": 1,
    "spread_while_driving": 0.3,
}

# ---- Way 3: decoupled ------------------------------------------------------------------------
# Half 1 runs first. Its best try goes into BEST_READER; then half 2 can start.


# Half 1 learns to read nine distances to the road from stored pictures. It does not drive.
def road_reader(pick: Pick) -> Pipeline:
    """Build the network that reads the road.

    Args:
        pick: Chooses the settings that the search varies.

    Returns:
        The experiment. Its score is minus the mean error on the scoring tracks, in cm.
    """
    return (
        RecordedPictures(cameras=("wide_base", "wide_lens", "wide_mount"))
        >> RoadReader(values="shape", cnn=CNN, hidden=DENSE)
        >> LearnFromPictures(
            lr=pick.between("learning_rate", 0.0001, 0.001, log=True),
            steps=pick.whole_number("steps", 5_000, 45_000, log=True) // SHORTER,
            batch=128,
        )
    )


READER_FIRST = {"learning_rate": 0.0003, "steps": 15_000}
# Settings of the best reader, for example READER_FIRST. None: half 1 is not finished yet.
# Then run ``prepare.py`` and this file again. From None to the first reader PREPARED and
# ``version`` stay: teachers and finished tries are still right. After any later change raise both.
BEST_READER = None

# Drives while the reading errors are recorded; it learned with simple made-up errors.
RECORDING_DRIVER = exact_driver(RoadSetFeatures, "shape-noisy")


# Half 2 learns to drive from the nine distances and runs second, with the best reader.
def driver_with_reader(pick: Pick) -> Pipeline:
    """Build the policy that drives with what the reader reads.

    Args:
        pick: Chooses the settings that the search varies.

    Returns:
        The experiment.
    """
    return (
        camera(cars=256)
        >> ReadRoad(
            reader=road_reader(Fixed(BEST_READER)),
            recorded_with=RECORDING_DRIVER,
            prepared=PREPARED,
            error_strength=pick.between("error_strength", 0.5, 1.5),
        )
        >> DriverPolicy(
            actor_sees=("road_values", "sent_commands"), mlp=ACTOR,
            critic_sees=("road_values", "sent_commands", "true_values"), critic_mlp=SMALL,
        )
        >> learn_by_reward(
            entropy=pick.between("entropy", 0.0001, 0.005, log=True),
            change=pick.between("change_per_update", 0.003, 0.02, log=True),
        )
        >> CommandSpread(start=0.2, least=pick.between("least_spread", 0.02, 0.15, log=True))
        >> SlowerActor(share=pick.between("actor_rate_share", 0.03, 1.0, log=True))
    )


# The policies with road values learned with an actor as fast as the critic until now.
DRIVER_FIRST = BY_REWARD_FIRST | {"actor_rate_share": 1.0, "error_strength": 1.0}

# ---- The campaign ----------------------------------------------------------------------------

# 4-fold cross-validation on the 47 training tracks: every setting is trained 4 times. Each time
# another group of tracks is left out and scores it; the score of a setting is the mean.
GROUPS = 4
COPIES_TOGETHER, DRIVERS_TOGETHER = 3, 6  # tries in one simulator; the same on every computer

# Three copies, because four needed 7.7 GB of card memory, too much for the laptop.
METHODS = {
    "end_to_end": Method(end_to_end, end_to_end_way.train, BY_REWARD_FIRST),
    "copying": Method(copying, copying_way.train, COPYING_FIRST, together=COPIES_TOGETHER),
    "road_reader": Method(
        road_reader,
        reader_way.train,
        READER_FIRST,
        score=reader_way.score,
        computers=PICTURE_COMPUTERS,
        tries=HALF_TRIES,
    ),
}
if BEST_READER is not None:
    METHODS["driver_with_reader"] = Method(
        driver_with_reader,
        driver_way.train,
        DRIVER_FIRST,
        together=DRIVERS_TOGETHER,
        tries=HALF_TRIES,
    )

CAMPAIGN = Campaign(
    name=NAME,
    version="1",  # raise it when the code or a chain changes
    database=DATABASE,  # from database.py, which git ignores
    methods=METHODS,
    # All 47; the 12 test tracks and di_track are not in it.
    tracks=TRAINING_TRACKS[::4] if REHEARSAL else TRAINING_TRACKS,
    n_folds=GROUPS,
    rounds=(None,),  # one search with all groups; the 12 test tracks give the final answer
    inner_folds=GROUPS,  # trains on 3 groups, is scored on the other one; 4 times
    trials_per_study=TRIES,  # except where a method has its own number
    pruner_startup_trials=8,  # the first 8 always get all their trainings
    pruner_startup_cells=LEAST_TRAININGS,
    # Driving steps of one training, if nothing stops it earlier.
    search_steps=6_635_520 // SHORTER,
    # Each check drives two laps on every training track; the best network is scored.
    checks=3 if REHEARSAL else 10,
    # The measure is the share of clean laps (the package's own ``train_alone``: laps driven).
    # Ends a training from check 3 on, if the last 2 checks were not 3 points better.
    stop=EarlyStop(least_checks=3, patience=2, least_gain=0.03),
    # The slowest case, measured on the PC: 4 passes, all 10 checks, 4 trainings:
    # 2.1 s x 4,320 rounds x 4 = 10.1 h, plus the checks. The laptop needs 1.3 times as long.
    trial_timeout_s=16 * 3600,
)

# What ``prepare.py`` makes for every set of training tracks.
SEEDS = (0,)  # the search trains each setting once per group
RECORDING_DRIVERS = 8  # policies that drive while the reading errors are recorded
RECORDING_CARS = 12  # cars of each of them on each track

# ---- The finals ------------------------------------------------------------------------------

# The programs of this folder in their order; each one skips what is finished:
#   1. prepare.py          teachers                          5. question_1.py      half 2 of way 3
#   2. question_1.py       ways 1, 2, half 1 of way 3        6. choose_winners.py  the best tries
#   3. choose_reader.py    names BEST_READER, set it here    7. finals.py          the 12 seeds
#   4. prepare.py          readers and their errors          8. final_drives.py, final_table.py
# The original DeepRacer network is the reference; with DENSE = (512,) way 1 is this reference.
# 12 trainings of each winner on all 47 tracks.
FINAL_SEEDS = (3, 4) if REHEARSAL else tuple(range(3, 15))
FINAL_STOP = EarlyStop(least_checks=5, patience=3, least_gain=0.02)
# The 12 test tracks are driven once and decide. True, by hand, when all finals are trained.
UNSEEN_TRACKS_OPENED = False


if __name__ == "__main__":
    run_worker(CAMPAIGN)
    show_status(CAMPAIGN)
