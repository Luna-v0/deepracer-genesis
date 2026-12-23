"""Does a steering PID on the gyroscope make the same driver finish more clean laps?"""

from experiments.configs.pull_estimate import compare

if __name__ == "__main__":
    compare(("turn_rate_loop", "turn_rate_loop_true_speed"))
