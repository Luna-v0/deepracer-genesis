"""Does the car's own gyroscope find the pull better than the camera does?"""

from experiments.configs.pull_estimate import compare

if __name__ == "__main__":
    compare(("gyroscope",))
