"""Policies with gross mistakes, step 2, on a graphics card: trainings and replayed drives."""

from __future__ import annotations

from experiments.input_errors.mistakes import train_and_drive
from experiments.input_errors.settings import GROUPS

if __name__ == "__main__":
    for group in GROUPS:
        train_and_drive(group)
        print(f"END group {group}", flush=True)
    print("ALL END", flush=True)
