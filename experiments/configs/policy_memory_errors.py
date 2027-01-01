"""Memory study, step 1, on the PC: sorts the recorded errors by place."""

from __future__ import annotations

from experiments.policy_memory.recordings import write_errors

if __name__ == "__main__":
    print("\n".join(write_errors()))
