"""Memory study, step 2, on a graphics card: the check, the trainings and the drives."""

from __future__ import annotations

from experiments.policy_memory.study import choose_changes
from experiments.policy_memory.study import main_part

if __name__ == "__main__":
    main_part(choose_changes())
    print("ALL END", flush=True)
