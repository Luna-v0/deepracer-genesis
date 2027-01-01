"""Memory study, step 3: applies the rule and prints the tables. No simulator."""

from __future__ import annotations

from experiments.policy_memory.results import report

if __name__ == "__main__":
    print("\n".join(report()))
