#!/usr/bin/env python
"""Analyze experiment results."""

from __future__ import annotations

import json
from pathlib import Path


def load_results(results_dir: Path) -> list[dict]:
    """Load all experiment results."""
    results = []
    for file_path in results_dir.glob("exp_*.json"):
        with open(file_path) as f:
            results.append(json.load(f))
    return results


def main() -> None:
    """Load and analyze results."""
    results_dir = Path("experiments/results")
    results = load_results(results_dir)

    if not results:
        print("No results found.")
        return

    print(f"Loaded {len(results)} experiments")
    # TODO: Add analysis


if __name__ == "__main__":
    main()
