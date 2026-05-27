#!/usr/bin/env python
"""Run experiments and save results."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def get_git_hash() -> str:
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()[:8]
    except subprocess.CalledProcessError:
        return "unknown"


def run_experiment(experiment_id: str, parameters: dict) -> dict:
    """Run a single experiment."""
    # TODO: Implement experiment logic
    return {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "parameters": parameters,
        "results": {"metric": 0.0},
        "metadata": {"git_hash": get_git_hash()},
    }


def main() -> None:
    """Run experiments and save results."""
    parameters = {"param1": 1.0}
    experiment_id = f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    results = run_experiment(experiment_id, parameters)

    output_dir = Path("experiments/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{experiment_id}.json"
    output_file.write_text(json.dumps(results, indent=2))

    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
