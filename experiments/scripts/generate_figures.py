#!/usr/bin/env python
"""Generate figures from experiment results."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    """Generate figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("paper/figures"))
    parser.add_argument("--style", choices=["paper", "presentation"], default="paper")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # TODO: Implement figure generation
    print(f"Figures would be saved to {args.output}")


if __name__ == "__main__":
    main()
