# Experiments

This folder contains experimental scripts and results.

## Structure

```
experiments/
├── README.md
├── scripts/
│   ├── run_experiment.py
│   ├── analyze_results.py
│   └── generate_figures.py
└── results/
    └── *.json, *.csv
```

## Running Experiments

```bash
# Run experiments
uv run python experiments/scripts/run_experiment.py

# Analyze results
uv run python experiments/scripts/analyze_results.py

# Generate figures for paper
uv run python experiments/scripts/generate_figures.py --output paper/figures/

# Generate figures for presentation
uv run python experiments/scripts/generate_figures.py --output presentation/figures/ --style presentation
```

## See Also

- [WORKFLOW.md](../WORKFLOW.md) - Complete workflow
- [paper/README.md](../paper/README.md) - Writing the paper
- [presentation/README.md](../presentation/README.md) - Creating slides
