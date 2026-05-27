# Presentation

This folder contains the scientific presentation for the project.

## Structure

```
presentation/
├── README.md           # This file
├── slides.md           # Main presentation (Marp format)
└── figures/            # Presentation figures
```

## Creating the Presentation

### Step 1: Generate Slides

```bash
/scientific-slides "Create 20-minute presentation from paper/paper.md"
```

### Step 2: Humanize

```bash
/humanizer presentation/slides.md
```

### Step 3: Export

```bash
make slides      # PDF
make slides-html # HTML

# Or manually:
marp presentation/slides.md -o presentation/slides.pdf
```

## See Also

- [WORKFLOW.md](../WORKFLOW.md) - Complete workflow
- [paper/README.md](../paper/README.md) - Writing the paper
- [experiments/README.md](../experiments/README.md) - Running experiments
