# Paper

This folder contains the scientific paper for the project.

## Structure

```
paper/
├── README.md           # This file
├── paper.md            # Main paper (Markdown)
├── references.bib      # BibTeX references
└── figures/            # Paper figures
```

## Writing the Paper

### Step 1: Research Literature

```bash
/literature-review "your research topic"
```

### Step 2: Write Paper

```bash
/scientific-writing "Write a paper about X.
Use data from experiments/results/.
Follow IMRaD structure."
```

### Step 3: Humanize

```bash
/humanizer paper/paper.md
```

### Step 4: Export to PDF

```bash
make paper
# Or manually:
pandoc paper/paper.md -o paper/paper.pdf \
  --bibliography=paper/references.bib \
  --citeproc --pdf-engine=xelatex
```

## See Also

- [WORKFLOW.md](../WORKFLOW.md) - Complete workflow
- [experiments/README.md](../experiments/README.md) - Running experiments
- [presentation/README.md](../presentation/README.md) - Creating slides
