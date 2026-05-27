# Python Project Template

A modern Python project template with AI agent configuration for Claude Code and GitHub Copilot.

## Features

- **Modern Python Tooling**: uv, ruff, mypy, pytest, pre-commit
- **AI Agent Ready**: Claude Code skills, GitHub Copilot instructions
- **Academic Workflow**: Paper, presentation, experiments structure
- **CI/CD**: GitHub Actions for testing and releases
- **TDD Enforced**: Strict test-driven development workflow

## Quick Start

### Option 1: Use as GitHub Template

1. Click "Use this template" on GitHub
2. Clone your new repository
3. Run the setup script:

```bash
# Replace placeholders
./scripts/setup.sh my-project "Project description" "Your Name" "github-username"

# Or manually find/replace:
# - my-project → your-project-name
# - my_project → your_project_name
# - Your Name → your name
# - your-username → your GitHub username
```

### Option 2: Clone and Rename

```bash
git clone https://github.com/your-username/python-project-template.git my-project
cd my-project
rm -rf .git
git init

# Find and replace placeholders (see below)
```

## After Setup

```bash
# Install dependencies
uv sync --all-groups

# Install pre-commit hooks
uv run pre-commit install
uv run pre-commit install --hook-type commit-msg

# Verify everything works
make check
```

## Placeholders to Replace

| Placeholder | Replace With | Example |
|-------------|--------------|---------|
| `my-project` | Project name (kebab-case) | `aetherx` |
| `my_project` | Package name (snake_case) | `aetherx` |
| `Your Name` | Your name | `Ramon Dalmau` |
| `your-username` | GitHub username | `ramondalmau` |
| `your.email@example.com` | Your email | `ramon@example.com` |

## What's Included

```
my-project/
├── src/my_project/          # Source code
│   ├── __init__.py
│   └── py.typed
├── tests/                   # Tests
│   ├── __init__.py
│   └── conftest.py
├── .claude/                 # Claude Code configuration
│   ├── CLAUDE.md            # Entry point
│   ├── rules/               # Generic standards
│   │   ├── python.md
│   │   ├── testing.md
│   │   ├── git.md
│   │   ├── libraries.md
│   │   └── verification.md
│   └── skills/              # Development skills
│       ├── tdd/
│       ├── writing-plans/
│       └── systematic-debugging/
├── .github/                 # GitHub configuration
│   ├── workflows/
│   │   ├── ci.yml
│   │   └── release.yml
│   ├── copilot-instructions.md
│   └── instructions/
├── .vscode/                 # VS Code settings
│   ├── extensions.json
│   └── settings.json
├── paper/                   # Academic paper
├── presentation/            # Slides (Marp)
├── experiments/             # Experiments
├── pyproject.toml           # Package config
├── Makefile                 # Development commands
├── .pre-commit-config.yaml  # Pre-commit hooks
├── .gitignore
├── LICENSE
├── AGENTS.md                # Project-specific AI instructions
├── WORKFLOW.md              # Complete workflow guide
└── README.md                # This file
```

## Development Workflow

See [WORKFLOW.md](WORKFLOW.md) for the complete guide.

### Quick Reference

```bash
make test       # Run tests
make lint       # Run linting
make check      # Run all checks
make format     # Auto-format code

make paper      # Build paper PDF
make slides     # Build presentation PDF
```

### TDD Workflow

1. Write failing test
2. Verify it fails
3. Implement minimal code
4. Verify it passes
5. Refactor (keep tests green)

See `/tdd` skill for details.

## AI Agent Skills

### Claude Code Skills

| Skill | Purpose |
|-------|---------|
| `/tdd` | Test-driven development |
| `/writing-plans` | Implementation planning |
| `/systematic-debugging` | Debug with tests |

### External Skills (Install Separately)

```bash
# Scientific writing
git clone https://github.com/K-Dense-AI/claude-scientific-writer.git ~/.claude/skills/claude-scientific-writer

# Text humanization
git clone https://github.com/blader/humanizer.git ~/.claude/skills/humanizer
```

## Privacy

Before making repo public, hide AI and academic files:

```bash
make hide-private   # Add to .gitignore and untrack
git commit -m "chore: prepare for public release"
```

To restore:

```bash
make show-private   # Remove from .gitignore and track
```

## License

MIT License - see [LICENSE](LICENSE)

## Acknowledgments

- [obra/superpowers](https://github.com/obra/superpowers) - Inspiration for verification and planning skills
- [K-Dense-AI/claude-scientific-writer](https://github.com/K-Dense-AI/claude-scientific-writer) - Scientific writing skills
