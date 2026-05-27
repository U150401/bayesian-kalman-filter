.PHONY: help install dev test lint format check clean docs build release

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install package
	uv sync

dev:  ## Install with dev dependencies
	uv sync --all-groups
	uv run pre-commit install
	uv run pre-commit install --hook-type commit-msg

test:  ## Run tests
	uv run pytest tests/ -v

test-cov:  ## Run tests with coverage
	uv run pytest tests/ -v --cov=src/my_project --cov-report=term-missing --cov-report=html

lint:  ## Run linting
	uv run ruff check src/ tests/
	uv run mypy src/

format:  ## Format code
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

check: lint test  ## Run all checks (lint + test)

clean:  ## Clean build artifacts
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ .mypy_cache/ .ruff_cache/ htmlcov/ .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

docs:  ## Build documentation
	uv run mkdocs build

docs-serve:  ## Serve documentation locally
	uv run mkdocs serve

build:  ## Build package
	uv build

release:  ## Create a release (usage: make release VERSION=1.0.0)
	@if [ -z "$(VERSION)" ]; then echo "Usage: make release VERSION=1.0.0"; exit 1; fi
	git tag -a v$(VERSION) -m "Release v$(VERSION)"
	git push origin v$(VERSION)

# Academic workflow
paper:  ## Build paper PDF
	pandoc paper/paper.md -o paper/paper.pdf --bibliography=paper/references.bib --citeproc --pdf-engine=xelatex

slides:  ## Build presentation PDF
	marp presentation/slides.md -o presentation/slides.pdf

slides-html:  ## Build presentation HTML
	marp presentation/slides.md -o presentation/slides.html

# Privacy management
hide-private:  ## Hide AI config and academic files from git
	@echo "# Private (hidden via make hide-private)" >> .gitignore
	@echo ".claude/" >> .gitignore
	@echo ".cursor/" >> .gitignore
	@echo "AGENTS.md" >> .gitignore
	@echo "WORKFLOW.md" >> .gitignore
	@echo "paper/" >> .gitignore
	@echo "presentation/" >> .gitignore
	@echo "experiments/" >> .gitignore
	@git rm -r --cached .claude/ AGENTS.md WORKFLOW.md paper/ presentation/ experiments/ 2>/dev/null || true
	@echo "Private files hidden from git. Commit to apply."

show-private:  ## Restore AI config and academic files to git
	@sed -i '/^# Private (hidden via/d' .gitignore
	@sed -i '/^\.claude\/$$/d' .gitignore
	@sed -i '/^\.cursor\/$$/d' .gitignore
	@sed -i '/^AGENTS\.md$$/d' .gitignore
	@sed -i '/^WORKFLOW\.md$$/d' .gitignore
	@sed -i '/^paper\/$$/d' .gitignore
	@sed -i '/^presentation\/$$/d' .gitignore
	@sed -i '/^experiments\/$$/d' .gitignore
	@git add .claude/ AGENTS.md WORKFLOW.md paper/ presentation/ experiments/ 2>/dev/null || true
	@echo "Private files restored to git tracking. Commit to apply."
