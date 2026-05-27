#!/usr/bin/env bash
#
# Setup script for Python Project Template
#
# Usage:
#   ./scripts/setup.sh <project-name> "<description>" "<author>" "<github-username>"
#
# Example:
#   ./scripts/setup.sh aetherx "Aircraft performance modeling" "Ramon Dalmau" "ramondalmau"
#

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check arguments
if [ $# -lt 4 ]; then
    echo -e "${RED}Error: Missing arguments${NC}"
    echo ""
    echo "Usage: $0 <project-name> \"<description>\" \"<author>\" \"<github-username>\""
    echo ""
    echo "Example:"
    echo "  $0 aetherx \"Aircraft performance modeling\" \"Ramon Dalmau\" \"ramondalmau\""
    exit 1
fi

PROJECT_NAME="$1"
DESCRIPTION="$2"
AUTHOR="$3"
GITHUB_USERNAME="$4"

# Convert project name to snake_case for Python package
PROJECT_SLUG="${PROJECT_NAME//-/_}"

# Get current year
YEAR=$(date +%Y)

echo -e "${GREEN}Setting up project: ${PROJECT_NAME}${NC}"
echo "  Description: ${DESCRIPTION}"
echo "  Author: ${AUTHOR}"
echo "  GitHub: ${GITHUB_USERNAME}"
echo "  Package: ${PROJECT_SLUG}"
echo ""

# Function to replace in files (works on both Linux and macOS)
replace_in_file() {
    local file="$1"
    local search="$2"
    local replace="$3"

    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        sed -i '' "s|${search}|${replace}|g" "$file"
    else
        # Linux
        sed -i "s|${search}|${replace}|g" "$file"
    fi
}

# Find all files to process (exclude .git, scripts/setup.sh itself, and binary files)
echo -e "${YELLOW}Replacing placeholders...${NC}"

# Process each file
find . -type f \
    -not -path "./.git/*" \
    -not -path "./scripts/setup.sh" \
    -not -name "*.png" \
    -not -name "*.jpg" \
    -not -name "*.ico" \
    -not -name "*.pdf" \
    | while read -r file; do

    # Check if file contains any placeholder
    if grep -q "my-project\|my_project\|Your Name\|your-username\|your.email@example.com" "$file" 2>/dev/null; then
        echo "  Processing: $file"

        # Replace placeholders
        replace_in_file "$file" "my-project" "$PROJECT_NAME"
        replace_in_file "$file" "my_project" "$PROJECT_SLUG"
        replace_in_file "$file" "Your Name" "$AUTHOR"
        replace_in_file "$file" "your-username" "$GITHUB_USERNAME"
        replace_in_file "$file" "your.email@example.com" "${GITHUB_USERNAME}@users.noreply.github.com"
        replace_in_file "$file" "A short description of your project" "$DESCRIPTION"
        replace_in_file "$file" "A short description" "$DESCRIPTION"
    fi
done

# Rename the source directory
if [ -d "src/my_project" ]; then
    echo -e "${YELLOW}Renaming src/my_project to src/${PROJECT_SLUG}${NC}"
    mv "src/my_project" "src/${PROJECT_SLUG}"
fi

# Remove this setup script (optional - user can keep it)
echo ""
read -p "Remove setup script? (y/N) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    rm -f scripts/setup.sh
    rmdir scripts 2>/dev/null || true
    echo -e "${GREEN}Setup script removed${NC}"
fi

echo ""
echo -e "${GREEN}Setup complete!${NC}"
echo ""
echo "Next steps:"
echo "  1. Review the changes: git diff"
echo "  2. Install dependencies: uv sync --all-groups"
echo "  3. Install pre-commit: uv run pre-commit install"
echo "  4. Run checks: make check"
echo "  5. Commit: git add -A && git commit -m 'feat: initialize ${PROJECT_NAME}'"
echo ""
