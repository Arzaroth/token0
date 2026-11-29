#!/usr/bin/env bash
# Line coverage of the host tools (src/token0) under pytest-cov. The kernel's
# own coverage is tracked separately (see brain/architecture/testing.md).
#
#   scripts/coverage.sh              summary, then the files with the most
#                                    uncovered lines
#   scripts/coverage.sh --check      fail below TOKEN0_COVERAGE_FLOOR (98)
#   scripts/coverage.sh --html       write htmlcov/index.html
#   scripts/coverage.sh --lcov       write build/coverage.lcov
#   scripts/coverage.sh -- ARGS      everything after -- goes to pytest
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TOP="${TOKEN0_COVERAGE_TOP:-15}"
FLOOR="${TOKEN0_COVERAGE_FLOOR:-98}"

if [[ -t 1 ]]; then B="\033[0;34m"; G="\033[0;32m"; Y="\033[0;33m"; R="\033[0;31m"; Z="\033[0m"; else B=""; G=""; Y=""; R=""; Z=""; fi
info()    { printf '%b\n' "${B}$*${Z}"; }
success() { printf '%b\n' "${G}$*${Z}"; }
warn()    { printf '%b\n' "${Y}$*${Z}"; }
fail()    { printf '%b\n' "${R}$*${Z}" >&2; }

MODE=summary
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
  --check) MODE=check ;;
  --html) MODE=html ;;
  --lcov) MODE=lcov ;;
  --) shift; EXTRA=("$@"); break ;;
  -h | --help)
    sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
    exit 0
    ;;
  *)
    fail "unknown option: $1 (pass pytest flags after --)"
    exit 1
    ;;
  esac
  shift
done

if ! command -v uv >/dev/null 2>&1; then
  fail "uv not found."
  warn "  mise install"
  exit 1
fi

cd "$REPO_DIR"
COMMON=(--cov=token0 --cov-branch -q)

case "$MODE" in
check)
  info "Running coverage, floor ${FLOOR}% of lines..."
  uv run pytest "${COMMON[@]}" --cov-report=term --cov-fail-under="$FLOOR" "${EXTRA[@]+"${EXTRA[@]}"}"
  success "Line coverage is at or above ${FLOOR}%."
  ;;
html)
  info "Running coverage (html)..."
  uv run pytest "${COMMON[@]}" --cov-report=html "${EXTRA[@]+"${EXTRA[@]}"}"
  success "Report at htmlcov/index.html"
  ;;
lcov)
  info "Running coverage (lcov)..."
  mkdir -p build
  uv run pytest "${COMMON[@]}" --cov-report=lcov:build/coverage.lcov "${EXTRA[@]+"${EXTRA[@]}"}"
  success "Report at build/coverage.lcov"
  ;;
summary)
  info "Running coverage..."
  uv run pytest "${COMMON[@]}" --cov-report=term "${EXTRA[@]+"${EXTRA[@]}"}"
  echo
  info "Most uncovered lines:"
  uv run coverage report --format=total >/dev/null
  uv run coverage json -q -o - |
    uv run python -c '
import json, sys
top = int(sys.argv[1])
files = json.load(sys.stdin)["files"]
rows = sorted(((f["summary"]["missing_lines"], f["summary"]["percent_covered"], n)
               for n, f in files.items() if f["summary"]["missing_lines"]), reverse=True)
for missing, pct, name in rows[:top]:
    print(f"  {missing:6d} uncovered  {pct:6.2f}%  {name}")
print("  (nothing uncovered)") if not rows else None
' "$TOP"
  ;;
esac
