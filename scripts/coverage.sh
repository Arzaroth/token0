#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mode=summary
floor=${TOKEN0_COVERAGE_FLOOR:-98}
while (( $# )); do
  case "$1" in
    --check|--html|--lcov) mode=${1#--} ;;
    --) shift; break ;;
    -h|--help) echo "usage: scripts/coverage.sh [--check|--html|--lcov] [-- blood-test-options]"; exit ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done

TOKEN0_KCOV=$(command -v kcov) || { echo "kcov is required" >&2; exit 1; }
mkdir -p build
(
  cd host
  BLOOD_CPU="${BLOOD_CPU:-native}" blood build --dev --opt 0 --symbols -o ../build/measured
)
TOKEN0_COVERAGE_DIR=$(mktemp -d "$PWD/build/kcov.XXXXXXXX")
export TOKEN0_COVERAGE_DIR TOKEN0_KCOV
scripts/test.sh --tag cli "$@"
kcov --merge "$TOKEN0_COVERAGE_DIR/report" "$TOKEN0_COVERAGE_DIR"/run-*
report=$TOKEN0_COVERAGE_DIR/report/kcov-merged
summary=$report/coverage.json
for path in host/*.blood; do
  case "$path" in host/package.blood|*_tests.blood) continue ;; esac
  jq -e --arg path "$PWD/$path" 'any(.files[]; .file == $path)' "$summary" >/dev/null ||
    { echo "Missing coverage for $path" >&2; exit 1; }
done
jq -r '"Blood line coverage \(.percent_covered)% (\(.covered_lines)/\(.total_lines))",
  (.files[] | select(.covered_lines != .total_lines) | "  \(.percent_covered)% \(.file)")' "$summary"
echo "Report at $report/index.html"
if [[ $mode == check ]]; then
  jq -e --argjson floor "$floor" '(.total_lines|tonumber) > 0 and
    100 * (.covered_lines|tonumber) >= $floor * (.total_lines|tonumber)' "$summary" >/dev/null ||
    { echo "Blood coverage is below $floor%" >&2; exit 1; }
fi
if [[ $mode == lcov ]]; then
  jq -r '.coverage | to_entries[] | "SF:host/\(.key)",
    (.value | to_entries[] | "DA:\(.key),\(.value)"), "end_of_record"' \
    "$report/codecov.json" > build/coverage.lcov
  echo "LCOV at build/coverage.lcov"
fi
