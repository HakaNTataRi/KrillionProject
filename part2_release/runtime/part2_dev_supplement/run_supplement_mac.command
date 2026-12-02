#!/bin/bash
set -euo pipefail
SUPPLEMENT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SUPPLEMENT_ROOT/.." && pwd)"
SUPPLEMENT_PYTHON="$PROJECT_ROOT/.venv-part2/bin/python"
PLAN_ONLY=0
for argument in "$@"; do
  if [[ "$argument" == "--plan-only" ]]; then PLAN_ONLY=1; fi
done
if [[ ! -x "$SUPPLEMENT_PYTHON" ]]; then
  if [[ "$PLAN_ONLY" == 1 ]]; then
    SUPPLEMENT_PYTHON="$(command -v python3 || true)"
    if [[ -z "$SUPPLEMENT_PYTHON" ]]; then
      echo "ERROR: Python 3 is required for planning." >&2
      exit 2
    fi
  else
    echo "ERROR: Original environment not found: $PROJECT_ROOT/.venv-part2/bin/python" >&2
    echo "Place part2_dev_supplement inside the original KrillionProject-Part2 folder and rerun." >&2
    echo "No packages were installed and no model calls were made." >&2
    exit 2
  fi
fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
exec "$SUPPLEMENT_PYTHON" -u "$SUPPLEMENT_ROOT/run_supplement.py" "$@"
