#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

planning_only=0
for arg in "$@"; do
  if [[ "$arg" == "--plan-only" || "$arg" == "--help" || "$arg" == "-h" ]]; then
    planning_only=1
  fi
done
if [[ "$planning_only" -eq 0 ]] && { [[ "$(uname -s)" != "Darwin" ]] || [[ "$(uname -m)" != "arm64" ]]; }; then
  echo "此入口需要 Apple 芯片 Mac 和原生 arm64 终端。"
  echo "只查看计划可使用 --plan-only；不会自动切换到 API。"
  exit 2
fi

python_bin=""
for candidate in ".venv-part2/bin/python" python3.12 python3.11 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if [[ "$planning_only" -eq 1 ]] && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)' >/dev/null 2>&1; then
      python_bin="$candidate"
      break
    fi
    if "$candidate" -c 'import platform,sys; raise SystemExit(0 if platform.machine()=="arm64" and sys.version_info[:2] in {(3,11),(3,12)} else 1)' >/dev/null 2>&1; then
      python_bin="$candidate"
      break
    fi
  fi
done
if [[ -z "$python_bin" ]]; then
  echo "请先安装原生 arm64 Python 3.11 或 3.12。"
  echo "已有 Python 环境会保留；本脚本不会安装 Python 或 Homebrew。"
  exit 2
fi
exec "$python_bin" scripts/run_part2_mac.py "$@"
