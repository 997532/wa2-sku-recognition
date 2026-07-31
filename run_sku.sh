#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_PYTHON="/data/isaac/isaacsim/python.sh"
if [[ -n "${SKU_PYTHON:-}" ]]; then
  PYTHON_BIN="$SKU_PYTHON"
elif [[ -x "$ISAAC_PYTHON" ]]; then
  PYTHON_BIN="$ISAAC_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "错误: 未找到Python。请设置 SKU_PYTHON=/path/to/python" >&2
  exit 2
fi

cd "$PROJECT_DIR"
export PYTHONDONTWRITEBYTECODE=1
if [[ "${SKU_OFFLINE:-1}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi
export HF_HUB_DISABLE_TELEMETRY=1

exec "$PYTHON_BIN" -B -m sku_recognition "$@"
