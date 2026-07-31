#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${SKU_PYTHON:-python3}"
TARGET="$PROJECT_DIR/vendor/transformers_5_13_1"

mkdir -p "$TARGET"
"$PYTHON_BIN" -m pip install --no-deps --target "$TARGET" \
  "transformers==5.13.1" "huggingface-hub==1.5.0"
echo "SAM3隔离依赖已安装到: $TARGET"
