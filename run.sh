#!/usr/bin/env bash
# カメラ実況アプリ 起動スクリプト（MLX + Gemma 4）
# 依存(mlx-vlm / pillow)は uv が自動で解決します。
set -euo pipefail
cd "$(dirname "$0")"
exec uv run --with mlx-vlm --with pillow python server.py "$@"
