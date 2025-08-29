#!/bin/bash

set -e

ROOT_DIR="/Users/mapleleaf/Downloads/project/doc_extractor/docs-model-dataset"
LABEL_INPUT="$ROOT_DIR/data/filtered_data/valid_data_20250805_164357.jsonl"
LABEL_DIR="$ROOT_DIR/data/label_data"
UNITS_FILE="$ROOT_DIR/data/processed/units_prs_open.jsonl"
OUT_DIR="$ROOT_DIR/data/validation_results"
MODEL_NAME="${MODEL_NAME:-deepseek-ai/DeepSeek-R1-0528-Qwen3-8B}"
BASE_URL="${BASE_URL:-https://api.siliconflow.cn}"
API_KEY="${API_KEY:-EMPTY}"

# 使用当前激活环境的 Python（可用 PYTHON_BIN 覆盖）
PYTHON_BIN="${PYTHON_BIN:-$(which python)}"

# 创建必要的目录
mkdir -p "$LABEL_DIR" "$OUT_DIR" "Logs"

# 请求耗时日志文件（可通过环境变量覆盖）
REQUEST_LOG_FILE="${REQUEST_LOG_FILE:-$OUT_DIR/request_times_$(date +%F_%H%M%S).csv}"

# Few-shot prompt日志文件（可通过环境变量覆盖）
PROMPT_LOG_FILE="${PROMPT_LOG_FILE:-$OUT_DIR/few_shot_prompts_$(date +%F_%H%M%S).txt}"

REQUEST_LOG_FILE="$REQUEST_LOG_FILE" PROMPT_LOG_FILE="$PROMPT_LOG_FILE" $PYTHON_BIN "$(dirname "$0")/pipeline.py" \
  --data-for-label-split "$LABEL_INPUT" \
  --label-output-dir "$LABEL_DIR" \
  --units-data-file "$UNITS_FILE" \
  --output-dir "$OUT_DIR" \
  --sample-count 1000 \
  --model-name "$MODEL_NAME" \
  --api-key "$API_KEY" \
  --base-url "$BASE_URL"

echo "Done. Results in: $OUT_DIR"
echo "Request times logged at: $REQUEST_LOG_FILE"
echo "Few-shot prompts logged at: $PROMPT_LOG_FILE"
echo "Application logs saved in: Logs/"


