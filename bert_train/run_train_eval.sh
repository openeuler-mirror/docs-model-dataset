#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${ROOT_DIR}/bert_train/models"
FINAL_MODEL_DIR="${MODEL_DIR}/final_model"

# 数据版本（可通过环境变量覆盖），例如：23_label_v2 / 23_label_v1
DATA_VERSION="${DATA_VERSION:-23_label_v2}"
DATA_DIR_BASE="${ROOT_DIR}/bert_train/data"
DATA_DIR="${DATA_DIR_BASE}/${DATA_VERSION}"
RESULT_DIR="${DATA_DIR}/result"

# 可配置参数
MODEL_NAME="ckiplab/bert-tiny-chinese"
EPOCHS=${EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-16}
MAX_LENGTH=${MAX_LENGTH:-512}

echo "[1/3] 检查数据是否已准备... (版本: ${DATA_VERSION})"
NEED_PREP=0
for i in 1 2 3 4 5; do
  if [ ! -s "${DATA_DIR}/fold_${i}.jsonl" ]; then
    NEED_PREP=1
    break
  fi
done
if [ ! -s "${DATA_DIR}/split_meta.json" ]; then
  NEED_PREP=1
fi

if [ ${NEED_PREP} -eq 1 ]; then
  echo "未检测到完整折分数据，开始生成（含token过滤与5折分层）..."
  mkdir -p "${DATA_DIR}"
  python3 "${ROOT_DIR}/bert_train/prepare_core_dataset.py" \
    --output_dir "${DATA_DIR}"
else
  echo "检测到现有折分数据，跳过生成步骤。"
fi

# echo "[2/3] 训练模型（fold_1-4为训练集，fold_5不参与）..."
# python3 "${ROOT_DIR}/bert_train/train_classifier.py" \
#   --data_dir "${DATA_DIR}" \
#   --output_dir "${MODEL_DIR}" \
#   --final_model_dir "${FINAL_MODEL_DIR}" \
#   --model_name "${MODEL_NAME}" \
#   --epochs "${EPOCHS}" \
#   --batch_size "${BATCH_SIZE}" \
#   --max_length "${MAX_LENGTH}"

echo "[3/3] 评测模型（使用fold_5作为测试集）..."
python3 "${ROOT_DIR}/bert_train/eval_classifier.py" \
  --data_dir "${DATA_DIR}" \
  --model_dir "${FINAL_MODEL_DIR}" \
  --result_dir "${RESULT_DIR}" \
  --max_length "${MAX_LENGTH}"

echo "完成。最终模型保存在：${FINAL_MODEL_DIR}"
echo "训练checkpoints保存在：${MODEL_DIR}"
echo "数据与评测结果保存在：${DATA_DIR} / ${RESULT_DIR}"


