# BERT 分类器训练模块

基于 BERT 的文档变更分类器训练和评估工具。

## 功能概述

- **数据预处理**：支持多种文本格式，自动进行 5 折分层采样
- **模型训练**：使用 HuggingFace Transformers 进行 BERT 微调
- **模型评估**：完整的分类性能评估和预测结果分析

## 文件结构

```
bert_train/
├── prepare_core_dataset.py    # 数据预处理和折分
├── train_classifier.py        # 模型训练
├── eval_classifier.py         # 模型评估  
├── run_train_eval.sh          # 一键训练评估脚本
├── requirements.txt           # 依赖包列表
├── data/                      # 训练数据目录
├── models/                    # 模型输出目录
└── README.md                  # 本文档
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 一键训练和评估

```bash
# 使用默认配置
./run_train_eval.sh

# 自定义配置
MODEL_NAME=bert-base-chinese EPOCHS=5 ./run_train_eval.sh
```

### 3. 分步执行

#### 数据预处理
```bash
python prepare_core_dataset.py \
  --input ../data/label_data/auto_pass_*.jsonl \
  --output_dir data \
  --text_format bert_pair \
  --filter_by_tokens
```

#### 模型训练
```bash
python train_classifier.py \
  --data_dir data \
  --output_dir models \
  --model_name ckiplab/bert-tiny-chinese \
  --epochs 3 \
  --batch_size 16 \
  --max_length 512
```

#### 模型评估
```bash
python eval_classifier.py \
  --data_dir data \
  --model_dir models/checkpoint-xxx \
  --result_dir data/result \
  --max_length 512
```

## 配置参数

### 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `DATA_DIR` | `bert_train/data` | 训练数据目录 |
| `MODEL_DIR` | `bert_train/models` | 模型输出目录 |
| `RESULT_DIR` | `${DATA_DIR}/result` | 评测结果目录 |
| `MODEL_NAME` | `ckiplab/bert-tiny-chinese` | 预训练模型名称 |
| `EPOCHS` | `3` | 训练轮数 |
| `BATCH_SIZE` | `16` | 批次大小 |
| `MAX_LENGTH` | `512` | 最大序列长度 |
| `TEXT_FORMAT` | `bert_pair` | 文本格式 |
| `FILTER_BY_TOKENS` | `0` | 是否按 token 长度过滤 |

### 文本格式选项

- **`bert_pair`**：将原内容和修改内容作为句对输入
- **`with_context`**：包含上下文的单一文本格式

## 输出文件

### 训练输出
- `models/checkpoint-*/`：训练检查点
- `models/label_mapping.json`：标签映射文件

### 评估输出
- `data/result/eval_metrics.json`：评估指标
- `data/result/confusion_matrix.json`：混淆矩阵
- `data/result/classification_report.txt`：分类报告
- `data/result/test_predictions.jsonl`：测试集预测结果
- `data/result/misclassified.jsonl`：误分类样本

## 数据格式

### 输入数据格式
```json
{
  "unit_id": "sample_001",
  "add_content": "新增内容",
  "remove_content": "删除内容", 
  "context_before": "前文内容",
  "context_after": "后文内容",
  "evaluation": {
    "label_id": "trivial_formatting",
    "label_name": "格式微调"
  }
}
```

### 折分后数据格式
```json
{
  "id": "sample_001",
  "text_a": "原内容",
  "text_b": "修改内容",
  "label_id": "trivial_formatting",
  "label_name": "格式微调"
}
```

## 注意事项

1. **数据要求**：确保输入数据包含必要的标签和内容字段
2. **内存使用**：大模型训练时注意 GPU 内存限制
3. **路径配置**：相对路径基于项目根目录计算
4. **依赖版本**：建议使用 requirements.txt 中指定的版本

## 性能调优

- **批次大小**：根据 GPU 内存调整 `BATCH_SIZE`
- **序列长度**：根据数据特征调整 `MAX_LENGTH`
- **学习率**：可在 `train_classifier.py` 中调整学习率策略
- **模型选择**：可选择不同的预训练模型（TinyBERT、BERT-base 等）
