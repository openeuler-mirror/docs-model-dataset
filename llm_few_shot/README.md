# 数据集验证与动态Few-shot流水线

通过大模型评估PR变更质量的框架，采用两阶段架构：先构建向量数据库，再进行智能验证。

## 功能特性

- **PR变更评估**：评估PR变更的好坏和质量
- **智能Few-shot**：基于向量相似度的动态示例选择
- **预标签支持**：自动为待验证数据生成标签分类
- **多模式验证**：支持few-shot和zero-shot对比
- **完整分析报告**：成功率、质量评分、性能时间对比
- **流式处理**：支持大规模数据的增量处理

## 数据格式

支持JSONL格式的PR变更数据，每条记录包含以下字段：

**必需字段**：
- `pr_number`: PR编号
- `file_path`: 文件路径
- `unit_id`: 变更单元ID
- `add_content`: 新增内容
- `remove_content`: 删除内容  
- `context_before`: 修改前上下文
- `context_after`: 修改后上下文
- `change_type`: 变更类型

**可选字段**：
- `pre_label`: 预标签信息（支持动态生成）
- `evaluation`: 评估结果（已有标签数据）

## 系统架构

两阶段架构：
1. **向量数据库构建**：将标签数据向量化并建立检索索引
2. **验证流程**：使用向量库进行智能few-shot验证

```
标签数据 → 向量化 → 按标签存储 → 待验证数据 → 预标签 → 验证 → 结果分析
```

## 快速开始

### 0. 安装依赖
```bash
# 安装项目依赖
pip install -r requirements.txt

# 或者安装基础依赖
pip install openai pandas tqdm sentence-transformers faiss-cpu numpy torch scikit-learn
```

### 2. 构建向量数据库
```bash
python build_embedding_database.py \
  --input-file ../data/label_data/auto_pass.jsonl \
  --output-dir data/label_embedding
```

### 3. 运行验证流程
```bash
# 一键运行
./run.sh

# 或手动运行
python pipeline.py \
  --units-data-file ../data/processed/units_prs_open.jsonl \
  --output-dir data/validation_results \
  --sample-count 10 \
  --model-name "Qwen/Qwen3-8B" \
  --api-key "YOUR_API_KEY" \
  --base-url "https://api.siliconflow.cn"
```

### 4. 主要参数

**pipeline.py 参数**：
- `--api-key`: API密钥（默认: EMPTY）
- `--base-url`: API基础URL（默认: https://api.siliconflow.cn）
- `--model-name`: 模型名称（默认: Qwen/Qwen3-8B）
- `--units-data-file`: 输入数据文件路径
- `--sample-count`: 验证样本数量（默认: 10）
- `--output-dir`: 输出目录（默认: data/validation_results）
- `--no-pre-label`: 禁用预标签功能

**build_embedding_database.py 参数**：
- `--input-file`: 输入标签数据文件路径
- `--output-dir`: 向量库输出目录（默认: data/label_embedding）
- `--model-name`: SentenceTransformers模型名称

## 输出文件

验证完成后会生成：
- **验证结果**：`data/validation_results/validation_results_*.jsonl`
- **分析报告**：`data/validation_results/analysis_report_*.txt`
- **对比数据**：`data/validation_results/comparison_data_*.json`
- **Few-shot提示词**：`data/validation_results/few_shot_prompts_*.txt`
- **Few-shot选择日志**：`logs/few_shot_selections/`
- **应用日志**：`logs/validation_*.log`

## 文件结构

```
llm_few_shot/
├── build_embedding_database.py      # 向量数据库构建器
├── embedding_retriever.py           # 向量检索器
├── embedding_few_shot_selector.py   # Few-shot选择器
├── validator.py                     # 核心验证器
├── result_analyzer.py               # 结果分析器
├── pipeline.py                      # 主流程
├── prompts.py                       # 提示词配置
├── pre_labeler.py                   # 预标签器
├── run.sh                           # 启动脚本
├── data/                            # 数据存储
│   ├── label_embedding/             # 向量数据库
│   └── validation_results/          # 验证结果
└── logs/                            # 日志文件
```

## 核心组件

- **`build_embedding_database.py`**: 构建向量数据库，按标签分类存储
- **`embedding_few_shot_selector.py`**: 基于向量相似度的智能示例选择
- **`embedding_retriever.py`**: 向量检索服务，支持FAISS索引查询
- **`pre_labeler.py`**: 预标签生成器，为待验证数据自动分类
- **`validator.py`**: 核心验证器，支持few-shot和zero-shot对比
- **`pipeline.py`**: 主流程，包含数据加载和验证流程
- **`result_analyzer.py`**: 结果分析和报告生成
- **`config.py`**: 配置管理，统一管理默认参数和环境变量
- **`prompts.py`**: 提示词模板和few-shot示例管理
