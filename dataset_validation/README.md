# 数据集验证与动态Few-shot流水线

一个专门用于验证数据集有效性的框架，通过调用大模型来评估Pull Request变更的好坏，并直接修改PR中的原始数据。

## 功能特性

- **双重验证任务**：评估PR变更的好坏 + 直接修改PR原始数据
- **Few-shot vs Zero-shot对比**：自动对比两种提示词模式的效果
- **智能数据处理**：自动查找、过滤、采样验证数据
- **完整分析报告**：成功率、质量评分、性能时间对比
- **可配置的提示词**：所有prompt和few-shot示例都在单独文件中，方便调整

## 数据格式支持

### 支持的输入数据格式
框架完全支持以下JSONL格式的数据：

```json
{
  "pr_number": 15427,
  "file_path": "docs/en/docs/Installation/installation-preparations.md",
  "hunk_header": "@@ -102,6 +102,6 @@ ...",
  "add_content": "| CPU  | One CPUs|",
  "remove_content": "| CPU  | Two CPUs|",
  "unit_id": "PR15427_docs_en_docs_Installation_installation-preparations.md_unit_0",
  "context_before": " | Component | Virtualization Platform Specifications |",
  "context_after": " | Memory | ≥ 4 GB |",
  "change_type": "modify"
}
```

### 必需字段
- `pr_number`: PR编号
- `file_path`: 文件路径
- `add_content`: 修改后的内容
- `remove_content`: 修改前的内容
- `unit_id`: 唯一标识符
- `context_before`: 修改前的上下文
- `context_after`: 修改后的上下文
- `change_type`: 变更类型

## 快速开始

### 1. 安装依赖
```bash
pip install openai pandas tqdm
```

### 2. 配置和运行

#### 编辑配置文件
```bash
vim config.json
```

#### 一键运行
```bash
./run.sh
```

### 3. 管道式运行
```bash
# 将 valid_data_* 拆分为 label_data 库
python3 dataset_validation/data_splitter.py \
  --input data/filtered_data/valid_data_20250805_164357.jsonl \
  --output data/label_data

# 使用动态few-shot运行主验证
python3 dataset_validation/pipeline.py \
  --data-for-label-split data/filtered_data/valid_data_20250805_164357.jsonl \
  --label-output-dir data/label_data \
  --units-data-file data/processed/units_prs_open.jsonl \
  --output-dir data/validation_results \
  --sample-count 10
```

### 4. 手动运行
```bash
# 运行完整验证流程
python dataset_validation/pipeline.py --sample-count 20 --output-dir ./results --units-data-file path/to/your/data.jsonl

# 查看帮助
python dataset_validation/pipeline.py --help
```

### 5. 主要参数
- `--api-key`: API密钥
- `--base-url`: API基础URL  
- `--model-name`: 模型名称
- `--data-file`: 输入数据文件路径
- `--sample-count`: 验证样本数量
- `--output-dir`: 输出目录

### 6. 编程接口
```python
from validator import DatasetValidator
from data_loader import DataLoader
from result_analyzer import ResultAnalyzer

# 初始化组件
validator = DatasetValidator(api_key="your_key", base_url="your_url", label_data_dir="../data/label_data")
data_loader = DataLoader()
analyzer = ResultAnalyzer("./results")

# 执行验证
data = data_loader.load_data("../data/processed/units_prs_open.jsonl")
samples = data_loader.get_random_samples(data, 10)
results = validator.validate_sample(samples[0])
analysis = analyzer.analyze_evaluation_results(results)
```

## 自定义提示词和Few-shot示例

### 修改提示词
编辑 `prompts.py` 文件中的提示词模板：

```python
def create_evaluation_prompt(sample, use_few_shot=True):
    # 修改这里的提示词内容
    prompt = """你的自定义提示词..."""
    return prompt
```

### 修改Few-shot示例
编辑 `prompts.py` 文件中的示例：

```python
EVALUATION_EXAMPLES = [
    {
        "input": {
            # 你的自定义输入示例
        },
        "output": {
            # 你的自定义输出示例
        }
    }
]
```

## 配置管理

### 环境变量配置
```bash
export VALIDATION_API_KEY="your_api_key"
export VALIDATION_BASE_URL="http://localhost:15070"
export VALIDATION_MODEL_NAME="Qwen/Qwen3-8B"
```

### 配置文件
修改 `config.json`（可选）：
```json
{
  "api_key": "your_api_key",
  "base_url": "https://api.siliconflow.cn",
  "model_name": "Qwen/Qwen3-8B",
  "data_file": "/Users/mapleleaf/Downloads/project/doc_extractor/docs-model-dataset/data/processed/units_prs_open.jsonl",
  "output_dir": "/Users/mapleleaf/Downloads/project/doc_extractor/docs-model-dataset/data/validation_results",
  "label_data_dir": "/Users/mapleleaf/Downloads/project/doc_extractor/docs-model-dataset/data/label_data",
  "sample_count": 10
}
```

## 输出文件

验证完成后会生成：
1. **验证结果**：JSONL格式的详细记录
2. **分析报告**：TXT格式的统计分析
3. **对比数据**：JSON格式的结构化对比数据

## 文件结构

```
dataset_validation/
├── __init__.py              # 包初始化
├── validator.py             # 核心验证器
├── data_loader.py           # 数据加载器
├── result_analyzer.py       # 结果分析器
├── config.py                # 配置管理
├── pipeline.py              # 核心主流程
├── prompts.py               # 提示词和few-shot示例配置
├── run.sh                   # 启动脚本
├── config.json              # 配置文件
├── requirements.txt         # 依赖包列表
└── README.md                # 使用说明
```

## 核心功能说明

### 提示词配置 (`prompts.py`)
- `EVALUATION_EXAMPLES`: 评估任务的few-shot示例
- `MODIFICATION_EXAMPLES`: 修改任务的few-shot示例
- `create_evaluation_prompt()`: 创建评估提示词
- `create_modification_prompt()`: 创建修改提示词

### 验证器 (`validator.py`)
- `DatasetValidator`: 主要的验证类
- `ValidationResult`: 验证结果数据类
- 支持评估和修改两种任务
- 支持few-shot和zero-shot两种模式
- 自动处理模型输出中的`</think>`标签，分离思考过程和最终结果

### 数据加载器 (`data_loader.py`)
- 直接加载指定的数据文件
- 随机采样功能
- 数据统计功能

### 结果分析器 (`result_analyzer.py`)
- 分析验证结果
- 生成统计报告
- 创建对比表格

## 许可证

MIT许可证
