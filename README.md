# docs-model-dataset

## 介绍

本项目基于 Gitee openEuler 社区 `docs-centralized` 仓库的 PR 数据构建工具，用于获取和处理文档修改数据，生成可用于文档质量优化模型训练的数据集。  具备灵活可配置的过滤系统，支持快速扩展新规则。

## 核心特性

- **多规则过滤**：策略模式设计，可通过配置文件启用/禁用
- **详细追踪**：记录被过滤数据的原因
- **易扩展**：可快速添加自定义过滤器
- **AI智能评估**：基于大模型的文档质量评估与标签分类
- **异步处理**：支持高并发评估，提升处理效率

## 内置过滤规则

| 规则名称                  | 功能描述       | 过滤条件                                  |
| ------------------------- | -------------- | ----------------------------------------- |
| `file_extension`          | 文件类型过滤   | 只保留.md文件，过滤其他类型文件           |
| `type_base`               | 修改类型过滤   | 只保留指定类型（modify/add/delete）       |
| `trivial_whitespace`      | 格式过滤       | 过滤仅空格、换行的格式改动                |
| `code_block_language_tag` | 代码块标记过滤 | 过滤代码块语言标记的修改                  |
| `url_change`              | URL修改过滤    | 过滤URL的小幅修改（如扩展名）             |
| `markdown_heading_level`  | 标题级别过滤   | 过滤仅改变Markdown标题级别的修改          |
| `punctuation_change`      | 标点符号过滤   | 过滤中英文标点或末尾句号的小幅改动        |
| `list_style_change`       | 列表样式过滤   | 过滤列表符号变化（如 `-` ↔ `*`）          |
| `content_length`          | 内容长度过滤   | 过滤少于8个字符的短内容修改               |
| `trivial_edge_change`     | 边缘变化过滤   | 过滤只在开头或结尾添加/删除少量字符的修改 |
| `code_only_change`        | 纯代码修改过滤 | 过滤纯代码语句修改，不含注释或自然语言    |
| `trailing_symbol_change`  | 尾部装饰符过滤 | 过滤语句尾部装饰符变动（如末尾添加标点）  |
| `config_value_only`       | 配置项值过滤   | 过滤配置项值微调（如port=8080→port=80）   |

## 使用方法

### 安装

```bash
pip install -r requirements.txt
```

### 下载 PR 数据

```bash
python main.py download --state open --per_page 50 --max_pages 2
```

### 处理数据（应用过滤规则）

```bash
python main.py process \
  --input data/raw/prs_open.json \
  --output data/processed/units_filtered.jsonl \
  --rejected data/processed/rejected.jsonl
```

### 一步执行下载 + 处理

```bash
python main.py deal --state open --per_page 50 --max_pages 2
```

### AI智能评估与标签分类

```bash
# 使用大模型评估文档质量并打标签
python llm_judge/llm_eval.py

# 筛选有效数据并统计标签分布
python llm_judge/filter_valid_data.py evaluation_results.jsonl --save-valid
```

## 配置说明

### 过滤器配置结构

在 `config/app_config.py` 中配置过滤器：

```python
FILTER_CONFIG = {
    'enabled_filters': [
        "file_extension",           # 启用文件类型过滤
        "type_base",               # 启用修改类型过滤
        "content_length",          # 启用内容长度过滤
        # ... 其他过滤器
    ],
    'filter_params': {
        'file_extension': {
            'allowed_extensions': ['.md']  # 只允许.md文件
        },
        'type_base': {
            'allowed_types': ['modify']   # 只允许修改类型
        },
        'content_length': {
            'min_length': 8              # 最小字符数
        },
        'trivial_edge_change': {
            'max_edge_length': 3         # 边缘变化最大字符数
        },
        'code_only_change': {
            'code_keywords': [           # 代码关键词列表
                'config', 'conf', 'ini', 'yaml', 'yml', 'json',
                'bash', 'sh', 'shell', 'python', 'js', 'sql'
            ]
        },
        'trailing_symbol_change': {
            'trailing_symbols': [        # 尾部符号列表
                '。', '，', '；', '：', '！', '？',
                '.', ',', ';', ':', '!', '?',
                ' ', '\t', '\n', '、', '…', '~', '-', '_'
            ]
        },
        'config_value_only': {
            'config_patterns': [         # 配置项正则表达式
                r'^\s*[a-zA-Z_]\w*\s*=\s*[^#\n]*$',
                r'^\s*[a-zA-Z_]\w*\s*:\s*[^#\n]*$',
                r'^\s*["\']?[a-zA-Z_]\w*["\']?\s*:'
            ]
        }
    }
}
```

### 可配置参数说明

- **file_extension**: `allowed_extensions` - 允许的文件扩展名列表
- **type_base**: `allowed_types` - 允许的修改类型列表（modify/add/delete）
- **content_length**: `min_length` - 内容最小字符数
- **trivial_edge_change**: `max_edge_length` - 边缘变化最大字符数
- **code_only_change**: `code_keywords` - 代码关键词列表
- **trailing_symbol_change**: `trailing_symbols` - 尾部符号列表
- **config_value_only**: `config_patterns` - 配置项匹配正则表达式列表

### AI评估配置

在 `llm_judge/llm_eval.py` 中配置大模型参数：

```python
# 模型配置
model_name = "Qwen/Qwen3-8B"  # 使用的模型名称
max_concurrency = 10           # 最大并发数
api_key = "your_api_key"       # API密钥
base_url = "http://localhost:8000"  # API基础地址
```

## 输出格式

### 基础过滤后的数据格式

```json
{
  "pr_number": 123,
  "file_path": "docs/example.md",
  "hunk_header": "@@ -10,7 +10,7 @@",
  "add_content": "新的内容",
  "remove_content": "旧的内容",
  "unit_id": "PR123_docs_example_md_unit_0",
  "context_before": "上下文内容",
  "context_after": "上下文内容",
  "change_type": "modify"
}
```

### AI评估后的数据格式

```json
{
  "pr_number": 123,
  "file_path": "docs/example.md",
  "hunk_header": "@@ -10,7 +10,7 @@",
  "add_content": "新的内容",
  "remove_content": "旧的内容",
  "unit_id": "PR123_docs_example_md_unit_0",
  "context_before": "上下文内容",
  "context_after": "上下文内容",
  "change_type": "modify",
  "evaluation": {
    "is_valid": true,
    "valid_reason": "该修改修复了专业术语的拼写错误，具有教学价值",
    "label_id": "1",
    "label_name": "错别字-英文错别字",
    "label_reason": "属于专业名词的拼写错误修正，符合标签1的定义",
    "error": null
  }
}
```

### 字段说明

- `pr_number`: PR编号
- `file_path`: 文件路径
- `hunk_header`: Git diff的hunk头部信息
- `add_content`: 新增内容
- `remove_content`: 删除内容
- `unit_id`: 唯一标识符（格式：PR{编号}_{文件路径}_unit_{序号}）
- `context_before`: 修改前的上下文
- `context_after`: 修改后的上下文
- `change_type`: 修改类型（modify/add/delete）
- `evaluation`: AI评估结果
  - `is_valid`: 是否具备训练价值
  - `valid_reason`: 有效性判断理由
  - `label_id`: 标签编号（1-23）
  - `label_name`: 标签名称
  - `label_reason`: 标签选择理由
  - `error`: 评估过程中的错误信息

## 文档质量标签体系

系统定义了 23 个文档质量优化标签，分为 5 大类，涵盖错别字、超链接、标点符号、风格问题等方面。  
每个标签包含问题类型、适用范围（unit）、重要性（importance）等信息。

### 1. 错别字类（标签 1-4）
- **英文错别字**
  - 专业名词大小写错误（高，句子）
  - 同一单词大小写不一致（中，章节）
- **中文错别字**
  - 中文相似字或词写错（高，句子）
  - 键盘误触造成多余文字，句子不通顺（中，句子）

### 2. 超链接错误（标签 5-6）
- 超链接文字描述有误（中，超链接）
- 外链缺少书名号（高，超链接）

### 3. 标点符号错误（标签 7-20）

#### 空格错误（标签 7-11）
- 句末或短语末多余空格（中，句子/代码行）
- 中文文字之间无空格（中，句子）
- 中英混排缺少空格（高，句子）
- 中文标点前后无空格（运算符和章节符除外）（高，句子）
- 英文标点前无空格，后最多一个空格（中，句子）

#### 标点符号错误（标签 12-20）
- 英文代码示例中含中文标点（注释除外）（中，句子）
- 成对标点不完整（中，段落）
- 段落中中英文标点混用（高，段落）
- 中文字段使用英文标点（高，句子）
- 同一级内容结尾标点一致性（高，章节内容）
- 表格/列表结尾符号一致性（中，表格）
- 同一级内容换行格式不一致（中，段落）
- 顿号 `、` 用于并列词语停顿（中，句子）
- 代码中的注释符号错误（中，代码）

### 4. 风格问题（标签 21-22）
- 图片插入位置错误，文本有重叠（中）
- 上下文行间距不一致（中）

### 5. 其他分类（标签 23）
- 不属于以上任何分类的问题（中）


## 参与贡献

1. Fork 本仓库
2. 新建功能分支（`Feat_xxx`）
3. 提交代码
4. 新建 Pull Request