#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Gitee API 配置
REPO_OWNER = "openeuler"
REPO_NAME = "docs-centralized"
ACCESS_TOKEN = ""

# API 基础URL
GITEE_API_BASE = "https://gitee.com/api/v5"

# 请求配置
REQUEST_TIMEOUT = 10
DEFAULT_PER_PAGE = 100

# 文件路径配置
DEFAULT_OUTPUT_DIR = "./pr_data_constructor/data"
RAW_DATA_DIR = "./pr_data_constructor/data/raw"
PROCESSED_DATA_DIR = "./pr_data_constructor/data/processed"

# 日志配置
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# 过滤器配置 - 统一管理
FILTER_CONFIG = {
    'enabled_filters': [
        "file_extension",                # 过滤非.md文件
        "type_base",                    # 基于修改类型的过滤
        "trivial_whitespace",           # 过滤仅格式层面的改动
        "code_block_language_tag",      # 过滤代码块语言标记修改
        "url_change",                   # 过滤链接小幅修改
        "markdown_heading_level",       # 过滤Markdown标题级别变化
        "punctuation_change",           # 过滤标点符号变化
        "list_style_change",            # 过滤列表样式变化
        "content_length",               # 过滤过短的内容
        "trivial_edge_change",          # 过滤边缘微小变化
        "code_only_change",             # 过滤纯代码修改
        "trailing_symbol_change",       # 过滤尾部装饰符变动
        "config_value_only"             # 过滤配置项值微调
    ],
    'filter_params': {
        'file_extension': {
            'allowed_extensions': ['.md']  # 只允许.md文件
        },
        'type_base': {
            'allowed_types': ['modify']  # 只允许修改，过滤add和delete
        },
        'trivial_whitespace': {},
        'code_block_language_tag': {},
        'url_change': {},
        'markdown_heading_level': {},
        'punctuation_change': {},
        'list_style_change': {},
        'content_length': {
            'min_length': 8  # 最小字符数
        },
        'trivial_edge_change': {
            'max_edge_length': 3  # 边缘变化的最大字符数
        },
        'code_only_change': {
            'code_keywords': [
                'config', 'conf', 'ini', 'yaml', 'yml', 'json', 'xml', 'toml',
                'bash', 'sh', 'shell', 'python', 'js', 'sql',
                'systemctl', 'service', 'docker', 'kubectl', 'git'
            ]
        },
        'trailing_symbol_change': {
            'trailing_symbols': [
                '。', '，', '；', '：', '！', '？', '"', '"', ''', ''',
                '.', ',', ';', ':', '!', '?', '"', "'",
                ' ', '\t', '\n', '、', '…', '~', '-', '_'
            ]
        },
        'config_value_only': {
            'config_patterns': [
                r'^\s*[a-zA-Z_]\w*\s*=\s*[^#\n]*$',
                r'^\s*[a-zA-Z_]\w*\s*:\s*[^#\n]*$',
                r'^\s*["\']?[a-zA-Z_]\w*["\']?\s*:'
            ]
        }
    }
} 