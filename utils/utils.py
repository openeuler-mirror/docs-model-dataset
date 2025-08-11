#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import logging
from typing import Any, Dict, List
from config.app_config import LOG_LEVEL, LOG_FORMAT

def setup_logging(name: str = "pr_data_constructor") -> logging.Logger:
    """设置日志配置"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL))
    
    # 避免重复添加handler
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(LOG_FORMAT)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger

def ensure_dir(path: str) -> None:
    """确保目录存在，不存在则创建"""
    os.makedirs(path, exist_ok=True)

def save_json(data: Any, filepath: str, ensure_ascii: bool = False) -> None:
    """保存数据为JSON文件"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=ensure_ascii, indent=2)

def load_json(filepath: str) -> Any:
    """加载JSON文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def append_json(data: Any, filepath: str, ensure_ascii: bool = False) -> None:
    """追加数据到JSON文件（如果文件不存在则创建）"""
    ensure_dir(os.path.dirname(filepath))
    
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump([data], f, ensure_ascii=ensure_ascii, indent=2)
    else:
        with open(filepath, 'r', encoding='utf-8') as f:
            try:
                existing_data = json.load(f)
            except Exception:
                existing_data = []
        
        existing_data.append(data)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(existing_data, f, ensure_ascii=ensure_ascii, indent=2)

def save_jsonl(data_list: List[Dict], filepath: str, ensure_ascii: bool = False) -> None:
    """保存数据为JSONL格式（每行一个JSON对象）"""
    ensure_dir(os.path.dirname(filepath))
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=ensure_ascii) + '\n')

def load_jsonl(filepath: str) -> List[Dict]:
    """加载JSONL文件"""
    data_list = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data_list.append(json.loads(line))
    return data_list 

def append_batch_to_json(batch, filepath, ensure_ascii: bool = False):
    """将一批数据追加到标准json数组文件（自动创建/合并/保存）"""
    import os, json
    ensure_dir(os.path.dirname(filepath))
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = []
    data.extend(batch)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=ensure_ascii, indent=2)

def find_latest_file(directory, pattern):
    """查找目录下最新的文件（按pattern匹配）"""
    import os, glob
    if not os.path.exists(directory):
        return None
    files = glob.glob(os.path.join(directory, pattern))
    if not files:
        return None
    return max(files, key=os.path.getmtime) 