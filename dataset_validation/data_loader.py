"""
数据加载器

负责从指定文件加载数据并进行采样
"""

import json
import logging
import os
import random
from typing import Dict, List, Any

# 获取日志记录器
logger = logging.getLogger(__name__)

class DataLoader:
    """数据加载器"""
    
    def __init__(self):
        """初始化数据加载器"""
        logger.info("初始化数据加载器")
    
    def load_data(self, file_path: str) -> List[Dict]:
        """
        加载验证数据
        
        Args:
            file_path: 数据文件路径
            
        Returns:
            数据列表
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"数据文件不存在: {file_path}")
        
        logger.info(f"加载数据文件: {file_path}")
        
        data = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        sample = json.loads(line)
                        data.append(sample)
                    except json.JSONDecodeError as e:
                        logger.warning(f"第{line_num}行JSON解析失败: {e}")
                        continue
            
            logger.info(f"成功加载 {len(data)} 条数据")
            return data
            
        except Exception as e:
            logger.error(f"加载数据文件失败: {e}")
            raise
    

    
    def get_random_samples(self, data: List[Dict], count: int = 5) -> List[Dict]:
        """
        随机获取指定数量的样本
        
        Args:
            data: 数据列表
            count: 样本数量
            
        Returns:
            随机样本列表
        """
        random.seed(42)  # 设置随机种子以确保结果可重现
        
        if count >= len(data):
            return data
        
        return random.sample(data, count)
