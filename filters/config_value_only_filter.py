#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict
from .base import FilterRule

class ConfigValueOnlyFilter(FilterRule):
    """配置项值微调过滤规则 - 过滤配置项值的微小变化，如port=8080→port=80"""
    
    def __init__(self, config_patterns: List[str] = None):
        """
        初始化配置项值微调过滤器
        
        Args:
            config_patterns: 配置项模式列表，用于识别配置项
        """
        if config_patterns is None:
            config_patterns = [
                # 常见配置项模式
                r'^\s*[a-zA-Z_]\w*\s*=\s*[^#\n]*$',  # key=value
                r'^\s*[a-zA-Z_]\w*\s*:\s*[^#\n]*$',  # key: value
                r'^\s*["\']?[a-zA-Z_]\w*["\']?\s*:',  # JSON/YAML格式
                r'^\s*<[a-zA-Z_]\w*\s+[^>]*>',  # XML格式
                r'^\s*[a-zA-Z_]\w*\s+[^\s]+',  # 空格分隔的配置
            ]
        self.config_patterns = config_patterns
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为配置项值微调"""
        add_clean = add_content.strip()
        remove_clean = remove_content.strip()
        
        # 如果内容完全相同，不是配置项值微调
        if add_clean == remove_clean:
            return False
        
        # 检查是否为配置项值微调
        if self._is_config_value_change(add_clean, remove_clean):
            return True
        
        return False
    
    def _is_config_value_change(self, add_content: str, remove_content: str) -> bool:
        """检查是否为配置项值微调"""
        # 检查是否匹配配置项模式
        add_is_config = self._matches_config_pattern(add_content)
        remove_is_config = self._matches_config_pattern(remove_content)
        
        if not (add_is_config and remove_is_config):
            return False
        
        # 提取配置项名称和值
        add_key, add_value = self._extract_config_key_value(add_content)
        remove_key, remove_value = self._extract_config_key_value(remove_content)
        
        # 如果配置项名称相同，但值不同，则可能是配置项值微调
        if add_key and remove_key and add_key == remove_key:
            # 检查值的变化是否只是数字、字符串等简单变化
            if self._is_simple_value_change(add_value, remove_value):
                return True
        
        return False
    
    def _matches_config_pattern(self, content: str) -> bool:
        """检查内容是否匹配配置项模式"""
        return any(re.match(pattern, content) for pattern in self.config_patterns)
    
    def _extract_config_key_value(self, content: str) -> tuple:
        """提取配置项的名称和值"""
        # 处理 key=value 格式
        if '=' in content:
            parts = content.split('=', 1)
            if len(parts) == 2:
                key = parts[0].strip()
                value = parts[1].strip()
                return key, value
        
        # 处理 key: value 格式
        if ':' in content:
            parts = content.split(':', 1)
            if len(parts) == 2:
                key = parts[0].strip()
                value = parts[1].strip()
                return key, value
        
        # 处理空格分隔的格式
        parts = content.split()
        if len(parts) >= 2:
            key = parts[0]
            value = ' '.join(parts[1:])
            return key, value
        
        return None, None
    
    def _is_simple_value_change(self, value1: str, value2: str) -> bool:
        """检查值的变化是否只是简单的数字、字符串等变化"""
        if not value1 or not value2:
            return False
        
        # 去除引号和空白
        value1_clean = value1.strip('"\' \t\n')
        value2_clean = value2.strip('"\' \t\n')
        
        # 如果值完全相同，不是变化
        if value1_clean == value2_clean:
            return False
        
        # 检查是否为数字变化
        if self._is_numeric_change(value1_clean, value2_clean):
            return True
        
        # 检查是否为简单字符串变化
        if self._is_simple_string_change(value1_clean, value2_clean):
            return True
        
        # 检查是否为布尔值变化
        if self._is_boolean_change(value1_clean, value2_clean):
            return True
        
        return False
    
    def _is_numeric_change(self, value1: str, value2: str) -> bool:
        """检查是否为数字变化"""
        try:
            num1 = float(value1)
            num2 = float(value2)
            return True
        except ValueError:
            return False
    
    def _is_simple_string_change(self, value1: str, value2: str) -> bool:
        """检查是否为简单字符串变化"""
        # 检查是否只是简单的字符串替换
        if len(value1) <= 20 and len(value2) <= 20:
            # 计算字符差异
            diff_chars = sum(1 for a, b in zip(value1, value2) if a != b)
            total_chars = max(len(value1), len(value2))
            
            # 如果差异字符数占总字符数的比例较小，认为是简单变化
            if total_chars > 0 and diff_chars / total_chars <= 0.3:
                return True
        
        return False
    
    def _is_boolean_change(self, value1: str, value2: str) -> bool:
        """检查是否为布尔值变化"""
        boolean_values = {
            'true', 'false', 'yes', 'no', 'on', 'off', 'enabled', 'disabled',
            '1', '0', 'True', 'False', 'Yes', 'No', 'On', 'Off'
        }
        
        return value1.lower() in boolean_values and value2.lower() in boolean_values
    
    def get_filter_reason(self) -> str:
        return "config_value_only" 