#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict
from .base import FilterRule

class TrivialEdgeChangeFilter(FilterRule):
    """过滤只在开头或结尾添加/删除少量字符的修改"""
    
    def __init__(self, max_edge_length: int = 3):
        """
        初始化边缘变化过滤器
        
        Args:
            max_edge_length: 边缘变化的最大字符数，默认为3
        """
        self.max_edge_length = max_edge_length
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为边缘的微小变化"""
        add_clean = add_content.strip()
        remove_clean = remove_content.strip()
        
        if add_clean == remove_clean:
            return False
        
        if self._is_prefix_change(add_clean, remove_clean):
            return True
        
        if self._is_suffix_change(add_clean, remove_clean):
            return True
        
        return False
    
    def _is_prefix_change(self, add_content: str, remove_content: str) -> bool:
        """检查是否为开头变化"""
        common_suffix = self._find_common_suffix(add_content, remove_content)
        
        if common_suffix:
            add_prefix = add_content[:-len(common_suffix)] if common_suffix else add_content
            remove_prefix = remove_content[:-len(common_suffix)] if common_suffix else remove_content
            
            if (len(add_prefix) <= self.max_edge_length and 
                len(remove_prefix) <= self.max_edge_length):
                return True
        
        return False
    
    def _is_suffix_change(self, add_content: str, remove_content: str) -> bool:
        """检查是否为结尾变化"""
        common_prefix = self._find_common_prefix(add_content, remove_content)
        
        if common_prefix:
            add_suffix = add_content[len(common_prefix):] if common_prefix else add_content
            remove_suffix = remove_content[len(common_prefix):] if common_prefix else remove_content
            
            if (len(add_suffix) <= self.max_edge_length and 
                len(remove_suffix) <= self.max_edge_length):
                return True
        
        return False
    
    def _find_common_prefix(self, str1: str, str2: str) -> str:
        """找到两个字符串的共同前缀"""
        min_len = min(len(str1), len(str2))
        for i in range(min_len):
            if str1[i] != str2[i]:
                return str1[:i]
        return str1[:min_len]
    
    def _find_common_suffix(self, str1: str, str2: str) -> str:
        """找到两个字符串的共同后缀"""
        min_len = min(len(str1), len(str2))
        for i in range(1, min_len + 1):
            if str1[-i] != str2[-i]:
                return str1[-i+1:] if i > 1 else ""
        return str1[-min_len:] if min_len > 0 else ""
    
    def get_filter_reason(self) -> str:
        return f"trivial_edge_change: max_edge_length={self.max_edge_length}" 