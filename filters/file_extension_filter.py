#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from typing import List, Dict
from .base import FilterRule

class FileExtensionFilter(FilterRule):
    """文件扩展名过滤规则 - 只保留.md文件"""
    
    def __init__(self, allowed_extensions: List[str] = None):
        """
        初始化文件扩展名过滤器
        
        Args:
            allowed_extensions: 允许的文件扩展名列表，默认为['.md']
        """
        if allowed_extensions is None:
            allowed_extensions = ['.md']
        self.allowed_extensions = allowed_extensions
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否应该过滤（非.md文件）"""
        # 从hunk_changes中获取文件路径信息
        if not hunk_changes:
            return False  # 如果没有hunk_changes信息，不过滤
        
        # 查找包含文件路径的hunk信息
        file_path = None
        
        # 方法1: 从hunk_changes中查找file_path
        for hunk in hunk_changes:
            if 'file_path' in hunk:
                file_path = hunk['file_path']
                break
        
        # 方法2: 如果hunk_changes是unit数据，直接查找file_path
        if not file_path and len(hunk_changes) > 0:
            # 检查第一个元素是否包含file_path（可能是unit数据）
            first_item = hunk_changes[0]
            if isinstance(first_item, dict) and 'file_path' in first_item:
                file_path = first_item['file_path']
        
        # 如果没有找到文件路径，不过滤
        if not file_path:
            return False
        
        # 获取文件扩展名
        _, file_extension = os.path.splitext(file_path)
        
        # 检查文件扩展名是否在允许列表中
        return file_extension.lower() not in [ext.lower() for ext in self.allowed_extensions]
    
    def get_filter_reason(self) -> str:
        """获取过滤原因"""
        return f"file_extension_not_allowed: {self.allowed_extensions}" 