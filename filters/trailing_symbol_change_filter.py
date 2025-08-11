#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict
from .base import FilterRule

class TrailingSymbolChangeFilter(FilterRule):
    """语句尾部装饰符变动过滤规则 - 过滤末尾添加的标点符号等风格微调"""
    
    def __init__(self, trailing_symbols: List[str] = None):
        """
        初始化尾部装饰符变动过滤器
        
        Args:
            trailing_symbols: 尾部装饰符列表，默认为常见标点符号
        """
        if trailing_symbols is None:
            trailing_symbols = [
                # 中文标点
                '。', '，', '；', '：', '！', '？', '"', '"', ''', ''',
                # 英文标点
                '.', ',', ';', ':', '!', '?', '"', "'",
                # 其他装饰符
                ' ', '\t', '\n', '、', '…', '~', '-', '_'
            ]
        self.trailing_symbols = trailing_symbols
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为尾部装饰符变动"""
        add_clean = add_content.strip()
        remove_clean = remove_content.strip()
        
        if add_clean == remove_clean:
            return False
        
        if self._is_trailing_symbol_change(add_clean, remove_clean):
            return True
        
        return False
    
    def _is_trailing_symbol_change(self, add_content: str, remove_content: str) -> bool:
        """检查是否为尾部装饰符变动"""
        add_without_trailing = self._remove_trailing_symbols(add_content)
        remove_without_trailing = self._remove_trailing_symbols(remove_content)
        
        if add_without_trailing == remove_without_trailing and add_without_trailing:
            add_trailing = add_content[len(add_without_trailing):]
            remove_trailing = remove_content[len(remove_without_trailing):]
            
            if self._contains_only_trailing_symbols(add_trailing) and \
               self._contains_only_trailing_symbols(remove_trailing):
                return True
        
        return False
    
    def _remove_trailing_symbols(self, content: str) -> str:
        """去除尾部装饰符"""
        if not content:
            return content
        
        for i in range(len(content) - 1, -1, -1):
            if content[i] not in self.trailing_symbols:
                return content[:i + 1]
        
        return ""
    
    def _contains_only_trailing_symbols(self, content: str) -> bool:
        """检查内容是否只包含尾部装饰符"""
        if not content:
            return True
        
        return all(char in self.trailing_symbols for char in content)
    
    def get_filter_reason(self) -> str:
        return "trailing_symbol_change" 