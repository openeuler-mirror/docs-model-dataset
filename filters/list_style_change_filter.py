#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict
from .base import FilterRule

class ListStyleChangeFilter(FilterRule):
    """列表样式变化过滤规则"""
    
    def __init__(self):
        # 定义列表符号对应关系
        self.list_symbols = {
            '-': '*',      # 短横线 -> 星号
            '*': '-',      # 星号 -> 短横线
            '+': '-',      # 加号 -> 短横线
            '-': '+',      # 短横线 -> 加号
            '*': '+',      # 星号 -> 加号
            '+': '*',      # 加号 -> 星号
        }
        
        # 有序列表数字模式
        self.ordered_list_pattern = r'^\d+[.)]\s+'
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为列表样式变化"""
        add_clean = add_content.strip()
        remove_clean = remove_content.strip()
        
        if add_clean == remove_clean:
            return False
        
        if self._is_unordered_list_change(add_clean, remove_clean):
            return True
        
        if self._is_ordered_list_change(add_clean, remove_clean):
            return True
        
        return False
    
    def _is_unordered_list_change(self, add_content: str, remove_content: str) -> bool:
        """检查是否为无序列表符号变化"""
        add_starts_with_symbol = add_content.startswith(('- ', '* ', '+ '))
        remove_starts_with_symbol = remove_content.startswith(('- ', '* ', '+ '))
        
        if not (add_starts_with_symbol and remove_starts_with_symbol):
            return False
        
        add_symbol = add_content[:2].strip()
        remove_symbol = remove_content[:2].strip()
        
        if add_symbol in self.list_symbols and remove_symbol == self.list_symbols[add_symbol]:
            return True
        if remove_symbol in self.list_symbols and add_symbol == self.list_symbols[remove_symbol]:
            return True
        
        return False
    
    def _is_ordered_list_change(self, add_content: str, remove_content: str) -> bool:
        """检查是否为有序列表符号变化"""
        add_match = re.match(self.ordered_list_pattern, add_content)
        remove_match = re.match(self.ordered_list_pattern, remove_content)
        
        if not (add_match and remove_match):
            return False
        
        add_number = re.match(r'^\d+', add_content).group()
        remove_number = re.match(r'^\d+', remove_content).group()
        
        if add_number == remove_number:
            add_symbol = add_content[len(add_number)]
            remove_symbol = remove_content[len(remove_number)]
            return add_symbol != remove_symbol and add_symbol in '.)' and remove_symbol in '.)'
        
        return False
    
    def get_filter_reason(self) -> str:
        return "list_style_change" 