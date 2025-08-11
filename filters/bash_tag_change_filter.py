#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict
from .base import FilterRule

class CodeBlockLanguageTagFilter(FilterRule):
    """代码块语言标记修改过滤规则"""
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为代码块语言标记修改"""
        # 清理内容，去除前后的空白字符
        add_clean = add_content.strip()
        remove_clean = remove_content.strip()
        
        # 匹配模式：
        # 添加内容：以```开头，后跟可选的字母数字字符（语言标识符）
        # 删除内容：仅包含```
        add_pattern = r'^```[a-zA-Z0-9]*$'
        remove_pattern = r'^```$'
        
        # 检查是否匹配代码块语言标记变化模式
        add_match = re.match(add_pattern, add_clean)
        remove_match = re.match(remove_pattern, remove_clean)
        
        return bool(add_match and remove_match)
    
    def get_filter_reason(self) -> str:
        return "code_block_language_tag_change" 