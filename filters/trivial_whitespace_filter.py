#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict
from .base import FilterRule

class TrivialWhitespaceFilter(FilterRule):
    """只改空格换行的过滤规则"""
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为仅格式层面的改动"""
        add_lines = add_content.strip().splitlines()
        remove_lines = remove_content.strip().splitlines()
        
        if len(add_lines) != len(remove_lines):
            return False
        
        for a, r in zip(add_lines, remove_lines):
            if a.strip() == r.strip():
                continue
            if re.sub(r'\s+', '', a) != re.sub(r'\s+', '', r):
                return False
        
        return True
    
    def get_filter_reason(self) -> str:
        return "trivial_whitespace" 