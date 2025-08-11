#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from urllib.parse import urlparse
from typing import List, Dict
from .base import FilterRule

class UrlChangeFilter(FilterRule):
    """链接小幅修改过滤规则"""
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为链接的小幅修改"""
        add_clean = add_content.strip('+- ')
        remove_clean = remove_content.strip('+- ')
        
        if not remove_clean.startswith('http') or not add_clean.startswith('http'):
            return False
        
        try:
            add_url = urlparse(add_clean)
            remove_url = urlparse(remove_clean)
            
            add_path_base = add_url.path.split('.')[0] if '.' in add_url.path else add_url.path
            remove_path_base = remove_url.path.split('.')[0] if '.' in remove_url.path else remove_url.path
            
            if (add_url.scheme == remove_url.scheme and 
                add_url.netloc == remove_url.netloc and 
                add_path_base == remove_path_base):
                return True
                
        except Exception:
            pass
        
        return False
    
    def get_filter_reason(self) -> str:
        return "url_change" 