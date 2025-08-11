#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from typing import List, Dict
from .base import FilterRule

class CodeOnlyChangeFilter(FilterRule):
    """纯代码修改过滤规则 - 过滤纯代码语句修改，不含注释或自然语言"""
    
    def __init__(self, code_keywords: List[str] = None):
        """
        初始化纯代码修改过滤器
        
        Args:
            code_keywords: 代码关键词列表，用于识别代码语句
        """
        if code_keywords is None:
            code_keywords = [
                # 配置相关
                'config', 'conf', 'ini', 'yaml', 'yml', 'json', 'xml', 'toml',
                # 脚本相关
                'bash', 'sh', 'shell', 'python', 'js', 'sql',
                # 系统命令
                'systemctl', 'service', 'docker', 'kubectl', 'git',
                # 编程语言关键词
                'function', 'def', 'class', 'var', 'let', 'const', 'if', 'for', 'while',
                'import', 'export', 'require', 'include', 'package', 'module',
                # 数据库相关
                'select', 'insert', 'update', 'delete', 'create', 'drop', 'alter',
                'table', 'database', 'schema', 'index', 'primary', 'foreign',
                # 网络相关
                'http', 'https', 'tcp', 'udp', 'port', 'host', 'ip', 'dns',
                # 文件操作
                'file', 'path', 'dir', 'directory', 'mkdir', 'rm', 'cp', 'mv',
                # 权限相关
                'chmod', 'chown', 'sudo', 'root', 'user', 'group', 'permission'
            ]
        self.code_keywords = [kw.lower() for kw in code_keywords]
    
    def should_filter(self, add_content: str, remove_content: str, hunk_changes: List[Dict]) -> bool:
        """判断是否为纯代码修改"""
        add_clean = add_content.strip()
        remove_clean = remove_content.strip()
        
        # 如果内容完全相同，不是代码修改
        if add_clean == remove_clean:
            return False
        
        # 检查是否包含代码特征
        if self._is_code_only(add_clean) and self._is_code_only(remove_clean):
            return True
        
        return False
    
    def _is_code_only(self, content: str) -> bool:
        """判断内容是否为纯代码"""
        if not content:
            return False
        
        # 转换为小写进行检查
        content_lower = content.lower()
        
        # 1. 检查是否包含代码关键词
        has_code_keywords = any(keyword in content_lower for keyword in self.code_keywords)
        
        # 2. 检查是否包含代码特征符号
        has_code_symbols = any(symbol in content for symbol in [
            '=', '==', '!=', '<=', '>=', '&&', '||', '!', '&', '|',
            '(', ')', '[', ']', '{', '}', ';', ':', '->', '=>',
            '+=', '-=', '*=', '/=', '%=', '++', '--'
        ])
        
        # 3. 检查是否包含编程语言特征
        has_programming_patterns = any(re.search(pattern, content) for pattern in [
            r'^\s*[a-zA-Z_]\w*\s*=',  # 变量赋值
            r'^\s*[a-zA-Z_]\w*\s*\(',  # 函数调用
            r'^\s*[a-zA-Z_]\w*\s*\{',  # 代码块开始
            r'^\s*[a-zA-Z_]\w*\s*\[',  # 数组/对象访问
            r'^\s*[a-zA-Z_]\w*\s*\.',  # 对象属性访问
            r'^\s*[a-zA-Z_]\w*\s*->',  # 指针/引用
            r'^\s*[a-zA-Z_]\w*\s*=>',  # 箭头函数
            r'^\s*[a-zA-Z_]\w*\s*\+\+',  # 自增
            r'^\s*[a-zA-Z_]\w*\s*--',   # 自减
            r'^\s*[a-zA-Z_]\w*\s*[+\-*/%]=',  # 复合赋值
        ])
        
        # 4. 检查是否包含配置格式
        has_config_patterns = any(re.search(pattern, content) for pattern in [
            r'^\s*[a-zA-Z_]\w*\s*=\s*[^#\n]*$',  # key=value 格式
            r'^\s*[a-zA-Z_]\w*\s*:\s*[^#\n]*$',  # key: value 格式
            r'^\s*["\']?[a-zA-Z_]\w*["\']?\s*:',  # JSON/YAML 格式
        ])
        
        # 5. 检查是否包含SQL语句特征
        has_sql_patterns = any(re.search(pattern, content_lower) for pattern in [
            r'^\s*(select|insert|update|delete|create|drop|alter)\s+',
            r'^\s*(from|where|group\s+by|order\s+by|having|limit)\s+',
            r'^\s*(inner|left|right|outer)\s+join\s+',
            r'^\s*(and|or|not)\s+',
        ])
        
        # 6. 检查是否包含shell命令特征
        has_shell_patterns = any(re.search(pattern, content_lower) for pattern in [
            r'^\s*(sudo|chmod|chown|mkdir|rm|cp|mv|ls|cat|grep|find)\s+',
            r'^\s*(systemctl|service|docker|kubectl|git)\s+',
            r'^\s*[a-zA-Z_]\w*\s*\(\)\s*\{',  # 函数定义
        ])
        
        # 7. 排除包含自然语言的情况
        has_natural_language = any(re.search(pattern, content) for pattern in [
            r'[\u4e00-\u9fff]',  # 中文字符
            r'\b(the|a|an|is|are|was|were|will|can|could|should|would)\b',  # 英文常见词汇
            r'\b(说明|配置|设置|参数|选项|功能|特性|版本|更新|修复)\b',  # 中文常见词汇
        ])
        
        # 8. 排除注释
        is_comment = any(re.search(pattern, content) for pattern in [
            r'^\s*#',  # Python/bash 注释
            r'^\s*//',  # C/C++/Java 注释
            r'^\s*/\*',  # C/C++ 多行注释开始
            r'^\s*\*/',  # C/C++ 多行注释结束
            r'^\s*<!--',  # HTML 注释
            r'^\s*--',  # SQL 注释
        ])
        
        # 判断是否为纯代码：包含代码特征且不包含自然语言和注释
        is_code = (has_code_keywords or has_code_symbols or has_programming_patterns or 
                   has_config_patterns or has_sql_patterns or has_shell_patterns)
        
        return is_code and not has_natural_language and not is_comment
    
    def get_filter_reason(self) -> str:
        return "code_only_change" 