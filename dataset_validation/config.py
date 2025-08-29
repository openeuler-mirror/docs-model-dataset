"""
配置文件

存储数据集验证器的配置参数
"""

import os
from typing import Dict, Any

class ValidationConfig:
    """验证配置类"""
    
    # 移除不必要的默认值，强制从文件/环境/入参提供
    DEFAULT_CONFIG = {}
    
    def __init__(self, config_file: str = None, **kwargs):
        """
        初始化配置
        
        Args:
            config_file: 配置文件路径
            **kwargs: 其他配置参数
        """
        # 起始空配置
        self.config = {}
        
        # 从环境变量加载配置
        self._load_from_env()
        
        # 从配置文件加载（如果指定）
        if config_file and os.path.exists(config_file):
            self._load_from_file(config_file)
        
        # 从kwargs更新配置
        self.config.update(kwargs)
    
    def _load_from_env(self):
        """从环境变量加载配置"""
        env_mapping = {
            'VALIDATION_API_KEY': 'api_key',
            'VALIDATION_BASE_URL': 'base_url',
            'VALIDATION_MODEL_NAME': 'model_name',
            'VALIDATION_OUTPUT_DIR': 'output_dir',
            'VALIDATION_SAMPLE_COUNT': 'sample_count',
            'VALIDATION_LOG_LEVEL': 'log_level',
        }
        
        for env_var, config_key in env_mapping.items():
            value = os.getenv(env_var)
            if value is not None:
                if config_key == 'sample_count':
                    try:
                        self.config[config_key] = int(value)
                    except ValueError:
                        pass
                else:
                    self.config[config_key] = value
    
    def _load_from_file(self, config_file: str):
        """从配置文件加载配置"""
        try:
            import json
            with open(config_file, 'r', encoding='utf-8') as f:
                file_config = json.load(f)
                self.config.update(file_config)
        except Exception as e:
            print(f"加载配置文件失败: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        return self.config.get(key, default)
    
    def set(self, key: str, value: Any):
        """设置配置值"""
        self.config[key] = value
    
    def update(self, **kwargs):
        """更新配置"""
        self.config.update(kwargs)
