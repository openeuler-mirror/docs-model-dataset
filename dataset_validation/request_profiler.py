"""
请求性能分析器

记录和分析API请求的性能指标，包括响应时间、状态等
"""

import csv
import logging
import os
from datetime import datetime
from typing import Optional

# 获取日志记录器
logger = logging.getLogger(__name__)


def init_request_log(log_file: str) -> None:
    """初始化请求日志文件（写入表头）。"""
    if not log_file:
        return
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    need_header = not os.path.exists(log_file) or os.path.getsize(log_file) == 0
    if need_header:
        with open(log_file, 'a', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'module', 'task_type', 'model', 'sample_id', 'pr_number', 'file_path',
                'prompt_chars', 'response_chars', 'duration_seconds', 'status', 'error'
            ])


def log_request(
    log_file: Optional[str],
    module: str,
    task_type: str,
    model: str,
    sample_id: str = '',
    pr_number: str = '',
    file_path: str = '',
    prompt_chars: int = 0,
    response_chars: int = 0,
    duration_seconds: float = 0.0,
    status: str = 'ok',
    error: str = '',
) -> None:
    """记录一次请求。

    Args:
        log_file: CSV日志文件路径（None/空则不记录）
        module: 调用来源，如 'pre_labeler' / 'validator'
        task_type: 任务类型，如 'pre_label' / 'evaluation' / 'modification'
        model: 模型名称
        sample_id: 样本ID
        pr_number: PR编号
        file_path: 文件路径
        prompt_chars: 提示词字符数
        response_chars: 响应字符数
        duration_seconds: 耗时（秒）
        status: 'ok' 或 'error'
        error: 错误信息
    """
    if not log_file:
        return
    try:
        with open(log_file, 'a', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(timespec='seconds'),
                module,
                task_type,
                model,
                sample_id,
                pr_number,
                file_path,
                int(prompt_chars or 0),
                int(response_chars or 0),
                float(f"{duration_seconds:.6f}"),
                status,
                error or ''
            ])
    except Exception:
        # 静默失败，避免影响主流程
        pass


