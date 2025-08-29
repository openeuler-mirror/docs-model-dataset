"""
数据集验证器

用于验证数据集有效性的核心类，包括：
1. 评估PR变更的好坏
2. 直接修改PR原始数据
3. 支持few-shot和无few-shot两种模式
"""

from datetime import datetime
import logging
import re
import os
from typing import Dict, Any, Tuple
from dataclasses import dataclass
from openai import OpenAI
from prompts import create_evaluation_prompt, create_modification_prompt
from few_shot_selector import FewShotSelector
from request_profiler import init_request_log, log_request

# 获取日志记录器
logger = logging.getLogger(__name__)

@dataclass
class ValidationResult:
    """验证结果数据类"""
    sample_id: str
    task_type: str  # 'evaluation' 或 'modification'
    prompt_type: str  # 'few_shot' 或 'zero_shot'
    input_content: Dict[str, Any]
    model_output: str
    processed_output: str  # 处理后的输出
    think_content: str = None  # 思考过程内容
    success: bool = True
    error: str = None
    execution_time: float = None

class DatasetValidator:
    """数据集验证器"""
    
    def __init__(self, api_key: str, base_url: str, model_name: str = "Qwen/Qwen3-8B", label_data_dir: str = "../data/label_data"):
        """
        初始化验证器
        
        Args:
            api_key: API密钥
            base_url: API基础URL
            model_name: 模型名称
        """
        self.api_key = api_key
        # 确保base_url格式正确，拼接完整的API端点
        self.base_url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model_name = model_name
        
        # 初始化OpenAI客户端
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url.rstrip("/") + "/v1"  # OpenAI客户端只需要到/v1
        )
        # few-shot选择器
        self.few_shot_selector = FewShotSelector(label_data_dir)
        
        logger.info(f"初始化数据集验证器，模型: {model_name}")
        
        # 初始化请求日志文件（从环境变量读取路径，可选）
        import os as _os
        self.request_log_file = _os.getenv('REQUEST_LOG_FILE', '')
        if self.request_log_file:
            init_request_log(self.request_log_file)
        
        # 初始化few-shot prompt日志文件
        self.prompt_log_file = _os.getenv('PROMPT_LOG_FILE', '')
        if self.prompt_log_file:
            self._init_prompt_log()
    
    def _init_prompt_log(self):
        """初始化prompt日志文件"""
        try:
            os.makedirs(os.path.dirname(self.prompt_log_file), exist_ok=True)
            if not os.path.exists(self.prompt_log_file):
                with open(self.prompt_log_file, 'w', encoding='utf-8') as f:
                    f.write("="*80 + "\n")
                    f.write("Few-shot Prompt 日志文件\n")
                    f.write(f"创建时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("="*80 + "\n\n")
            logger.info(f"Few-shot prompt日志文件: {self.prompt_log_file}")
        except Exception as e:
            logger.warning(f"初始化prompt日志文件失败: {e}")
    
    def _log_few_shot_prompt(self, sample_id: str, task_type: str, prompt: str, examples_count: int = 0):
        """记录few-shot prompt到文件"""
        if not self.prompt_log_file:
            return
        
        try:
            with open(self.prompt_log_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{'='*60}\n")
                f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"样本ID: {sample_id}\n")
                f.write(f"任务类型: {task_type}\n")
                f.write(f"Few-shot示例数量: {examples_count}\n")
                f.write(f"{'='*60}\n")
                f.write("Prompt内容:\n")
                f.write(prompt)
                f.write(f"\n{'='*60}\n\n")
        except Exception as e:
            logger.warning(f"记录prompt失败: {e}")
    
    def call_model(self, prompt: str) -> str:
        """
        调用大模型
        
        Args:
            prompt: 提示词
            
        Returns:
            模型输出
        """
        import time as _t
        start_ts = _t.time()
        prompt_len = len(prompt or '')
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=2048
            )
            content = response.choices[0].message.content
            duration = _t.time() - start_ts
            log_request(
                self.request_log_file,
                module='validator',
                task_type='generic',
                model=self.model_name,
                prompt_chars=prompt_len,
                response_chars=len(content or ''),
                duration_seconds=duration,
                status='ok'
            )
            return content
        except Exception as e:
            duration = _t.time() - start_ts
            log_request(
                self.request_log_file,
                module='validator',
                task_type='generic',
                model=self.model_name,
                prompt_chars=prompt_len,
                response_chars=0,
                duration_seconds=duration,
                status='error',
                error=str(e)
            )
            logger.error(f"调用模型失败: {e}")
            raise
    
    def process_model_output(self, output: str) -> Tuple[str, str]:
        """
        处理模型输出，分离思考过程和最终结果
        
        Args:
            output: 原始模型输出
            
        Returns:
            (processed_output, think_content): 处理后的输出和思考过程
        """
        if not output:
            return "", ""
        
        # 查找</think>标签
        think_pattern = r'</think>'
        think_match = re.search(think_pattern, output)
        
        if think_match:
            # 分割思考过程和最终结果
            think_end_pos = think_match.end()
            think_content = output[:think_end_pos].strip()
            processed_output = output[think_end_pos:].strip()
            
            logger.info(f"检测到</think>标签，分离思考过程和结果")
            return processed_output, think_content
        else:
            # 没有</think>标签，整个输出作为结果
            return output.strip(), ""
    
    def evaluate_pr_change(self, sample: Dict, use_few_shot: bool = True) -> ValidationResult:
        """
        评估PR变更的好坏
        
        Args:
            sample: 样本数据
            use_few_shot: 是否使用few-shot
            
        Returns:
            验证结果
        """
        start_time = datetime.now()
        
        try:
            # 创建提示词（动态few-shot：若sample中已有预标签则优先使用其label_id检索）
            if use_few_shot:
                label_id = None
                pre_label = sample.get('pre_label') or sample.get('evaluation') or {}
                if isinstance(pre_label, dict):
                    label_id = pre_label.get('label_id')
                    if isinstance(label_id, str) and label_id.isdigit():
                        label_id = int(label_id)
                examples = []
                # 仅当存在有效label且不为-1时才尝试取示例
                if isinstance(label_id, int) and label_id != -1:
                    examples = self.few_shot_selector.get_few_shot_examples(label_id, count=5, strategy="representative")
                prompt = create_evaluation_prompt(sample, examples if examples else [])
                
                # 记录few-shot prompt
                if examples:
                    self._log_few_shot_prompt(
                        sample.get('unit_id', 'unknown'),
                        'evaluation',
                        prompt,
                        len(examples)
                    )
            else:
                prompt = create_evaluation_prompt(sample, [])
            
            # 调用模型
            model_output = self.call_model(prompt)
            
            # 处理模型输出
            processed_output, think_content = self.process_model_output(model_output)
            
            # 计算执行时间
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ValidationResult(
                sample_id=sample.get('unit_id', 'unknown'),
                task_type='evaluation',
                prompt_type='few_shot' if (use_few_shot and examples) else 'zero_shot',
                input_content=sample,
                model_output=model_output,
                processed_output=processed_output,
                think_content=think_content,
                success=True,
                execution_time=execution_time
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return ValidationResult(
                sample_id=sample.get('unit_id', 'unknown'),
                task_type='evaluation',
                prompt_type='few_shot' if use_few_shot else 'zero_shot',
                input_content=sample,
                model_output="",
                processed_output="",
                think_content="",
                success=False,
                error=str(e),
                execution_time=execution_time
            )
    
    def modify_pr_content(self, sample: Dict, use_few_shot: bool = True) -> ValidationResult:
        """
        直接修改PR原始数据
        
        Args:
            sample: 样本数据
            use_few_shot: 是否使用few-shot
            
        Returns:
            验证结果
        """
        start_time = datetime.now()
        
        try:
            # 创建提示词
            examples = []
            if use_few_shot:
                # 从预标签中读取label
                pre_label = sample.get('pre_label') or {}
                label_id = pre_label.get('label_id')
                if isinstance(label_id, str) and label_id.isdigit():
                    label_id = int(label_id)
                if isinstance(label_id, int) and label_id != -1:
                    examples = self.few_shot_selector.get_few_shot_examples(
                        label_id,
                        count=5,
                        strategy="representative"
                    )
                prompt = create_modification_prompt(sample, examples if examples else [])
                
                # 记录few-shot prompt
                if examples:
                    self._log_few_shot_prompt(
                        sample.get('unit_id', 'unknown'),
                        'modification',
                        prompt,
                        len(examples)
                    )
            else:
                prompt = create_modification_prompt(sample, [])
            
            # 调用模型
            model_output = self.call_model(prompt)
            
            # 处理模型输出
            processed_output, think_content = self.process_model_output(model_output)
            
            # 计算执行时间
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ValidationResult(
                sample_id=sample.get('unit_id', 'unknown'),
                task_type='modification',
                prompt_type='few_shot' if (use_few_shot and examples) else 'zero_shot',
                input_content=sample,
                model_output=model_output,
                processed_output=processed_output,
                think_content=think_content,
                success=True,
                execution_time=execution_time
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            return ValidationResult(
                sample_id=sample.get('unit_id', 'unknown'),
                task_type='modification',
                prompt_type='few_shot' if use_few_shot else 'zero_shot',
                input_content=sample,
                model_output="",
                processed_output="",
                think_content="",
                success=False,
                error=str(e),
                execution_time=execution_time
            )
    
    def validate_sample(self, sample: Dict) -> Dict[str, ValidationResult]:
        """
        对单个样本进行完整验证（包括评估和修改两种任务）
        
        Args:
            sample: 样本数据
            
        Returns:
            包含所有验证结果的字典
        """
        results = {}
        
        # 1. 评估PR变更（few-shot）
        logger.info(f"评估样本 {sample.get('unit_id', 'unknown')} (few-shot)")
        results['evaluation_few_shot'] = self.evaluate_pr_change(sample, use_few_shot=True)
        
        # 2. 评估PR变更（zero-shot）
        logger.info(f"评估样本 {sample.get('unit_id', 'unknown')} (zero-shot)")
        results['evaluation_zero_shot'] = self.evaluate_pr_change(sample, use_few_shot=False)
        
        # 3. 修改PR内容（few-shot）
        logger.info(f"修改样本 {sample.get('unit_id', 'unknown')} (few-shot)")
        results['modification_few_shot'] = self.modify_pr_content(sample, use_few_shot=True)
        
        # 4. 修改PR内容（zero-shot）
        logger.info(f"修改样本 {sample.get('unit_id', 'unknown')} (zero-shot)")
        results['modification_zero_shot'] = self.modify_pr_content(sample, use_few_shot=False)
        
        return results
