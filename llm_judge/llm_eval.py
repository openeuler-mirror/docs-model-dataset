from openai import OpenAI
import json
import os
import datetime
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass, asdict
import pandas as pd
from tqdm import tqdm
import asyncio
import aiohttp
import threading
from queue import Queue

DOCUMENT_QUALITY_TAGS = [
    # ===== 拼写类 =====
    {"label_id": 1, "type": "拼写-英文大小写规范", "detail": "英文单词大小写错误或不一致（含专有名词、同词多种写法）", "unit": "句子/章节"},
    {"label_id": 2, "type": "拼写-中文相似字错误", "detail": "中文相似字或词写错，如'阈值'写成'阀值'", "unit": "句子"},
    {"label_id": 3, "type": "拼写-中文误触多余字", "detail": "键盘误触造成多余文字，句子不通顺", "unit": "句子"},

    # ===== 超链接类 =====
    {"label_id": 4, "type": "超链接-描述与格式错误", "detail": "超链接文字描述或格式（如缺少书名号）错误", "unit": "超链接"},

    # ===== 空格类 =====
    {"label_id": 5, "type": "空格-中英文与标点空格错误", "detail": "中英文混排、标点、句尾等空格使用不规范", "unit": "句子/代码行"},

    # ===== 标点类 =====
    {"label_id": 6, "type": "标点-代码中含中文标点", "detail": "英文代码示例中含中文标点（注释除外）", "unit": "句子"},
    {"label_id": 7, "type": "标点-中文用英文标点", "detail": "中文字段错误使用英文标点", "unit": "句子"},
    {"label_id": 8, "type": "标点-同级内容结尾一致性", "detail": "同一级内容结尾标点不一致", "unit": "章节内容"},
    {"label_id": 9, "type": "标点-表格列表结尾一致性", "detail": "表格/列表结尾符号不一致", "unit": "表格"},
    {"label_id": 10, "type": "标点-顿号使用错误", "detail": "顿号'、'使用不当", "unit": "句子"},
    {"label_id": 11, "type": "标点-其他错误", "detail": "成对标点缺失、中英文标点混用、注释符错误等", "unit": "句子/段落/代码"},

    # ===== 格式 & 版式类 =====
    {"label_id": 12, "type": "格式-换行不一致", "detail": "同一级内容换行格式不一致", "unit": "段落"},
    {"label_id": 13, "type": "版式-排版错误", "detail": "图片位置、行间距等排版错误", "unit": "文档"},

    # ===== 内容优化类 =====
    {"label_id": 14, "type": "内容-语义与表达优化", "detail": "句子表达不清晰或有歧义，需要优化", "unit": "句子/段落"},
    {"label_id": 15, "type": "内容-结构优化", "detail": "文档结构或标题层级混乱，需要调整", "unit": "章节/文档"},
    {"label_id": 16, "type": "内容-完整性补充", "detail": "缺失的信息或步骤，需要补充", "unit": "句子/段落"},
    {"label_id": 17, "type": "内容-冗余与精简", "detail": "存在重复或无效内容，应精简", "unit": "句子/段落"},
    {"label_id": 18, "type": "内容-标题优化", "detail": "标题不准确、不精炼或层级不合理", "unit": "标题"},
    {"label_id": 19, "type": "内容-术语与技术准确性", "detail": "专业术语、参数、路径、命令等不准确", "unit": "句子/段落"},

    # ===== 标记与代码类 =====
    {"label_id": 20, "type": "标记-文档标记规范化", "detail": "Markdown/HTML/XML/注释/元数据等标记不规范", "unit": "文档/代码块"},
    {"label_id": 21, "type": "标记-代码块规范", "detail": "代码块缺少语言标识或格式不正确", "unit": "代码块"},

    # ===== 文件与路径类 =====
    {"label_id": 22, "type": "文件-命名与路径规范", "detail": "文件名、路径或扩展名使用不一致/错误", "unit": "文件"},

    # ===== 兜底类 =====
    {"label_id": 23, "type": "其他", "detail": "不属于以上任何类别的情况", "unit": "文档/句子"}
]



# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class EvaluationResult:
    """评估结果数据类"""
    is_valid: bool
    valid_reason: str
    label_id: Optional[str] = None
    label_name: Optional[str] = None
    label_reason: Optional[str] = None
    error: Optional[str] = None
    raw_output: Optional[str] = None

class ThreadSafeFileWriter:
    """线程安全的文件写入器"""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.lock = threading.Lock()
        self.file_handle = open(file_path, 'w', encoding='utf-8')
    
    def write(self, content: str):
        with self.lock:
            self.file_handle.write(content)
            self.file_handle.flush()
    
    def close(self):
        with self.lock:
            if not self.file_handle.closed:
                self.file_handle.close()

class AsyncDocumentQualityEvaluator:
    """异步文档质量评估器"""
    
    def __init__(self, api_key: str, base_url: str, model_name: str = "Qwen/Qwen3-8B", max_concurrency: int = 10):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model_name = model_name
        self.max_concurrency = max_concurrency
        self.evaluation_results = []
        self.output_files = {}  # 存储线程安全的文件写入器
        
    def load_samples(self, file_path: str) -> List[Dict]:
        """加载测试样本"""
        samples = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        sample = json.loads(line)
                        # 只保留 .md 文件的数据
                        if sample.get('file_path', '').endswith('.md'):
                            samples.append(sample)
            logger.info(f"成功加载 {len(samples)} 个 .md 文件样本")
        except Exception as e:
            logger.error(f"加载样本文件失败: {e}")
            raise
        return samples
    
    def construct_context(self, sample: Dict) -> Tuple[str, str, str]:
        """构造评估所需的上下文"""
        full_document = (
            sample.get('context_before', '') + 
            sample.get('remove_content', '') + 
            sample.get('context_after', '')
        )
        original_content = sample.get('remove_content', '')
        modified_content = sample.get('add_content', '')
        
        return full_document, original_content, modified_content
    
    # 合并式提示词已废弃（改为 create_validity_prompt 与 create_classification_prompt 分步使用）
    
    def create_validity_prompt(self, sample: Dict) -> str:
        """创建仅用于有效性判断的提示词（步骤1）"""
        full_doc, original, modified = self.construct_context(sample)
        # 构建标签描述，让模型了解什么样的修改是有意义的
        tags_description = ""
        for tag in DOCUMENT_QUALITY_TAGS:
            tags_description += f"{tag['label_id']}. {tag['type']}: {tag['detail']} ({tag['unit']})\n"
        
        prompt = f"""你是一位专业的技术文档优化模型训练师。请只完成"步骤1 有效性判断"，不要进行分类。

## 参考标准
以下是我们定义的23个文档质量优化标签，用于指导你判断什么样的修改是有意义的：
{tags_description}

## 有效性判断原则
基于上述标签体系，判断本次修改是否具备足够的优化教学价值：
- 如果修改属于上述标签中的某一类，说明它是「有效优化样本」
- 如果修改过于细微、不具普适性，或属于编辑者个人偏好，则视为「无效训练样本」

## 文档内容
### 完整上下文：
{full_doc}
### 修改详情：
- **修改前内容**：{original}
- **修改后内容**：{modified}

## 评估任务（仅执行步骤1）
### 步骤1：判断是否具备训练价值（is_valid）
基于上述标签体系，判断本次修改是否具备足够的优化教学价值：

有效修改特征（通常对应上述标签）：
- 改进用词表达，使句子更清晰（对应标签14：内容-语义与表达优化）
- 修复语法、拼写、标点、空格、术语格式等（对应标签1-11：拼写/超链接/空格/标点类）
- 提升结构条理，如并列表达一致性、排版统一（对应标签12-13：格式与版式类）
- 增添关键上下文、示例或澄清含义（对应标签16：内容-完整性补充）
- 优化结构与标题层级（对应标签15/18：内容-结构优化/标题优化）
- 规范化文档标记和代码块（对应标签20-21：标记类）

无效修改特征（不属于上述标签范围）：
- 内容等价，修改过于细微（如换行位置、空格数量微调）
- 编辑者习惯或风格差异，不具普适优化规律
- 仅格式或标点微调，缺乏学习价值
- 删除/替换造成信息缺失
- 属于个人写作偏好，不具通用性

## 输出要求
请严格返回如下JSON，仅包含有效性判断：
{{
"is_valid": true/false,
"valid_reason": "为什么是有效/无效"
}}
"""
        return prompt

    def create_classification_prompt(self, sample: Dict) -> str:
        """创建仅用于分类的提示词（步骤2），仅在有效时调用"""
        full_doc, original, modified = self.construct_context(sample)
        tags_description = ""
        for tag in DOCUMENT_QUALITY_TAGS:
            tags_description += f"{tag['label_id']}. {tag['type']}: {tag['detail']} ({tag['unit']})\n"
        prompt = f"""你是一位专业的技术文档优化模型训练师。该修改已被判定为“具备训练价值”。请只完成“步骤2 分类标签匹配”。

## 文档内容（用于参考分类）：
### 完整上下文：
{full_doc}
### 修改详情：
- **修改前内容**：{original}
- **修改后内容**：{modified}

## 步骤2：从下列 23 个优化类型标签中选择最贴合的一项
{tags_description}

## 输出要求
请严格返回如下JSON，仅包含分类信息：
{{
"label_id": "1-23",
"label_name": "标签名称",
"label_reason": "为何选择此标签"
}}
"""
        return prompt
        
    async def call_model_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        """异步调用模型进行评估"""
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 4096
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        try:
            async with session.post(self.base_url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                result = await resp.json()
                return result['choices'][0]['message']['content']
        except Exception as e:
            # 将模型调用失败的信息写入error.log文件
            error_entry = f"""{'='*80}
时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
错误类型: 模型调用失败
错误信息: {str(e)}
模型名称: {self.model_name}
API地址: {self.base_url}
{'='*80}

"""
            if hasattr(self, 'output_files') and 'error' in self.output_files:
                self.output_files['error'].write(error_entry)
            else:
                # 如果文件还未初始化，直接写入到控制台
                print(error_entry)
            
            logger.error(f"模型调用失败: {e}")
            raise
    
    def parse_model_output(self, output: str) -> EvaluationResult:
        """解析模型输出"""
        try:
            output = output.split("</think>")[-1].strip()
            # 尝试提取JSON
            json_start = output.find('{')
            json_end = output.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = output[json_start:json_end]
                data = json.loads(json_str)
                
                # 构建评估结果
                result = EvaluationResult(
                    is_valid=data.get('is_valid', False),
                    valid_reason=data.get('valid_reason', ''),
                    label_id=data.get('label_id'),
                    label_name=data.get('label_name'),
                    label_reason=data.get('label_reason'),
                    raw_output=output
                )
                return result
            else:
                # 未找到有效的JSON输出
                raise ValueError("未找到有效的JSON输出")
                
        except Exception as e:
            # 统一处理所有解析错误，避免重复写入
            error_type = "未找到有效的JSON输出" if "未找到有效的JSON输出" in str(e) else "解析模型输出失败"
            
            # 将错误的模型输出写入error.log文件
            error_entry = f"""{'='*80}
时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
错误类型: {error_type}
错误信息: {str(e)}
原始输出:
{output}
{'='*80}

"""
            if hasattr(self, 'output_files') and 'error' in self.output_files:
                self.output_files['error'].write(error_entry)
            else:
                # 如果文件还未初始化，直接写入到控制台
                print(error_entry)
            
            logger.error(f"解析模型输出失败: {e}")
            return EvaluationResult(
                is_valid=False,
                valid_reason="解析失败",
                error=str(e),
                raw_output=output
            )
    
    async def evaluate_sample_async(self, session: aiohttp.ClientSession, sample: Dict) -> Tuple[Dict, EvaluationResult]:
        """异步评估单个样本"""
        try:
            # 第一步：先进行有效性判断
            validity_prompt = self.create_validity_prompt(sample)
            validity_output = await self.call_model_async(session, validity_prompt)
            validity_result = self.parse_model_output(validity_output)

            # 若无效，直接返回（不进行分类）
            if not validity_result.is_valid:
                # 记录提示词
                sample = {**sample, 'prompts': {'validity': validity_prompt, 'classification': None}}
                return sample, EvaluationResult(
                    is_valid=False,
                    valid_reason=validity_result.valid_reason,
                    label_id=None,
                    label_name=None,
                    label_reason=None,
                    error=validity_result.error,
                    raw_output=validity_result.raw_output
                )

            # 第二步：仅对有效样本进行分类
            classification_prompt = self.create_classification_prompt(sample)
            classification_output = await self.call_model_async(session, classification_prompt)
            classification_result = self.parse_model_output(classification_output)

            # 记录提示词
            sample = {**sample, 'prompts': {'validity': validity_prompt, 'classification': classification_prompt}}

            # 合并结果：有效性来自第一步，分类来自第二步
            merged = EvaluationResult(
                is_valid=True,
                valid_reason=validity_result.valid_reason,
                label_id=classification_result.label_id,
                label_name=classification_result.label_name,
                label_reason=classification_result.label_reason,
                error=classification_result.error,
                raw_output=classification_result.raw_output
            )

            return sample, merged
            
        except Exception as e:
            # 将评估失败的样本信息写入error.log文件
            error_entry = f"""{'='*80}
时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
错误类型: 评估样本失败
错误信息: {str(e)}
样本信息:
文件路径: {sample.get('file_path')}
unit_id: {sample.get('unit_id')}
原始内容: {sample.get('remove_content')}
修改内容: {sample.get('add_content')}
{'='*80}

"""
            if hasattr(self, 'output_files') and 'error' in self.output_files:
                self.output_files['error'].write(error_entry)
            else:
                # 如果文件还未初始化，直接写入到控制台
                print(error_entry)
            
            logger.error(f"评估样本失败: {e}")
            result = EvaluationResult(
                is_valid=False,
                valid_reason="评估失败",
                error=str(e)
            )
            return sample, result
    
    def init_output_files(self, output_dir: str):
        """初始化输出文件"""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建线程安全的文件写入器
        jsonl_path = os.path.join(output_dir, f'evaluation_results_{timestamp}.jsonl')
        log_path = os.path.join(output_dir, f'evaluation_log_{timestamp}.txt')
        error_log_path = os.path.join(output_dir, f'error_{timestamp}.log')
        
        self.output_files['jsonl'] = ThreadSafeFileWriter(jsonl_path)
        self.output_files['log'] = ThreadSafeFileWriter(log_path)
        self.output_files['error'] = ThreadSafeFileWriter(error_log_path)
        
        self.output_dir = output_dir
        self.timestamp = timestamp
        
        logger.info(f"初始化输出文件：")
        logger.info(f"  - JSONL: {jsonl_path}")
        logger.info(f"  - 日志: {log_path}")
        logger.info(f"  - 错误日志: {error_log_path}")
    
    def close_output_files(self):
        """关闭所有打开的文件"""
        for writer in self.output_files.values():
            if writer:
                writer.close()
    
    def write_evaluation_result(self, sample: Dict, result: EvaluationResult):
        """线程安全地写入单条评估结果"""
        # 1. 写入JSONL文件
        jsonl_record = {
            # 保留原始样本的所有字段
            **sample,
            # 添加评估结果
            'evaluation': {
                'is_valid': result.is_valid,
                'valid_reason': result.valid_reason,
                'label_id': result.label_id,
                'label_name': result.label_name,
                'label_reason': result.label_reason,
                'error': result.error
            },
            'prompts': sample.get('prompts')
        }
        
        # 线程安全写入JSONL
        jsonl_line = json.dumps(jsonl_record, ensure_ascii=False) + '\n'
        self.output_files['jsonl'].write(jsonl_line)
        
        # 2. 写入日志文件
        log_entry = f"""{'='*80}
文件: {sample.get('file_path')}
unit_id: {sample.get('unit_id')}
{'-'*40}
原始内容:
{sample.get('remove_content')}
{'-'*40}
修改内容:
{sample.get('add_content')}
{'-'*40}
评估结果:
  是否有效: {result.is_valid}
  有效性理由: {result.valid_reason}
"""
        
        if result.is_valid and result.label_id:
            log_entry += f"  标签编号: {result.label_id}\n"
            log_entry += f"  标签名称: {result.label_name}\n"
            log_entry += f"  分类理由: {result.label_reason}\n"
        
        if result.error:
            log_entry += f"  错误: {result.error}\n"
            
        log_entry += f"{'='*80}\n\n"
        
        # 线程安全写入日志
        self.output_files['log'].write(log_entry)
    
    async def evaluate_all_samples_async(self, samples: List[Dict], output_dir: str):
        """异步批量评估所有样本"""
        # 初始化输出文件
        self.init_output_files(output_dir)
        
        try:
            async with aiohttp.ClientSession() as session:
                # 使用任务池模式，控制同时存在的协程数量
                pending_tasks = set()
                sample_iter = iter(samples)
                progress_bar = tqdm(total=len(samples), desc="评估进度")
                processed_count = 0
                
                # 初始化任务池
                for _ in range(min(self.max_concurrency, len(samples))):
                    try:
                        sample = next(sample_iter)
                        task = asyncio.create_task(
                            self.evaluate_sample_async(session, sample)
                        )
                        pending_tasks.add(task)
                    except StopIteration:
                        break
                
                # 处理任务
                while pending_tasks:
                    # 等待至少一个任务完成
                    done, pending_tasks = await asyncio.wait(
                        pending_tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    
                    # 处理完成的任务
                    for task in done:
                        sample, result = await task
                        
                        # 线程安全写入结果
                        self.write_evaluation_result(sample, result)
                        
                        # 保存到内存中用于后续统计
                        evaluation_record = {
                            'sample': sample,
                            'evaluation': result
                        }
                        self.evaluation_results.append(evaluation_record)
                        
                        processed_count += 1
                        progress_bar.update(1)
                        
                        # 显示进度信息
                        if result.is_valid:
                            logger.debug(f"样本 {processed_count}: ✓ 有效修改 - {result.label_name}")
                        else:
                            logger.debug(f"样本 {processed_count}: ✗ 无效修改")
                        
                        # 如果还有未处理的数据，创建新任务
                        try:
                            sample = next(sample_iter)
                            new_task = asyncio.create_task(
                                self.evaluate_sample_async(session, sample)
                            )
                            pending_tasks.add(new_task)
                        except StopIteration:
                            pass
                
                progress_bar.close()
                
        finally:
            # 确保文件被关闭
            self.close_output_files()
    
    def generate_final_reports(self):
        """生成最终的统计报告和CSV文件"""
        # 只生成统计报告，不再生成CSV文件
        stats_file = os.path.join(self.output_dir, f'statistics_report_{self.timestamp}.txt')
        self._generate_statistics_report(stats_file)
        logger.info("已生成最终报告")
    
    def _generate_statistics_report(self, file_path: str):
        """生成统计报告"""
        total = len(self.evaluation_results)
        valid_count = sum(1 for r in self.evaluation_results if r['evaluation'].is_valid)
        error_count = sum(1 for r in self.evaluation_results if r['evaluation'].error)
        
        # 收集标签分布（只按label_id统计）
        label_distribution = {}
        label_id_to_name = {}
        for record in self.evaluation_results:
            result = record['evaluation']
            if result.is_valid and result.label_id:
                label_id = str(result.label_id)
                label_distribution[label_id] = label_distribution.get(label_id, 0) + 1
                # 记录第一个遇到的名称
                if label_id not in label_id_to_name and result.label_name:
                    label_id_to_name[label_id] = result.label_name
        
        # 生成报告
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("文档质量评估统计报告\n")
            f.write(f"生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*60}\n\n")
            
            f.write("## 总体统计\n")
            f.write(f"- 总样本数: {total}\n")
            f.write(f"- 有效修改: {valid_count} ({valid_count/total*100:.1f}%)\n")
            f.write(f"- 无效修改: {total - valid_count} ({(total-valid_count)/total*100:.1f}%)\n")
            f.write(f"- 处理错误: {error_count}\n\n")
            
            f.write("## 标签分布\n")
            if label_distribution:
                for label_id, count in sorted(label_distribution.items(), key=lambda x: int(x[0])):
                    label_name = label_id_to_name.get(label_id, "")
                    percentage = count / valid_count * 100 if valid_count > 0 else 0
                    if label_name:
                        f.write(f"  {label_id}: {label_name} - {count} ({percentage:.1f}%)\n")
                    else:
                        f.write(f"  {label_id}: {count} ({percentage:.1f}%)\n")
            else:
                f.write("  无有效标签数据\n")

async def main_async():
    """异步主函数"""
    # 配置参数
    config = {
        'api_key': os.getenv('API_KEY', 'EMPTY'),
        'base_url': os.getenv('BASE_URL', 'http://localhost:15070'),
        'model_name': os.getenv('MODEL_NAME', '/remote-home1/fyyuan/tool_research/models/QwQ-32B'),
        'input_file': '../data/processed/units_prs_merged.jsonl',
        'output_dir': '../logs/evaluation_results',
        'max_concurrency': int(os.getenv('MAX_CONCURRENCY', '20'))
    }
    
    # 创建异步评估器
    evaluator = AsyncDocumentQualityEvaluator(
        api_key=config['api_key'],
        base_url=config['base_url'],
        model_name=config['model_name'],
        max_concurrency=config['max_concurrency']
    )
    
    try:
        # 加载样本
        samples = evaluator.load_samples(config['input_file'])
        
        # 执行异步评估
        logger.info("开始异步评估样本...")
        await evaluator.evaluate_all_samples_async(samples, config['output_dir'])
        
        # 生成最终报告
        evaluator.generate_final_reports()
        
        logger.info("评估完成！")
        logger.info(f"结果保存在: {config['output_dir']}")
        
    except Exception as e:
        logger.error(f"评估过程出错: {e}")
        raise
    finally:
        # 确保文件被关闭
        evaluator.close_output_files()

def main():
    """主函数"""
    asyncio.run(main_async())

if __name__ == "__main__":
    main()