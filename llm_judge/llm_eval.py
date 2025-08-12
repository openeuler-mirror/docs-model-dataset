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
    {"id": 1, "primary": "错别字", "secondary": "英文错别字", "detail": "专业名词大小写错误（专业名词写法错误）", "unit": "句子", "importance": "高"},
    {"id": 2, "primary": "错别字", "secondary": "英文错别字", "detail": "同一单词大小写不一致", "unit": "章节", "importance": "中"},
    {"id": 3, "primary": "错别字", "secondary": "中文错别字", "detail": "中文相似字或词写错，如'阈值'写成'阀值'", "unit": "句子", "importance": "高"},
    {"id": 4, "primary": "错别字", "secondary": "中文错别字", "detail": "键盘误触造成多余文字，句子不通顺", "unit": "句子", "importance": "中"},
    {"id": 5, "primary": "超链接错误", "secondary": "超链接错误", "detail": "超链接文字描述有误", "unit": "超链接", "importance": "中"},
    {"id": 6, "primary": "超链接错误", "secondary": "超链接错误", "detail": "外链缺少书名号", "unit": "超链接", "importance": "高"},
    {"id": 7, "primary": "标点符号错误", "secondary": "空格错误", "detail": "句末或短语末有多余空格", "unit": "句子/代码行", "importance": "中"},
    {"id": 8, "primary": "标点符号错误", "secondary": "空格错误", "detail": "中文文字之间无空格", "unit": "句子", "importance": "中"},
    {"id": 9, "primary": "标点符号错误", "secondary": "空格错误", "detail": "中英混排时，英文单词前后无空格", "unit": "句子", "importance": "高"},
    {"id": 10, "primary": "标点符号错误", "secondary": "空格错误", "detail": "中文标点前后无空格（运算符和章节符除外）", "unit": "句子", "importance": "高"},
    {"id": 11, "primary": "标点符号错误", "secondary": "空格错误", "detail": "英文标点前无空格，后最多一个空格", "unit": "句子", "importance": "中"},
    {"id": 12, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "英文代码示例中含中文标点（注释除外）", "unit": "句子", "importance": "中"},
    {"id": 13, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "成对标点不完整", "unit": "段落", "importance": "中"},
    {"id": 14, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "段落中中英文标点混用", "unit": "段落", "importance": "高"},
    {"id": 15, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "中文字段使用英文标点", "unit": "句子", "importance": "高"},
    {"id": 16, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "同一级内容结尾标点一致性", "unit": "章节内容", "importance": "高"},
    {"id": 17, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "表格/列表结尾符号一致性", "unit": "表格", "importance": "中"},
    {"id": 18, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "同一级内容换行格式不一致", "unit": "段落", "importance": "中"},
    {"id": 19, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "顿号'、'用于并列词语停顿", "unit": "句子", "importance": "中"},
    {"id": 20, "primary": "标点符号错误", "secondary": "标点符号错误", "detail": "代码中的注释符号错误", "unit": "代码", "importance": "中"},
    {"id": 21, "primary": "风格问题", "secondary": "风格问题", "detail": "图片插入位置错误，文本有重叠", "unit": "", "importance": "中"},
    {"id": 22, "primary": "风格问题", "secondary": "风格问题", "detail": "上下文行间距不一致", "unit": "", "importance": "中"},
    {"id": 23, "primary": "其他", "secondary": "其他分类", "detail": "不属于以上任何分类", "unit": "", "importance": "中"},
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
    
    def create_prompt(self, sample: Dict) -> str:
        """创建评估提示词"""
        full_doc, original, modified = self.construct_context(sample)
        
        # 构建标签描述
        tags_description = ""
        for tag in DOCUMENT_QUALITY_TAGS:
            tags_description += f"{tag['id']}. {tag['primary']}-{tag['secondary']}: {tag['detail']}\n"
        
        prompt = f"""你是一位专业的技术文档优化模型训练师。你现在的任务是**评估一条文档变更是否具备“教学价值”**，是否可以被用作训练文档优化模型的示例。
## 你的目标
从“教学角度”出发，判断以下文档修改是否具有以下价值：
- 是否展示了明确的优化模式（如错别字修复、表达更清晰、结构更合理）
- 是否具有普遍适用性（不是个别风格偏好，而是通用写作原则）
- 是否能教会模型如何写出更好、可维护的技术文档
如果修改满足上述任一项，说明它是「有效优化样本」；否则，即便内容合理，也不一定值得模型学习，视为「无效训练样本」。

## 文档内容
### 完整上下文：
{full_doc}
### 修改详情：
- **修改前内容**：{original}
- **修改后内容**：{modified}

## 评估任务

### 步骤1：判断是否具备训练价值（is_valid）
判断本次修改是否具备足够的优化教学价值，是否能成为一个有代表性的模型学习样本。

有效修改的常见类型包括但不限于：
- 改进用词表达，使句子更清晰
- 修复语法、拼写、标点、空格、术语格式等
- 提升结构条理（如并列表达一致性、排版统一）
- 增添关键上下文、示例或澄清含义

无效修改通常包括：
- 内容等价，修改过于细微（如换行位置）
- 编辑者习惯或风格差异，不具普适优化规律
- 仅格式或标点微调，缺乏学习价值
- 删除/替换造成信息缺失


### 步骤2：若有效，请分类标签匹配（label_id, label_name）
请从下列 23 个优化类型标签中选出最贴合的一项，用于指导下游模型学习不同类别的优化策略。
{tags_description}

## 输出要求
请严格按照以下JSON格式输出评估结果：
{{
"is_valid": true/false,
"valid_reason": "详细说明为什么这个修改是有效/无效的",
"label_id": "标签编号(1-22)，如果无效则为null",
"label_name": "标签名称，如'中文错别字'，如果无效则为null",
"label_reason": "解释为什么选择这个标签分类，如果无效则为null"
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
            # 创建prompt
            prompt = self.create_prompt(sample)
            
            # 调用模型
            model_output = await self.call_model_async(session, prompt)
            
            # 解析结果
            result = self.parse_model_output(model_output)
            
            return sample, result
            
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
            }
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
        'api_key': "EMPTY",
        'base_url': 'http://localhost:15070',
        'model_name': '/remote-home1/fyyuan/tool_research/models/QwQ-32B',
        'input_file': '../data/processed/units_prs_merged.jsonl',
        'output_dir': '../logs/evaluation_results',
        'max_concurrency': 20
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