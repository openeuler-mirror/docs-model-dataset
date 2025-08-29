"""
LLM标签分析器 - 分析 label_id 为 23 的数据并给出分类建议
"""

import json
import os
import datetime
import argparse
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass
import asyncio
import aiohttp
from tqdm import tqdm
import threading

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class TaggingResult:
    """标签分析结果数据类"""
    original_label_id: int
    suggested_label_id: Optional[int] = None
    suggested_label_name: Optional[str] = None
    analysis_reason: str = ""
    confidence_score: Optional[float] = None
    # 当不属于现有22类时，模型给出的新标签建议
    new_label_suggestion: Optional[str] = None
    new_label_description: Optional[str] = None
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

class LLMTagger:
    """LLM标签分析器"""
    
    def __init__(self, api_key: str, base_url: str, model_name: str = "Qwen/Qwen3-8B", max_concurrency: int = 10):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model_name = model_name
        self.max_concurrency = max_concurrency
        self.tagging_results = []
        self.output_files = {}
        
        # 定义现有的22个标签（排除标签23）
        self.EXISTING_LABELS = [
            {"label_id": 1, "type": "英文拼写-专有名词大小写", "detail": "专业名词大小写错误（专业名词写法错误）", "unit": "句子"},
            {"label_id": 2, "type": "英文拼写-单词大小写一致性", "detail": "同一单词大小写不一致", "unit": "章节"},
            {"label_id": 3, "type": "中文拼写-相似字错误", "detail": "中文相似字或词写错，如'阈值'写成'阀值'", "unit": "句子"},
            {"label_id": 4, "type": "中文拼写-误触多余字", "detail": "键盘误触造成多余文字，句子不通顺", "unit": "句子"},
            {"label_id": 5, "type": "超链接-文字描述错误", "detail": "超链接文字描述有误", "unit": "超链接"},
            {"label_id": 6, "type": "超链接-格式缺少书名号", "detail": "外链缺少书名号", "unit": "超链接"},
            {"label_id": 7, "type": "空格-句尾多余空格", "detail": "句末或短语末有多余空格", "unit": "句子/代码行"},
            {"label_id": 8, "type": "空格-中文缺少空格", "detail": "中文文字之间无空格", "unit": "句子"},
            {"label_id": 9, "type": "空格-中英混排缺空格", "detail": "中英混排时，英文单词前后无空格", "unit": "句子"},
            {"label_id": 10, "type": "空格-中文标点缺空格", "detail": "中文标点前后无空格（运算符和章节符除外）", "unit": "句子"},
            {"label_id": 11, "type": "空格-英文标点空格错误", "detail": "英文标点前无空格，后最多一个空格", "unit": "句子"},
            {"label_id": 12, "type": "标点-代码中含中文标点", "detail": "英文代码示例中含中文标点（注释除外）", "unit": "句子"},
            {"label_id": 13, "type": "标点-成对标点缺失", "detail": "成对标点不完整", "unit": "段落"},
            {"label_id": 14, "type": "标点-中英文标点混用", "detail": "段落中中英文标点混用", "unit": "段落"},
            {"label_id": 15, "type": "标点-中文用英文标点", "detail": "中文字段使用英文标点", "unit": "句子"},
            {"label_id": 16, "type": "标点-同级内容结尾一致性", "detail": "同一级内容结尾标点一致性", "unit": "章节内容"},
            {"label_id": 17, "type": "标点-表格列表结尾一致性", "detail": "表格/列表结尾符号一致性", "unit": "表格"},
            {"label_id": 18, "type": "格式-换行不一致", "detail": "同一级内容换行格式不一致", "unit": "段落"},
            {"label_id": 19, "type": "标点-顿号使用错误", "detail": "顿号'、'用于并列词语停顿", "unit": "句子"},
            {"label_id": 20, "type": "标点-代码注释符错误", "detail": "代码中的注释符号错误", "unit": "代码"},
            {"label_id": 21, "type": "版式-图片位置错误", "detail": "图片插入位置错误，文本有重叠", "unit": ""},
            {"label_id": 22, "type": "版式-行间距不一致", "detail": "上下文行间距不一致", "unit": ""},
        ]
    
    def load_label_23_data(self, file_path: str, max_samples: int = 500) -> List[Dict]:
        """加载 label_id 为 23 的数据"""
        samples = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip() and len(samples) < max_samples:
                        try:
                            sample = json.loads(line.strip())
                            # 只保留 label_id 为 23 的数据
                            if sample.get('evaluation', {}).get('label_id') == 23:
                                samples.append(sample)
                        except json.JSONDecodeError:
                            continue
            logger.info(f"成功加载 {len(samples)} 个 label_id=23 的样本")
            return samples
        except Exception as e:
            logger.error(f"加载数据文件失败: {e}")
            raise
    
    def create_tagging_prompt(self, sample: Dict) -> str:
        """创建标签分析提示词"""
        # 构建现有标签描述
        labels_description = ""
        for label in self.EXISTING_LABELS:
            labels_description += f"{label['label_id']}. {label['type']}: {label['detail']} ({label['unit']})\n"
        
        # 获取样本信息
        full_doc = (
            sample.get('context_before', '') + 
            sample.get('remove_content', '') + 
            sample.get('context_after', '')
        )
        original_content = sample.get('remove_content', '')
        modified_content = sample.get('add_content', '')
        current_reason = sample.get('evaluation', {}).get('label_reason', '')
        
        prompt = f"""你是一位专业的技术文档质量分析专家。你的任务是分析一个被标记为"其他分类"（标签23）的文档修改，判断它是否应该被重新分类到前22个具体标签中的某一个；如果不属于这22类中的任意一类，请给出一个新的标签建议（名称+一句话定义）。

## 分析任务
请仔细分析以下文档修改，判断它是否应该被重新分类到现有的22个具体标签中，还是确实应该保持为"其他分类"。

## 现有标签分类
{labels_description}

## 待分析的文档修改
### 完整上下文：
{full_doc}

### 修改详情：
- **修改前内容**：{original_content}
- **修改后内容**：{modified_content}

### 当前分类理由：
{current_reason}

## 分析要求
1. **仔细分析**：仔细分析这个修改的具体内容和性质
2. **标签匹配**：判断是否应该重新分类到前22个标签中的某一个
3. **理由说明**：给出详细的分类理由
4. **置信度评估**：给出分类建议的置信度（0.0-1.0）

## 输出格式
请严格按照以下JSON格式输出分析结果（必须是合法JSON）：
{{
  "should_reclassify": true/false,
  "suggested_label_id": "建议的标签ID（1-22），如果不重新分类则为null",
  "suggested_label_name": "建议的标签名称，如果不重新分类则为null",
  "analysis_reason": "详细的分析理由，说明为什么建议重新分类或保持现状",
  "confidence_score": 0.85,
  "detailed_analysis": "更详细的分析过程，包括为什么选择这个标签或为什么保持其他分类",
  "new_label_suggestion": "当should_reclassify为false时，建议的新标签名称；否则为null",
  "new_label_description": "对新标签的一句话定义或边界说明；当should_reclassify为true时为null"
}}

注意：
- 如果修改确实属于前22个标签中的某一个，请建议重新分类
- 如果修改确实不属于前22个标签，请保持"其他分类"
- 置信度应该反映你的分析确定性
"""
        return prompt
    
    async def call_model_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        """异步调用模型进行分析"""
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,  # 降低温度以获得更一致的结果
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
            logger.error(f"模型调用失败: {e}")
            raise
    
    def parse_model_output(self, output: str) -> TaggingResult:
        """解析模型输出"""
        try:
            # 尝试提取JSON
            json_start = output.find('{')
            json_end = output.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = output[json_start:json_end]
                data = json.loads(json_str)
                
                # 构建标签分析结果
                result = TaggingResult(
                    original_label_id=23,
                    suggested_label_id=data.get('suggested_label_id'),
                    suggested_label_name=data.get('suggested_label_name'),
                    analysis_reason=data.get('analysis_reason', ''),
                    confidence_score=data.get('confidence_score'),
                    new_label_suggestion=data.get('new_label_suggestion'),
                    new_label_description=data.get('new_label_description'),
                    raw_output=output
                )
                return result
            else:
                raise ValueError("未找到有效的JSON输出")
                
        except Exception as e:
            logger.error(f"解析模型输出失败: {e}")
            return TaggingResult(
                original_label_id=23,
                analysis_reason="解析失败",
                error=str(e),
                raw_output=output
            )
    
    async def analyze_sample_async(self, session: aiohttp.ClientSession, sample: Dict) -> Tuple[Dict, TaggingResult]:
        """异步分析单个样本"""
        try:
            # 创建提示词
            prompt = self.create_tagging_prompt(sample)
            
            # 调用模型
            model_output = await self.call_model_async(session, prompt)
            
            # 解析结果
            result = self.parse_model_output(model_output)
            
            return sample, result
            
        except Exception as e:
            logger.error(f"分析样本失败: {e}")
            result = TaggingResult(
                original_label_id=23,
                analysis_reason="分析失败",
                error=str(e)
            )
            return sample, result
    
    def init_output_files(self, output_dir: str):
        """初始化输出文件"""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建线程安全的文件写入器
        jsonl_path = os.path.join(output_dir, f'tagging_results_{timestamp}.jsonl')
        log_path = os.path.join(output_dir, f'tagging_log_{timestamp}.txt')
        summary_path = os.path.join(output_dir, f'tagging_summary_{timestamp}.txt')
        
        self.output_files['jsonl'] = ThreadSafeFileWriter(jsonl_path)
        self.output_files['log'] = ThreadSafeFileWriter(log_path)
        self.output_files['summary'] = ThreadSafeFileWriter(summary_path)
        
        self.output_dir = output_dir
        self.timestamp = timestamp
        
        logger.info(f"初始化输出文件：")
        logger.info(f"  - JSONL: {jsonl_path}")
        logger.info(f"  - 日志: {log_path}")
        logger.info(f"  - 总结: {summary_path}")
    
    def close_output_files(self):
        """关闭所有打开的文件"""
        for writer in self.output_files.values():
            if writer:
                writer.close()
    
    def write_tagging_result(self, sample: Dict, result: TaggingResult):
        """线程安全地写入单条标签分析结果"""
        # 1. 写入JSONL文件
        jsonl_record = {
            # 保留原始样本的所有字段
            **sample,
            # 添加标签分析结果
            'tagging_analysis': {
                'original_label_id': result.original_label_id,
                'suggested_label_id': result.suggested_label_id,
                'suggested_label_name': result.suggested_label_name,
                'analysis_reason': result.analysis_reason,
                'confidence_score': result.confidence_score,
                'new_label_suggestion': result.new_label_suggestion,
                'new_label_description': result.new_label_description,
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
标签分析结果:
  原始标签: {result.original_label_id}
  建议标签: {result.suggested_label_id or '保持现状'}
  标签名称: {result.suggested_label_name or '其他分类'}
  分析理由: {result.analysis_reason}
  置信度: {result.confidence_score or 'N/A'}
"""
        
        if not result.suggested_label_id and result.new_label_suggestion:
            log_entry += f"  新标签建议: {result.new_label_suggestion}\n"
            if result.new_label_description:
                log_entry += f"  新标签定义: {result.new_label_description}\n"

        if result.error:
            log_entry += f"  错误: {result.error}\n"
            
        log_entry += f"{'='*80}\n\n"
        
        # 线程安全写入日志
        self.output_files['log'].write(log_entry)
    
    async def analyze_all_samples_async(self, samples: List[Dict], output_dir: str):
        """异步批量分析所有样本"""
        # 初始化输出文件
        self.init_output_files(output_dir)
        
        try:
            async with aiohttp.ClientSession() as session:
                # 使用任务池模式，控制同时存在的协程数量
                pending_tasks = set()
                sample_iter = iter(samples)
                progress_bar = tqdm(total=len(samples), desc="标签分析进度")
                processed_count = 0
                
                # 初始化任务池
                for _ in range(min(self.max_concurrency, len(samples))):
                    try:
                        sample = next(sample_iter)
                        task = asyncio.create_task(
                            self.analyze_sample_async(session, sample)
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
                        self.write_tagging_result(sample, result)
                        
                        # 保存到内存中用于后续统计
                        tagging_record = {
                            'sample': sample,
                            'result': result
                        }
                        self.tagging_results.append(tagging_record)
                        
                        processed_count += 1
                        progress_bar.update(1)
                        
                        # 显示进度信息
                        if result.suggested_label_id:
                            logger.debug(f"样本 {processed_count}: ✓ 建议重新分类到标签 {result.suggested_label_id}")
                        else:
                            logger.debug(f"样本 {processed_count}: ✗ 保持其他分类")
                        
                        # 如果还有未处理的数据，创建新任务
                        try:
                            sample = next(sample_iter)
                            new_task = asyncio.create_task(
                                self.analyze_sample_async(session, sample)
                            )
                            pending_tasks.add(new_task)
                        except StopIteration:
                            pass
                
                progress_bar.close()
                
        finally:
            # 文件关闭统一由调用方(main/main_async)的 finally 处理，避免总结报告阶段句柄已被关闭
            pass
    
    def generate_summary_report(self):
        """生成标签分析总结报告"""
        total = len(self.tagging_results)
        reclassified_count = sum(1 for r in self.tagging_results if r['result'].suggested_label_id)
        kept_other_count = total - reclassified_count
        new_label_suggest_count = sum(1 for r in self.tagging_results 
                                      if (not r['result'].suggested_label_id) and r['result'].new_label_suggestion)
        error_count = sum(1 for r in self.tagging_results if r['result'].error)
        
        # 收集重新分类的标签分布
        label_distribution = {}
        for record in self.tagging_results:
            result = record['result']
            if result.suggested_label_id:
                label_id = str(result.suggested_label_id)
                label_distribution[label_id] = label_distribution.get(label_id, 0) + 1
        
        # 生成总结报告
        summary_content = f"""标签分析总结报告
生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*60}

## 总体统计
- 总样本数: {total}
- 建议重新分类: {reclassified_count} ({reclassified_count/total*100:.1f}%)
- 保持其他分类: {kept_other_count} ({kept_other_count/total*100:.1f}%)
- 处理错误: {error_count}

## 重新分类分布
"""
        
        if label_distribution:
            for label_id in sorted(label_distribution.keys(), key=lambda x: int(x)):
                count = label_distribution[label_id]
                percentage = count / reclassified_count * 100 if reclassified_count > 0 else 0
                # 查找标签名称
                label_name = next((label['type'] for label in self.EXISTING_LABELS if label['label_id'] == int(label_id)), "未知标签")
                summary_content += f"  标签 {label_id}: {label_name} - {count} ({percentage:.1f}%)\n"
        else:
            summary_content += "  无重新分类数据\n"
        
        summary_content += f"""

## 分析说明
本报告分析了原本标记为"其他分类"（标签23）的文档修改，通过LLM模型判断是否应该重新分类到前22个具体标签中。

重新分类的样本将有助于：
1. 提高标签体系的准确性
2. 减少"其他分类"的使用
3. 为模型训练提供更精确的标签数据

保持"其他分类"的样本说明：
1. 这些修改确实不属于前22个具体分类
2. 可能需要考虑添加新的标签类型
3. 或者这些修改确实属于"其他"范畴
 
 另外：
 - 对于保持"其他分类"的样本，如果提供了新标签建议（共 {new_label_suggest_count} 条），建议人工评审后纳入标签体系。
"""
        
        # 写入总结文件
        self.output_files['summary'].write(summary_content)
        logger.info("已生成标签分析总结报告")

async def main_async():
    """异步主函数"""
    # 配置参数
    config = {
        'api_key': os.getenv('API_KEY', 'EMPTY'),
        'base_url': os.getenv('BASE_URL', 'http://localhost:15070'),
        'model_name': os.getenv('MODEL_NAME', '/remote-home1/fyyuan/tool_research/models/QwQ-32B'),
        'input_file': '../data/filtered_data/valid_data_20250805_164357.jsonl',
        'output_dir': '../logs/tag_log',
        'max_samples': int(os.getenv('MAX_SAMPLES', '500')),
        'max_concurrency': int(os.getenv('MAX_CONCURRENCY', '10'))
    }
    
    # 创建标签分析器
    tagger = LLMTagger(
        api_key=config['api_key'],
        base_url=config['base_url'],
        model_name=config['model_name'],
        max_concurrency=config['max_concurrency']
    )
    
    try:
        # 加载 label_id=23 的样本
        samples = tagger.load_label_23_data(config['input_file'], config['max_samples'])
        
        if not samples:
            logger.warning("没有找到 label_id=23 的样本")
            return
        
        # 执行异步标签分析
        logger.info("开始异步标签分析...")
        await tagger.analyze_all_samples_async(samples, config['output_dir'])
        
        # 生成总结报告
        tagger.generate_summary_report()
        
        logger.info("标签分析完成！")
        logger.info(f"结果保存在: {config['output_dir']}")
        
    except Exception as e:
        logger.error(f"标签分析过程出错: {e}")
        raise
    finally:
        # 确保文件被关闭
        tagger.close_output_files()

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='分析 label_id 为 23 的数据并给出分类建议')
    parser.add_argument('--input-file', default='../data/filtered_data/valid_data_20250805_164357.jsonl', 
                       help='输入的JSONL文件路径')
    parser.add_argument('--output-dir', default='../logs/tag_log', help='输出目录')
    parser.add_argument('--max-samples', type=int, default=int(os.getenv('MAX_SAMPLES', '500')), help='最大分析样本数量')
    parser.add_argument('--max-concurrency', type=int, default=int(os.getenv('MAX_CONCURRENCY', '10')), help='最大并发数')
    parser.add_argument('--api-key', default=os.getenv('API_KEY', 'EMPTY'), help='API密钥')
    parser.add_argument('--base-url', default=os.getenv('BASE_URL', 'http://localhost:15070'), help='API基础URL')
    parser.add_argument('--model-name', default=os.getenv('MODEL_NAME', '/remote-home1/fyyuan/tool_research/models/QwQ-32B'), help='模型名称')
    
    args = parser.parse_args()
    
    # 更新配置
    config = {
        'api_key': args.api_key,
        'base_url': args.base_url,
        'model_name': args.model_name,
        'input_file': args.input_file,
        'output_dir': args.output_dir,
        'max_samples': args.max_samples,
        'max_concurrency': args.max_concurrency
    }
    
    # 创建标签分析器
    tagger = LLMTagger(
        api_key=config['api_key'],
        base_url=config['base_url'],
        model_name=config['model_name'],
        max_concurrency=config['max_concurrency']
    )
    
    try:
        # 加载 label_id=23 的样本
        samples = tagger.load_label_23_data(config['input_file'], config['max_samples'])
        
        if not samples:
            logger.warning("没有找到 label_id=23 的样本")
            return
        
        # 执行异步标签分析
        logger.info("开始异步标签分析...")
        asyncio.run(tagger.analyze_all_samples_async(samples, config['output_dir']))
        
        # 生成总结报告
        tagger.generate_summary_report()
        
        logger.info("标签分析完成！")
        logger.info(f"结果保存在: {config['output_dir']}")
        
    except Exception as e:
        logger.error(f"标签分析过程出错: {e}")
        raise
    finally:
        # 确保文件被关闭
        tagger.close_output_files()

if __name__ == "__main__":
    main()
