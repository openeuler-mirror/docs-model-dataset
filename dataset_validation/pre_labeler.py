"""
预标签器

使用大模型对PR修改数据进行预标签，为后续的few-shot选择提供标签信息
"""

import json
import logging
import os
import time
from typing import Dict, Any, List, Optional, Tuple
from openai import OpenAI
from prompts import create_prelabel_prompt
from request_profiler import init_request_log, log_request

# 获取日志记录器
logger = logging.getLogger(__name__)

# 文档质量标签定义
DOCUMENT_QUALITY_TAGS = [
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
    {"label_id": 23, "type": "其他", "detail": "不属于以上任何分类", "unit": ""},
]


class PreLabeler:
    """预标签器"""
    
    def __init__(self, api_key: str, base_url: str, model_name: str = "Qwen/Qwen3-8B"):
        """
        初始化预标签器
        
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
        
        self.allowed_label_ids = {
            tag['label_id']
            for tag in DOCUMENT_QUALITY_TAGS
            if isinstance(tag.get('label_id'), int)
        }
        self.label_id_to_name = {
            tag['label_id']: (tag.get('type') or f"label_{tag['label_id']}")
            for tag in DOCUMENT_QUALITY_TAGS
            if isinstance(tag.get('label_id'), int)
        }

        # 统计信息
        self.total_processed = 0
        self.total_filtered = 0
        self.label_distribution = {}
        
        logger.info(f"初始化预标签器，模型: {model_name}")
        # 初始化请求日志文件（从环境变量读取路径，可选）
        self.request_log_file = os.getenv('REQUEST_LOG_FILE', '')
        if self.request_log_file:
            init_request_log(self.request_log_file)
    
    def create_labeling_prompt(self, data: Dict[str, Any]) -> str:
        """创建标签提示词（统一从 prompts 构造）"""
        return create_prelabel_prompt(data, DOCUMENT_QUALITY_TAGS)
    
    def call_model_for_labeling(self, prompt: str) -> Optional[Dict[str, Any]]:
        """调用模型进行标签"""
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
            
            content = response.choices[0].message.content.strip()
            duration = _t.time() - start_ts
            # 记录成功请求
            log_request(
                self.request_log_file,
                module='pre_labeler',
                task_type='pre_label',
                model=self.model_name,
                sample_id='',
                pr_number='',
                file_path='',
                prompt_chars=prompt_len,
                response_chars=len(content),
                duration_seconds=duration,
                status='ok'
            )
            
            # 尝试解析JSON响应
            try:
                # 处理可能的Markdown格式（包含```json和```标记）
                content_clean = content.strip()
                if content_clean.startswith('```json'):
                    # 移除开头的```json
                    content_clean = content_clean[7:]
                if content_clean.startswith('```'):
                    # 移除开头的```
                    content_clean = content_clean[3:]
                if content_clean.endswith('```'):
                    # 移除结尾的```
                    content_clean = content_clean[:-3]
                
                # 清理后的内容
                content_clean = content_clean.strip()
                
                result = json.loads(content_clean)
                return result
            except json.JSONDecodeError:
                # 如果不是JSON格式，检查是否表示不属于任何标签
                if "不属于任何标签类型" in content:
                    # 返回特殊标记，包含模型的分类原因
                    return {"skip_reason": content, "raw_response": content}
                else:
                    logger.warning(f"模型返回格式异常: {content}")
                    logger.debug(f"清理后的内容: {content_clean}")
                    return None
                    
        except Exception as e:
            duration = _t.time() - start_ts
            log_request(
                self.request_log_file,
                module='pre_labeler',
                task_type='pre_label',
                model=self.model_name,
                prompt_chars=prompt_len,
                response_chars=0,
                duration_seconds=duration,
                status='error',
                error=str(e)
            )
            logger.error(f"调用模型失败: {e}")
            return None
    
    def process_single_data(self, data: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """处理单条数据
        
        Returns:
            (is_valid, processed_data, skip_reason): 
            - is_valid: 是否有效（True=有效标签，False=跳过或无效）
            - processed_data: 处理后的数据（如果有效）
            - skip_reason: 跳过的原因（如果跳过）
        """
        self.total_processed += 1
        
        # 创建提示词
        prompt = self.create_labeling_prompt(data)
        
        # 调用模型
        label_result = self.call_model_for_labeling(prompt)
        
        if label_result and 'label_id' in label_result:
            # 验证标签ID是否在允许范围内
            label_id = label_result['label_id']
            # 兼容字符串数字
            if isinstance(label_id, str) and label_id.isdigit():
                label_id = int(label_id)

            if label_id in self.allowed_label_ids:
                # 更新统计信息
                label_name = label_result.get('label_name') or self.label_id_to_name.get(label_id, f'label_{label_id}')
                # 若模型未返回label_name则补全
                label_result['label_name'] = label_name
                self.label_distribution[label_name] = self.label_distribution.get(label_name, 0) + 1
                
                # 添加标签信息到原始数据
                data['pre_label'] = label_result

                # 记录成功打标日志
                try:
                    logger.info(
                        f"预标签成功: unit_id={data.get('unit_id','N/A')}, pr={data.get('pr_number','N/A')}, "
                        f"file={data.get('file_path','N/A')} -> label_id={label_id}, label_name={label_name}, "
                        f"reason={label_result.get('reason','')}"
                    )
                except Exception:
                    pass
                return True, data, None
            else:
                logger.warning(
                    f"标签ID {label_id} 不在允许范围内"
                    f"reason={label_result.get('reason','')}"
                )
                self.total_filtered += 1
                return False, None, f"标签ID {label_id} 不在允许范围内"
        elif label_result and 'skip_reason' in label_result:
            # 模型明确表示不属于任何标签类型
            self.total_filtered += 1
            skip_reason = label_result['skip_reason']
            logger.info(
                f"预标签跳过: unit_id={data.get('unit_id','N/A')}, pr={data.get('pr_number','N/A')}, "
                f"file={data.get('file_path','N/A')} 不属于任何标签类型"
            )
            logger.info(f"模型分类原因: {skip_reason}")
            return False, None, skip_reason
        else:
            # 其他情况（如模型返回格式异常等）
            self.total_filtered += 1
            logger.info(
                f"预标签跳过: unit_id={data.get('unit_id','N/A')}, pr={data.get('pr_number','N/A')}, "
                f"file={data.get('file_path','N/A')} 模型返回异常或无结果"
            )
            return False, None, "模型返回异常或无结果"
    
    def process_data_file(self, input_file: str, output_file: str, log_file: str = None):
        """处理数据文件"""
        logger.info(f"开始处理数据文件: {input_file}")
        
        # 设置日志文件
        if log_file:
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            logger.addHandler(file_handler)
        
        processed_data = []
        filtered_data = []
        
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    
                    # 处理数据
                    is_valid, processed_item, skip_reason = self.process_single_data(data)
                    
                    if is_valid:
                        processed_data.append(processed_item)
                    else:
                        filtered_data.append(data)
                    
                    # 每处理100条数据输出一次进度
                    if line_num % 10 == 0:
                        logger.info(f"已处理 {line_num} 条数据")
                    
                    
                except json.JSONDecodeError as e:
                    logger.error(f"第{line_num}行JSON解析失败: {e}")
                except Exception as e:
                    logger.error(f"处理第{line_num}行时发生错误: {e}")
        
        # 保存处理后的数据
        with open(output_file, 'w', encoding='utf-8') as f:
            for data in processed_data:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        
        # 保存过滤的数据（用于调试）
        filtered_file = output_file.replace('.jsonl', '_filtered.jsonl')
        with open(filtered_file, 'w', encoding='utf-8') as f:
            for data in filtered_data:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        
        # 输出统计信息
        logger.info(f"数据处理完成！")
        logger.info(f"总处理数据: {self.total_processed}")
        logger.info(f"有效数据: {len(processed_data)}")
        logger.info(f"过滤数据: {len(filtered_data)}")
        logger.info(f"标签分布: {self.label_distribution}")
        
        # 保存统计信息
        stats_file = output_file.replace('.jsonl', '_stats.json')
        stats = {
            "total_processed": self.total_processed,
            "valid_count": len(processed_data),
            "filtered_count": len(filtered_data),
            "label_distribution": self.label_distribution,
            "timestamp": str(time.time())
        }
        
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        
        return processed_data, filtered_data


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="预标签数据")
    parser.add_argument("--input", "-i", required=True, help="输入文件路径")
    parser.add_argument("--output", "-o", required=True, help="输出文件路径")
    parser.add_argument("--log", "-l", help="日志文件路径")
    parser.add_argument("--api-key", required=True, help="API密钥")
    parser.add_argument("--base-url", required=True, help="API基础URL")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="模型名称")
    
    args = parser.parse_args()
    
    labeler = PreLabeler(args.api_key, args.base_url, args.model)
    labeler.process_data_file(args.input, args.output, args.log)

if __name__ == "__main__":
    main()
