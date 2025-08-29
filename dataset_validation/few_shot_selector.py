"""
动态Few-shot选择器

从数据集中选择对应的标签数据作为few-shot示例，用于引导模型检查新的PR修改
"""

import json
import logging
import os
import random
from typing import Dict, List, Any, Optional
from collections import defaultdict
from prompts import create_label_examples_prompt

# 获取日志记录器
logger = logging.getLogger(__name__)

class FewShotSelector:
    """Few-shot选择器"""
    
    def __init__(self, data_dir: str = "../data/label_data"):
        """
        初始化Few-shot选择器
        
        Args:
            data_dir: 数据目录路径
        """
        self.data_dir = data_dir
        self.label_data_cache = {}
        self.label_stats = {}
        
        # 加载所有标签数据
        self._load_label_data()
    
    def _load_label_data(self):
        """加载所有标签数据"""
        logger.info(f"开始加载标签数据从目录: {self.data_dir}")
        
        if not os.path.exists(self.data_dir):
            logger.error(f"数据目录不存在: {self.data_dir}")
            return
        
        # 遍历目录中的所有label_*.jsonl文件
        for filename in os.listdir(self.data_dir):
            if filename.startswith('label_') and filename.endswith('.jsonl'):
                label_id = filename.replace('label_', '').replace('.jsonl', '')
                file_path = os.path.join(self.data_dir, filename)
                
                try:
                    data_list = []
                    with open(file_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            try:
                                data = json.loads(line.strip())
                                data_list.append(data)
                            except json.JSONDecodeError:
                                continue
                    
                    self.label_data_cache[label_id] = data_list
                    self.label_stats[label_id] = len(data_list)
                    logger.info(f"加载标签 {label_id}: {len(data_list)} 条数据")
                    
                except Exception as e:
                    logger.error(f"加载标签 {label_id} 数据失败: {e}")
        
        logger.info(f"标签数据加载完成，共 {len(self.label_data_cache)} 个标签")
    
    def get_few_shot_examples(self, target_label_id: int, count: int = 5, 
                             strategy: str = "random") -> List[Dict[str, Any]]:
        """
        获取指定标签的few-shot示例
        
        Args:
            target_label_id: 目标标签ID
            count: 示例数量
            strategy: 选择策略 ("random", "diverse", "representative")
            
        Returns:
            few-shot示例列表
        """
        label_key = str(target_label_id)
        
        if label_key not in self.label_data_cache:
            logger.warning(f"标签 {target_label_id} 不存在数据")
            return []
        
        available_data = self.label_data_cache[label_key]
        
        if len(available_data) <= count:
            # 如果数据不够，返回所有数据
            logger.info(f"标签 {target_label_id} 数据不足 {count} 条，返回所有 {len(available_data)} 条")
            return available_data
        
        # 根据策略选择数据
        if strategy == "random":
            selected_data = random.sample(available_data, count)
        elif strategy == "diverse":
            selected_data = self._select_diverse_examples(available_data, count)
        elif strategy == "representative":
            selected_data = self._select_representative_examples(available_data, count)
        else:
            logger.warning(f"未知策略 {strategy}，使用随机策略")
            selected_data = random.sample(available_data, count)
        
        logger.info(f"为标签 {target_label_id} 选择了 {len(selected_data)} 条few-shot示例")
        return selected_data
    
    def _select_diverse_examples(self, data_list: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
        """选择多样化的示例"""
        if len(data_list) <= count:
            return data_list
        
        # 简单的多样性选择：按文件路径和PR编号分组
        grouped_data = defaultdict(list)
        for data in data_list:
            file_path = data.get('file_path', '')
            pr_number = data.get('pr_number', 0)
            group_key = f"{file_path}_{pr_number}"
            grouped_data[group_key].append(data)
        
        # 从不同组中选择数据
        selected = []
        group_keys = list(grouped_data.keys())
        random.shuffle(group_keys)
        
        for group_key in group_keys:
            if len(selected) >= count:
                break
            # 从每个组中选择一个示例
            group_data = grouped_data[group_key]
            selected.append(random.choice(group_data))
        
        # 如果还不够，随机补充
        remaining_data = [d for d in data_list if d not in selected]
        if remaining_data and len(selected) < count:
            additional = random.sample(remaining_data, min(count - len(selected), len(remaining_data)))
            selected.extend(additional)
        
        return selected[:count]
    
    def _select_representative_examples(self, data_list: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
        """选择代表性示例"""
        if len(data_list) <= count:
            return data_list
        
        # 简单的代表性选择：优先选择有详细评估信息的数据
        scored_data = []
        for data in data_list:
            score = 0
            evaluation = data.get('evaluation', {})
            
            # 评估信息越详细，分数越高
            if evaluation.get('valid_reason'):
                score += 2
            if evaluation.get('label_reason'):
                score += 2
            if evaluation.get('is_valid') is not None:
                score += 1
            
            # 修改内容越具体，分数越高
            add_content = data.get('add_content', '')
            remove_content = data.get('remove_content', '')
            if add_content and remove_content:
                score += 1
            
            scored_data.append((score, data))
        
        # 按分数排序，选择前count个
        scored_data.sort(key=lambda x: x[0], reverse=True)
        selected = [data for score, data in scored_data[:count]]
        
        return selected
    
    def get_few_shot_prompt(self, target_label_id: int, count: int = 5, 
                           strategy: str = "random") -> str:
        """
        生成包含few-shot示例的提示词
        
        Args:
            target_label_id: 目标标签ID
            count: 示例数量
            strategy: 选择策略
            
        Returns:
            包含few-shot示例的提示词
        """
        examples = self.get_few_shot_examples(target_label_id, count, strategy)
        if not examples:
            return "没有找到相关的few-shot示例。"
        return create_label_examples_prompt(target_label_id, examples, count)
    
    def get_all_labels_summary(self) -> Dict[str, Any]:
        """获取所有标签的摘要信息"""
        summary = {
            "total_labels": len(self.label_data_cache),
            "label_stats": self.label_stats,
            "total_samples": sum(self.label_stats.values())
        }
        return summary
    
    def refresh_data(self):
        """刷新数据缓存"""
        logger.info("刷新数据缓存...")
        self.label_data_cache.clear()
        self.label_stats.clear()
        self._load_label_data()

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Few-shot选择器")
    parser.add_argument("--data-dir", "-d", default="../data/label_data", help="数据目录")
    parser.add_argument("--label-id", "-l", type=int, help="目标标签ID")
    parser.add_argument("--count", "-c", type=int, default=5, help="示例数量")
    parser.add_argument("--strategy", "-s", default="random", 
                       choices=["random", "diverse", "representative"], help="选择策略")
    parser.add_argument("--summary", action="store_true", help="显示所有标签摘要")
    
    args = parser.parse_args()
    
    selector = FewShotSelector(args.data_dir)
    
    if args.summary:
        summary = selector.get_all_labels_summary()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.label_id:
        examples = selector.get_few_shot_examples(args.label_id, args.count, args.strategy)
        print(f"为标签 {args.label_id} 选择了 {len(examples)} 条示例:")
        for i, example in enumerate(examples, 1):
            print(f"\n示例{i}:")
            print(f"  PR编号: {example.get('pr_number')}")
            print(f"  文件路径: {example.get('file_path')}")
            print(f"  标签: {example.get('evaluation', {}).get('label_name')}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
