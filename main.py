#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
from typing import List, Dict

try:
    from utils.utils import setup_logging, save_json, load_json, save_jsonl, append_batch_to_json, find_latest_file
    from crawler import (
        fetch_pull_requests, extract_pr_info, 
        fetch_pr_commits, fetch_pr_files, extract_commit_messages, extract_file_diffs
    )
    from processors import UnitSplitter, UnitFormatter
except ImportError:
    from .utils.utils import setup_logging, save_json, load_json, save_jsonl, append_batch_to_json, find_latest_file
    from .crawler import (
        fetch_pull_requests, extract_pr_info, 
        fetch_pr_commits, fetch_pr_files, extract_commit_messages, extract_file_diffs
    )
    from .processors import UnitSplitter, UnitContextProcessor, UnitFormatter

class PRDataConstructor:
    """PR数据构建器 - 外观模式主类"""
    
    def __init__(self, filter_config=None, enable_stats=True):
        """初始化数据构建器"""
        self.logger = setup_logging("PRDataConstructor")
        self.enable_stats = enable_stats
        
        if filter_config is None:
            try:
                from config.app_config import FILTER_CONFIG
                filter_config = FILTER_CONFIG
            except ImportError:
                filter_config = {'enabled_filters': [], 'filter_params': {}}
        
        try:
            from filters import FilterRegistry
            
            enabled_filters = filter_config.get('enabled_filters', [])
            filter_params = filter_config.get('filter_params', {})
            
            filter_configs = []
            for filter_name in enabled_filters:
                params = filter_params.get(filter_name, {})
                filter_configs.append({
                    'type': filter_name,
                    'params': params
                })
            
            filter_rules = FilterRegistry.create_filters_from_config(filter_configs)
                
        except ImportError:
            filter_rules = []
        
        self.unit_splitter = UnitSplitter(filter_rules=filter_rules, enable_stats=enable_stats)
        self.formatter = UnitFormatter()
    
    def get_filter_stats(self):
        """获取筛选统计信息"""
        if self.enable_stats:
            return self.unit_splitter.get_filter_stats()
        return {}
    
    def get_detailed_filter_stats(self):
        """获取详细筛选统计信息"""
        if self.enable_stats:
            return self.unit_splitter.get_detailed_filter_stats()
        return {}
    
    def print_filter_stats(self):
        """打印筛选统计信息"""
        if self.enable_stats:
            self.unit_splitter.print_filter_stats()
        else:
            self.logger.info("筛选统计未启用")
    
    def reset_filter_stats(self):
        """重置筛选统计"""
        if self.enable_stats:
            self.unit_splitter.reset_filter_stats()
            self.logger.info("筛选统计已重置")
    
    def fetch_pr_data(self, state: str = "open", per_page: int = 100, max_pages: int = None) -> List[Dict]:
        """获取PR数据"""
        self.logger.info(f"开始获取PR数据，状态: {state}")
        
        prs = fetch_pull_requests(state=state, per_page=per_page, max_pages=max_pages)
        self.logger.info(f"共获取到 {len(prs)} 个PR")
        
        pr_data_list = []
        for i, pr in enumerate(prs):
            self.logger.info(f"处理PR {i+1}/{len(prs)}: #{pr['number']}")
            
            pr_info = extract_pr_info(pr)
            
            commits = fetch_pr_commits(pr_info["number"])
            commit_messages = extract_commit_messages(commits)
            pr_info["commit_messages"] = commit_messages
            
            files = fetch_pr_files(pr_info["number"])
            diffs = extract_file_diffs(files)
            
            pr_data = {
                "pr_info": pr_info,
                "diffs": diffs
            }
            
            pr_data_list.append(pr_data)
        
        return pr_data_list
    
    def process_pr_data(self, pr_data_list: List[Dict], output_file: str, rejected_file: str = None) -> None:
        """处理PR数据"""
        self.logger.info("开始处理PR数据")
        
        all_units = []
        all_rejected_units = []
        total_diff_count = 0
        total_unit_count = 0
        total_valid_count = 0
        total_rejected_count = 0
        
        for i, pr_data in enumerate(pr_data_list):
            self.logger.info(f"处理PR {i+1}/{len(pr_data_list)}: #{pr_data['pr_info']['number']}")
            
            diff_count = len(pr_data.get('diffs', []))
            total_diff_count += diff_count
            
            units, rejected_by_filter = self.unit_splitter.split_pr_into_units(pr_data)
            total_unit_count += len(units) + len(rejected_by_filter)
            
            valid_units = self.formatter.filter_valid_units(units)
            total_valid_count += len(valid_units)
            
            rejected_by_formatter = [u for u in units if u not in valid_units]
            total_rejected_count += len(rejected_by_filter) + len(rejected_by_formatter)
            
            for unit in rejected_by_filter:
                if 'reason' not in unit:
                    unit['reason'] = 'filtered_by_rules'
            for unit in rejected_by_formatter:
                unit['reason'] = 'invalid_format'
                
            all_rejected_units.extend(rejected_by_filter)
            all_rejected_units.extend(rejected_by_formatter)
            
            all_units.extend(valid_units)
            
            pr_rejected_count = len(rejected_by_filter) + len(rejected_by_formatter)
            self.logger.info(f"  PR #{pr_data['pr_info']['number']}: diff数={diff_count}, "
                           f"生成unit={len(units) + len(rejected_by_filter)}, "
                           f"有效unit={len(valid_units)}, "
                           f"筛除unit={pr_rejected_count} (规则筛除={len(rejected_by_filter)}, 格式无效={len(rejected_by_formatter)})")
        
        self.logger.info(f"保存 {len(all_units)} 个units到: {output_file}")
        save_jsonl(all_units, output_file)
        
        if rejected_file:
            self.logger.info(f"保存 {len(all_rejected_units)} 个被筛除的units到: {rejected_file}")
            save_jsonl(all_rejected_units, rejected_file)
        
        self.logger.info("[统计] 总PR数: %d", len(pr_data_list))
        self.logger.info("[统计] 总diff数: %d", total_diff_count)
        self.logger.info("[统计] 拆分unit数: %d", total_unit_count)
        self.logger.info("[统计] 筛除unit数: %d", total_rejected_count)
        self.logger.info("[统计] 保留unit数: %d", total_valid_count)
        
        if self.enable_stats:
            self.logger.info("=== 筛选器统计信息 ===")
            filter_stats = self.unit_splitter.get_filter_stats()
            if filter_stats:
                for filter_name, count in sorted(filter_stats.items(), key=lambda x: x[1], reverse=True):
                    self.logger.info(f"[筛选统计] {filter_name}: {count} 条")
            else:
                self.logger.info("[筛选统计] 没有筛选记录")
        
        self.logger.info("处理完成！")
    
    def run_full_pipeline(self, state: str = "open", per_page: int = 100, max_pages: int = None,
                         output_file: str = None, rejected_file: str = None) -> None:
        """运行完整的数据构建流水线"""
        self.logger.info("开始运行PR数据构建流水线")
        
        # 1. 获取PR数据
        pr_data_list = self.fetch_pr_data(state, per_page, max_pages)
        
        # 2. 保存原始数据
        raw_data_file = f"./data/raw/prs_{state}_{len(pr_data_list)}.json"
        save_json(pr_data_list, raw_data_file)
        self.logger.info(f"原始数据已保存到: {raw_data_file}")
        
        # 3. 处理数据
        if output_file is None:
            output_file = f"./data/processed/units_{state}_{len(pr_data_list)}.jsonl"
        
        self.process_pr_data(pr_data_list, output_file, rejected_file)
        
        self.logger.info("流水线执行完成！")
    
    def download_pr_data(self, state: str = "open", per_page: int = 100, max_pages: int = None, buffer_size: int = 50) -> str:
        """仅下载PR数据，分批append到标准json数组文件"""
        self.logger.info("开始下载PR数据（分批append到json）")
        import os
        from utils.utils import append_batch_to_json

        # 文件路径
        raw_dir = "./data/raw"
        os.makedirs(raw_dir, exist_ok=True)
        raw_data_file = os.path.join(raw_dir, f"prs_{state}.json")

        # 获取PR列表（分页）
        prs = fetch_pull_requests(state=state, per_page=per_page, max_pages=max_pages)
        self.logger.info(f"共获取到 {len(prs)} 个PR")

        buffer = []
        count = 0

        for i, pr in enumerate(prs):
            self.logger.info(f"处理PR {i+1}/{len(prs)}: #{pr['number']}")
            pr_info = extract_pr_info(pr)
            commits = fetch_pr_commits(pr_info["number"])
            commit_messages = extract_commit_messages(commits)
            pr_info["commit_messages"] = commit_messages
            files = fetch_pr_files(pr_info["number"])
            diffs = extract_file_diffs(files)
            pr_data = {
                "pr_info": pr_info,
                "diffs": diffs
            }
            buffer.append(pr_data)
            count += 1

            # 每buffer_size条写入一次
            if count % buffer_size == 0:
                append_batch_to_json(buffer, raw_data_file)
                buffer.clear()
                self.logger.info(f"已写入 {count} 条PR数据")

        # 写入剩余数据
        if buffer:
            append_batch_to_json(buffer, raw_data_file)
            self.logger.info(f"已写入全部 {count} 条PR数据")

        self.logger.info(f"原始数据已保存到: {raw_data_file}")
        return raw_data_file

    def process_raw_data(self, input_file: str, output_file: str = None, rejected_file: str = None) -> None:
        """处理raw数据文件（支持jsonl和json格式）"""
        self.logger.info(f"开始处理raw数据文件: {input_file}")
        import json
        # 判断文件格式
        if input_file.endswith(".jsonl"):
            pr_data_list = []
            with open(input_file, "r", encoding="utf-8") as f:
                for line in f:
                    pr_data_list.append(json.loads(line))
        else:
            pr_data_list = load_json(input_file)

        self.logger.info(f"加载了 {len(pr_data_list)} 个PR的数据")
        # 处理数据
        if output_file is None:
            # 从输入文件名生成输出文件名
            import os
            base_name = os.path.splitext(os.path.basename(input_file))[0]
            output_file = f"./data/processed/units_{base_name}.jsonl"
        self.process_pr_data(pr_data_list, output_file, rejected_file)
    
    def find_latest_raw_data(self) -> str:
        """查找最新的raw数据文件"""
        from utils.utils import find_latest_file
        raw_dir = "./data/raw"
        return find_latest_file(raw_dir, "prs_*.json")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="PR数据构建器")
    parser.add_argument('mode', choices=['download', 'process', 'deal'], 
                       help='运行模式: download(仅下载), process(仅处理), deal(下载并处理)')
    parser.add_argument('--state', type=str, default="open", 
                       help='PR状态(open/closed/all/merged)')
    parser.add_argument('--per_page', type=int, default=100, 
                       help='每页数量（最大100）')
    parser.add_argument('--max_pages', type=int, default=0, 
                       help='最多抓取页数，0表示全部')
    parser.add_argument('--output', type=str, default=None,
                       help='输出文件路径')
    parser.add_argument('--rejected', type=str, default=None,
                       help='过滤掉的units保存路径（可选）')
    parser.add_argument('--input', type=str, default=None,
                       help='输入文件路径（process模式使用）')
    
    args = parser.parse_args()
    
    # 创建数据构建器
    constructor = PRDataConstructor()
    
    try:
        if args.mode == 'download':
            # 仅下载模式
            constructor.download_pr_data(
                state=args.state,
                per_page=args.per_page,
                max_pages=args.max_pages if args.max_pages > 0 else None
            )
            print("✅ 下载成功完成！")
            
        elif args.mode == 'process':
            # 仅处理模式
            input_file = args.input
            if input_file is None:
                input_file = constructor.find_latest_raw_data()
                if input_file is None:
                    print("❌ 未找到raw数据文件，请先运行download模式或指定--input参数")
                    sys.exit(1)
            
            constructor.process_raw_data(
                input_file=input_file,
                output_file=args.output,
                rejected_file=args.rejected
            )
            print("✅ 处理成功完成！")
            
        elif args.mode == 'deal':
            # 下载并处理模式
            constructor.run_full_pipeline(
                state=args.state,
                per_page=args.per_page,
                max_pages=args.max_pages if args.max_pages > 0 else None,
                output_file=args.output,
                rejected_file=args.rejected
            )
            print("✅ 下载并处理成功完成！")
            
        sys.exit(0)
    except Exception as e:
        print(f"❌ 处理失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 