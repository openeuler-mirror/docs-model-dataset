#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
筛选有效数据并统计标签分布
"""

import json
import os
import argparse
from typing import Dict, List, Tuple
from collections import Counter
import datetime

def load_jsonl_data(file_path: str) -> List[Dict]:
    """加载JSONL文件数据"""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        record = json.loads(line.strip())
                        data.append(record)
                    except json.JSONDecodeError as e:
                        print(f"第{line_num}行JSON解析错误: {e}")
                        continue
        print(f"成功加载 {len(data)} 条记录")
        return data
    except FileNotFoundError:
        print(f"文件不存在: {file_path}")
        return []
    except Exception as e:
        print(f"读取文件失败: {e}")
        return []

def filter_valid_data(data: List[Dict]) -> List[Dict]:
    """筛选有效数据"""
    valid_data = []
    invalid_count = 0
    
    for record in data:
        evaluation = record.get('evaluation', {})
        
        # 检查是否为有效数据
        if (evaluation.get('is_valid', False) and 
            evaluation.get('label_id') is not None and
            evaluation.get('label_name') is not None):
            valid_data.append(record)
        else:
            invalid_count += 1
    
    print(f"有效数据: {len(valid_data)} 条")
    print(f"无效数据: {invalid_count} 条")
    print(f"有效率: {len(valid_data)/(len(valid_data)+invalid_count)*100:.1f}%")
    
    return valid_data

def analyze_label_distribution(valid_data: List[Dict]) -> Tuple[Dict[str, int], Dict[str, str]]:
    """分析标签分布"""
    label_counter = Counter()
    label_id_to_name: Dict[str, str] = {}

    for record in valid_data:
        evaluation = record.get('evaluation', {})
        label_id = evaluation.get('label_id')
        label_name = evaluation.get('label_name')
        if label_id:
            key = str(label_id)
            label_counter[key] += 1
            # 以首次出现的名称为准
            if key not in label_id_to_name and label_name:
                label_id_to_name[key] = str(label_name)

    return dict(label_counter), label_id_to_name

def save_valid_data(valid_data: List[Dict], output_file: str):
    """保存有效数据到新的JSONL文件"""
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in valid_data:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(f"有效数据已保存到: {output_file}")
    except Exception as e:
        print(f"保存文件失败: {e}")

def generate_label_report(label_distribution: Dict[str, int], output_file: str, label_id_to_name: Dict[str, str]):
    """生成标签分布报告（名称直接取自数据中的 evaluation.label_name）"""

    total_count = sum(label_distribution.values())

    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("标签分布统计报告\n")
            f.write(f"生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*60}\n\n")

            f.write(f"总有效样本数: {total_count}\n\n")

            f.write("## 标签分布详情\n")
            if label_distribution:
                for label_id in sorted(label_distribution.keys(), key=lambda x: int(x)):
                    count = label_distribution[label_id]
                    percentage = count / total_count * 100 if total_count > 0 else 0
                    label_name = label_id_to_name.get(label_id, "未知标签")
                    f.write(f"标签 {label_id}: {label_name}\n")
                    f.write(f"  数量: {count} ({percentage:.1f}%)\n\n")
            else:
                f.write("  无有效标签数据\n")

        print(f"标签分布报告已保存到: {output_file}")
    except Exception as e:
        print(f"生成报告失败: {e}")

def main():
    parser = argparse.ArgumentParser(description='筛选有效数据并统计标签分布')
    parser.add_argument('input_file', help='输入的JSONL文件路径')
    parser.add_argument('--output-dir', default='../data/filtered_data', help='输出目录')
    parser.add_argument('--save-valid', action='store_true', help='是否保存有效数据到新文件')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载数据
    print(f"正在加载数据: {args.input_file}")
    data = load_jsonl_data(args.input_file)
    
    if not data:
        print("没有加载到任何数据，程序退出")
        return
    
    # 筛选有效数据
    print("\n正在筛选有效数据...")
    valid_data = filter_valid_data(data)
    
    if not valid_data:
        print("没有找到有效数据，程序退出")
        return
    
    # 分析标签分布
    print("\n正在分析标签分布...")
    label_distribution, label_id_to_name = analyze_label_distribution(valid_data)
    
    # 生成时间戳
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 保存有效数据（可选）
    if args.save_valid:
        valid_data_file = os.path.join(args.output_dir, f'valid_data_{timestamp}.jsonl')
        save_valid_data(valid_data, valid_data_file)
    
    # 生成标签分布报告
    report_file = os.path.join(args.output_dir, f'label_distribution_{timestamp}.txt')
    generate_label_report(label_distribution, report_file, label_id_to_name)
    
    # 打印简要统计
    print(f"\n简要统计:")
    print(f"总样本数: {len(data)}")
    print(f"有效样本数: {len(valid_data)}")
    print(f"标签种类数: {len(label_distribution)}")
    print(f"结果保存在: {args.output_dir}")

if __name__ == "__main__":
    main() 