#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量库使用示例

展示如何读取和使用构建好的embedding向量库的几种常见场景
"""

import json
from dataset_validation.embedding_retriever import EmbeddingRetriever


def example1_basic_search():
    """示例1: 基础的相似性搜索"""
    print("=" * 50)
    print("示例1: 基础的相似性搜索")
    print("=" * 50)
    
    retriever = EmbeddingRetriever()
    
    # 搜索与"修复拼写错误"相关的样本
    query = "修复拼写错误"
    results = retriever.search_in_label(query, "1", top_k=3)  # 在标签1（拼写-英文大小写规范）中搜索
    
    print(f"查询: {query}")
    print(f"在标签1中找到{len(results)}个相似样本:\n")
    
    for i, (score, item) in enumerate(results, 1):
        print(f"结果{i} (相似度: {score:.4f}):")
        print(f"  文件: {item['file_path']}")
        print(f"  修改前: {item['remove_content'][:80]}...")
        print(f"  修改后: {item['add_content'][:80]}...")
        print(f"  标签原因: {item['label_reason'][:100]}...")
        print()


def example2_cross_label_search():
    """示例2: 跨标签搜索"""
    print("=" * 50)
    print("示例2: 跨标签搜索")
    print("=" * 50)
    
    retriever = EmbeddingRetriever()
    
    # 搜索与"空格问题"相关的样本
    query = "中英文之间的空格"
    results = retriever.search_across_all_labels(query, top_k_per_label=2, min_labels=3)
    
    print(f"查询: {query}")
    print(f"跨标签搜索结果:\n")
    
    for label_id, label_results in results.items():
        stats = retriever.get_label_statistics(label_id)
        print(f"标签{label_id} ({stats['label_name']}):")
        
        for i, (score, item) in enumerate(label_results, 1):
            print(f"  结果{i} (相似度: {score:.4f}):")
            print(f"    {item['file_path']}")
            print(f"    {item['remove_content'][:60]}... → {item['add_content'][:60]}...")
        print()


def example3_browse_by_label():
    """示例3: 按标签浏览数据"""
    print("=" * 50)
    print("示例3: 按标签浏览数据")
    print("=" * 50)
    
    retriever = EmbeddingRetriever()
    
    # 查看标签19（术语与技术准确性）的样本
    label_id = "19"
    stats = retriever.get_label_statistics(label_id)
    
    print(f"标签{label_id}: {stats['label_name']}")
    print(f"总样本数: {stats['sample_count']}\n")
    
    # 浏览前5个样本
    samples = retriever.browse_samples(label_id, start_idx=0, count=5)
    
    for i, sample in enumerate(samples, 1):
        print(f"样本{i}:")
        print(f"  文件: {sample['file_path']}")
        print(f"  PR号: {sample['pr_number']}")
        print(f"  修改类型: {sample['change_type']}")
        print(f"  修改前: {sample['remove_content'][:60]}...")
        print(f"  修改后: {sample['add_content'][:60]}...")
        print(f"  标签原因: {sample['label_reason'][:80]}...")
        print()


def example4_find_similar_to_sample():
    """示例4: 根据已有样本找相似样本"""
    print("=" * 50)
    print("示例4: 根据已有样本找相似样本")
    print("=" * 50)
    
    retriever = EmbeddingRetriever()
    
    # 先获取一个参考样本
    reference_samples = retriever.browse_samples("5", start_idx=0, count=1)  # 标签5: 空格错误
    if not reference_samples:
        print("没有找到参考样本")
        return
        
    reference_sample = reference_samples[0]
    
    print("参考样本:")
    print(f"  文件: {reference_sample['file_path']}")
    print(f"  修改前: {reference_sample['remove_content'][:60]}...")
    print(f"  修改后: {reference_sample['add_content'][:60]}...")
    print()
    
    # 在同一标签内找相似样本
    similar_samples = retriever.find_similar_samples(reference_sample, label_id="5", top_k=3)
    
    print("在同一标签内找到的相似样本:")
    for i, (score, item) in enumerate(similar_samples, 1):
        if item['unit_id'] != reference_sample['unit_id']:  # 排除自己
            print(f"  相似样本{i} (相似度: {score:.4f}):")
            print(f"    文件: {item['file_path']}")
            print(f"    修改: {item['remove_content'][:40]}... → {item['add_content'][:40]}...")


def example5_statistics_overview():
    """示例5: 数据统计概览"""
    print("=" * 50)
    print("示例5: 数据统计概览")
    print("=" * 50)
    
    retriever = EmbeddingRetriever()
    
    # 获取全局统计
    global_stats = retriever.get_label_statistics()
    
    print("全局统计信息:")
    print(f"  总样本数: {global_stats['global_metadata'].get('total_samples', 0)}")
    print(f"  标签类别数: {global_stats['global_metadata'].get('total_labels', 0)}")
    print(f"  模型名称: {global_stats['global_metadata'].get('model_name', '')}")
    print(f"  embedding维度: {global_stats['global_metadata'].get('embedding_dimension', 0)}")
    print()
    
    # 显示标签分布（按样本数排序）
    label_distribution = global_stats['global_metadata'].get('label_distribution', {})
    sorted_labels = sorted(label_distribution.items(), key=lambda x: x[1], reverse=True)
    
    print("标签分布 (按样本数排序):")
    for label_id, count in sorted_labels[:10]:  # 显示前10个
        stats = retriever.get_label_statistics(label_id)
        print(f"  标签{label_id}: {stats.get('label_name', '未知')} - {count}条")


def main():
    """运行所有示例"""
    print("向量库使用示例演示")
    print("请确保已经运行了 build_embedding_database.py 构建向量库\n")
    
    try:
        example1_basic_search()
        example2_cross_label_search()
        example3_browse_by_label()
        example4_find_similar_to_sample()
        example5_statistics_overview()
        
        print("=" * 50)
        print("所有示例演示完成!")
        print("你可以根据这些示例来开发自己的应用")
        
    except Exception as e:
        print(f"运行示例时出错: {e}")
        print("请确保:")
        print("1. 已经运行了 build_embedding_database.py")
        print("2. data/label_data_embedding 目录存在")
        print("3. 安装了必要的依赖包")


if __name__ == "__main__":
    main()
