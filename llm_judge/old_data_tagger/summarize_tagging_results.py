"""
从 tagging_results_*.jsonl 生成总结报告。

用法示例：
  python llm_judge/summarize_tagging_results.py \
    --input logs/tag_log/tagging_results_20250826_150730.jsonl \
    --output logs/tag_log/tagging_summary_20250826_150730.txt
"""

import argparse
import datetime
import json
import os
from typing import Dict, List, Optional


# 与 LLMTagger 中一致的标签定义（用于显示名称）
EXISTING_LABELS: List[Dict] = [
    {"label_id": 1, "type": "英文拼写-专有名词大小写"},
    {"label_id": 2, "type": "英文拼写-单词大小写一致性"},
    {"label_id": 3, "type": "中文拼写-相似字错误"},
    {"label_id": 4, "type": "中文拼写-误触多余字"},
    {"label_id": 5, "type": "超链接-文字描述错误"},
    {"label_id": 6, "type": "超链接-格式缺少书名号"},
    {"label_id": 7, "type": "空格-句尾多余空格"},
    {"label_id": 8, "type": "空格-中文缺少空格"},
    {"label_id": 9, "type": "空格-中英混排缺空格"},
    {"label_id": 10, "type": "空格-中文标点缺空格"},
    {"label_id": 11, "type": "空格-英文标点空格错误"},
    {"label_id": 12, "type": "标点-代码中含中文标点"},
    {"label_id": 13, "type": "标点-成对标点缺失"},
    {"label_id": 14, "type": "标点-中英文标点混用"},
    {"label_id": 15, "type": "标点-中文用英文标点"},
    {"label_id": 16, "type": "标点-同级内容结尾一致性"},
    {"label_id": 17, "type": "标点-表格列表结尾一致性"},
    {"label_id": 18, "type": "格式-换行不一致"},
    {"label_id": 19, "type": "标点-顿号使用错误"},
    {"label_id": 20, "type": "标点-代码注释符错误"},
    {"label_id": 21, "type": "版式-图片位置错误"},
    {"label_id": 22, "type": "版式-行间距不一致"},
]

LABEL_ID_TO_NAME: Dict[int, str] = {l["label_id"]: l["type"] for l in EXISTING_LABELS}


def load_jsonl(path: str) -> List[Dict]:
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def summarize(records: List[Dict]) -> str:
    total = len(records)
    reclassified_count = 0
    kept_other_count = 0
    new_label_suggest_count = 0
    error_count = 0
    label_distribution: Dict[str, int] = {}
    other_suggestion_distribution: Dict[str, int] = {}

    for rec in records:
        tagging = rec.get("tagging_analysis", {})
        suggested_label_id: Optional[int] = tagging.get("suggested_label_id")
        error = tagging.get("error")

        if error:
            error_count += 1

        if suggested_label_id:
            reclassified_count += 1
            key = str(suggested_label_id)
            label_distribution[key] = label_distribution.get(key, 0) + 1
        else:
            kept_other_count += 1
            # 新标签建议计数（仅在未重新分类时统计）
            sample_result = rec.get("tagging_analysis", {})
            suggestion = sample_result.get("new_label_suggestion")
            if suggestion:
                new_label_suggest_count += 1
                key = str(suggestion).strip()
                if key:
                    other_suggestion_distribution[key] = other_suggestion_distribution.get(key, 0) + 1

    # 保护除零
    total_pct = (lambda n: (n / total * 100.0) if total > 0 else 0.0)
    re_pct = total_pct(reclassified_count)
    kept_pct = total_pct(kept_other_count)

    lines: List[str] = []
    lines.append("标签分析总结报告")
    lines.append(f"生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 60)
    lines.append("")
    lines.append("## 总体统计")
    lines.append(f"- 总样本数: {total}")
    lines.append(f"- 建议重新分类: {reclassified_count} ({re_pct:.1f}%)")
    lines.append(f"- 保持其他分类: {kept_other_count} ({kept_pct:.1f}%)")
    lines.append(f"- 处理错误: {error_count}")
    lines.append("")
    lines.append("## 重新分类分布")

    if label_distribution:
        for label_id in sorted(label_distribution.keys(), key=lambda x: int(x)):
            count = label_distribution[label_id]
            pct = (count / reclassified_count * 100.0) if reclassified_count > 0 else 0.0
            label_name = LABEL_ID_TO_NAME.get(int(label_id), "未知标签")
            lines.append(f"  标签 {label_id}: {label_name} - {count} ({pct:.1f}%)")
    else:
        lines.append("  无重新分类数据")

    lines.append("")
    lines.append("## 保持其他分类统计与建议分布")
    lines.append(f"- 保持其他分类样本数: {kept_other_count}")
    lines.append(f"- 其中包含新标签建议的样本数: {new_label_suggest_count}")
    if other_suggestion_distribution:
        lines.append("- 新标签建议分布：")
        for name in sorted(other_suggestion_distribution.keys(), key=lambda x: (-other_suggestion_distribution[x], x)):
            count = other_suggestion_distribution[name]
            pct = (count / kept_other_count * 100.0) if kept_other_count > 0 else 0.0
            lines.append(f"  - {name}: {count} ({pct:.1f}%)")
    else:
        lines.append("- 未检测到新标签建议")
    lines.append("")
    lines.append("## 分析说明")
    lines.append("本报告分析了原本标记为\"其他分类\"（标签23）的文档修改，通过LLM模型判断是否应该重新分类到前22个具体标签中。")
    lines.append("")
    lines.append("重新分类的样本将有助于：")
    lines.append("1. 提高标签体系的准确性")
    lines.append("2. 减少\"其他分类\"的使用")
    lines.append("3. 为模型训练提供更精确的标签数据")
    lines.append("")
    lines.append("保持\"其他分类\"的样本说明：")
    lines.append("1. 这些修改确实不属于前22个具体分类")
    lines.append("2. 可能需要考虑添加新的标签类型")
    lines.append("3. 或者这些修改确实属于\"其他\"范畴")
    lines.append("")
    lines.append("另外：")
    lines.append(f"- 对于保持\"其他分类\"的样本，如果提供了新标签建议，建议人工评审后纳入标签体系。当前检测到的样本数：{new_label_suggest_count}")

    return "\n".join(lines) + "\n"


def infer_output_path(input_path: str, explicit_output: Optional[str]) -> str:
    if explicit_output:
        return explicit_output

    # 根据输入文件名中的时间戳生成对应的 summary 文件名
    base_dir = os.path.dirname(input_path)
    filename = os.path.basename(input_path)
    # 期望形如: tagging_results_YYYYMMDD_HHMMSS.jsonl
    if filename.startswith("tagging_results_") and filename.endswith(".jsonl"):
        timestamp = filename[len("tagging_results_"):-len(".jsonl")]
        return os.path.join(base_dir, f"tagging_summary_{timestamp}.txt")

    # 兜底：同名不同后缀
    name, _ = os.path.splitext(filename)
    return os.path.join(base_dir, f"{name}_summary.txt")


def main():
    parser = argparse.ArgumentParser(description="从 tagging_results JSONL 生成总结报告")
    parser.add_argument("--input", required=True, help="输入 JSONL 文件路径")
    parser.add_argument("--output", default=None, help="输出总结报告路径（可选）")
    args = parser.parse_args()

    records = load_jsonl(args.input)
    summary = summarize(records)
    output_path = infer_output_path(args.input, args.output)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"总结报告已生成: {output_path}")


if __name__ == "__main__":
    main()


