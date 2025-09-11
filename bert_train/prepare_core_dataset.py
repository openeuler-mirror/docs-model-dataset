import json
import os
import argparse
from collections import defaultdict
from typing import Dict, List, Any

import pandas as pd


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def extract_core_fields(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    core: List[Dict[str, Any]] = []
    for r in records:
        evaluation = r.get("evaluation") or {}
        classification = r.get("classification") or {}
        label_value = r.get("label")
        label_name = r.get("label_name")
        if label_value is None:
            label_value = evaluation.get("label_id")
        if label_name is None:
            label_name = evaluation.get("label_name")
        if label_value is None:
            label_value = classification.get("label_id")
        if label_name is None:
            label_name = classification.get("label_name")

        item = {
            "label": label_value,
            "label_name": label_name,
            "id": r.get("unit_id"),
            "add_content": r.get("add_content"),
            "remove_content": r.get("remove_content"),
            "context_before": r.get("context_before"),
            "context_after": r.get("context_after"),
        }
        if item["label"] is not None and item["id"] is not None:
            core.append(item)
    return core


def stratified_kfold_split(core: List[Dict[str, Any]], k: int = 5) -> List[List[int]]:
    label_to_indices: Dict[Any, List[int]] = defaultdict(list)
    for idx, item in enumerate(core):
        label_to_indices[item["label"]].append(idx)

    folds: List[List[int]] = [[] for _ in range(k)]
    for _, indices in label_to_indices.items():
        for i, sample_idx in enumerate(indices):
            folds[i % k].append(sample_idx)
    return folds


def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="准备训练数据并按标签分层5折，支持按token长度过滤")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="输入JSONL路径，默认使用项目内evaluation_result/auto_pass_*.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录，默认 bert_train/data",
    )
    parser.add_argument(
        "--filter_by_tokens",
        action="store_true",
        default=True,
        help="是否按分词器token长度过滤样本（默认开启）",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=512,
        help="最大token长度阈值（含），默认512",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="bert-base-chinese",
        help="用于统计token长度的分词器，默认bert-base-chinese",
    )
    args = parser.parse_args()

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = args.input or os.path.join(project_root, "data", "evaluation_result", "auto_pass_20250908_210812.jsonl")
    output_dir = args.output_dir or os.path.join(project_root, "bert_train", "data", "23_label_v2")
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据并抽取核心字段
    records = load_jsonl(input_path)
    core = extract_core_fields(records)

    # 文本构造（压缩格式）
    def build_contrast_text(context_before: str, add_content: str, remove_content: str, context_after: str) -> str:
        cb = context_before or ""
        ca = context_after or ""
        cb_tail = cb[-50:] if len(cb) > 50 else cb
        ca_head = ca[:50] if len(ca) > 50 else ca
        return f"{cb_tail}【原内容】{remove_content or ''}【修改为】{add_content or ''}【后续内容】{ca_head}"

    # 可选：按token长度过滤
    filtered_core: List[Dict[str, Any]] = []
    filtered_out: List[Dict[str, Any]] = []
    tokenizer = None
    if args.filter_by_tokens:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        except Exception:
            print(f"[WARN] 无法加载分词器 {args.tokenizer}，将跳过按token长度过滤")
            tokenizer = None

    for item in core:
        text = build_contrast_text(
            item.get("context_before"),
            item.get("add_content"),
            item.get("remove_content"),
            item.get("context_after"),
        )
        token_len = None
        if tokenizer is not None:
            ids = tokenizer.encode(text, add_special_tokens=True)
            token_len = len(ids)
            if token_len > args.max_tokens:
                filtered_out.append({
                    "id": item.get("id"),
                    "label": item.get("label"),
                    "label_name": item.get("label_name"),
                    "token_len": token_len,
                    "max_tokens": args.max_tokens,
                })
                continue
        # 仅保留用于原始与训练构造的必要字段
        new_item = {
            "label": item.get("label"),
            "label_name": item.get("label_name"),
            "id": item.get("id"),
            "add_content": item.get("add_content"),
            "remove_content": item.get("remove_content"),
            "context_before": item.get("context_before"),
            "context_after": item.get("context_after"),
            "__text__": text,
        }
        filtered_core.append(new_item)

    # 过滤后的数据用于后续分层切分，确保均匀性不受影响
    k = 5
    folds = stratified_kfold_split(filtered_core, k=k)
    # 输出被过滤样本
    if filtered_out:
        with open(os.path.join(output_dir, "filtered_out.jsonl"), "w", encoding="utf-8") as f:
            for r in filtered_out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # 过滤统计
        df_f = pd.DataFrame(filtered_out)
        filtered_meta = {
            "filtered_count": len(filtered_out),
            "filtered_label_distribution": df_f["label"].value_counts().to_dict() if not df_f.empty else {},
        }
        with open(os.path.join(output_dir, "filtered_meta.json"), "w", encoding="utf-8") as f:
            json.dump(filtered_meta, f, ensure_ascii=False, indent=2)
    # 保存过滤后原始字段（不含text）
    for i in range(k):
        fold_rows = []
        for j in folds[i]:
            it = filtered_core[j].copy()
            it.pop("__text__", None)
            fold_rows.append(it)
        save_jsonl(os.path.join(output_dir, f"origin_fold_{i+1}.jsonl"), fold_rows)

    # 生成标签分布元数据
    meta = {"total": len(core), "label_distribution": {}, "folds": []}
    df = pd.DataFrame(filtered_core)
    if not df.empty and "label" in df.columns:
        meta["label_distribution"] = df["label"].value_counts().to_dict()
    for i in range(k):
        labels = [filtered_core[j]["label"] for j in folds[i]]
        s = pd.Series(labels)
        meta["folds"].append({
            "fold": i + 1,
            "size": len(labels),
            "label_distribution": s.value_counts().to_dict() if not s.empty else {},
        })
    with open(os.path.join(output_dir, "split_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    for i in range(k):
        out_path = os.path.join(output_dir, f"fold_{i+1}.jsonl")
        formatted: List[Dict[str, Any]] = []
        for j in folds[i]:
            row = filtered_core[j]
            formatted.append({
                "id": row.get("id"),
                "text": row.get("__text__"),
                "label_name": row.get("label_name"),
                "label_id": row.get("label"),
            })
        save_jsonl(out_path, formatted)

    # 打印数据分布与过滤摘要
    print(json.dumps({
        "kept_total": len(filtered_core),
        "filtered_total": len(filtered_out),
        "label_distribution": meta.get("label_distribution", {}),
        "fold_sizes": {f"fold_{i+1}": len([idx for idx in folds[i]]) for i in range(k)},
    }, ensure_ascii=False, indent=2))
    print(f"Created {k} folds under: {output_dir}")


if __name__ == "__main__":
    main()


