import argparse
import json
import os
from typing import Any, Dict, List
from collections import Counter


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def iter_samples_from_fold_file(path: str):
    for row in load_jsonl(path):
        text = row.get("text")
        if text is None:
            rid = row.get("id") or row.get("unit_id")
            print(f"[ERROR] 样本缺少text字段，已跳过。file={path} id={rid}")
            continue
        yield {
            "id": row.get("id") or row.get("unit_id"),
            "text": text,
            "label_id": row.get("label_id") or row.get("label"),
            "label_name": row.get("label_name"),
        }


def compute_stats(lengths: List[int]) -> Dict[str, Any]:
    if not lengths:
        return {"count": 0, "total_tokens": 0, "mean": 0, "p50": 0, "p95": 0, "max": 0}
    import numpy as np

    arr = np.array(lengths)
    return {
        "count": int(arr.size),
        "total_tokens": int(arr.sum()),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": int(arr.max()),
    }


def build_length_counts(lengths: List[int]) -> Dict[str, int]:
    return {str(k): int(v) for k, v in Counter(lengths).items()}


def build_histogram(lengths: List[int]) -> Dict[str, int]:
    # 自适应分桶规则：
    # - 0-512：每100一桶（0-100,101-200,...,401-512）
    # - 513-2048：每256一桶
    # - 2049-8192：每1024一桶
    # - 8193-16384：每2048一桶
    # - >16384：汇总到最后一桶

    def add_range(bkts: Dict[str, int], start: int, end: int, step: int) -> None:
        s = start
        while s <= end:
            e = min(s + step - 1, end)
            bkts[f"{s}-{e}"] = 0
            s = e + 1

    buckets: Dict[str, int] = {}
    # 0-512（边界含0，便于极短样本）
    add_range(buckets, 0, 512, 100)
    # 513-2048
    add_range(buckets, 513, 2048, 256)
    # 2049-8192
    add_range(buckets, 2049, 8192, 1024)
    # 8193-16384
    add_range(buckets, 8193, 16384, 2048)
    buckets["> 16384"] = 0

    # 计数
    for x in lengths:
        placed = False
        for rng in buckets.keys():
            if rng.startswith(">"):
                continue
            a, b = rng.split("-")
            lo, hi = int(a), int(b)
            if lo <= x <= hi:
                buckets[rng] += 1
                placed = True
                break
        if not placed and x > 16384:
            buckets["> 16384"] += 1
    return buckets


def main():
    parser = argparse.ArgumentParser(description="Token统计（Chinese TinyBERT 分词器）")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="bert-base-chinese",
        help="HuggingFace 分词器模型名称，默认 bert-base-chinese。可传入 Chinese-TinyBERT 的标识",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=None,
        help="可选：指定截断最大长度（默认不截断，仅统计真实长度）",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "data"),
        help="折分文件所在目录（包含 fold_*.jsonl 或 origin_fold_*.jsonl）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "data", "token_stats.json"),
        help="统计输出路径",
    )
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except Exception as e:
        raise SystemExit(
            "未安装 transformers。请先执行: pip install transformers --upgrade"
        )

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    except Exception:
        print(f"加载分词器失败: {args.tokenizer}，回退到 bert-base-chinese")
        tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")

    # 准备文件列表
    fold_files: List[str] = []
    for i in range(1, 6):
        path = os.path.join(args.data_dir, f"fold_{i}.jsonl")
        if os.path.exists(path):
            fold_files.append(path)
    if not fold_files:
        raise SystemExit("未找到折分文件，请先在 bert_train/data 生成 fold_*.jsonl")

    result: Dict[str, Any] = {"tokenizer": args.tokenizer, "per_fold": {}, "overall": {}}

    all_lengths: List[int] = []
    for idx, fp in enumerate(fold_files, start=1):
        lengths: List[int] = []
        for sample in iter_samples_from_fold_file(fp):
            if args.max_length:
                ids = tokenizer.encode(
                    sample["text"],
                    add_special_tokens=True,
                    truncation=True,
                    max_length=args.max_length,
                )
            else:
                ids = tokenizer.encode(sample["text"], add_special_tokens=True)
            lengths.append(len(ids))
        stats = compute_stats(lengths)
        result["per_fold"][f"fold_{idx}"] = {
            **stats,
            "length_counts": build_length_counts(lengths),
            "histogram": build_histogram(lengths),
        }
        all_lengths.extend(lengths)

    overall_stats = compute_stats(all_lengths)
    result["overall"] = {
        **overall_stats,
        "length_counts": build_length_counts(all_lengths),
        "histogram": build_histogram(all_lengths),
    }
    save_json(args.output, result)

    # 仅打印分桶直方图，避免冗长输出
    print(json.dumps(result["overall"].get("histogram", {}), ensure_ascii=False, indent=2))
    print(f"明细已保存到: {args.output}")


if __name__ == "__main__":
    main()


