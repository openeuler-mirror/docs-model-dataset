import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from torch.utils.data import Dataset


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


class EvalDataset(Dataset):
    def __init__(self, items: List[Dict[str, Any]], tokenizer, max_length: int = 256):
        self.items = items
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        enc = self.tokenizer(
            it["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(it["label"], dtype=torch.long)
        item["id"] = it["id"]
        return item


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved classifier on fold_5")
    parser.add_argument("--data_dir", type=str, default=os.path.join(os.path.dirname(__file__), "data", "23_label_v2"))
    parser.add_argument("--model_dir", type=str, default=os.path.join(os.path.dirname(__file__), "models"))
    parser.add_argument("--result_dir", type=str, default=os.path.join(os.path.dirname(__file__), "data", "result"))
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()
    
    # 确保结果目录存在
    ensure_dir(args.result_dir)

    # Load label mapping
    with open(os.path.join(args.model_dir, "label_mapping.json"), "r", encoding="utf-8") as f:
        mapping = json.load(f)
    label2id = mapping["label2id"]
    id2label = {int(k): v for k, v in mapping["id2label"].items()}

    # Load tokenizer and model
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)

    # Load test fold
    test_rows = load_jsonl(os.path.join(args.data_dir, "fold_5.jsonl"))
    # Map labels to indices as training time
    test_items = []
    for r in test_rows:
        lid = r.get("label_id") or r.get("label")
        if lid not in label2id:
            # Skip unseen label
            continue
        test_items.append({
            "id": r["id"],
            "text": r["text"],
            "label": label2id[lid],
            "label_id": lid,
            "label_name": r.get("label_name"),
        })

    ds = EvalDataset(test_items, tokenizer, max_length=args.max_length)
    trainer = Trainer(model=model, tokenizer=tokenizer)
    output = trainer.predict(ds)
    logits = output.predictions
    y_true = output.label_ids.tolist()
    y_pred = np.argmax(logits, axis=-1).tolist()
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_micro = f1_score(y_true, y_pred, average="micro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    metrics = {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_micro": float(f1_micro),
        "f1_weighted": float(f1_weighted),
    }
    with open(os.path.join(args.result_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 确定实际出现的类别
    unique_labels = sorted(set(y_true + y_pred))
    actual_labels = list(range(len(unique_labels)))
    actual_id2label = {i: id2label[unique_labels[i]] for i in range(len(unique_labels))}
    
    print(f"训练时总类别数: {len(id2label)}")
    print(f"测试时实际出现类别数: {len(unique_labels)}")
    print(f"实际出现的类别: {[actual_id2label[i] for i in actual_labels]}")
    
    # 重新映射标签到连续索引
    label_remap = {unique_labels[i]: i for i in range(len(unique_labels))}
    y_true_remapped = [label_remap[label] for label in y_true]
    y_pred_remapped = [label_remap[label] for label in y_pred]

    # Confusion matrix（基础版：纯矩阵）
    cm = confusion_matrix(y_true_remapped, y_pred_remapped, labels=actual_labels)
    with open(os.path.join(args.result_dir, "confusion_matrix.json"), "w", encoding="utf-8") as f:
        json.dump(cm.tolist(), f, ensure_ascii=False, indent=2)

    # 美化输出：保存标签顺序与名称映射
    ordered_label_ids = [actual_id2label[i] for i in actual_labels]
    # 从测试样本中收集 label_id -> label_name 的映射（若存在）
    label_id_to_name = {}
    for it in test_items:
        lid = it.get("label_id")
        lname = it.get("label_name")
        if lid is not None and lname:
            label_id_to_name[lid] = lname
    ordered_label_names = [label_id_to_name.get(lid) for lid in ordered_label_ids]

    labels_meta = {
        "label_ids": ordered_label_ids,
        "label_names": ordered_label_names,
        "note": "order aligns with rows(真实)/cols(预测) of confusion_matrix"
    }
    with open(os.path.join(args.result_dir, "labels_order.json"), "w", encoding="utf-8") as f:
        json.dump(labels_meta, f, ensure_ascii=False, indent=2)

    # 美化输出：带表头的CSV
    try:
        import csv
        csv_path = os.path.join(args.result_dir, "confusion_matrix_labeled.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as fcsv:
            writer = csv.writer(fcsv)
            header = ["true\\pred"] + ordered_label_ids
            writer.writerow(header)
            for i, row in enumerate(cm.tolist()):
                writer.writerow([ordered_label_ids[i]] + row)
    except Exception as e:
        print("写入 confusion_matrix_labeled.csv 失败:", e)


    # 美化输出：易读的TXT表格
    txt_path = os.path.join(args.result_dir, "confusion_matrix_readable.txt")
    try:
        width = max(6, max(len(s) for s in ordered_label_ids)) if ordered_label_ids else 6
        with open(txt_path, "w", encoding="utf-8") as ft:
            ft.write("labels order (rows=true, cols=pred):\n")
            ft.write(", ".join(ordered_label_ids) + "\n\n")
            ft.write("".rjust(width) + " " + " ".join(s.rjust(width) for s in ordered_label_ids) + "\n")
            for i, row in enumerate(cm.tolist()):
                ft.write(ordered_label_ids[i].rjust(width) + " " + " ".join(str(v).rjust(width) for v in row) + "\n")
    except Exception as e:
        print("写入 confusion_matrix_readable.txt 失败:", e)

    # Classification report
    report = classification_report(y_true_remapped, y_pred_remapped, target_names=[actual_id2label[i] for i in actual_labels])
    with open(os.path.join(args.result_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # Per-sample predictions 与 误分类样本
    preds_path = os.path.join(args.result_dir, "test_predictions.jsonl")
    miscls_path = os.path.join(args.result_dir, "misclassified.jsonl")
    mis_count = 0
    with open(preds_path, "w", encoding="utf-8") as f_all, open(miscls_path, "w", encoding="utf-8") as f_bad:
        for i, it in enumerate(test_items):
            pred_label_id = actual_id2label[y_pred_remapped[i]]
            entry = {
                "id": it["id"],
                "text": it["text"],
                "label_id_true": it["label_id"],
                "label_id_pred": pred_label_id,
                "label_name_true": it.get("label_name"),
                "label_name_pred": None,
                "probs": probs[i].tolist(),
            }
            f_all.write(json.dumps(entry, ensure_ascii=False) + "\n")
            # 误分类样本：内部索引不相等
            if y_true_remapped[i] != y_pred_remapped[i]:
                f_bad.write(json.dumps(entry, ensure_ascii=False) + "\n")
                mis_count += 1
    print(f"Misclassified samples: {mis_count} / {len(test_items)}")

    print("Evaluation completed. Artifacts saved to:", args.result_dir)


if __name__ == "__main__":
    main()
