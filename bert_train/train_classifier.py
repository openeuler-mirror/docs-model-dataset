import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import torch
from torch.utils.data import Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


@dataclass
class TextLabelItem:
    id: str
    text: str
    label_id: str
    label_name: Optional[str]


def load_folds(data_dir: str) -> Dict[str, List[TextLabelItem]]:
    folds: Dict[str, List[TextLabelItem]] = {}
    for i in range(1, 6):
        path = os.path.join(data_dir, f"fold_{i}.jsonl")
        rows = load_jsonl(path)
        items: List[TextLabelItem] = []
        for r in rows:
            tid = r.get("id")
            text = r.get("text")
            lid = r.get("label_id") or r.get("label")
            lname = r.get("label_name")
            if tid is None or text is None or lid is None:
                continue
            items.append(TextLabelItem(id=str(tid), text=str(text), label_id=str(lid), label_name=lname))
        folds[f"fold_{i}"] = items
    return folds


def build_label_mapping(train_items: List[TextLabelItem]) -> Dict[str, int]:
    unique_labels = sorted({it.label_id for it in train_items}, key=lambda x: (len(x), x))
    label2id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    return label2id


class ClassificationDataset(Dataset):
    def __init__(self, items: List[TextLabelItem], tokenizer, label2id: Dict[str, int], max_length: int = 512):
        self.items = items
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]
        enc = self.tokenizer(
            it.text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.label2id[it.label_id], dtype=torch.long)
        item["id"] = it.id
        return item


def compute_metrics_builder(id2label: Dict[int, str]):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        f1_macro = f1_score(labels, preds, average="macro")
        f1_micro = f1_score(labels, preds, average="micro")
        f1_weighted = f1_score(labels, preds, average="weighted")
        return {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_micro": f1_micro,
            "f1_weighted": f1_weighted,
        }

    return compute_metrics


def save_eval_artifacts(output_dir: str, y_true: List[int], y_pred: List[int], id2label: Dict[int, str], test_items: List[TextLabelItem], probs: Optional[np.ndarray] = None) -> None:
    ensure_dir(output_dir)
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(id2label))))
    with open(os.path.join(output_dir, "confusion_matrix.json"), "w", encoding="utf-8") as f:
        json.dump(cm.tolist(), f, ensure_ascii=False, indent=2)

    # Classification report
    report = classification_report(y_true, y_pred, target_names=[id2label[i] for i in range(len(id2label))])
    with open(os.path.join(output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)

    # Per-sample predictions
    pred_path = os.path.join(output_dir, "test_predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8") as f:
        for i, it in enumerate(test_items):
            entry = {
                "id": it.id,
                "text": it.text,
                "label_id_true": it.label_id,
                "label_id_pred": id2label[y_pred[i]],
                "label_name_true": it.label_name,
                "label_name_pred": None,
            }
            if probs is not None:
                entry["probs"] = probs[i].tolist()
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Train a Chinese TinyBERT classifier with 4-fold train and 1-fold test")
    parser.add_argument("--data_dir", type=str, default=os.path.join(os.path.dirname(__file__), "data"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(os.path.dirname(__file__), "models"))
    parser.add_argument("--final_model_dir", type=str, default=os.path.join(os.path.dirname(__file__), "models", "final_model"))
    parser.add_argument("--model_name", type=str, default="bert-base-chinese", help="HF model id (pass your TinyBERT id if available)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--do_eval", action="store_true", help="训练结束是否立即评测（默认不评测，建议用独立脚本评测）")
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_dir)

    # Load folds
    folds = load_folds(args.data_dir)
    train_items = folds["fold_1"] + folds["fold_2"] + folds["fold_3"] + folds["fold_4"]
    test_items = folds["fold_5"]
    if not train_items or not test_items:
        raise SystemExit("训练或测试数据为空，请先生成 fold_*.jsonl")

    # Build labels mapping
    label2id = build_label_mapping(train_items)
    id2label_strid = {v: k for k, v in label2id.items()}  # maps index -> label_id string

    # Load model
    from transformers import AutoTokenizer, AutoConfig, AutoModelForSequenceClassification, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    num_labels = len(label2id)
    id2label = {i: id2label_strid[i] for i in range(num_labels)}
    config = AutoConfig.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=config)

    # Datasets
    train_ds = ClassificationDataset(train_items, tokenizer, label2id, max_length=args.max_length)
    test_ds = ClassificationDataset(test_items, tokenizer, label2id, max_length=args.max_length)

    # Trainer
    warmup_steps = int(len(train_ds) * args.epochs * args.warmup_ratio / args.batch_size)
    # 尝试使用较新API；若本地transformers版本较旧，降级为兼容参数
    try:
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            warmup_steps=warmup_steps,
            fp16=args.fp16,
            logging_steps=50,
            save_total_limit=2,
        )
    except TypeError:
        # 回退（不使用 evaluation_strategy/save_strategy 等新参）
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            warmup_steps=warmup_steps,
            fp16=args.fp16,
            logging_steps=50,
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds if args.do_eval else None,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_builder(id2label) if args.do_eval else None,
    )

    # Train
    trainer.train()

    if args.do_eval:
        eval_metrics = trainer.evaluate()
        with open(os.path.join(args.output_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({k: float(v) for k, v in eval_metrics.items()}, f, ensure_ascii=False, indent=2)

        preds_output = trainer.predict(test_ds)
        logits = preds_output.predictions
        y_true = preds_output.label_ids.tolist()
        y_pred = np.argmax(logits, axis=-1).tolist()
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()

        save_eval_artifacts(args.output_dir, y_true, y_pred, id2label, test_items, probs)

    # Save final model & tokenizer to separate directory
    ensure_dir(args.final_model_dir)
    
    # 确保保存的是最佳模型（由于设置了load_best_model_at_end=True，trainer.model应该是最佳模型）
    trainer.save_model(args.final_model_dir)
    tokenizer.save_pretrained(args.final_model_dir)
    with open(os.path.join(args.final_model_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, ensure_ascii=False, indent=2)
    
    # 额外保存最佳模型的checkpoint信息
    if hasattr(trainer.state, 'best_model_checkpoint') and trainer.state.best_model_checkpoint:
        print(f"最佳模型来自checkpoint: {trainer.state.best_model_checkpoint}")
        with open(os.path.join(args.final_model_dir, "best_checkpoint.txt"), "w", encoding="utf-8") as f:
            f.write(f"Best checkpoint: {trainer.state.best_model_checkpoint}\n")
            f.write(f"Best metric: {trainer.state.best_metric}\n")

    print("Training completed. Final model saved to:", args.final_model_dir)
    print("Training checkpoints saved to:", args.output_dir)


if __name__ == "__main__":
    main()


