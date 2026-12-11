"""LoRA fine-tuning demo for the ESG classifier.

Mirrors the approach from the original ``FinBERT_ESG_FineTuning`` notebook:
load a FinBERT-family checkpoint, attach LoRA adapters (training <2% of
parameters), and fine-tune on labeled ESG sentences. The bundled
``data.SAMPLE_DATA`` is tiny on purpose so this finishes on a CPU laptop in
well under a minute -- swap it for a full dataset (e.g. load one with
``datasets.load_dataset``) for a real run.

Usage:
    python -m src.esg_analyzer.train_lora --epochs 3 --output checkpoints/esg_lora_adapter
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune FinBERT for ESG classification with LoRA.")
    parser.add_argument("--base-model", default="yiyanghkust/finbert-esg", help="HF model id to fine-tune.")
    parser.add_argument("--output", default="checkpoints/esg_lora_adapter", help="Where to save the LoRA adapter.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    from .data import SAMPLE_DATA, id2label, label2id

    label_to_id = label2id()
    texts = [row["text"] for row in SAMPLE_DATA]
    labels = [label_to_id[row["label"]] for row in SAMPLE_DATA]

    dataset = Dataset.from_dict({"text": texts, "label": labels}).train_test_split(test_size=0.25, seed=42)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(label_to_id),
        id2label=id2label(),
        label2id=label_to_id,
        ignore_mismatched_sizes=True,
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def compute_metrics(eval_pred):
        logits, refs = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(refs, preds),
            "f1_macro": f1_score(refs, preds, average="macro"),
        }

    os.makedirs(args.output, exist_ok=True)
    training_args = TrainingArguments(
        output_dir="checkpoints/trainer_runs",
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        logging_steps=1,
        save_strategy="no",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print(f"Final eval metrics: {metrics}")

    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved LoRA adapter to {args.output}")


if __name__ == "__main__":
    main()
