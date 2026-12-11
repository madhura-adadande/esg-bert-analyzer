"""Inference wrapper around a HuggingFace ESG text classifier.

Defaults to ``yiyanghkust/finbert-esg``, a FinBERT checkpoint fine-tuned to
classify corporate disclosures into Environmental / Social / Governance /
None. If a local LoRA adapter produced by ``train_lora.py`` exists, it is
merged on top automatically.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

DEFAULT_MODEL_ID = "yiyanghkust/finbert-esg"
DEFAULT_ADAPTER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "checkpoints",
    "esg_lora_adapter",
)


@dataclass
class Prediction:
    label: str
    score: float
    scores: dict[str, float]


class ESGClassifier:
    """Loads a (optionally LoRA-adapted) sequence classification model once
    and exposes a simple ``predict`` API for single sentences or batches."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, adapter_dir: str | None = DEFAULT_ADAPTER_DIR):
        self.model_id = model_id
        self.adapter_dir = adapter_dir if adapter_dir and os.path.isdir(adapter_dir) else None
        self._pipeline = None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline

        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            TextClassificationPipeline,
        )

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_id)

        if self.adapter_dir:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_dir)
            model = model.merge_and_unload()

        self._pipeline = TextClassificationPipeline(
            model=model, tokenizer=tokenizer, top_k=None, function_to_apply="softmax"
        )
        return self._pipeline

    def predict(self, text: str) -> Prediction:
        pipe = self._load()
        raw = pipe(text)[0]
        scores = {item["label"]: float(item["score"]) for item in raw}
        best = max(raw, key=lambda item: item["score"])
        return Prediction(label=best["label"], score=float(best["score"]), scores=scores)

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        return [self.predict(text) for text in texts]

    @property
    def using_fine_tuned_adapter(self) -> bool:
        return self.adapter_dir is not None


@lru_cache(maxsize=1)
def get_default_classifier() -> ESGClassifier:
    """Process-wide cached classifier so the Gradio app only loads weights once."""
    return ESGClassifier()
