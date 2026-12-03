"""Hugging Face sequence classifier."""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .util import AbstractClassifier

logger = logging.getLogger(__name__)


class HuggingfaceClassifier(AbstractClassifier):
    def __init__(self, path: Path | str, inference_batch_size: int = 16) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_path = Path(path)
        source = str(model_path.resolve())
        super().__init__(path=model_path)

        info_path = model_path / "model_info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"Missing model_info.json in {source}")

        with info_path.open("r", encoding="utf-8") as fp:
            self.info: dict[str, Any] = json.load(fp)

        # Thresholds are tuned per model, so there is no safe default.
        if self.info.get("threshold") is None:
            raise ValueError(f"model_info.json in {source} has no `threshold`")

        self.model_name: str = self.info["model_name"]
        self.model_max_length: int = int(self.info.get("model_max_length", 512))
        self.classes_ = np.asarray(self.info.get("classes_", [0, 1]))
        self.threshold_: float = float(self.info["threshold"])
        self.positive_index = int(np.flatnonzero(self.classes_ == 1)[0])
        self.inference_batch_size = inference_batch_size

        logger.info(f"Loading trained model from {source}")
        self.model_ = AutoModelForSequenceClassification.from_pretrained(source, dtype=torch.float32)
        self.model_.eval()
        self.tokenizer_ = AutoTokenizer.from_pretrained(source, model_max_length=self.model_max_length)

    def predict_proba(self, X: list[str]) -> np.ndarray:
        import torch

        # Batch similar lengths together to minimise padding.
        order = np.argsort([len(text) for text in X], kind="stable")
        scores = np.empty(len(X), dtype=np.float32)

        for start in range(0, len(X), self.inference_batch_size):
            indices = order[start : start + self.inference_batch_size]
            inputs = self.tokenizer_(
                [X[i] for i in indices],
                padding=True,
                truncation=True,
                max_length=self.model_max_length,
                return_tensors="pt",
            )
            with torch.inference_mode():
                logits = self.model_(**inputs).logits
            scores[indices] = torch.softmax(logits, dim=-1)[:, self.positive_index].numpy()

        logger.debug(f"  > Predictions include {(scores > self.threshold_).sum():,} records at threshold > {self.threshold_}")
        return scores

    def predict(self, X: list[str]) -> np.ndarray:
        return self.predict_proba(X) > self.threshold_
