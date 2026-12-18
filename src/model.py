"""BERT model construction, saving, loading and device selection."""
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertForSequenceClassification

import config


class ModelNotAvailableError(RuntimeError):
    """Raised when there is no fine-tuned model on disk."""


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _label_maps():
    id2label = dict(enumerate(config.LABELS))
    return {"id2label": id2label, "label2id": {v: k for k, v in id2label.items()}}


def build_model(model_name: str = config.MODEL_NAME):
    """Pre-trained BERT plus a new, untrained 3-class head."""
    model = BertForSequenceClassification.from_pretrained(
        model_name, num_labels=config.NUM_LABELS, **_label_maps()
    )
    return model, AutoTokenizer.from_pretrained(model_name)


def is_model_available(model_dir=None) -> bool:
    model_dir = Path(model_dir or config.BEST_MODEL_DIR)
    has_weights = (model_dir / "model.safetensors").exists()
    return has_weights and (model_dir / "config.json").exists()


def load_trained(model_dir=None, device=None):
    """Load the fine-tuned model. Never falls back to another model."""
    model_dir = Path(model_dir or config.BEST_MODEL_DIR)
    if not is_model_available(model_dir):
        raise ModelNotAvailableError(
            f"No fine-tuned model found in {model_dir}. Train it first with: python -m src.train"
        )
    model = BertForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.to(device or get_device()).eval()
    return model, tokenizer
