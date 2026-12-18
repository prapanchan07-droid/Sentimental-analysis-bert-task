"""Inference with the fine-tuned model.  Run: python -m src.predict "some text" """
import sys

import numpy as np
import pandas as pd
import torch

import config
from src.model import get_device, load_trained
from src.preprocessing import encode_texts, is_valid_text

PROB_COLUMNS = [f"prob_{label.lower()}" for label in config.LABELS]


def predict_proba(model, tokenizer, texts, device, batch_size=config.EVAL_BATCH_SIZE, progress=None):
    """Class probabilities, shape (len(texts), 3), in the order of `texts`."""
    model.eval()
    probs = np.zeros((len(texts), config.NUM_LABELS), dtype=np.float32)
    # Process similar lengths together to limit padding, then restore order.
    order = sorted(range(len(texts)), key=lambda i: len(str(texts[i])))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = encode_texts(tokenizer, [texts[i] for i in idx]).to(device)
            probs[idx] = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            if progress:
                progress(min(start + batch_size, len(order)) / len(order))
    return probs


class SentimentPredictor:
    def __init__(self, model_dir=None, device=None):
        self.device = device or get_device()
        self.model, self.tokenizer = load_trained(model_dir, self.device)

    def predict(self, text: str) -> dict:
        if not is_valid_text(text):
            raise ValueError("Please enter some text to analyse.")
        probs = predict_proba(self.model, self.tokenizer, [text], self.device)[0]
        best = int(probs.argmax())
        return {
            "label": config.LABELS[best],
            "confidence": float(probs[best]),
            "probabilities": {l: float(p) for l, p in zip(config.LABELS, probs)},
        }

    def predict_frame(self, frame: pd.DataFrame, column: str, progress=None) -> pd.DataFrame:
        """Append prediction columns. Blank rows are kept and marked, not guessed."""
        if frame.empty:
            raise ValueError("The file has no data rows.")
        if column not in frame.columns:
            raise ValueError(f"Column '{column}' was not found.")
        texts = frame[column].map(lambda v: "" if pd.isna(v) else str(v))
        valid = texts.map(is_valid_text).to_numpy()
        if not valid.any():
            raise ValueError(f"Column '{column}' contains no usable text.")
        probs = np.full((len(frame), config.NUM_LABELS), np.nan)
        probs[valid] = predict_proba(
            self.model, self.tokenizer, texts[valid].tolist(), self.device, progress=progress
        )
        out = frame.copy()
        labels = np.full(len(frame), "Invalid (empty text)", dtype=object)
        labels[valid] = np.array(config.LABELS, dtype=object)[probs[valid].argmax(axis=1)]
        out["predicted_sentiment"] = labels
        out["confidence"] = probs.max(axis=1)
        for j, name in enumerate(PROB_COLUMNS):
            out[name] = probs[:, j]
        return out


if __name__ == "__main__":
    predictor = SentimentPredictor()
    for text in sys.argv[1:]:
        print(text, "->", predictor.predict(text))
