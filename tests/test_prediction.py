import numpy as np
import pandas as pd
import pytest

import config
from src.model import ModelNotAvailableError, is_model_available, load_trained
from src.predict import PROB_COLUMNS, SentimentPredictor, predict_proba


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelNotAvailableError, match="python -m src.train"):
        load_trained(tmp_path)


def test_single_prediction(tiny_model_dir):
    result = SentimentPredictor(tiny_model_dir).predict("I love it")
    assert result["label"] in config.LABELS
    assert sum(result["probabilities"].values()) == pytest.approx(1, abs=1e-5)
    assert result["confidence"] == max(result["probabilities"].values())
    with pytest.raises(ValueError):
        SentimentPredictor(tiny_model_dir).predict("   ")


def test_batch_order_is_preserved(tiny_model_dir):
    p = SentimentPredictor(tiny_model_dir)
    texts = ["a much longer piece of text goes here", "ok", "medium length text"]
    together = predict_proba(p.model, p.tokenizer, texts, p.device, batch_size=2)
    alone = np.vstack([predict_proba(p.model, p.tokenizer, [t], p.device) for t in texts])
    np.testing.assert_allclose(together, alone, atol=1e-5)


def test_batch_frame_marks_blank_rows(tiny_model_dir):
    frame = pd.DataFrame({"id": [1, 2, 3], "text": ["great", None, "bad"]})
    out = SentimentPredictor(tiny_model_dir).predict_frame(frame, "text")
    assert out["id"].tolist() == [1, 2, 3]
    assert out["predicted_sentiment"][1] == "Invalid (empty text)"
    assert np.isnan(out["confidence"][1])
    assert out.loc[[0, 2], PROB_COLUMNS].sum(axis=1).tolist() == pytest.approx([1, 1], abs=1e-5)


@pytest.mark.parametrize("frame,column", [
    (pd.DataFrame({"text": []}), "text"),
    (pd.DataFrame({"text": ["a"]}), "nope"),
    (pd.DataFrame({"text": ["", None]}), "text"),
])
def test_batch_rejects_bad_input(tiny_model_dir, frame, column):
    with pytest.raises(ValueError):
        SentimentPredictor(tiny_model_dir).predict_frame(frame, column)


@pytest.mark.skipif(not is_model_available(), reason="fine-tuned model not trained yet")
@pytest.mark.parametrize("text,expected", [
    ("I absolutely love this product!", "Positive"),
    ("This is the worst experience ever.", "Negative"),
    ("The meeting starts at 10 AM.", "Neutral"),
])
def test_trained_model_on_demo_sentences(text, expected):
    assert SentimentPredictor().predict(text)["label"] == expected
