import pandas as pd
import pytest

from src import misclassification
from src.evaluate import compute_metrics


def test_metrics_match_hand_calculation():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert m["per_class"]["Neutral"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["Neutral"]["recall"] == pytest.approx(1.0)
    assert m["macro_avg"]["recall"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert m["official_tweeteval_macro_recall"] == pytest.approx(m["macro_avg"]["recall"])


def test_misclassification_keeps_only_errors():
    preds = pd.DataFrame({
        "text": ["not good at all", "great", "is it on?"],
        "actual": ["Negative", "Positive", "Neutral"],
        "predicted": ["Positive", "Positive", "Negative"],
        "confidence": [0.6, 0.99, 0.95],
    })
    wrong = misclassification.extract(preds)
    assert wrong["text"].tolist() == ["is it on?", "not good at all"]
    assert "Negation" in wrong["patterns"][1]
    summary = misclassification.analyze(preds, wrong)
    assert summary["total_misclassified"] == 2
    assert summary["high_confidence_errors"] == 1
