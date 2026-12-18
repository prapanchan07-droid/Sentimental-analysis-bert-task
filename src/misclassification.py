"""Collect the model's real test errors and look for patterns in them.

The pattern flags are simple text rules. They show which errors have a given
surface feature; they do not prove that the feature caused the error.
"""
import json
import re

import pandas as pd

import config

PATTERNS = {
    "Negation": r"\b(?:not|no|never|nothing|nobody|cannot|can't|won't|don't|doesn't|didn't|isn't|wasn't|ain't)\b|n't\b",
    "Possible sarcasm cue": r"(?:\b(?:yeah right|oh great|just great|thanks a lot|so much fun|lol|lmao)\b|/s\b|🙄|😒)",
    "Mixed or contrastive (but, though ...)": r"\b(?:but|though|although|however|yet|despite)\b",
    "Question": r"\?",
    "Hashtag (context outside the words)": r"#\w+",
    "Very short (6 words or fewer)": r"^\s*(?:\S+\s+){0,5}\S+\s*$",
}


def extract(predictions: pd.DataFrame) -> pd.DataFrame:
    """Rows where the prediction differs from the label, most confident first."""
    wrong = predictions[predictions["actual"] != predictions["predicted"]].copy()
    flags = pd.DataFrame(
        {name: wrong["text"].str.contains(rx, case=False, regex=True) for name, rx in PATTERNS.items()},
        index=wrong.index,
    )
    wrong["patterns"] = [", ".join(n for n in flags.columns if row[n]) for _, row in flags.iterrows()]
    return wrong.sort_values("confidence", ascending=False).reset_index(drop=True)


def analyze(predictions: pd.DataFrame, wrong: pd.DataFrame) -> dict:
    """Error rate with and without each surface feature, plus confusion pairs."""
    total = len(predictions)
    is_wrong = predictions["actual"] != predictions["predicted"]
    patterns = []
    for name, rx in PATTERNS.items():
        has = predictions["text"].str.contains(rx, case=False, regex=True)
        patterns.append({
            "pattern": name,
            "errors": int((has & is_wrong).sum()),
            "test_samples": int(has.sum()),
            "error_rate_with": float(is_wrong[has].mean()) if has.any() else None,
            "error_rate_without": float(is_wrong[~has].mean()) if (~has).any() else None,
        })
    pairs = wrong.groupby(["actual", "predicted"]).size().sort_values(ascending=False)
    return {
        "total_test_samples": total,
        "total_misclassified": len(wrong),
        "error_rate": len(wrong) / total if total else 0.0,
        "confusion_pairs": [{"actual": a, "predicted": p, "count": int(n)} for (a, p), n in pairs.items()],
        "patterns": patterns,
        "high_confidence_errors": int((wrong["confidence"] >= 0.9).sum()),
        "neutral_involved_share": float(((wrong["actual"] == "Neutral") | (wrong["predicted"] == "Neutral")).mean()) if len(wrong) else 0.0,
    }


def run(predictions: pd.DataFrame) -> dict:
    wrong = extract(predictions)
    summary = analyze(predictions, wrong)
    config.MISCLASSIFIED_DIR.mkdir(parents=True, exist_ok=True)
    wrong.to_csv(config.MISCLASSIFIED_PATH, index=False, encoding="utf-8")
    config.MISCLASSIFICATION_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    path = config.REPORTS_DIR / "test_predictions.csv"
    if not path.exists():
        raise SystemExit("Run `python -m src.evaluate` first.")
    print(json.dumps(run(pd.read_csv(path)), indent=2))
