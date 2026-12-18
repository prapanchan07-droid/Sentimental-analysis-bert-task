"""TweetEval sentiment: download, cache and explore.  Run: python -m src.dataset"""
import json

import pandas as pd

import config
from src.preprocessing import is_valid_text


def load_splits() -> dict:
    """Return the official splits as DataFrames with columns text, label."""
    cached = {s: config.DATA_DIR / f"{s}.parquet" for s in config.SPLITS}
    if all(p.exists() for p in cached.values()):
        return {s: pd.read_parquet(p) for s, p in cached.items()}

    from datasets import load_dataset

    raw = load_dataset(
        config.DATASET_NAME, config.DATASET_CONFIG, cache_dir=str(config.HF_CACHE_DIR)
    )
    splits = {}
    for name in config.SPLITS:
        frame = raw[name].to_pandas()[["text", "label"]]
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cached[name], index=False)
        splits[name] = frame
    return splits


def clean_train(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop unusable and exactly repeated rows from TRAINING data only.

    Validation and test are left untouched so results stay comparable.
    """
    frame = frame[frame["text"].map(is_valid_text) & frame["label"].isin(range(config.NUM_LABELS))]
    return frame.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)


def explore(splits: dict) -> dict:
    """Compute statistics from the actual data."""
    stats = {"splits": {}, "total_samples": sum(len(f) for f in splits.values())}
    for name, frame in splits.items():
        words = frame["text"].fillna("").str.split().str.len()
        counts = frame["label"].value_counts()
        stats["splits"][name] = {
            "samples": len(frame),
            "class_counts": {l: int(counts.get(i, 0)) for i, l in enumerate(config.LABELS)},
            "missing_text": int(frame["text"].isna().sum()),
            "empty_text": int((~frame["text"].map(is_valid_text)).sum()),
            "missing_label": int(frame["label"].isna().sum()),
            "duplicate_texts": int(frame["text"].duplicated().sum()),
            "duplicate_rows": int(frame.duplicated(["text", "label"]).sum()),
            "words_mean": round(float(words.mean()), 2),
            "words_max": int(words.max()),
        }
    train_texts = set(splits["train"]["text"])
    for name in ("validation", "test"):
        stats["splits"][name]["texts_also_in_train"] = int(splits[name]["text"].isin(train_texts).sum())
    stats["train_rows_after_cleaning"] = len(clean_train(splits["train"]))
    return stats


def main():
    splits = load_splits()
    stats = explore(splits)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.STATS_PATH.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name in zip(axes, config.SPLITS):
        counts = stats["splits"][name]["class_counts"]
        bars = ax.bar(counts.keys(), counts.values(), color=[config.LABEL_COLORS[l] for l in counts])
        ax.bar_label(bars, fmt="{:,.0f}", fontsize=9)
        ax.set_title(f"{name} ({stats['splits'][name]['samples']:,})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.12)
    fig.suptitle("TweetEval sentiment: class distribution")
    fig.tight_layout()
    config.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.GRAPHS_DIR / "class_distribution.png", dpi=150)


if __name__ == "__main__":
    main()
