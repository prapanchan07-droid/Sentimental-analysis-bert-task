"""Evaluate the fine-tuned model on the test split.  Run: python -m src.evaluate"""
import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score

import config
from src import misclassification
from src.dataset import load_splits
from src.model import get_device, load_trained
from src.predict import PROB_COLUMNS, predict_proba


def compute_metrics(y_true, y_pred) -> dict:
    ids = list(range(config.NUM_LABELS))
    report = classification_report(
        y_true, y_pred, labels=ids, target_names=config.LABELS, output_dict=True, zero_division=0
    )
    return {
        "samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {l: report[l] for l in config.LABELS},
        "macro_avg": report["macro avg"],
        "weighted_avg": report["weighted avg"],
        # TweetEval's official ranking metric for this task: macro-averaged recall.
        "official_tweeteval_macro_recall": float(
            recall_score(y_true, y_pred, labels=ids, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }


def plot_confusion(matrix, path):
    cm = pd.DataFrame(matrix, index=config.LABELS, columns=config.LABELS)
    share = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    labels = [[f"{cm.iat[r, c]:,}\n{share.iat[r, c]:.0%}" for c in range(len(cm))] for r in range(len(cm))]
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    sns.heatmap(share, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, linewidths=2, ax=ax,
                cbar_kws={"label": "share of actual class"})
    ax.set(xlabel="Predicted", ylabel="Actual", title="Test confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_losses(history, graphs_dir):
    epochs = history["epochs"]
    steps = history.get("train_loss_steps", [])
    if steps:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot([s["step"] for s in steps], [s["loss"] for s in steps], color=config.SERIES_BLUE, lw=2)
        ax.set(xlabel="Optimizer step", ylabel="Loss", title="Training loss")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(graphs_dir / "training_loss.png", dpi=150)
        plt.close(fig)
    x = [e["epoch"] for e in epochs]
    for key, filename, title, series in [
        ("val_loss", "validation_loss.png", "Validation loss", [("val_loss", "Validation", config.SERIES_ORANGE)]),
        ("loss", "loss_curves.png", "Training vs validation loss",
         [("train_loss", "Training", config.SERIES_BLUE), ("val_loss", "Validation", config.SERIES_ORANGE)]),
    ]:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for column, name, color in series:
            ax.plot(x, [e[column] for e in epochs], marker="o", ms=8, lw=2, color=color, label=name)
        ax.set(xlabel="Epoch", ylabel="Loss", title=title, xticks=x)
        ax.spines[["top", "right"]].set_visible(False)
        if len(series) > 1:
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(graphs_dir / filename, dpi=150)
        plt.close(fig)


def write_reports(metrics, report_text):
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    (config.REPORTS_DIR / "classification_report.txt").write_text(report_text)
    m, w = metrics["macro_avg"], metrics["weighted_avg"]
    lines = [
        "# Evaluation summary", "",
        f"Model: fine-tuned {config.MODEL_NAME}. Test samples: {metrics['samples']:,}. "
        f"Evaluated: {metrics['evaluated_at']}.", "",
        "| Metric | Value |", "|---|---|",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Macro precision | {m['precision']:.4f} |",
        f"| Macro recall (official TweetEval metric) | {m['recall']:.4f} |",
        f"| Macro F1 | {m['f1-score']:.4f} |",
        f"| Weighted precision | {w['precision']:.4f} |",
        f"| Weighted recall | {w['recall']:.4f} |",
        f"| Weighted F1 | {w['f1-score']:.4f} |",
        f"| Majority-class baseline accuracy | {metrics['majority_baseline_accuracy']:.4f} |",
        "", "```", report_text, "```",
    ]
    (config.REPORTS_DIR / "evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    device = get_device()
    model, tokenizer = load_trained(device=device)
    test = load_splits()["test"].reset_index(drop=True)
    texts = test["text"].tolist()
    probs = predict_proba(model, tokenizer, texts, device)
    y_true, y_pred = test["label"].to_numpy(), probs.argmax(axis=1)

    metrics = compute_metrics(y_true, y_pred)
    metrics["majority_baseline_accuracy"] = float(test["label"].value_counts().max() / len(test))
    metrics["evaluated_at"] = datetime.now().isoformat(timespec="seconds")
    report_text = classification_report(
        y_true, y_pred, labels=range(config.NUM_LABELS), target_names=config.LABELS, digits=4, zero_division=0
    )
    write_reports(metrics, report_text)

    config.GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion(metrics["confusion_matrix"], config.GRAPHS_DIR / "confusion_matrix.png")
    if config.HISTORY_PATH.exists():
        plot_losses(json.loads(config.HISTORY_PATH.read_text()), config.GRAPHS_DIR)

    predictions = pd.DataFrame({"text": texts, "actual": [config.LABELS[i] for i in y_true],
                                "predicted": [config.LABELS[i] for i in y_pred],
                                "confidence": probs.max(axis=1)})
    for j, name in enumerate(PROB_COLUMNS):
        predictions[name] = probs[:, j]
    predictions.to_csv(config.REPORTS_DIR / "test_predictions.csv", index=False, encoding="utf-8")
    misclassification.run(predictions)

    print(report_text)
    print(f"Accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_avg']['f1-score']:.4f}")


if __name__ == "__main__":
    main()
