"""Central configuration: paths, model and training settings, label mapping."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
HF_CACHE_DIR = DATA_DIR / "hf_cache"
MODELS_DIR = ROOT / "models"
BEST_MODEL_DIR = MODELS_DIR / "best"
LAST_STATE_PATH = MODELS_DIR / "last_state.pt"

OUTPUTS_DIR = ROOT / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MISCLASSIFIED_DIR = OUTPUTS_DIR / "misclassified"

HISTORY_PATH = REPORTS_DIR / "training_history.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
STATS_PATH = REPORTS_DIR / "dataset_stats.json"
MISCLASSIFIED_PATH = MISCLASSIFIED_DIR / "misclassified.csv"
MISCLASSIFICATION_SUMMARY_PATH = MISCLASSIFIED_DIR / "analysis.json"

DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"
SPLITS = ("train", "validation", "test")

MODEL_NAME = "bert-base-uncased"
LABELS = ["Negative", "Neutral", "Positive"]  # index == dataset label id
NUM_LABELS = len(LABELS)

MAX_LENGTH = 128
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
EPOCHS = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
SEED = 42

# Polarity palette (diverging: red / gray / blue), used by plots and the app.
LABEL_COLORS = {"Negative": "#e34948", "Neutral": "#8a8880", "Positive": "#2a78d6"}
SERIES_BLUE = "#2a78d6"
SERIES_ORANGE = "#eb6834"
