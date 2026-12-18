import streamlit as st

import config
import ui
from src.model import is_model_available

ui.header("BERT Sentiment Analyzer",
          "Classifies short English text as Positive, Negative or Neutral with a fine-tuned BERT model.")

history = ui.read_json(config.HISTORY_PATH)
metrics = ui.read_json(config.METRICS_PATH)
stats = ui.read_json(config.STATS_PATH) or ui.get_stats()

if is_model_available() and history and history.get("completed"):
    st.success(f"Model trained: {len(history['epochs'])} epochs on {history['device'].upper()}, "
               f"best checkpoint from epoch {history['best_epoch']}.")
elif is_model_available():
    st.warning("A checkpoint exists, but training did not finish. Resume with `python -m src.train --resume`.")
else:
    st.warning("Model not trained yet. Run `python -m src.train`, then `python -m src.evaluate`.")

st.subheader("Performance on the unseen test set")
if metrics:
    cols = st.columns(4)
    cols[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    cols[1].metric("Macro precision", f"{metrics['macro_avg']['precision']:.1%}")
    cols[2].metric("Macro recall", f"{metrics['macro_avg']['recall']:.1%}")
    cols[3].metric("Macro F1", f"{metrics['macro_avg']['f1-score']:.1%}")
else:
    st.info("No evaluation results yet. Run `python -m src.evaluate`.")

st.subheader("Data")
cols = st.columns(4)
cols[0].metric("Training samples", f"{stats['splits']['train']['samples']:,}")
cols[1].metric("Validation samples", f"{stats['splits']['validation']['samples']:,}")
cols[2].metric("Test samples", f"{stats['splits']['test']['samples']:,}")
cols[3].metric("Total", f"{stats['total_samples']:,}")
st.caption("TweetEval Sentiment (cardiffnlp/tweet_eval, configuration “sentiment”): English tweets "
           "labelled 0 = Negative, 1 = Neutral, 2 = Positive.")

st.subheader("How a prediction is made")
st.graphviz_chart("""
digraph { rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#2a78d6", fontname="Helvetica"];
  edge [color="#8a8880"];
  "Input Text" -> "Tokenization" -> "BERT" -> "Classification Head" -> "Sentiment Prediction";
}
""", width="stretch")

st.subheader("Model architecture")
st.markdown(f"""
| Component | Setting |
|---|---|
| Encoder | `{config.MODEL_NAME}`: 12 Transformer layers, 12 attention heads, hidden size 768 (about 110M parameters) |
| Head | Dropout and one linear layer: 768 → {config.NUM_LABELS} classes, then softmax |
| Input | WordPiece tokens, at most {config.MAX_LENGTH} per text |
""")
