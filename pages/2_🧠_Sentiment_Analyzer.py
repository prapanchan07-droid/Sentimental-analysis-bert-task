import pandas as pd
import streamlit as st

import ui

SAMPLES = {
    "😊 Positive example": "I absolutely love this product!",
    "😠 Negative example": "This is the worst experience ever.",
    "😐 Neutral example": "The meeting starts at 10 AM.",
}
EMOJI = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}


def set_text(value: str):
    st.session_state["text"] = value
    st.session_state.pop("result", None)


ui.header("Live Sentiment Analyzer", "Type or paste a sentence. The fine-tuned model scores all three classes.")
predictor = ui.get_predictor()

for column, (name, sample) in zip(st.columns(len(SAMPLES)), SAMPLES.items()):
    column.button(name, on_click=set_text, args=(sample,), width="stretch")

text = st.text_area("Text to analyse", key="text", height=150, max_chars=5000,
                    placeholder="e.g. The new update is fantastic, everything feels faster!")
left, right, _ = st.columns([1.4, 1, 3])
analyze = left.button("Analyze Sentiment", type="primary", width="stretch")
right.button("Clear", on_click=set_text, args=("",), width="stretch")

if analyze:
    try:
        with st.spinner("Analysing..."):
            st.session_state["result"] = (text, predictor.predict(text))
    except ValueError as exc:
        st.session_state.pop("result", None)
        st.warning(str(exc))

shown = st.session_state.get("result")
if shown and shown[0] == text:
    result = shown[1]
    a, b = st.columns(2)
    a.metric("Predicted sentiment", f"{EMOJI[result['label']]} {result['label']}")
    b.metric("Confidence", f"{result['confidence']:.1%}")
    st.plotly_chart(ui.label_bars(result["probabilities"], percent=True, y_title="Probability"), width="stretch")
    st.dataframe(pd.DataFrame({"Class": list(result["probabilities"]),
                               "Probability": [f"{p:.2%}" for p in result["probabilities"].values()]}),
                 hide_index=True, width="stretch")
    st.caption("Confidence is the model's softmax score, not a guarantee of correctness. "
               "The model was trained on tweets, so other kinds of text may be less reliable. "
               "Only the first 128 tokens are read.")
