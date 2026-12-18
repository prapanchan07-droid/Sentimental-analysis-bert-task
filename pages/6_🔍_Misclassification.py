import pandas as pd
import streamlit as st

import config
import ui

ui.header("Misclassification Analysis", "Real errors the fine-tuned model made on the test split.")
summary = ui.need(ui.read_json(config.MISCLASSIFICATION_SUMMARY_PATH), "python -m src.evaluate")
if not config.MISCLASSIFIED_PATH.exists():
    ui.need(None, "python -m src.evaluate")
wrong = pd.read_csv(config.MISCLASSIFIED_PATH, keep_default_na=False)

cols = st.columns(4)
cols[0].metric("Misclassified", f"{summary['total_misclassified']:,}")
cols[1].metric("Error rate", f"{summary['error_rate']:.1%}")
cols[2].metric("Wrong with ≥90% confidence", f"{summary['high_confidence_errors']:,}")
cols[3].metric("Errors involving Neutral", f"{summary['neutral_involved_share']:.0%}")

st.subheader("Actual vs predicted")
pairs = summary["confusion_pairs"]
st.plotly_chart(ui.bars([f"{p['actual']} → {p['predicted']}" for p in pairs], [p["count"] for p in pairs],
                        config.SERIES_BLUE, text=[f"{p['count']:,}" for p in pairs], y_title="Errors"),
                width="stretch")

st.subheader("Error rate by text feature")
patterns = pd.DataFrame(summary["patterns"])
for name in ("error_rate_with", "error_rate_without"):
    patterns[name] = patterns[name].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}")
patterns.columns = ["Feature", "Errors", "Test samples", "Error rate with feature", "Error rate without"]
st.dataframe(patterns, hide_index=True, width="stretch")
st.caption("Features are detected with simple text rules. A higher error rate shows an association, not a proven cause.")

notes = config.REPORTS_DIR / "error_analysis.md"
if notes.exists():
    st.subheader("Observed mistakes")
    st.markdown(notes.read_text(encoding="utf-8"))

st.subheader("Incorrectly classified text")
a, b, c = st.columns(3)
actual = a.multiselect("Actual label", config.LABELS, default=config.LABELS)
predicted = b.multiselect("Predicted label", config.LABELS, default=config.LABELS)
feature = c.selectbox("Feature", ["Any"] + [p["pattern"] for p in summary["patterns"]])
view = wrong[wrong["actual"].isin(actual) & wrong["predicted"].isin(predicted)]
if feature != "Any":
    view = view[view["patterns"].str.contains(feature, regex=False)]
st.caption(f"{len(view):,} records, most confident mistakes first.")
st.dataframe(view[["actual", "predicted", "text", "confidence", "patterns"]].rename(columns={
    "actual": "Actual Label", "predicted": "Predicted Label", "text": "Text",
    "confidence": "Confidence", "patterns": "Features"}), hide_index=True, width="stretch")
st.download_button("Download all errors (CSV)", config.MISCLASSIFIED_PATH.read_bytes(),
                   "misclassified.csv", "text/csv")
