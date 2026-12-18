import pandas as pd
import streamlit as st

import config
import ui

MAX_ROWS = 5000


def read_csv(upload) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            upload.seek(0)
            return pd.read_csv(upload, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unsupported text encoding. Save the file as UTF-8 CSV.")


ui.header("Batch Sentiment Analysis", "Upload a CSV file, pick its text column and score every row.")
predictor = ui.get_predictor()

upload = st.file_uploader("CSV file", type=["csv"])
if upload is None:
    st.info("The file needs a header row and at least one column containing text.")
    st.stop()

try:
    frame = read_csv(upload)
except pd.errors.EmptyDataError:
    st.error("The file is empty.")
    st.stop()
except (pd.errors.ParserError, ValueError) as exc:
    st.error(f"Could not read this CSV: {exc}")
    st.stop()
if frame.empty:
    st.error("The file has a header but no data rows.")
    st.stop()
if len(frame) > MAX_ROWS:
    st.warning(f"Only the first {MAX_ROWS:,} of {len(frame):,} rows will be analysed.")
    frame = frame.head(MAX_ROWS)

columns = list(frame.columns)
default = next((i for i, c in enumerate(columns) if str(c).strip().lower() in ("text", "tweet", "review")), 0)
column = st.selectbox("Text column", columns, index=default)
st.caption(f"{len(frame):,} rows loaded.")
st.dataframe(frame.head(5), hide_index=True, width="stretch")

key = (upload.file_id, column)
if st.button("Analyze file", type="primary"):
    bar = st.progress(0.0, text="Analysing...")
    try:
        st.session_state["batch"] = (key, predictor.predict_frame(
            frame, column, progress=lambda f: bar.progress(f, text=f"Analysing... {f:.0%}")))
    except ValueError as exc:
        st.session_state.pop("batch", None)
        st.error(str(exc))
    bar.empty()

saved = st.session_state.get("batch")
if not saved or saved[0] != key:
    st.stop()
result = saved[1]

st.subheader("Results")
counts = result["predicted_sentiment"].value_counts()
for slot, label in zip(st.columns(len(config.LABELS)), config.LABELS):
    slot.metric(label, f"{int(counts.get(label, 0)):,}")
invalid = len(result) - int(sum(counts.get(l, 0) for l in config.LABELS))
if invalid:
    st.warning(f"{invalid} row(s) had no usable text and were not scored.")
st.plotly_chart(ui.label_bars({l: int(counts.get(l, 0)) for l in config.LABELS}, y_title="Rows"), width="stretch")
st.dataframe(result, hide_index=True, width="stretch")
st.download_button("Download results as CSV", result.to_csv(index=False).encode("utf-8-sig"),
                   "sentiment_results.csv", "text/csv", type="primary")
