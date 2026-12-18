import pandas as pd
import streamlit as st

import config
import ui

ui.header("Dataset Explorer", "TweetEval Sentiment with its official train, validation and test splits.")
try:
    splits, stats = ui.get_splits(), ui.get_stats()
except Exception as exc:
    st.error(f"The dataset could not be loaded (an internet connection is needed the first time): {exc}")
    st.stop()

cols = st.columns(4)
cols[0].metric("Total samples", f"{stats['total_samples']:,}")
for slot, name in zip(cols[1:], config.SPLITS):
    slot.metric(name.title(), f"{stats['splits'][name]['samples']:,}")

left, right = st.columns(2)
with left:
    st.subheader("Split sizes")
    sizes = [stats["splits"][n]["samples"] for n in config.SPLITS]
    st.plotly_chart(ui.bars([n.title() for n in config.SPLITS], sizes, config.SERIES_BLUE,
                            text=[f"{v:,}" for v in sizes], y_title="Samples"), width="stretch")
with right:
    st.subheader("Sentiment distribution")
    name = st.selectbox("Split", config.SPLITS, format_func=str.title)
    st.plotly_chart(ui.label_bars(stats["splits"][name]["class_counts"], y_title="Samples", height=270),
                    width="stretch")

st.subheader("Data quality")
quality = pd.DataFrame(stats["splits"]).T.drop(columns=["class_counts"])
st.dataframe(quality.rename(columns=lambda c: c.replace("_", " ").title()), width="stretch")
st.caption(f"Training drops only unusable rows and exact duplicates, leaving "
           f"{stats['train_rows_after_cleaning']:,} rows. Validation and test are used unchanged.")

st.subheader(f"Sample records: {name}")
frame = splits[name].copy()
frame["sentiment"] = frame["label"].map(dict(enumerate(config.LABELS)))
frame["words"] = frame["text"].str.split().str.len()
a, b = st.columns(2)
chosen = a.multiselect("Sentiment", config.LABELS, default=config.LABELS)
query = b.text_input("Search text")
view = frame[frame["sentiment"].isin(chosen)]
if query:
    view = view[view["text"].str.contains(query, case=False, regex=False, na=False)]
st.caption(f"{len(view):,} matching records (showing up to 200).")
st.dataframe(view[["text", "sentiment", "words"]].head(200), hide_index=True, width="stretch")
