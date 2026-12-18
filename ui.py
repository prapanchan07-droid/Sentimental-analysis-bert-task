"""Shared Streamlit helpers (presentation only; ML logic lives in src/)."""
import json

import plotly.graph_objects as go
import streamlit as st

import config

CSS = """
<style>
  .block-container {padding-top: 2.5rem; max-width: 1150px;}
  [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 14px 16px;}
  .subtitle {opacity: .72; margin-top: -.6rem; margin-bottom: 1.2rem;}
</style>
"""


def header(title: str, subtitle: str):
    st.title(title)
    st.markdown(f"<p class='subtitle'>{subtitle}</p>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the fine-tuned BERT model...")
def _predictor(_version: float):
    from src.predict import SentimentPredictor

    return SentimentPredictor()


def get_predictor():
    """The model, loaded once per session server; stops the page if untrained."""
    from src.model import is_model_available

    if not is_model_available():
        st.error(
            "No fine-tuned model was found, so no predictions can be made. "
            "Train it from the project folder, then reload this page:"
        )
        st.code("python -m src.train\npython -m src.evaluate", language="bash")
        st.stop()
    try:
        return _predictor((config.BEST_MODEL_DIR / "model.safetensors").stat().st_mtime)
    except Exception as exc:
        st.error(f"The saved model could not be loaded: {exc}")
        st.stop()


@st.cache_data(show_spinner="Loading the TweetEval dataset...")
def get_splits():
    from src.dataset import load_splits

    return load_splits()


@st.cache_data(show_spinner="Computing dataset statistics...")
def get_stats():
    from src.dataset import explore

    return explore(get_splits())


@st.cache_data
def _read_json(path: str, _mtime: float):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_json(path):
    """Parsed JSON, or None when the file has not been produced yet."""
    return _read_json(str(path), path.stat().st_mtime) if path.exists() else None


def need(data, command: str):
    if data is None:
        st.info(f"Not available yet. Run `{command}` in the project folder, then reload.")
        st.stop()
    return data


def bars(x, y, colors, *, text=None, y_title="", y_range=None, height=340):
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=colors, text=text, textposition="outside",
                           cliponaxis=False, hovertemplate="%{x}: %{y}<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), yaxis_title=y_title,
                      bargap=0.35, showlegend=False)
    if y_range:
        fig.update_yaxes(range=y_range)
    return fig


def label_bars(values: dict, *, percent=False, **kwargs):
    """Bar chart keyed by sentiment label, using the fixed sentiment colours."""
    labels = list(values)
    y = [values[l] for l in labels]
    text = [f"{v:.1%}" if percent else f"{v:,}" for v in y]
    if percent:
        kwargs.setdefault("y_range", [0, 1.1])
    fig = bars(labels, y, [config.LABEL_COLORS.get(l, "#b5b3ad") for l in labels], text=text, **kwargs)
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return fig
