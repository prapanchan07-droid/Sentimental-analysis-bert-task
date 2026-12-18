import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
import ui

ui.header("Model Performance", "Measured on the official test split, which was never used for training or model selection.")
m = ui.need(ui.read_json(config.METRICS_PATH), "python -m src.evaluate")

cols = st.columns(4)
cols[0].metric("Accuracy", f"{m['accuracy']:.2%}")
cols[1].metric("Macro precision", f"{m['macro_avg']['precision']:.2%}")
cols[2].metric("Macro recall", f"{m['macro_avg']['recall']:.2%}")
cols[3].metric("Macro F1", f"{m['macro_avg']['f1-score']:.2%}")
st.caption(f"{m['samples']:,} test tweets. Always guessing the most common class would give "
           f"{m['majority_baseline_accuracy']:.1%} accuracy. TweetEval ranks this task by macro recall.")

st.subheader("Classification report")
rows = {**m["per_class"], "Macro average": m["macro_avg"], "Weighted average": m["weighted_avg"]}
table = pd.DataFrame(rows).T
table["support"] = table["support"].astype(int)
st.dataframe(table.style.format({"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}"}), width="stretch")

st.subheader("Confusion matrix")
cm = m["confusion_matrix"]
share = [[v / max(sum(row), 1) for v in row] for row in cm]
heat = go.Figure(go.Heatmap(
    z=share, x=config.LABELS, y=config.LABELS, colorscale="Blues", zmin=0, zmax=1, xgap=2, ygap=2,
    text=[[f"{cm[r][c]:,}<br>{share[r][c]:.0%}" for c in range(3)] for r in range(3)],
    texttemplate="%{text}", colorbar=dict(title="Share of actual", tickformat=".0%"),
    hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{text}<extra></extra>"))
heat.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Predicted",
                   yaxis=dict(title="Actual", autorange="reversed"))
st.plotly_chart(heat, width="stretch")

st.subheader("Training history")
history = ui.need(ui.read_json(config.HISTORY_PATH), "python -m src.train")
epochs = [e["epoch"] for e in history["epochs"]]


def line(title, x, series, x_title):
    fig = go.Figure([go.Scatter(x=x, y=y, name=name, mode="lines+markers", line=dict(width=2, color=color),
                                marker=dict(size=8)) for name, y, color in series])
    fig.update_layout(title=title, height=320, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      xaxis_title=x_title, yaxis_title="Loss", showlegend=len(series) > 1,
                      legend=dict(orientation="h", y=-0.3))
    return fig


left, right = st.columns(2)
steps = history["train_loss_steps"]
left.plotly_chart(line("Training loss (per step)", [s["step"] for s in steps],
                       [("Training", [s["loss"] for s in steps], config.SERIES_BLUE)], "Optimizer step"),
                  width="stretch")
curves = line("Loss per epoch", epochs,
              [("Training", [e["train_loss"] for e in history["epochs"]], config.SERIES_BLUE),
               ("Validation", [e["val_loss"] for e in history["epochs"]], config.SERIES_ORANGE)], "Epoch")
curves.update_xaxes(tickvals=epochs)
right.plotly_chart(curves, width="stretch")
st.dataframe(pd.DataFrame(history["epochs"]), hide_index=True, width="stretch")
st.caption(f"Device {history['device']}, batch size {history['batch_size']}, learning rate "
           f"{history['learning_rate']}, maximum length {history['max_length']}. "
           f"The saved model is from epoch {history['best_epoch']} (highest validation macro F1).")
