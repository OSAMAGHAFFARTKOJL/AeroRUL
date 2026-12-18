"""AeroRUL demo: pick a test engine, see its sensor history and a Remaining Useful
Life prediction with a Monte-Carlo-dropout uncertainty band.

Run:  streamlit run app.py
"""
import os
import sys
import json
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from aerorul.data import load_fd001
from aerorul.model import RULCNN

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "cmapss")
RES = os.path.join(os.path.dirname(__file__), "results")

st.set_page_config(page_title="AeroRUL", layout="wide")
st.title("AeroRUL  -  Remaining Useful Life with uncertainty")
st.caption("NASA C-MAPSS FD001 turbofan engines. 1D-CNN + Monte-Carlo dropout.")


@st.cache_resource
def load_all():
    (_, _), (Xte, Yte, true_rul), raw_last, meta = load_fd001(DATA_DIR)
    model = RULCNN(meta["n_channels"], meta["win"])
    model.load_state_dict(torch.load(os.path.join(RES, "model.pt"), map_location="cpu"))
    model.eval()
    metrics = json.load(open(os.path.join(RES, "metrics.json")))
    return Xte, true_rul, raw_last, meta, model, metrics


Xte, true_rul, raw_last, meta, model, metrics = load_all()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test RMSE", "%.1f cycles" % metrics["mc_rmse"])
c2.metric("C-MAPSS score", "%.0f" % metrics["mc_score"])
c3.metric("90% coverage", "%.0f%%" % (metrics["interval90_coverage"] * 100))
c4.metric("Uncertainty vs life", "%.2f" % metrics["std_vs_rul_corr"])

eng = st.sidebar.slider("Test engine", 1, len(Xte), 1) - 1
passes = st.sidebar.slider("MC-dropout passes", 10, 100, 50, step=10)

x = torch.from_numpy(Xte[eng:eng + 1])
mean, std = model.mc_predict(x, passes=passes)
mean = float(mean[0]); std = float(std[0]); true = float(true_rul[eng])

left, right = st.columns([1, 1])
with left:
    st.subheader("Prediction")
    st.write("**Predicted RUL:** %.1f cycles" % mean)
    st.write("**Uncertainty (1 std):** %.1f cycles" % std)
    st.write("**90%% interval:** %.1f to %.1f cycles" % (mean - 1.645 * std, mean + 1.645 * std))
    st.write("**True RUL:** %.0f cycles" % true)
    fig, ax = plt.subplots(figsize=(5, 1.6))
    ax.errorbar([mean], [0], xerr=[[1.645 * std], [1.645 * std]], fmt="o",
                color="#2f4b6e", capsize=6, label="predicted (90%)")
    ax.scatter([true], [0], color="#b4461e", zorder=5, label="true")
    ax.set_yticks([]); ax.set_xlabel("RUL (cycles)"); ax.legend(loc="upper right", fontsize=8)
    st.pyplot(fig)

with right:
    st.subheader("Sensor history (last window)")
    w = Xte[eng]  # (win, C)
    fig2, ax2 = plt.subplots(figsize=(5, 3))
    for ch in range(min(6, w.shape[1])):
        ax2.plot(w[:, ch], lw=1)
    ax2.set_xlabel("cycle in window"); ax2.set_ylabel("normalised sensor")
    st.pyplot(fig2)

st.caption("Uncertainty from 50 stochastic forward passes; the band is narrow near failure "
           "(low RUL) and wider early in life.")
