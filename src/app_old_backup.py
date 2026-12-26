"""Streamlit dashboard for IPO Listing-Gain prediction.

Tabs:
  1. Overview      - dataset stats, gain distribution, subscription scatter
  2. Predict       - single-IPO form with dual output + per-feature attribution
  3. Batch table   - model vs actuals across the dataset
  4. Model info    - architecture, metrics (incl. calibration), explainability

Feature-vector construction is driven by the trained model's own
feature_names (stored in metrics.json), so the dashboard stays in sync with
whatever feature set the model was trained on (14-feature seed schema or
the 19-feature calibrated schema with imputation flags + FinBERT).

Run:  cd ipo-forecasting/src && streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from dataset import TARGET_REG, build_dataset, summary
from explain import explain_instance
from model import DualOutputIPOModel, predict

ROOT = Path(__file__).parent.parent
MODELS = ROOT / "models"

st.set_page_config(page_title="IPO Listing-Gain Predictor", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    scaler = joblib.load(MODELS / "scaler.pkl")
    metrics = json.loads((MODELS / "metrics.json").read_text())
    n_features = len(metrics["feature_names"])
    net = DualOutputIPOModel(n_features)
    net.load_state_dict(torch.load(MODELS / "model.pt", map_location="cpu"))
    net.eval()
    # calibrated pipeline stores platt.pkl with the tuned threshold
    platt_path = MODELS / "platt.pkl"
    platt = None
    if platt_path.exists():
        platt = joblib.load(platt_path)
    return scaler, net, metrics, platt


@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    return build_dataset()


try:
    scaler, model, metrics, platt = load_artifacts()
    df = load_data()
except FileNotFoundError:
    st.error("Model artifacts not found. Run `python train.py` (or `calibrate.py`) first.")
    st.stop()

FEATURE_NAMES = metrics["feature_names"]


def assemble_row(**vals) -> np.ndarray:
    """Build a model-order feature row from user inputs + dataset defaults."""
    # dataset-level defaults for anything the form does not ask
    defaults = {
        "market_vol_30d": float(df["market_vol_30d"].median() or 1.0),
        "news_sentiment": 0.0,
        "prospectus_sentiment": 0.0,
        "pe_ratio_imputed": 0.0,
        "ronw_pct_imputed": 0.0,
        "eps_imputed": 0.0,
        "finbert_sentiment": float(df["finbert_sentiment"].mean())
        if "finbert_sentiment" in df.columns else 0.0,
        "finbert_confidence": float(df["finbert_confidence"].mean())
        if "finbert_confidence" in df.columns else 0.0,
    }
    vals = {**defaults, **vals}
    return np.array([[vals.get(f, 0.0) for f in FEATURE_NAMES]], dtype=np.float32)


def score_row(row: np.ndarray) -> tuple[float, float]:
    """Probability (calibrated when platt.pkl exists) and expected gain."""
    Xs = scaler.transform(row).astype(np.float32)
    preds = predict(model, Xs)
    prob = float(preds["probability"][0])
    gain = float(preds["gain_pct"][0])
    threshold = 0.5
    if platt is not None:
        logit = np.log(max(prob, 1e-6) / max(1 - prob, 1e-6))
        prob = float(platt["platt"].predict_proba([[logit]])[0, 1])
        threshold = float(platt["threshold"])
    return prob, gain, threshold


@st.cache_data(show_spinner="Scoring dataset for calibration curve...")
def calibration_data():
    """Reliability-curve bins: raw vs calibrated predicted prob vs observed freq.

    Probabilities are out-of-sample-ish in the sense that the whole corpus is
    scored in-sample; the curve therefore illustrates calibration *shape*
    (what Platt fixed) rather than generalization. Report numbers come from
    the held-out time split (metrics.json).
    """
    Xs_all = scaler.transform(
        df[FEATURE_NAMES].to_numpy(dtype=np.float32)).astype(np.float32)
    preds = predict(model, Xs_all)
    y_true = df["listing_positive"].to_numpy(dtype=float)
    p_raw = preds["probability"]

    if platt is not None:
        eps = 1e-6
        logits = np.log(np.clip(p_raw, eps, 1 - eps) / np.clip(1 - p_raw, eps, 1 - eps))
        p_cal = platt["platt"].predict_proba(logits.reshape(-1, 1))[:, 1]
    else:
        p_cal = p_raw

    bins = np.linspace(0.0, 1.0, 11)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p_raw >= lo) & (p_raw < hi) if hi < 1 else (p_raw >= lo) & (p_raw <= hi)
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_center": round((lo + hi) / 2, 2),
            "n": int(mask.sum()),
            "raw_pred": float(p_raw[mask].mean()),
            "calibrated_pred": float(p_cal[mask].mean()),
            "observed_freq": float(y_true[mask].mean()),
        })
    return pd.DataFrame(rows)


tab_overview, tab_predict, tab_batch, tab_info = st.tabs(
    ["📊 Overview", "🔮 Predict", "📋 Batch", "🧠 Model"]
)

# ------------------------------------------------------------------ overview ----

with tab_overview:
    stats = summary(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("IPOs", stats["n_ipos"])
    c2.metric("Positive listings", f"{stats['positive_listings_pct']}%")
    c3.metric("Mean Day-1 gain", f"{stats['mean_gain_pct']}%")
    c4.metric("Median Day-1 gain", f"{stats['median_gain_pct']}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Day-1 listing gain distribution")
        st.bar_chart(df[TARGET_REG].sort_values(ignore_index=True), height=280)
    with right:
        st.subheader("Total subscription vs listing gain")
        chart_df = pd.DataFrame({
            "sub_total_x": df["sub_total_x"],
            "gain_pct": df[TARGET_REG],
        }).set_index("sub_total_x")
        st.scatter_chart(chart_df, height=280)

# ------------------------------------------------------------------ predict ----

with tab_predict:
    st.subheader("Single-IPO prediction")
    st.caption("Enter pre-listing fundamentals; the model fuses them with sentiment "
               "and market regime to output P(positive listing) and expected gain %.")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        issue_size = st.number_input("Issue size (₹ Cr)", 50.0, 50000.0, 2000.0)
        price_low = st.number_input("Price band low (₹)", 10.0, 5000.0, 200.0)
        price_high = st.number_input("Price band high (₹)", 10.0, 5000.0, 210.0)
        pe = st.number_input("P/E ratio", 0.0, 300.0, 30.0)
    with col_b:
        ronw = st.number_input("RoNW %", -50.0, 100.0, 15.0)
        eps = st.number_input("EPS (₹)", -100.0, 500.0, 8.0)
        sub_qib = st.number_input("QIB subscription (x)", 0.0, 300.0, 20.0)
        sub_nii = st.number_input("NII subscription (x)", 0.0, 400.0, 25.0)
    with col_c:
        sub_retail = st.number_input("Retail subscription (x)", 0.0, 300.0, 8.0)
        sub_total = st.number_input("Total subscription (x)", 0.0, 400.0, 18.0)
        mkt_ret = st.number_input("Market 30-day return %", -20.0, 20.0, 1.0)
        news_sent = st.slider("Headline sentiment [-1, 1] (FinBERT-style)", -1.0, 1.0, 0.1, 0.05)

    row = assemble_row(
        issue_size_cr=issue_size, price_band_low=price_low,
        price_band_high=price_high, pe_ratio=pe, ronw_pct=ronw, eps=eps,
        sub_qib_x=sub_qib, sub_nii_x=sub_nii, sub_retail_x=sub_retail,
        sub_total_x=sub_total, market_return_30d=mkt_ret,
        finbert_sentiment=news_sent,
        finbert_confidence=abs(news_sent),
    )

    if st.button("Predict listing outcome", type="primary"):
        prob, gain, threshold = score_row(row)
        Xs = scaler.transform(row).astype(np.float32)

        m1, m2, m3 = st.columns(3)
        m1.metric("P(positive listing)", f"{prob * 100:.1f}%")
        m2.metric("Expected Day-1 gain", f"{gain:+.2f}%")
        m3.metric("Verdict",
                  "🟢 Positive" if prob >= threshold else "🔴 Negative",
                  f"threshold {threshold:.2f}" + (" (calibrated)" if platt else ""))

        st.subheader("Why this prediction?")
        with st.spinner("Computing feature attribution..."):
            background = scaler.transform(
                df[FEATURE_NAMES].to_numpy(dtype=np.float32)).astype(np.float32)
            explanation = explain_instance(model, scaler, Xs[0], background,
                                           feature_names=FEATURE_NAMES)
        st.caption(f"Method: `{explanation['method']}`")
        contribs = pd.Series(explanation["contributions"]).sort_values()
        st.bar_chart(contribs, height=320)

# -------------------------------------------------------------------- batch ----

with tab_batch:
    st.subheader("Model vs actuals (whole dataset)")
    Xs_all = scaler.transform(
        df[FEATURE_NAMES].to_numpy(dtype=np.float32)).astype(np.float32)
    preds = predict(model, Xs_all)
    threshold = float(platt["threshold"]) if platt else 0.5
    probs_all = preds["probability"]
    if platt:  # apply Platt calibration in batch
        eps = 1e-6
        logits = np.log(np.clip(probs_all, eps, 1 - eps) / np.clip(1 - probs_all, eps, 1 - eps))
        probs_all = platt["platt"].predict_proba(logits.reshape(-1, 1))[:, 1]
    out = df[["listing_date"]].copy()
    out["actual_gain_pct"] = df[TARGET_REG].round(2)
    out["predicted_gain_pct"] = preds["gain_pct"].round(2)
    out["predicted_prob"] = np.round(probs_all, 3)
    out["predicted_positive"] = np.where(probs_all >= threshold, "Yes", "No")
    st.dataframe(out.sort_values("listing_date", ascending=False), use_container_width=True)

    mae = float(np.mean(np.abs(out["actual_gain_pct"] - out["predicted_gain_pct"])))
    st.caption(f"Decision threshold: {threshold:.2f}" + (" (calibrated)" if platt else ""))
    st.metric("In-sample MAE (gain %)", f"{mae:.2f}")

# ---------------------------------------------------------------- model info ----

with tab_info:
    st.subheader("Architecture")
    st.code(
        f"Input({len(FEATURE_NAMES)}) -> Linear(64)+BN+ReLU+Dropout -> Linear(32)+BN+ReLU+Dropout\n"
        "  Head A: classifier logit -> P(gain > 0)   [BCE]\n"
        "  Head A: regressor -> Day-1 gain %          [MSE x 0.5]\n"
        "  Head B: trajectory -> 30-day close path    [trained on resolved tickers]\n"
        + ("Post-hoc: Platt calibration + tuned threshold" if platt
           else "Post-hoc: none (raw sigmoid)"),
        language="text",
    )

    st.subheader("Calibration reliability curve")
    st.caption(
        "Binned predictions vs observed positive-listing frequency. A perfectly "
        "calibrated model sits on the diagonal. Points below the diagonal mean "
        "the model over-predicts; above means under-predicts."
    )
    cal = calibration_data()
    if len(cal):
        line_df = cal.set_index("raw_pred")[["observed_freq"]].rename(
            columns={"observed_freq": "observed vs raw predicted"})
        cal_line = cal.set_index("calibrated_pred")[["observed_freq"]].rename(
            columns={"observed_freq": "observed vs calibrated predicted"})
        chart = pd.concat([line_df, cal_line])
        st.line_chart(chart, height=340)

        c1, c2 = st.columns(2)
        c1.metric("Brier raw → calibrated", f"{metrics.get('brier_raw', '—')} → {metrics.get('brier_calibrated', '—')}")
        c2.metric("ECE raw → calibrated", f"{metrics.get('ece_raw', '—')} → {metrics.get('ece_calibrated', '—')}")
        with st.expander("Bin-level data"):
            st.dataframe(cal, use_container_width=True)
    else:
        st.info("Not enough data to build the reliability curve.")

    st.subheader("Latest training metrics")
    st.json(metrics)
