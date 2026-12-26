"""Calibrated training pipeline for the IPO listing-gain model.

Adds on top of train.py:
  1. FinBERT sentiment feature (from data/finbert_sentiment.csv)
  2. Cross-fitted Platt calibration (logistic on validation logits) so the
     reported probability is a real frequency, not a raw sigmoid
  3. Decision-threshold tuning on the calibration fold (maximize F1)
  4. Brier score / ECE reporting before vs after calibration

Run:  cd ipo-forecasting/src && python calibrate.py
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from dataset import TRAJECTORY_COL, build_dataset, feature_columns, summary
from model import predict, train_model

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "models"
SENT_PATH = Path(__file__).parent.parent / "data" / "finbert_sentiment.csv"


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Standard ECE: sum over bins of |accuracy - confidence| weighted."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob > lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def time_based_split(df: pd.DataFrame, test_frac: float = 0.2):
    df = df.sort_values("listing_date").reset_index(drop=True)
    cutoff = int(len(df) * (1 - test_frac))
    return df.iloc[:cutoff], df.iloc[cutoff:]


def run(epochs: int = 400) -> dict:
    df = build_dataset()
    df = df[df["offer_price"] > 0].dropna(subset=["listing_gain_pct"])

    # attach FinBERT scores (row-aligned with ipos.csv before the drop)
    sent = pd.read_csv(SENT_PATH)
    keep_mask = df.index  # build_dataset preserves ipos.csv row order
    df["finbert_sentiment"] = sent.loc[keep_mask, "finbert_score"].to_numpy()
    df["finbert_confidence"] = sent.loc[keep_mask, "finbert_confidence"].to_numpy()
    df["finbert_sentiment"] = df["finbert_sentiment"].fillna(0.0)
    df["finbert_confidence"] = df["finbert_confidence"].fillna(0.0)

    logger.info("dataset: %s", summary(df))
    feats = feature_columns(df) + ["finbert_sentiment", "finbert_confidence"]

    train_df, test_df = time_based_split(df)
    X_tr = train_df[feats].to_numpy(dtype=np.float32)
    X_te = test_df[feats].to_numpy(dtype=np.float32)
    yc_tr = train_df["listing_positive"].to_numpy(dtype=np.float32)
    yc_te = test_df["listing_positive"].to_numpy(dtype=np.float32)
    yr_tr = train_df["listing_gain_pct"].to_numpy(dtype=np.float32)
    yr_te = test_df["listing_gain_pct"].to_numpy(dtype=np.float32)
    p_tr = np.vstack(train_df[TRAJECTORY_COL].to_numpy())
    p_te = np.vstack(test_df[TRAJECTORY_COL].to_numpy())

    # ---- carve a calibration slice out of the TRAIN window (no test peeking)
    cal_cut = int(len(X_tr) * 0.8)
    X_fit, X_cal = X_tr[:cal_cut], X_tr[cal_cut:]
    yc_fit, yc_cal = yc_tr[:cal_cut], yc_tr[cal_cut:]
    yr_fit, yr_cal = yr_tr[:cal_cut], yr_tr[cal_cut:]
    p_fit, p_cal = p_tr[:cal_cut], p_tr[cal_cut:]

    scaler = StandardScaler().fit(X_fit)
    X_fit_s = scaler.transform(X_fit).astype(np.float32)
    X_cal_s = scaler.transform(X_cal).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    model, history = train_model(
        X_fit_s, yc_fit, yr_fit,
        X_val=X_cal_s, y_cls_val=yc_cal, y_reg_val=yr_cal,
        paths_train=p_fit, paths_val=p_cal,
        epochs=epochs,
    )

    # ---- cross-fitted Platt calibration: logistic on calibration logits
    model.eval()
    with torch.no_grad():
        cal_out = model(torch.tensor(X_cal_s))["logit"].numpy()
        te_out = model(torch.tensor(X_te_s))["logit"].numpy()
        cal_prob_raw = torch.sigmoid(torch.tensor(cal_out)).numpy()
        te_prob_raw = torch.sigmoid(torch.tensor(te_out)).numpy()

    platt = LogisticRegression(C=1e6).fit(cal_out.reshape(-1, 1), yc_cal)
    cal_prob_cal = platt.predict_proba(cal_out.reshape(-1, 1))[:, 1]
    te_prob_cal = platt.predict_proba(te_out.reshape(-1, 1))[:, 1]

    # ---- threshold tuned on the calibration fold (maximize F1)
    thresholds = np.linspace(0.2, 0.8, 61)
    f1s = [f1_score(yc_cal, (cal_prob_cal >= t).astype(int)) for t in thresholds]
    best_t = float(thresholds[int(np.argmax(f1s))])

    # ---- metrics before vs after calibration
    brier_raw = brier_score_loss(yc_te, te_prob_raw)
    brier_cal = brier_score_loss(yc_te, te_prob_cal)
    ece_raw = expected_calibration_error(yc_te, te_prob_raw)
    ece_cal = expected_calibration_error(yc_te, te_prob_cal)

    preds = predict(model, X_te_s)
    metrics = {
        "split": "time_based + calibration slice",
        "n_train": int(len(X_fit)), "n_calib": int(len(X_cal)), "n_test": int(len(X_te)),
        "train_window": [str(train_df["listing_date"].min().date()),
                         str(train_df["listing_date"].max().date())],
        "test_window": [str(test_df["listing_date"].min().date()),
                        str(test_df["listing_date"].max().date())],
        "roc_auc": round(float(roc_auc_score(yc_te, te_prob_cal)), 4),
        "accuracy_raw@0.5": round(float(((te_prob_raw >= 0.5) == yc_te).mean()), 4),
        "accuracy_cal@tuned": round(float(((te_prob_cal >= best_t) == yc_te).mean()), 4),
        "tuned_threshold": round(best_t, 3),
        "f1_cal@tuned": round(float(f1_score(yc_te, (te_prob_cal >= best_t).astype(int))), 4),
        "brier_raw": round(float(brier_raw), 4),
        "brier_calibrated": round(float(brier_cal), 4),
        "ece_raw": round(ece_raw, 4),
        "ece_calibrated": round(ece_cal, 4),
        "mae_gain_pct": round(float(np.mean(np.abs(yr_te - preds["gain_pct"]))), 3),
        "naive_mae_median": round(float(np.mean(np.abs(
            yr_te - np.full_like(yr_te, np.median(yr_tr))))), 3),
        "traj_rows_test": int(np.isfinite(p_te).all(axis=1).sum()),
        "base_rate_positive": round(float(yc_te.mean()), 4),
        "feature_names": feats,
        "finbert_mean_score": round(float(df["finbert_sentiment"].mean()), 4),
    }
    if metrics["traj_rows_test"] >= 2:
        mask = np.isfinite(p_te).all(axis=1)
        metrics["traj_mae_x"] = round(float(np.mean(
            np.abs(preds["path"][mask] - p_te[mask]))), 4)

    MODELS_DIR.mkdir(exist_ok=True)
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    torch.save(model.state_dict(), MODELS_DIR / "model.pt")
    with open(MODELS_DIR / "platt.pkl", "wb") as f:
        pickle.dump({"platt": platt, "threshold": best_t, "features": feats}, f)
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("metrics: %s", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(levelname)s %(message)s")
    run(epochs=int(sys.argv[1]) if len(sys.argv) > 1 else 400)
