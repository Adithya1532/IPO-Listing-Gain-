"""End-to-end training script for the IPO listing-gain model.

Builds the dataset, applies a TIME-BASED split (train on older IPOs, test on
newer ones - no lookahead), trains the dual-output model including the
30-day trajectory head where close series exist, and persists:
  models/scaler.pkl, models/model.pt, models/metrics.json

Run:  cd ipo-forecasting/src && python train.py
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
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from dataset import TRAJECTORY_COL, build_dataset, feature_columns, summary
from model import predict, train_model

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "models"


def time_based_split(df: pd.DataFrame, test_frac: float = 0.2):
    """Chronological split: oldest (1-test_frac) -> train, newest -> test."""
    df = df.sort_values("listing_date").reset_index(drop=True)
    cutoff = int(len(df) * (1 - test_frac))
    return df.iloc[:cutoff], df.iloc[cutoff:]


def run(epochs: int = 300) -> dict:
    """Train and evaluate; persist artifacts; return the metrics dict."""
    df = build_dataset()
    # Drop rows with unusable targets (e.g. zero offer price in the raw source)
    before = len(df)
    df = df[df["offer_price"] > 0].dropna(subset=["listing_gain_pct"])
    logger.info("dropped %d unusable rows", before - len(df))
    logger.info("dataset: %s", summary(df))

    feats = feature_columns(df)
    train_df, test_df = time_based_split(df)
    logger.info("time split: train %s..%s (%d) | test %s..%s (%d)",
                train_df["listing_date"].min().date(),
                train_df["listing_date"].max().date(), len(train_df),
                test_df["listing_date"].min().date(),
                test_df["listing_date"].max().date(), len(test_df))

    X_tr = train_df[feats].to_numpy(dtype=np.float32)
    X_te = test_df[feats].to_numpy(dtype=np.float32)
    yc_tr = train_df["listing_positive"].to_numpy(dtype=np.float32)
    yc_te = test_df["listing_positive"].to_numpy(dtype=np.float32)
    yr_tr = train_df["listing_gain_pct"].to_numpy(dtype=np.float32)
    yr_te = test_df["listing_gain_pct"].to_numpy(dtype=np.float32)
    p_tr = np.vstack(train_df[TRAJECTORY_COL].to_numpy())
    p_te = np.vstack(test_df[TRAJECTORY_COL].to_numpy())

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    model, history = train_model(
        X_tr_s, yc_tr, yr_tr,
        X_val=X_te_s, y_cls_val=yc_te, y_reg_val=yr_te,
        paths_train=p_tr, paths_val=p_te,
        epochs=epochs,
    )

    preds = predict(model, X_te_s)
    cls_hat = (preds["probability"] >= 0.5).astype(int)

    metrics = {
        "split": "time_based",
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "train_window": [str(train_df["listing_date"].min().date()),
                         str(train_df["listing_date"].max().date())],
        "test_window": [str(test_df["listing_date"].min().date()),
                        str(test_df["listing_date"].max().date())],
        "accuracy": round(float(accuracy_score(yc_te, cls_hat)), 4),
        "roc_auc": round(float(roc_auc_score(yc_te, preds["probability"])), 4)
        if len(np.unique(yc_te)) > 1 else None,
        "base_rate_positive": round(float(yc_te.mean()), 4),
        "mae_gain_pct": round(float(mean_absolute_error(yr_te, preds["gain_pct"])), 3),
        "rmse_gain_pct": round(
            float(np.sqrt(np.mean((yr_te - preds["gain_pct"]) ** 2))), 3
        ),
        "r2_gain_pct": round(float(r2_score(yr_te, preds["gain_pct"])), 4),
        "naive_mae_median": round(float(mean_absolute_error(
            yr_te, np.full_like(yr_te, np.median(yr_tr)))), 3),
        "final_train_loss": round(history["train_loss"][-1], 4),
        "epochs": epochs,
        "feature_names": feats,
        "traj_rows_train": int(np.isfinite(p_tr).all(axis=1).sum()),
        "traj_rows_test": int(np.isfinite(p_te).all(axis=1).sum()),
    }
    if metrics["traj_rows_test"] >= 2:
        mask = np.isfinite(p_te).all(axis=1)
        path_pred = preds["path"][mask]
        path_true = p_te[mask]
        metrics["traj_mae_x"] = round(float(np.mean(np.abs(path_pred - path_true))), 4)

    MODELS_DIR.mkdir(exist_ok=True)
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    torch.save(model.state_dict(), MODELS_DIR / "model.pt")
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("metrics: %s", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(levelname)s %(message)s")
    run(epochs=int(sys.argv[1]) if len(sys.argv) > 1 else 300)
