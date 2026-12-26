"""Dual-output deep learning model for IPO listing-gain prediction.

Architecture (report slide 10):
  - Input: structured features fused with sentiment embeddings
  - Shared trunk: MLP with batch-norm and dropout
  - Head A (classification): P(listing gain > 0)
  - Head B (regression): Day-1 listing gain %
  - Head C (trajectory, optional): 30-day close multiples from listing day

Training minimizes BCE + MSE (heads A+B); the trajectory head is trained
only on rows that carry a 30-day close series.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class DualOutputIPOModel(nn.Module):
    """Shared-trunk network with listing classification + gain regression heads."""

    def __init__(
        self,
        n_features: int,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        trajectory_len: int = 30,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev, 1)              # Task A: P(gain > 0)
        self.regressor = nn.Linear(prev, 1)               # Task A: gain %
        self.trajectory = nn.Linear(prev, trajectory_len)  # Task B: 30-day path

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.trunk(x)
        return {
            "logit": self.classifier(z).squeeze(-1),
            "gain": self.regressor(z).squeeze(-1),
            "path": self.trajectory(z),
        }


def train_model(
    X_train: np.ndarray,
    y_cls: np.ndarray,
    y_reg: np.ndarray,
    X_val: np.ndarray | None = None,
    y_cls_val: np.ndarray | None = None,
    y_reg_val: np.ndarray | None = None,
    paths_train: np.ndarray | None = None,
    paths_val: np.ndarray | None = None,
    epochs: int = 300,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: int = 42,
    traj_weight: float = 0.3,
) -> tuple[DualOutputIPOModel, dict]:
    """Train the dual-output model (+ trajectory head when paths are given).

    paths_* are (n, 30) arrays of close multiples; rows with any NaN are
    excluded from the trajectory loss so partially-resolved tickers still
    contribute to heads A1/A2.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    X = torch.tensor(X_train, dtype=torch.float32)
    yc = torch.tensor(y_cls, dtype=torch.float32)
    yr = torch.tensor(y_reg, dtype=torch.float32)

    has_traj = paths_train is not None and np.isfinite(paths_train).any()
    if has_traj:
        valid_traj = np.isfinite(paths_train).all(axis=1)
        P = torch.tensor(paths_train[valid_traj], dtype=torch.float32)
        idx_traj = torch.tensor(np.where(valid_traj)[0], dtype=torch.long)
    if has_traj and paths_val is not None:
        valid_traj_val = np.isfinite(paths_val).all(axis=1)
        P_val = torch.tensor(paths_val[valid_traj_val], dtype=torch.float32)
        idx_traj_val = torch.tensor(np.where(valid_traj_val)[0], dtype=torch.long)

    model = DualOutputIPOModel(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    n = len(X)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 2:  # batchnorm needs >1 sample
                continue
            out = model(X[idx])
            loss = bce(out["logit"], yc[idx]) + 0.5 * mse(out["gain"], yr[idx])
            if has_traj:
                sel = idx_traj[(idx_traj.unsqueeze(1) == idx.unsqueeze(0)).any(1)]
                if len(sel) >= 2:
                    pout = model(X[sel])
                    loss = loss + traj_weight * mse(pout["path"], P[
                        (idx_traj.unsqueeze(1) == sel.unsqueeze(0)).any(1)
                    ])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history["train_loss"].append(total / n)

        if X_val is not None and len(X_val) >= 2:
            model.eval()
            with torch.no_grad():
                out = model(torch.tensor(X_val, dtype=torch.float32))
                vloss = (
                    bce(out["logit"], torch.tensor(y_cls_val, dtype=torch.float32))
                    + 0.5 * mse(out["gain"], torch.tensor(y_reg_val, dtype=torch.float32))
                )
                if has_traj and paths_val is not None and len(P_val) >= 2:
                    pout = model(torch.tensor(X_val[idx_traj_val.numpy()], dtype=torch.float32))
                    vloss = vloss + traj_weight * mse(pout["path"], P_val)
                vloss = vloss.item()
            history["val_loss"].append(vloss)
            if epoch % 50 == 0 or epoch == epochs - 1:
                logger.info("epoch %3d  train %.4f  val %.4f", epoch, history["train_loss"][-1], vloss)

    return model, history


def predict(model: DualOutputIPOModel, X: np.ndarray) -> dict[str, np.ndarray]:
    """Batch prediction: probability, gain %, and 30-day path."""
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32))
    return {
        "probability": torch.sigmoid(out["logit"]).numpy(),
        "gain_pct": out["gain"].numpy(),
        "path": out["path"].numpy(),
    }
