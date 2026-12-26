"""Model explainability: SHAP values with a permutation-importance fallback.

Primary: shap.DeepExplainer on the PyTorch trunk+heads (DeepLift/Shapley
values on the classifier logit). Fallback (no shap / non-tensor path):
permutation importance on the classification probability, which still gives
investors a defensible "which inputs moved this prediction" answer.

Run standalone:  python explain.py
"""
from __future__ import annotations

import logging

import numpy as np

from dataset import FEATURES
from model import predict

logger = logging.getLogger(__name__)


def shap_values(model, X_scaled: np.ndarray, background_max: int = 64) -> np.ndarray | None:
    """Return (n_samples, n_features) SHAP values for the classifier logit."""
    try:
        import shap
        import torch

        model.eval()
        background = torch.tensor(
            X_scaled[np.random.choice(len(X_scaled), min(background_max, len(X_scaled)), replace=False)],
            dtype=torch.float32,
        )
        explain_x = torch.tensor(X_scaled, dtype=torch.float32, requires_grad=True)

        class LogitOnly(torch.nn.Module):
            """Wrap the model to expose only the classification logit."""

            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x):
                return self.net(x)["logit"]

        explainer = shap.DeepExplainer(LogitOnly(model), background)
        sv = explainer.shap_values(explain_x, check_additivity=False)
        arr = np.asarray(sv)
        return arr.reshape(arr.shape[0], arr.shape[-1])
    except Exception as exc:
        logger.warning("SHAP unavailable (%s); falling back to permutation importance", exc)
        return None


def permutation_importance_proba(model, X_scaled: np.ndarray, y: np.ndarray,
                                 n_repeats: int = 10, seed: int = 42) -> np.ndarray:
    """Permutation importance of each feature on AUC-like ranking quality."""
    rng = np.random.default_rng(seed)
    base = predict(model, X_scaled)["probability"]
    base_score = float(np.corrcoef(base, y)[0, 1])  # robust for tiny sets
    imps = np.zeros(X_scaled.shape[1])
    for j in range(X_scaled.shape[1]):
        drops = []
        for _ in range(n_repeats):
            Xp = X_scaled.copy()
            rng.shuffle(Xp[:, j])
            perm = predict(model, Xp)["probability"]
            drops.append(base_score - float(np.corrcoef(perm, y)[0, 1]))
        imps[j] = float(np.mean(drops))
    return imps


def explain_instance(model, scaler, X_scaled_row: np.ndarray,
                     X_background: np.ndarray,
                     feature_names: list[str] | None = None) -> dict:
    """Per-feature attribution for one IPO: SHAP if possible, else perturbation.

    feature_names should match the trained model's input order (pass
    metrics['feature_names']); defaults to the base dataset schema.
    """
    names = feature_names or FEATURES
    assert len(names) == X_background.shape[1], "feature name count mismatch"
    sv = shap_values(model, X_background)
    if sv is not None:
        row = sv[-1] if len(sv) == len(X_background) else sv[0]
        contribs = {f: round(float(v), 4) for f, v in zip(names, row)}
        method = "shap_deep"
    else:
        row_scaled = X_scaled_row.reshape(1, -1)
        # Single-instance fallback: perturb one feature at a time around the row.
        rng = np.random.default_rng(42)
        base_p = predict(model, row_scaled)["probability"][0]
        contribs = {}
        for j, feat in enumerate(names):
            deltas = []
            for _ in range(20):
                Xp = np.repeat(row_scaled, 2, axis=0)
                Xp[:, j] = rng.normal(X_background[:, j].mean(), X_background[:, j].std() + 1e-6, size=2)
                p = predict(model, Xp)["probability"].mean()
                deltas.append(p - base_p)
            contribs[feat] = round(float(np.mean(deltas)), 4)
        method = "input_perturbation"
    return {"method": method, "contributions": contribs}


if __name__ == "__main__":
    import json

    import joblib
    import torch

    from dataset import build_dataset, feature_columns
    from model import DualOutputIPOModel

    import pathlib
    here = pathlib.Path(__file__).parent
    models = here.parent / "models"

    df = build_dataset()
    names = json.loads((models / "metrics.json").read_text())["feature_names"]
    X = df[names].to_numpy(dtype=np.float32)
    scaler = joblib.load(models / "scaler.pkl")
    Xs = scaler.transform(X).astype(np.float32)

    net = DualOutputIPOModel(X.shape[1])
    net.load_state_dict(torch.load(models / "model.pt", map_location="cpu"))

    result = explain_instance(net, scaler, Xs[0], Xs, feature_names=names)
    print(json.dumps(result, indent=2))
