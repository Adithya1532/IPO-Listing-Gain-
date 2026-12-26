"""
Deep Learning Based IPO Listing Gain Prediction - Streamlit dashboard
=====================================================================
Place this file at  ipo-forecasting/src/app.py  (replacing the old one).
Run from the repo root:   streamlit run src/app.py

Expected repo layout (from the project report):
    models/scaler.pkl, models/model.pt, models/platt.pkl, models/metrics.json
    data/Indian_IPO_Market_Data.csv
    src/model.py  ->  DualOutputIPOModel

Design choice: the input form is generated from the feature list stored with
the model (metrics.json["feature_names"], else scaler.feature_names_in_), and
defaults come from the StandardScaler's training means. This avoids hard-coding
the feature count and prevents the "19 vs 17 features" scaler mismatch error.
"""
from __future__ import annotations

import io
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn

# --------------------------------------------------------------------------- #
# Paths & constants
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "models").exists() else HERE.parent
sys.path.insert(0, str(ROOT))

MODELS = ROOT / "models"
DATA_CSV = ROOT / "data" / "Indian_IPO_Market_Data.csv"

DEFAULT_THRESHOLD = 0.44          # tuned on the 51-IPO calibration slice
TRAJECTORY_LEN = 30
# What the Platt calibrator was fitted on. Check src/calibrate.py:
#   "logit" -> raw model logit (most common),  "prob" -> sigmoid(logit)
PLATT_INPUT = "logit"

REPORT_METRICS = pd.DataFrame(
    {
        "Metric": ["Accuracy", "F1 score", "ROC-AUC", "Brier score", "Expected calibration error"],
        "Raw (threshold 0.5)": [0.5781, None, 0.7121, 0.2358, 0.2302],
        "Calibrated (threshold 0.44)": [0.7344, 0.8381, 0.7121, 0.2002, 0.1773],
    }
)

st.set_page_config(page_title="IPO Listing Gain Predictor", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

      :root {
        --navy:#0B1F3A; --ink:#E2E8F0; --accent:#2563EB; --accent-soft:#3B82F6;
        --pos:#10B981; --neg:#EF4444;
        --muted-soft:#94A3B8; --muted:#64748B;
        --grid:#334155; --card:#1E293B; --bg:#0F172A; --bg-card:#1A2332;
      }
      html, body, .stApp { font-family:'Inter',-apple-system,'Segoe UI',Roboto,sans-serif; }
      .stApp { background:
        radial-gradient(1200px 420px at 85% -10%, rgba(37,99,235,.22), transparent),
        radial-gradient(900px 320px at 0% 0%, rgba(11,31,58,.42), transparent),
        var(--bg); }
      .block-container { padding:1.6rem 2.2rem 3rem; max-width:1280px; }

      /* ---- hero header ---- */
      .app-hero { background:linear-gradient(135deg,#0B1F3A 0%,#12305B 60%,#1D4ED8 135%);
        border-radius:16px; padding:1.7rem 2.2rem 1.4rem; color:#fff; margin-bottom:.35rem;
        box-shadow:0 14px 30px -18px rgba(11,31,58,.6); }
      .app-hero h1 { margin:.3rem 0 .25rem; font-size:2.05rem; font-weight:800; letter-spacing:-.02em; }
      .app-hero p { margin:0; color:#93C5FD; font-size:1.02rem; }
      .app-hero-badge { display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.14em;
        background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.22);
        padding:.28rem .75rem; border-radius:999px; color:#BFDBFE; }
      .app-hero-strip { margin-top:.95rem; padding-top:.8rem; border-top:1px solid rgba(255,255,255,.16);
        color:#9FB4D8; font-size:.86rem; letter-spacing:.02em; }

      /* ---- form (dark card) ---- */
      [data-testid="stForm"] { background:#1A2332 !important; border:1px solid #334155 !important;
        border-radius:12px; padding:1.1rem 1.2rem; box-shadow:0 8px 22px -16px rgba(0,0,0,.55); }
      [data-testid="stForm"] [data-baseweb="input"],
      [data-testid="stForm"] [data-baseweb="select"] {
        background:#0F172A !important;
        color:#E2E8F0 !important;
        border:1px solid #334155 !important;
        border-radius:8px !important;
        font-family:'Inter',-apple-system,'Segoe UI',Roboto,sans-serif !important;
        font-size:13px !important;
      }
      [data-testid="stForm"] [data-baseweb="input"]::placeholder {
        color:#475569 !important;
      }
      [data-testid="stForm"] [data-baseweb="input"][type="number"]::-webkit-outer-spin-button,
      [data-testid="stForm"] [data-baseweb="input"][type="number"]::-webkit-inner-spin-button {
        -webkit-appearance: none !important;
        margin: 0 !important;
      }
      [data-testid="stForm"] [data-baseweb="input"][type="number"] {
        -moz-appearance: textfield !important;
      }
      /* stepper buttons */
      [data-testid="stForm"] button[aria-label^="Decrease"],
      [data-testid="stForm"] button[aria-label^="Increase"] {
        background:#1E293B !important;
        color:#E2E8F0 !important;
        border:none !important;
        border-radius:6px !important;
      }
      [data-testid="stForm"] button[aria-label^="Decrease"]:hover,
      [data-testid="stForm"] button[aria-label^="Increase"]:hover {
        background:#334155 !important;
      }
      /* checkboxes */
      [data-testid="stForm"] [data-baseweb="checkbox"] span {
        background:#334155 !important;
      }
      [data-testid="stForm"] [data-baseweb="checkbox"] span::before {
        background:#FFFFFF !important;
      }

      /* ---- metric cards (dark) ---- */
      [data-testid="stMetric"] { background:#1A2332 !important; border:1px solid #334155 !important;
        border-top:3px solid #2563EB; border-radius:12px; padding:.95rem 1.05rem .8rem;
        box-shadow:0 6px 18px -12px rgba(0,0,0,.45); }
      [data-testid="stMetricLabel"] p { color:#94A3B8 !important; font-weight:600;
        font-size:.8rem; text-transform:uppercase; letter-spacing:.06em; }
      [data-testid="stMetricValue"] { color:#E2E8F0 !important; font-weight:800; }

      /* ---- chart cards (dark) ---- */
      [data-testid="stPlotlyChart"] { background:#1E293B !important; border:1px solid #334155 !important;
        border-radius:12px; padding:.55rem .4rem .15rem;
        box-shadow:0 8px 22px -16px rgba(0,0,0,.5); }
      [data-testid="stDataFrame"] { border:1px solid #334155; border-radius:12px; overflow:hidden; }

      /* ---- tabs (dark) ---- */
      .stTabs [data-baseweb="tab-list"] { gap:6px; border-bottom:2px solid #334155; }
      .stTabs [data-baseweb="tab"] { font-weight:600; color:#94A3B8;
        border-radius:8px 8px 0 0; padding:.45rem 1.15rem; }
      .stTabs [data-baseweb="tab"]:hover { color:#E2E8F0; background:rgba(37,99,235,.10); }
      .stTabs [aria-selected="true"] { background:#0B1F3A !important; color:#fff !important; }

      /* ---- sidebar (dark) ---- */
      section[data-testid="stSidebar"] { background:linear-gradient(180deg,#0B1F3A,#122A4E); }
      section[data-testid="stSidebar"] * { color:#E2E8F0 !important; }
      section[data-testid="stSidebar"] header, section[data-testid="stSidebar"] h2 { color:#fff !important; }
      section[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.14); }

      /* ---- buttons (dark) ---- */
      button[kind="primary"] { background:linear-gradient(135deg,#1D4ED8,#2563EB) !important;
        border:none !important; color:#fff !important; font-weight:700; border-radius:10px !important;
        box-shadow:0 10px 22px -12px rgba(37,99,235,.65); }
      button[kind="primary"]:hover { filter:brightness(1.08); }
      .stDownloadButton > button { border-radius:10px !important; font-weight:600; }

      /* ---- decision banners (dark) ---- */
      .decision-apply { background:linear-gradient(135deg,#052e22,#065f46); color:#6ee7b7;
        padding:1.05rem 1.2rem; border-radius:12px; font-size:1.55rem; font-weight:800;
        letter-spacing:.05em; text-align:center; border:1px solid rgba(110,231,183,.25);
        box-shadow:0 12px 26px -16px rgba(5,150,105,.6); }
      .decision-skip  { background:linear-gradient(135deg,#3f0d1c,#881337); color:#fda4af;
        padding:1.05rem 1.2rem; border-radius:12px; font-size:1.55rem; font-weight:800;
        letter-spacing:.05em; text-align:center; border:1px solid rgba(253,164,175,.25);
        box-shadow:0 12px 26px -16px rgba(225,29,72,.55); }

      h2 { color:#E2E8F0; font-weight:700; letter-spacing:-.01em; }
      hr { border:none; height:1px; background:#334155; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Artifact loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model artifacts...")
def load_artifacts() -> dict:
    from src.model import DualOutputIPOModel  # noqa: WPS433 (import inside for sys.path)

    with open(MODELS / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(MODELS / "platt.pkl", "rb") as f:
        platt_raw = pickle.load(f)
    # calibrate.py saves a dict: {"platt": LogisticRegression, "threshold": float, "features": [...]}
    if isinstance(platt_raw, dict):
        platt = platt_raw["platt"]
        platt_threshold = float(platt_raw.get("threshold") or DEFAULT_THRESHOLD)
    else:
        platt = platt_raw
        platt_threshold = DEFAULT_THRESHOLD

    metrics_path = MODELS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    n_features = int(scaler.n_features_in_)
    names = (
        metrics.get("feature_names")
        or list(getattr(scaler, "feature_names_in_", []))
        or [f"feature_{i}" for i in range(n_features)]
    )
    if len(names) != n_features:
        raise ValueError(
            f"Feature list has {len(names)} names but the scaler expects {n_features}. "
            "Re-run training so scaler.pkl, model.pt and metrics.json come from the same run."
        )

    ckpt = torch.load(MODELS / "model.pt", map_location="cpu", weights_only=False)
    if isinstance(ckpt, nn.Module):
        model = ckpt
    else:
        state = ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt
        model = DualOutputIPOModel(n_features=n_features)
        model.load_state_dict(state)
    model.eval()

    threshold = platt_threshold
    if not (0.05 <= threshold <= 0.95):
        threshold = DEFAULT_THRESHOLD
    for key in ("tuned_threshold", "threshold", "decision_threshold", "best_threshold"):
        if isinstance(metrics.get(key), (int, float)) and 0.05 <= metrics[key] <= 0.95:
            threshold = float(metrics[key])
            break

    return {
        "scaler": scaler,
        "platt": platt,
        "model": model,
        "metrics": metrics,
        "names": list(names),
        "n": n_features,
        "threshold": threshold,
    }


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame | None:
    if DATA_CSV.exists():
        return pd.read_csv(DATA_CSV)
    return None


# --------------------------------------------------------------------------- #
# Sentiment (FinBERT with lexical fallback)
# --------------------------------------------------------------------------- #
POS_WORDS = {"surge", "strong", "growth", "profit", "record", "beat", "upgrade", "bullish",
             "robust", "gain", "rally", "positive", "outperform", "success", "demand"}
NEG_WORDS = {"loss", "fall", "weak", "decline", "fraud", "probe", "downgrade", "bearish",
             "debt", "plunge", "negative", "concern", "risk", "slump", "penalty"}


@st.cache_resource(show_spinner="Loading FinBERT (first use only)...")
def load_finbert():
    try:
        from transformers import pipeline

        return pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
    except Exception:  # offline / not installed
        return None


def score_headlines(headlines: list[str]) -> tuple[float, float, str]:
    """Return (polarity in [-1,1], confidence in [0,1], source label)."""
    if not headlines:
        return 0.0, 0.0, "none"
    pipe = load_finbert()
    if pipe is not None:
        try:
            pols, confs = [], []
            for result in pipe(headlines):
                probs = {r["label"].lower(): r["score"] for r in result}
                pols.append(probs.get("positive", 0) - probs.get("negative", 0))
                confs.append(max(probs.values()))
            return float(np.mean(pols)), float(np.mean(confs)), "FinBERT"
        except Exception:
            pass
    pols, confs = [], []
    for h in headlines:
        words = {w.strip(".,!?").lower() for w in h.split()}
        p, n = len(words & POS_WORDS), len(words & NEG_WORDS)
        pols.append((p - n) / max(1, p + n))
        confs.append(min(1.0, (p + n) / 3))
    return float(np.mean(pols)), float(np.mean(confs)), "lexical fallback"


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def _scale(raw: np.ndarray) -> np.ndarray:
    art = load_artifacts()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return art["scaler"].transform(raw)


def _calibrate(logit: np.ndarray) -> np.ndarray:
    art = load_artifacts()
    x = logit if PLATT_INPUT == "logit" else 1 / (1 + np.exp(-logit))
    return art["platt"].predict_proba(x.reshape(-1, 1))[:, 1]


def predict(raw: np.ndarray) -> dict:
    """raw: (m, n_features) un-scaled feature matrix."""
    art = load_artifacts()
    xs = _scale(raw)
    with torch.no_grad():
        out = art["model"](torch.tensor(xs, dtype=torch.float32))
    logit = out["logit"].numpy().reshape(-1)
    return {
        "scaled": xs,
        "raw_prob": 1 / (1 + np.exp(-logit)),
        "cal_prob": _calibrate(logit),
        "gain": out["gain"].numpy().reshape(-1),
        "path": out["path"].numpy().reshape(len(logit), -1),
    }


class _LogitWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["logit"].unsqueeze(-1)


def explain(xs_row: np.ndarray) -> tuple[np.ndarray, str]:
    """Per-feature contribution to the raw logit for one scaled row (1, n)."""
    art = load_artifacts()
    model, n = art["model"], art["n"]
    try:
        import shap

        background = torch.tensor(
            np.random.default_rng(0).normal(size=(100, n)), dtype=torch.float32
        )
        explainer = shap.GradientExplainer(_LogitWrapper(model), background)
        sv = explainer.shap_values(torch.tensor(xs_row, dtype=torch.float32))
        sv = np.array(sv[0] if isinstance(sv, list) else sv).reshape(-1)
        if sv.size == n:
            return sv, "Gradient SHAP"
    except Exception:
        pass
    # Perturbation fallback: replace each feature by its training mean (0 in scaled space)
    with torch.no_grad():
        base = model(torch.tensor(xs_row, dtype=torch.float32))["logit"].item()
        contrib = np.zeros(n)
        for j in range(n):
            x2 = xs_row.copy()
            x2[0, j] = 0.0
            contrib[j] = base - model(torch.tensor(x2, dtype=torch.float32))["logit"].item()
    return contrib, "Perturbation (feature set to training mean)"


# --------------------------------------------------------------------------- #
# Helpers for the dynamic form
# --------------------------------------------------------------------------- #
def is_flag(name: str) -> bool:
    return any(k in name.lower() for k in ("imput", "missing", "flag"))


def is_sentiment(name: str) -> bool:
    return "sent" in name.lower()


def pretty(name: str) -> str:
    return name.replace("_", " ").strip().title()


def find_col(df: pd.DataFrame, *keys: str) -> str | None:
    for c in df.columns:
        if all(k in c.lower() for k in keys):
            return c
    return None


# --------------------------------------------------------------------------- #
# Design system: professional palette + unified Plotly theme
# --------------------------------------------------------------------------- #
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"
NAVY = "#0B1F3A"     # primary ink navy
MUTED_SOFT = "#475569"   # slate 600 -> AA/AAA on white
ACCENT = "#2563EB"   # royal blue
POS = "#059669"      # emerald 600
NEG = "#E11D48"      # rose 600
GRID = "#E2E8F0"     # slate 200
INK = "#0F172A"      # slate 900


def apply_theme(fig, title=None, x_title=None, y_title=None, height=None):
    """Unified fintech theme: fonts, soft gridlines, card-friendly backgrounds."""
    layout = dict(
        font=dict(family=FONT, size=12, color=MUTED_SOFT),
        paper_bgcolor="#F6F8FB",
        plot_bgcolor="#F6F8FB",
        margin=dict(t=54 if title else 18, b=48, l=8, r=8),
        showlegend=False,
        height=height or 380,
    )
    if title:
        layout["title"] = dict(text=title, font=dict(size=15, color=INK),
                               x=0.01, xanchor="left")
    fig.update_layout(**layout)
    axis = dict(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID,
                tickfont=dict(size=11, color=MUTED_SOFT))
    fig.update_xaxes(**axis, title_text=x_title, title_font=dict(size=12, color=MUTED_SOFT))
    fig.update_yaxes(**axis, title_text=y_title, title_font=dict(size=12, color=MUTED_SOFT))
    return fig


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="app-hero">
      <div class="app-hero-badge">DEEP LEARNING &middot; INDIAN MAINBOARD IPOS</div>
      <h1>IPO Listing Gain Predictor</h1>
      <p>Calibrated probability of a positive listing &middot; expected day-1 gain &middot; 30-day price trajectory</p>
      <div class="app-hero-strip">319 IPOs (2010&ndash;2022) &middot; 19 features &middot; 202 / 51 / 64 time-based split &middot; Platt-calibrated &middot; FinBERT sentiment</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info("Educational / research tool - not investment advice.", icon="⚠️")

try:
    art = load_artifacts()
except Exception as exc:  # show a readable error instead of a traceback wall
    st.error(f"Could not load model artifacts: {exc}")
    st.stop()

names, n_feat = art["names"], art["n"]
scaler = art["scaler"]
means, scales = np.asarray(scaler.mean_), np.asarray(scaler.scale_)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Decision threshold", 0.05, 0.95, float(art["threshold"]), 0.01,
                          help="Tuned value from the calibration slice is the default.")
    st.metric("Model inputs", n_feat)
    st.caption("Artifacts loaded from `models/`.")

tab_overview, tab_predict, tab_batch, tab_model = st.tabs(["Overview", "Predict", "Batch", "Model"])

# ------------------------------- Overview ---------------------------------- #
with tab_overview:
    df = load_dataset()
    if df is None:
        st.info(f"Dataset not found at `{DATA_CSV}`.")
    else:
        gain_col = find_col(df, "gain")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("IPOs", len(df))
        if gain_col is not None:
            g = pd.to_numeric(df[gain_col], errors="coerce").dropna()
            c2.metric("Positive listings", f"{(g > 0).mean():.1%}")
            c3.metric("Mean day-1 gain", f"{g.mean():.2f}%")
            c4.metric("Median day-1 gain", f"{g.median():.2f}%")

            left, right = st.columns(2)
            with left:
                fig = px.histogram(g.clip(-60, 200), nbins=40)
                fig.update_traces(marker_color=NAVY, marker_line_width=0)
                apply_theme(fig, "Day-1 listing gain distribution (%)", "Listing gain %", "IPOs")
                st.plotly_chart(fig, use_container_width=True)
            with right:
                sub_col = find_col(df, "total") or find_col(df, "subscription")
                if sub_col is not None:
                    sc = df[[sub_col, gain_col]].apply(pd.to_numeric, errors="coerce").dropna()
                    sc = sc[sc[sub_col] > 0]
                    fig = px.scatter(sc, x=sub_col, y=gain_col, log_x=True)
                    fig.update_traces(marker=dict(color=ACCENT, size=7, opacity=0.6))
                    apply_theme(fig, "Total subscription (x) vs listing gain (%)",
                                "Total subscription (x)", "Listing gain %")
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No listing-gain column detected in the CSV.")
        with st.expander("Browse dataset"):
            st.dataframe(df, use_container_width=True)

# -------------------------------- Predict ---------------------------------- #
with tab_predict:
    st.subheader("Single IPO prediction")
    headlines_text = st.text_area(
        "News headlines (optional, one per line, up to 3)",
        placeholder="Company X IPO draws strong demand from institutions\nBrokerages upgrade issue to 'subscribe'",
        height=90,
    )

    with st.form("predict_form"):
        st.markdown("**Features** (defaults = training-set means)")
        cols = st.columns(3)
        values: dict[str, float] = {}
        for i, name in enumerate(names):
            col = cols[i % 3]
            if is_flag(name):
                values[name] = float(col.checkbox(f"{pretty(name)} (tick if true)", value=False))
            elif is_sentiment(name):
                values[name] = float(means[i])  # replaced by headline scoring below
                col.caption(f"{pretty(name)}: auto from headlines")
            else:
                values[name] = col.number_input(pretty(name), value=float(means[i]), format="%.4f")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        # Sentiment features from headlines (if given)
        sent_source = "not provided (neutral = training mean)"
        headlines = [h.strip() for h in headlines_text.splitlines() if h.strip()][:3]
        if headlines:
            pol, conf, sent_source = score_headlines(headlines)
            for i, name in enumerate(names):
                if is_sentiment(name):
                    values[name] = conf if "conf" in name.lower() else pol

        raw = np.array([[values[n] for n in names]], dtype=float)
        res = predict(raw)
        prob, gain = float(res["cal_prob"][0]), float(res["gain"][0])
        decision_apply = prob >= threshold

        st.divider()
        r1, r2, r3 = st.columns([1.2, 1, 1])
        with r1:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "valueformat": ".1f",
                        "font": {"size": 36, "family": FONT, "color": INK}},
                title={"text": "<b>Calibrated P(listing gain > 0)</b><br>"
                                 "<span style='font-size:0.82em;color:#334155'>Platt-scaled probability</span>",
                       "font": {"size": 13, "family": FONT, "color": INK}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": GRID,
                             "tickfont": {"size": 10, "color": MUTED_SOFT}},
                    "bar": {"color": POS if decision_apply else NEG, "thickness": 0.28},
                    "bgcolor": "#F6F8FB",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, threshold * 100], "color": "rgba(225,29,72,0.06)"},
                        {"range": [threshold * 100, 100], "color": "rgba(5,150,105,0.06)"},
                    ],
                    "threshold": {"line": {"color": INK, "width": 3}, "value": threshold * 100},
                },
            ))
            gauge.update_layout(height=280, margin=dict(t=64, b=16, l=26, r=26),
                                paper_bgcolor="#F6F8FB", font=dict(family=FONT))
            st.plotly_chart(gauge, use_container_width=True)
        with r2:
            cls = "decision-apply" if decision_apply else "decision-skip"
            st.markdown(f'<div class="{cls}">{"APPLY" if decision_apply else "SKIP"}</div>',
                        unsafe_allow_html=True)
            st.caption(f"Threshold {threshold:.2f} · raw model score {res['raw_prob'][0]:.3f}")
        with r3:
            st.metric("Expected listing gain", f"{gain:.1f}%")
            st.caption("Regression MAE on test set ≈ 37 pp - treat as indicative only.")

        t_col, s_col = st.columns(2)
        with t_col:
            path = res["path"][0]
            fig = go.Figure(go.Scatter(
                x=list(range(1, len(path) + 1)), y=path, mode="lines+markers",
                line=dict(color=NAVY, width=3, shape="spline"),
                marker=dict(size=6, color=NAVY),
                fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
                hovertemplate="Day %{x}: %{y:.2f}x<extra></extra>",
            ))
            fig.add_hline(y=1.0, line_dash="dash", line_color=MUTED_SOFT,                           annotation_text="issue-price parity",
                          annotation_font=dict(size=11, color=MUTED_SOFT))
            apply_theme(fig, "30-day close trajectory (multiple)",
                        "Day after listing", "Close multiple (x)", height=380)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Trajectory head was validated on only 12 test IPOs (MAE ≈ 0.51x) - indicative.")
        with s_col:
            contrib, method = explain(res["scaled"])
            top = pd.DataFrame({"feature": [pretty(n) for n in names], "impact": contrib})
            top = top.reindex(top["impact"].abs().sort_values(ascending=False).index).head(10)
            top = top.iloc[::-1]
            fig = go.Figure(go.Bar(
                x=top["impact"], y=top["feature"], orientation="h",
                marker_color=[POS if v > 0 else NEG for v in top["impact"]],
                marker_line_width=0,
            ))
            apply_theme(fig, f"Top drivers - {method}", "Impact on log-odds of gain", height=380)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Green pushes toward a listing gain, red toward a loss.")

        # Warnings
        z = np.abs((raw[0] - means) / np.where(scales == 0, 1, scales))
        ood = [pretty(names[i]) for i in np.where(z > 4)[0]]
        if ood:
            st.warning("Inputs far outside the training range (|z| > 4): " + ", ".join(ood)
                       + ". The prediction may be unreliable.")
        st.caption(f"Sentiment source: {sent_source}")

# --------------------------------- Batch ----------------------------------- #
with tab_batch:
    st.subheader("Batch scoring")
    st.write("Upload a CSV containing the model's feature columns (any extra columns, e.g. IPO name, are kept).")
    template = pd.DataFrame([means], columns=names)
    st.download_button("Download CSV template", template.to_csv(index=False).encode(),
                       "ipo_batch_template.csv", "text/csv")

    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        try:
            batch = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            st.stop()
        missing = [n for n in names if n not in batch.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
        else:
            feats = batch[names].apply(pd.to_numeric, errors="coerce")
            n_bad = int(feats.isna().any(axis=1).sum())
            if n_bad:
                st.warning(f"{n_bad} row(s) had blank/invalid values; filled with training means.")
                feats = feats.fillna(pd.Series(means, index=names))
            res = predict(feats.to_numpy(dtype=float))
            out = batch.copy()
            out["calibrated_probability"] = res["cal_prob"].round(4)
            out["decision"] = np.where(res["cal_prob"] >= threshold, "APPLY", "SKIP")
            out["expected_gain_pct"] = res["gain"].round(2)
            out = out.sort_values("calibrated_probability", ascending=False)

            a, b, c = st.columns(3)
            a.metric("IPOs scored", len(out))
            b.metric("APPLY", int((out["decision"] == "APPLY").sum()))
            c.metric("SKIP", int((out["decision"] == "SKIP").sum()))
            st.dataframe(out, use_container_width=True)
            label_col = next((c for c in batch.columns if "name" in c.lower()), None)
            fig = px.bar(out.head(30), x=label_col or out.head(30).index, y="calibrated_probability",
                         color="decision", color_discrete_map={"APPLY": POS, "SKIP": NEG})
            fig.update_traces(marker_line_width=0)
            apply_theme(fig, "Calibrated probability (top 30)", height=420)
            fig.add_hline(y=threshold, line_dash="dash", line_color=INK,
                          annotation_text=f"threshold {threshold:.2f}",
                          annotation_font=dict(size=11, color=MUTED_SOFT))
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download results", out.to_csv(index=False).encode(),
                               "ipo_predictions.csv", "text/csv")

# --------------------------------- Model ----------------------------------- #
with tab_model:
    st.subheader("Architecture")
    st.code(
        f"Input ({n_feat} features) -> StandardScaler (train-only fit)\n"
        "Trunk: Linear(64) -> BatchNorm -> ReLU -> Dropout(0.2) -> Linear(32) -> BatchNorm -> ReLU -> Dropout(0.2)\n"
        "Heads: classifier (P(gain>0)) | regressor (gain %) | trajectory (30-day path)\n"
        f"Post-processing: Platt scaling -> threshold {art['threshold']:.2f}",
        language="text",
    )

    st.subheader("Test performance (64 out-of-time IPOs, Jun 2021 - Oct 2022)")
    st.dataframe(REPORT_METRICS, use_container_width=True, hide_index=True)
    st.info(
        "Read this honestly: calibrated accuracy (73.4%) equals the majority-class base rate (73.4%). "
        "The model's value is in its calibrated probabilities (Brier 0.200, ECE 0.177) and ROC-AUC 0.712, "
        "not in beating the base rate on accuracy. The 64-IPO test window is small."
    )

    st.subheader("Time-based split")
    st.write("202 train / 51 calibration / 64 test IPOs, ordered by issue date - no look-ahead.")

    st.subheader("Input features")
    st.dataframe(
        pd.DataFrame({"feature": names, "training mean": means.round(4), "training std": scales.round(4)}),
        use_container_width=True, hide_index=True,
    )

    if art["metrics"]:
        with st.expander("Raw metrics.json"):
            st.json(art["metrics"])
