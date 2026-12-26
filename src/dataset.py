"""Dataset construction for the IPO Listing-Gain project.

Builds a modeling table of Indian IPOs (NSE/BSE) with:
  - structured features: issue size, price band, valuation ratios (P/E, RoNW,
    EPS), multi-tranche subscription (QIB/NII/Retail), market regime
  - text-derived sentiment score (see sentiment.py)
  - targets: Day-1 listing gain % (regression) and positive-listing label
    (classification), plus first-30-day close series for trajectory modeling

Primary source: data/ipos.csv (extend data/ipos_sample.csv with real rows
scraped from SEBI DRHPs / Moneycontrol / Chittorgarh). Market regime
features are fetched live from Yahoo Finance via yfinance when available
and otherwise default to a neutral regime.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
SAMPLE_PATH = DATA_DIR / "ipos_sample.csv"
DATASET_PATH = DATA_DIR / "ipos.csv"

STRUCTURED_FEATURES = [
    "issue_size_cr",
    "price_band_low",
    "price_band_high",
    "pe_ratio",
    "ronw_pct",
    "eps",
    "sub_qib_x",
    "sub_nii_x",
    "sub_retail_x",
    "sub_total_x",
    "market_return_30d",
    "market_vol_30d",
]
# Columns that may be absent/imputed in real corpora; FEATURES is computed
# dynamically in feature_columns() after the dataframe is built.
IMPUTED_FLAG_FEATURES = ["pe_ratio_imputed", "ronw_pct_imputed", "eps_imputed"]
FINBERT_FEATURES = ["finbert_sentiment", "finbert_confidence"]
SENTIMENT_FEATURES = ["news_sentiment", "prospectus_sentiment"]
FEATURES = STRUCTURED_FEATURES + SENTIMENT_FEATURES  # base schema (seed set)
TARGET_CLASS = "listing_positive"
TARGET_REG = "listing_gain_pct"
TRAJECTORY_COL = "close_30d"  # 30-day close multiples array, for Task B


def feature_columns(df) -> list[str]:
    """Actual feature list for a dataframe: base + imputation flags + FinBERT."""
    return [c for c in STRUCTURED_FEATURES + SENTIMENT_FEATURES
            + IMPUTED_FLAG_FEATURES + FINBERT_FEATURES if c in df.columns]


def load_market_regime(ref_date: str, benchmark: str = "^NSEI") -> dict:
    """Return 30-day benchmark return and volatility as of ref_date.

    Uses yfinance when reachable; a neutral regime (0.0 return, 1.0 vol
    percentage) otherwise so the pipeline never hard-fails offline.
    """
    neutral = {"market_return_30d": 0.0, "market_vol_30d": 1.0}
    try:
        import yfinance as yf

        end = pd.Timestamp(ref_date)
        start = end - pd.Timedelta(days=30)
        hist = yf.download(
            benchmark, start=start, end=end, progress=False, auto_adjust=True
        )
        if hist is None or hist.empty:
            return neutral
        closes = hist["Close"]
        if isinstance(closes, pd.DataFrame):  # yfinance >= 0.2 returns DF
            closes = closes.iloc[:, 0]
        rets = closes.pct_change().dropna()
        return {
            "market_return_30d": round(float((closes.iloc[-1] / closes.iloc[0] - 1) * 100), 3),
            "market_vol_30d": round(float(rets.std() * 100), 3),
        }
    except Exception as exc:  # offline / rate-limited
        logger.warning("yfinance regime fetch failed (%s); using neutral", exc)
        return neutral


def build_dataset(
    csv_path: Path | None = None,
    use_live_regime: bool = False,
    with_sentiment: bool = True,
) -> pd.DataFrame:
    """Load the IPO table, attach market regime and sentiment, return features+targets.

    The CSV must contain the STRUCTURED columns plus listing price fields:
    issue_size_cr, price_band_low, price_band_high, pe_ratio, ronw_pct, eps,
    sub_qib_x, sub_nii_x, sub_retail_x, sub_total_x, list_price, offer_price,
    listing_date, and optionally close_series (semicolon list of 30 closes).
    """
    path = csv_path or (DATASET_PATH if DATASET_PATH.exists() else SAMPLE_PATH)
    df = pd.read_csv(path)
    df["listing_date"] = pd.to_datetime(df["listing_date"])

    if use_live_regime:
        regimes = (
            df["listing_date"]
            .dt.strftime("%Y-%m-%d")
            .map(lambda d: load_market_regime(d))
        )
        df["market_return_30d"] = [r["market_return_30d"] for r in regimes]
        df["market_vol_30d"] = [r["market_vol_30d"] for r in regimes]
    elif "market_return_30d" not in df.columns:
        df["market_return_30d"] = 0.0
        df["market_vol_30d"] = 1.0

    if with_sentiment:
        from sentiment import score_dataset

        df = score_dataset(df)
    else:
        for col in SENTIMENT_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

    # Targets
    df["list_price"] = df["list_price"].astype(float)
    df["offer_price"] = df["offer_price"].astype(float)
    df[TARGET_REG] = (df["list_price"] / df["offer_price"] - 1) * 100
    df[TARGET_CLASS] = (df[TARGET_REG] > 0).astype(int)

    # Optional 30-day trajectory multiples (day0 = offer price)
    if "close_series" in df.columns:
        df[TRAJECTORY_COL] = df["close_series"].apply(_parse_close_series)
    else:
        df[TRAJECTORY_COL] = [np.full(30, np.nan)] * len(df)

    # Imputation for real-world gaps (merged corpora lack some ratios):
    # median for ratios, 0.0 for sentiment, then flag what was imputed.
    # Fully-empty columns (median = NaN) fall back to 0.0 so the flag column
    # alone carries the "missing" signal.
    for col in ("pe_ratio", "ronw_pct", "eps"):
        if col in df.columns:
            missing = df[col].isna()
            if missing.any():
                median = df[col].median()
                df[col] = df[col].fillna(0.0 if pd.isna(median) else median)
                df[f"{col}_imputed"] = missing.astype(float)
    for col in SENTIMENT_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in ("market_return_30d", "market_vol_30d"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Precomputed FinBERT scores (produced by score_sentiment.py), joined by
    # row order of the assembled corpus. Absent -> neutral 0.0.
    finbert_path = DATA_DIR / "finbert_sentiment.csv"
    if finbert_path.exists() and "finbert_score" not in df.columns:
        sent = pd.read_csv(finbert_path)
        if len(sent) == len(df):
            df["finbert_score"] = pd.to_numeric(
                sent["finbert_score"], errors="coerce").fillna(0.0).to_numpy()
            df["finbert_confidence"] = pd.to_numeric(
                sent["finbert_confidence"], errors="coerce").fillna(0.0).to_numpy()
    if "finbert_score" in df.columns and "finbert_sentiment" not in df.columns:
        df["finbert_sentiment"] = df["finbert_score"]
        df["finbert_confidence"] = df.get("finbert_confidence", 0.0)

    return df


def _parse_close_series(raw) -> np.ndarray:
    """Parse '100.5;102.3;...' into a 30-length array of multiples vs offer."""
    try:
        closes = [float(x) for x in str(raw).split(";") if x != ""]
    except (ValueError, TypeError):
        return np.full(30, np.nan)
    closes = (closes + [np.nan] * 30)[:30]
    arr = np.array(closes, dtype=float)
    return arr


def summary(df: pd.DataFrame) -> dict:
    """Quick stats used by training logs and the Streamlit dashboard."""
    return {
        "n_ipos": int(len(df)),
        "positive_listings_pct": round(float(df[TARGET_CLASS].mean()) * 100, 1),
        "mean_gain_pct": round(float(df[TARGET_REG].mean()), 2),
        "median_gain_pct": round(float(df[TARGET_REG].median()), 2),
        "date_range": (
            str(df["listing_date"].min().date()),
            str(df["listing_date"].max().date()),
        ),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    frame = build_dataset()
    print(frame[FEATURES + [TARGET_REG, TARGET_CLASS]].head())
    print(summary(frame))
