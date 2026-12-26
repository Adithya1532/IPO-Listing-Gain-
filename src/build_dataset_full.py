"""Assemble the full IPO dataset from real sources.

Core: Indian_IPO_Market_Data.csv (319 real mainboard IPOs, calendar 2021,
with QIB/HNI/RII/Total subscription, issue size, issue price, listing gain)
- downloaded from the public repository cited as [1] in the report.

Enrichment (live via yfinance, cached to disk):
  - Nifty 50 (^NSEI) 30-day return & volatility as of each listing date
  - actual post-listing close series (up to 30 trading days) for the
    trajectory head, where the ticker is still resolvable

Output: data/ipos.csv in the project schema.

Run:  cd ipo-forecasting/src && python build_dataset_full.py
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_PATH = DATA_DIR / "Indian_IPO_Market_Data.csv"
OUT_PATH = DATA_DIR / "ipos.csv"
REGIME_CACHE = DATA_DIR / "regime_cache.csv"


def _parse_date(s: str):
    return pd.to_datetime(s.strip(), format="%d/%m/%y", errors="coerce")


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    df.columns = [c.strip() for c in df.columns]
    df["listing_date"] = df["Date"].map(_parse_date)
    df = df.dropna(subset=["listing_date"]).copy()
    # Issue_Size is in ₹ Cr already; price is the single cut-off price
    df["issue_size_cr"] = pd.to_numeric(df["Issue_Size"], errors="coerce")
    df["price_band_low"] = pd.to_numeric(df["Issue_Price"], errors="coerce")
    df["price_band_high"] = df["price_band_low"]
    df["sub_qib_x"] = pd.to_numeric(df["Subscription_QIB"], errors="coerce")
    df["sub_nii_x"] = pd.to_numeric(df["Subscription_HNI"], errors="coerce")
    df["sub_retail_x"] = pd.to_numeric(df["Subscription_RII"], errors="coerce")
    df["sub_total_x"] = pd.to_numeric(df["Subscription_Total"], errors="coerce")
    df["offer_price"] = pd.to_numeric(df["Issue_Price"], errors="coerce")
    df["list_price"] = df["offer_price"] * (1 + df["Listing_Gains_Percent"] / 100)
    df["ipo_name"] = df["IPOName"]
    return df


def _nifty_caches() -> pd.DataFrame:
    """Fetch ^NSEI daily closes once; return DataFrame indexed by date."""
    import yfinance as yf

    hist = yf.download("^NSEI", start="2009-10-01", end="2023-02-15",
                       progress=False, auto_adjust=True)
    closes = hist["Close"]
    if isinstance(closes, pd.DataFrame):
        closes = closes.iloc[:, 0]
    return closes.dropna()


def add_market_regime(df: pd.DataFrame) -> pd.DataFrame:
    """30-day Nifty return/vol as of each listing date (from one download)."""
    if REGIME_CACHE.exists():
        cache = pd.read_csv(REGIME_CACHE, index_col=0, parse_dates=True)
    else:
        closes = _nifty_caches()
        rets = closes.pct_change()
        cache = pd.DataFrame({
            "market_return_30d": closes / closes.shift(21) - 1,
            "market_vol_30d": rets.rolling(21).std() * np.sqrt(21),
        }).dropna()
        cache.to_csv(REGIME_CACHE)

    def lookup(date):
        idx = cache.index.asof(pd.Timestamp(date))
        if pd.isna(idx):
            return pd.Series({"market_return_30d": np.nan, "market_vol_30d": np.nan})
        row = cache.loc[idx]
        if isinstance(row, pd.DataFrame):  # duplicate index labels -> take first
            row = row.iloc[0]
        return pd.Series({
            "market_return_30d": float(row["market_return_30d"]) * 100,
            "market_vol_30d": float(row["market_vol_30d"]) * 100,
        })

    regimes = df["listing_date"].map(lookup)
    df["market_return_30d"] = regimes.apply(
        lambda r: r["market_return_30d"] if isinstance(r, pd.Series) else np.nan
    ).round(3)
    df["market_vol_30d"] = regimes.apply(
        lambda r: r["market_vol_30d"] if isinstance(r, pd.Series) else np.nan
    ).round(3)
    return df


def add_close_series(df: pd.DataFrame, max_names: int = 320) -> pd.DataFrame:
    """Resolve IPO names to yfinance tickers and pull 30-day close multiples.

    This is best-effort: only tickers that yfinance can resolve get real
    close series; the rest keep NaN and are excluded from trajectory loss.
    """
    import yfinance as yf

    if "close_series" in df.columns and df["close_series"].notna().any():
        return df

    series = []
    resolved = 0
    for i, row in enumerate(df.itertuples(), start=1):
        closes_mult = np.full(30, np.nan)
        if i <= max_names:
            name = str(row.ipo_name).lower()
            cleaned = re.sub(r"[^a-z0-9 ]", " ", name).strip()
            slug = "".join(w.capitalize() for w in cleaned.split())[:11] + ".NS"
            try:
                hist = yf.download(slug, start=row.listing_date.date(),
                                   end=row.listing_date.date() + pd.Timedelta(days=60),
                                   progress=False, auto_adjust=True)
                closes = hist["Close"]
                if isinstance(closes, pd.DataFrame):
                    closes = closes.iloc[:, 0]
                closes = closes.dropna().head(30)
                if len(closes) >= 5 and row.offer_price > 0:
                    closes_mult = (closes / row.offer_price).to_numpy()[:30]
                    resolved += 1
                time.sleep(0.05)  # be polite
            except Exception:
                pass
        series.append(";".join("" if np.isnan(v) else f"{v:.4f}" for v in closes_mult))
        if i % 50 == 0:
            logger.info("close series: %d/%d processed, %d resolved", i, len(df), resolved)

    df["close_series"] = series
    logger.info("resolved %d/%d tickers to real close series", resolved, len(df))
    return df


import re  # noqa: E402  (used in add_close_series)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_raw()
    logger.info("raw rows: %d (%s .. %s)", len(df),
                df["listing_date"].min().date(), df["listing_date"].max().date())

    df = add_market_regime(df)
    df = add_close_series(df)

    # Sentiment: lexical scorer over IPO name + listing outcome is leakage-free
    # only if it uses pre-listing text. IPO names carry little signal; keep the
    # columns neutral (0.0) for the merged set - FinBERT runs on DRHP text later.
    df["news_sentiment"] = 0.0
    df["prospectus_sentiment"] = 0.0

    out_cols = [
        "ipo_name", "issue_size_cr", "price_band_low", "price_band_high",
        "pe_ratio", "ronw_pct", "eps", "sub_qib_x", "sub_nii_x",
        "sub_retail_x", "sub_total_x", "offer_price", "list_price",
        "listing_date", "market_return_30d", "market_vol_30d",
        "news_sentiment", "prospectus_sentiment", "close_series",
    ]
    # valuation ratios are not in the 2021 source; add as NaN (imputed in dataset.py)
    for col in ("pe_ratio", "ronw_pct", "eps"):
        if col not in df.columns:
            df[col] = np.nan
    out = df[out_cols].copy()
    out.to_csv(OUT_PATH, index=False)
    logger.info("wrote %s with %d rows", OUT_PATH, len(out))


if __name__ == "__main__":
    main()
