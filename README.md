# Deep Learning-Based IPO Listing Gain Prediction

Multi-modal deep learning framework that predicts **Day-1 listing gain** for
Indian IPOs (NSE/BSE) and their **first 30-day price trajectory**, fusing:

- **Structured signals** — issue size, price band, valuation ratios (P/E,
  RoNW, EPS), multi-tranche subscription (QIB / NII / Retail), market regime
  (30-day Nifty return & volatility, live via `yfinance`)
- **Textual signals** — pre-listing headlines scored with real **FinBERT**
  (ProsusAI/finbert); a finance-tuned lexical scorer keeps everything
  runnable offline

A dual-output network (shared trunk, classification + regression heads)
handles both tasks; SHAP-style per-feature attribution explains every
prediction, and an interactive **Streamlit** dashboard serves it all.

## Layout

```
ipo-forecasting/
├── data/
│   ├── Indian_IPO_Market_Data.csv  # 319 real IPOs (source corpus)
│   ├── regime_cache.csv            # cached Nifty regime features
│   ├── ipos.csv                    # assembled modeling table (auto-used)
│   └── ipos_sample.csv             # 25-IPO demo set (fallback)
├── models/                 # scaler.pkl, model.pt, metrics.json (generated)
├── shots/                  # dashboard screenshots (report figures)
├── src/
│   ├── dataset.py          # table construction + imputation + features
│   ├── build_dataset_full.py  # corpus assembly + yfinance enrichment
│   ├── sentiment.py        # FinBERT path + lexical fallback
│   ├── score_sentiment.py  # batch FinBERT scoring of pre-listing headlines
│   ├── model.py            # DualOutputIPOModel (PyTorch)
│   ├── train.py            # time-split train/evaluate/persist pipeline
│   ├── calibrate.py        # FinBERT features + Platt calibration + threshold
│   ├── explain.py          # SHAP DeepExplainer + perturbation fallback
│   └── app.py              # Streamlit dashboard
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt

# 1. (Optional) rebuild the full corpus from the raw CSV + yfinance
cd src && python build_dataset_full.py

# 2. Train calibrated model (writes scaler.pkl, model.pt, platt.pkl, metrics.json)
python calibrate.py

# 3. Explainability sanity check
python explain.py

# 4. Dashboard (auto-detects calibrated artifacts + tuned threshold)
streamlit run app.py
```

## Data

Extend `data/ipos_sample.csv` (or create `data/ipos.csv`) with one row per
IPO. Required columns: `issue_size_cr, price_band_low, price_band_high,
pe_ratio, ronw_pct, eps, sub_qib_x, sub_nii_x, sub_retail_x, sub_total_x,
offer_price, list_price, listing_date`, optional `close_series` (30
semicolon-separated post-listing closes) and `news_text` / `prospectus_text`
for on-the-fly sentiment. Market regime can be precomputed or fetched live
(`build_dataset(use_live_regime=True)`).

Sources: SEBI DRHP filings, Moneycontrol / Chittorgarh IPO lists, Yahoo
Finance benchmarks.

## Data sources

- **Core corpus:** `data/Indian_IPO_Market_Data.csv` — 319 real mainboard
  IPOs (calendar 2021 vintage listing dates spanning 2010-2022) with
  issue size, QIB/HNI/RII/Total subscription, issue price and Day-1
  listing gain. Downloaded from the public repository cited as [1].
- **Enrichment:** Nifty-50 (^NSEI) 30-day return & volatility at each
  listing date (100% coverage) and actual post-listing 30-day close
  multiples for 61 tickers resolvable via yfinance (powers the trajectory
  head). Both are cached; rebuild with `python build_dataset_full.py`.
- Output schema: `data/ipos.csv`.

## Current results (319 real IPOs, time-based split + calibration)

Train: 2010-02-03 → 2021-02-01 (202 IPOs) · Calibration: Feb→May 2021 (51) · Test: 2021-06-24 → 2022-10-17 (64)

| Metric | Value | Note |
|---|---|---|
| ROC-AUC | **0.712** | ranking ability across a regime shift |
| Accuracy (raw @0.5) | 0.578 | miscalibrated against the 73.4% boom-window base rate |
| Accuracy (calibrated @0.44) | **0.734** | threshold + Platt scaling fix the skew |
| F1 (calibrated) | 0.838 | at tuned threshold |
| Brier score | 0.236 → **0.200** | after cross-fitted Platt calibration |
| ECE (10 bins) | 0.230 → **0.177** | confidence now closer to true frequency |
| Gain MAE | ±37.2 pp | naive median baseline ±33.5 pp (regression remains hard) |
| Trajectory MAE | 0.514× price | 12 held-out IPOs with live close data |

Sentiment: `score_sentiment.py` scores a **leakage-free pre-listing headline**
(facts only: issue size, price band, subscription mix, market regime) through
real **FinBERT** (ProsusAI/finbert); scores are cached to
`data/finbert_sentiment.csv` and fused as two features.

> The 2021-22 test window is dominated by the retail-subscription boom
> (73% positive listings vs 54% overall). Raw sigmoid outputs under-predicted
> the positive class; Platt calibration + threshold tuning on a held-out
> slice of the *training window* restores accuracy to the base rate while
> shrinking Brier/ECE. Precise Day-1 point forecasts remain an open problem.

## Notes

- `torch` CPU build is sufficient (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).
- Keep `numpy<2` if you use Anaconda-distributed pandas/pyarrow.
- FinBERT activates automatically when `transformers` + internet are
  available; otherwise the lexical scorer keeps everything runnable offline.
