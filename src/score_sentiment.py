"""Score pre-listing headline templates with FinBERT.

Leakage policy: templates are built ONLY from facts available before listing
(issue size, price band, subscription multiples, market regime). The listing
outcome itself never appears in the text.

Output: data/finbert_sentiment.csv keyed by row order of data/ipos.csv.

Run:  cd ipo-forecasting/src && python score_sentiment.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
OUT_PATH = DATA_DIR / "finbert_sentiment.csv"


def headline(row) -> str:
    """Compose a neutral pre-listing fact headline for one IPO."""
    regime = "strong market" if row.market_return_30d > 2 else (
        "weak market" if row.market_return_30d < -2 else "stable market")
    demand = "heavy investor demand" if row.sub_total_x >= 20 else (
        "moderate investor demand" if row.sub_total_x >= 5 else "muted investor demand")
    instit = ("strong qualified institutional backing"
              if row.sub_qib_x >= row.sub_retail_x * 2 else
              "retail-led subscription")
    return (
        f"IPO of {row.ipo_name}: Rs {row.issue_size_cr:.0f} crore issue at Rs "
        f"{row.price_band_low:.0f}-{row.price_band_high:.0f}; {demand} with "
        f"{instit}; listed in a {regime}."
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = pd.read_csv(DATA_DIR / "ipos.csv")
    texts = df.apply(headline, axis=1).tolist()
    logger.info("scoring %d headlines with FinBERT...", len(texts))

    from transformers import pipeline
    pipe = pipeline("sentiment-analysis", model="ProsusAI/finbert", truncation=True,
                    batch_size=16)
    results = pipe(texts)

    label_map = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}
    scores = []
    confs = []
    for label_res, text in zip(results, texts):
        # batched pipe returns dict per item (or list for per-text lists)
        r = label_res[0] if isinstance(label_res, list) else label_res
        scores.append(label_map[r["label"].lower()] * float(r["score"]))
        confs.append(float(r["score"]))

    out = pd.DataFrame({"finbert_score": scores, "finbert_confidence": confs})
    out.to_csv(OUT_PATH, index=False)
    logger.info("wrote %s (%d rows); mean score %.3f", OUT_PATH, len(out), out["finbert_score"].mean())


if __name__ == "__main__":
    main()
