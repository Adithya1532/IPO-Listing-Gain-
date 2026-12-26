"""Text sentiment for the IPO forecasting pipeline.

Primary path: FinBERT (ProsusAI/finbert) via Hugging Face transformers when
installed and the model is available. Fallback: a compact finance-tuned
lexical scorer (positive/negative word lists with negation handling) so the
whole pipeline runs offline with zero downloads. Both return a score in
[-1, 1] (negative -> positive).
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ FinBERT ----

_finbert_pipeline = None


def _get_finbert():
    """Lazily load FinBERT; return None when transformers/model unavailable."""
    global _finbert_pipeline
    if _finbert_pipeline is not None:
        return _finbert_pipeline
    try:
        from transformers import pipeline

        _finbert_pipeline = pipeline(
            "sentiment-analysis", model="ProsusAI/finbert", truncation=True
        )
        logger.info("FinBERT loaded")
        return _finbert_pipeline
    except Exception as exc:
        logger.warning("FinBERT unavailable (%s); using lexical scorer", exc)
        _finbert_pipeline = False  # cache the failure
        return None


def _finbert_score(texts: list[str]) -> list[float]:
    pipe = _get_finbert()
    if pipe is None:
        return []
    out = []
    for i in range(0, len(texts), 16):  # small batches
        batch = [t if t.strip() else "neutral" for t in texts[i : i + 16]]
        for res in pipe(batch):
            # positive/negative/neutral probabilities -> score in [-1, 1]
            label, score = res["label"].lower(), res["score"]
            if label == "positive":
                out.append(float(score))
            elif label == "negative":
                out.append(float(-score))
            else:
                out.append(0.0)
    return out


# --------------------------------------------------------------- lexical ----

_POSITIVE = {
    "growth", "profit", "surge", "gain", "strong", "robust", "record",
    "outperform", "bullish", "expand", "expansion", "demand", "leadership",
    "dominant", "margin", "upgrade", "momentum", "opportunity", "anchor",
    "bluechip", "promising", "undervalued", "recovery", "boost", "win",
    "leading", "profitable", "scalable", "moat", "tailwind", "beat",
}
_NEGATIVE = {
    "loss", "decline", "drop", "weak", "risk", "litigation", "default",
    "bearish", "downgrade", "contraction", "overvalued", "warning", "fraud",
    "probe", "penalty", "debt", "downturn", "headwind", "competition",
    "regulatory", "compliance", "volatility", "correction", "stake-sale",
    "pledged", "delay", "cancel", "resign", "exit", "losses", "weakening",
}
_NEGATORS = {"not", "no", "never", "without", "unlikely", "despite"}

_TOKEN_RE = re.compile(r"[a-z-]+")


def lexical_score(text: str) -> float:
    """Finance-tuned lexical sentiment in [-1, 1] with negation handling."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    if not tokens:
        return 0.0
    score = 0.0
    for i, tok in enumerate(tokens):
        negated = i > 0 and tokens[i - 1] in _NEGATORS
        if tok in _POSITIVE:
            # "no risk ... growth intact": negation flips sentiment
            score += -1.0 if negated else 1.0
        elif tok in _NEGATIVE:
            score += 1.0 if negated else -1.0
    return float(np.clip(score / np.sqrt(len(tokens)), -1.0, 1.0))


# ---------------------------------------------------------------- public ----

def score_texts(texts: list[str]) -> list[float]:
    """Score texts with FinBERT when available, else the lexical scorer."""
    if not texts:
        return []
    finbert = _finbert_score(texts)
    if len(finbert) == len(texts):
        return finbert
    return [lexical_score(t) for t in texts]


def score_dataset(df: pd.DataFrame,
                  news_col: str = "news_text",
                  prospectus_col: str = "prospectus_text") -> pd.DataFrame:
    """Attach news_sentiment / prospectus_sentiment columns to the dataset.

    Falls back to precomputed sentiment columns (already in the CSV) or to
    neutral 0.0 when no text columns exist.
    """
    df = df.copy()
    for target, source in (("news_sentiment", news_col),
                           ("prospectus_sentiment", prospectus_col)):
        if source in df.columns and df[source].notna().any():
            texts = df[source].fillna("").astype(str).tolist()
            df[target] = score_texts(texts)
        elif target in df.columns:
            df[target] = pd.to_numeric(df[target], errors="coerce").fillna(0.0)
        else:
            df[target] = 0.0
    return df


if __name__ == "__main__":
    demo = [
        "Strong demand and record subscription drive bullish listing hopes",
        "Regulatory probe and weak margins raise debt concerns",
        "No risk of litigation; growth outlook intact",
    ]
    print([round(s, 3) for s in lexical_score(t) for t in [demo[0]]] if False else
          [round(lexical_score(t), 3) for t in demo])
