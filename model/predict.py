"""
Article Summarization Inference Module (Route Final Project 3.10 + OmniEgypt Integration).
Loads the exported summarizer artifact (`model/summarizer_config.pkl`) and provides:
- `TextRankSummarizer`: Fast, offline, tuned Graph-based TextRank + TF-IDF cosine similarity
  with positional boost (works on BOTH English & Arabic articles with zero paid API keys).
- Optional Hugging Face Transformers (`sshleifer/distilbart-cnn-12-6`) abstractive mode
  when `transformers` + `torch` are available in the environment.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import math
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from model.preprocess import preprocess_article, clean_article_text

MODEL_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = MODEL_DIR / "summarizer_config.pkl"
METRICS_PATH = MODEL_DIR / "metrics_summary.json"

_CACHED_CONFIG = None
_HF_PIPELINE = None


class TextRankSummarizer:
    """Tuned Extractive TextRank Summarizer using TF-IDF cosine similarity + PageRank."""

    def __init__(
        self,
        damping: float = 0.85,
        ngram_max: int = 2,
        position_weight: float = 0.15,
        max_iter: int = 40,
        tol: float = 1e-5,
    ):
        self.damping = damping
        self.ngram_max = ngram_max
        self.position_weight = position_weight
        self.max_iter = max_iter
        self.tol = tol

    def score_sentences(self, normalized_sentences: List[str]) -> np.ndarray:
        n = len(normalized_sentences)
        if n == 0:
            return np.array([])
        if n == 1:
            return np.array([1.0])

        # Build TF-IDF matrix across sentences
        non_empty = [s if s.strip() else "placeholder" for s in normalized_sentences]
        vec = TfidfVectorizer(ngram_range=(1, self.ngram_max), sublinear_tf=True)
        try:
            tfidf = vec.fit_transform(non_empty)
            sim = cosine_similarity(tfidf)
        except ValueError:
            sim = np.ones((n, n), dtype=float)

        np.fill_diagonal(sim, 0.0)
        row_sums = sim.sum(axis=1, keepdims=True)
        # Transition matrix with uniform fallback for isolated sentences
        transition = np.where(row_sums > 0, sim / np.where(row_sums > 0, row_sums, 1.0), 1.0 / n)

        scores = np.full(n, 1.0 / n, dtype=float)
        for _ in range(self.max_iter):
            new_scores = (1.0 - self.damping) / n + self.damping * transition.T.dot(scores)
            if np.linalg.norm(new_scores - scores, ord=1) < self.tol:
                scores = new_scores
                break
            scores = new_scores

        # Mild lead-position boost (journalistic / historical articles state key facts early)
        if self.position_weight > 0:
            pos_bonus = np.array([1.0 / math.log2(i + 2.0) for i in range(n)])
            pos_bonus = pos_bonus / pos_bonus.sum()
            scores = (1.0 - self.position_weight) * (scores / scores.sum()) + self.position_weight * pos_bonus

        return scores

    def summarize(self, text: str, num_sentences: Optional[int] = None, ratio: float = 0.35) -> Dict[str, Any]:
        orig_sents, norm_sents = preprocess_article(text)
        n = len(orig_sents)
        if n == 0:
            return {"summary": "", "selected_sentences": [], "sentence_scores": [], "original_word_count": 0, "summary_word_count": 0, "compression_ratio": 0.0}

        k = num_sentences if num_sentences is not None else max(1, min(n, int(round(n * ratio))))
        k = max(1, min(k, n))

        scores = self.score_sentences(norm_sents)
        top_idx = sorted(np.argsort(scores)[-k:].tolist())  # preserve original narrative order
        selected = [orig_sents[i] for i in top_idx]
        summary = " ".join(selected)

        orig_words = len(clean_article_text(text).split())
        sum_words = len(summary.split())
        compression = round(1.0 - (sum_words / max(1, orig_words)), 4)

        return {
            "summary": summary,
            "selected_sentences": [
                {"index": int(i), "score": round(float(scores[i]), 4), "sentence": orig_sents[i]}
                for i in top_idx
            ],
            "total_sentences": n,
            "selected_count": len(selected),
            "original_word_count": orig_words,
            "summary_word_count": sum_words,
            "compression_ratio": compression,
        }


def load_config() -> Dict[str, Any]:
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None:
        if ARTIFACT_PATH.exists():
            _CACHED_CONFIG = joblib.load(ARTIFACT_PATH)
        else:
            _CACHED_CONFIG = {"damping": 0.85, "ngram_max": 2, "position_weight": 0.15}
    return _CACHED_CONFIG


def load_metrics_summary() -> Dict[str, Any]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def _try_abstractive_hf(text: str, max_length: int = 130, min_length: int = 35) -> Optional[str]:
    global _HF_PIPELINE
    try:
        if _HF_PIPELINE is None:
            from transformers import pipeline
            _HF_PIPELINE = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
        out = _HF_PIPELINE(text[:3500], max_length=max_length, min_length=min_length, do_sample=False)
        return out[0]["summary_text"]
    except Exception:
        return None


def inference(
    data: str,
    num_sentences: Optional[int] = None,
    ratio: float = 0.35,
    mode: str = "extractive",
) -> Dict[str, Any]:
    """
    Standard inference(data) entry point required by Route Academy project specification.
    """
    cfg = load_config()
    summarizer = TextRankSummarizer(
        damping=cfg.get("damping", 0.85),
        ngram_max=cfg.get("ngram_max", 2),
        position_weight=cfg.get("position_weight", 0.15),
    )

    if mode == "abstractive":
        hf_summary = _try_abstractive_hf(clean_article_text(data))
        if hf_summary:
            orig_words = len(clean_article_text(data).split())
            sum_words = len(hf_summary.split())
            return {
                "mode_used": "abstractive (DistilBART)",
                "summary": hf_summary,
                "original_word_count": orig_words,
                "summary_word_count": sum_words,
                "compression_ratio": round(1.0 - (sum_words / max(1, orig_words)), 4),
                "selected_sentences": [],
            }

    res = summarizer.summarize(data, num_sentences=num_sentences, ratio=ratio)
    res["mode_used"] = "extractive (Tuned TextRank + TF-IDF)"
    return res
