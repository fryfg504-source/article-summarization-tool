"""
Text preprocessing & sentence segmentation for Article Summarization Tool.
Supports both English and Arabic articles (clean whitespace, normalize punctuation,
split sentences, and remove noisy tokens without requiring external downloads).
"""

import re
from typing import List, Tuple

EN_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "have", "had", "not", "but", "or",
    "they", "their", "them", "been", "being", "which", "who", "whom", "into",
    "over", "after", "before", "under", "between", "about", "more", "most",
    "some", "such", "also", "than", "then", "there", "where", "when", "while",
    "can", "could", "would", "should", "may", "might", "must", "one", "two",
}

AR_STOPWORDS = {
    "في", "من", "إلى", "على", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "التي",
    "الذي", "الذين", "كان", "كانت", "يكون", "أن", "إن", "أو", "و", "ثم", "بل",
    "لا", "لم", "لن", "ما", "هو", "هي", "هم", "كما", "حيث", "بين", "بعد", "قبل",
    "عند", "كل", "قد", "لقد", "أي", "أيضاً", "لكن", "حتى", "منذ", "خلال",
}

ALL_STOPWORDS = EN_STOPWORDS | AR_STOPWORDS


def clean_article_text(text: str) -> str:
    """Normalize whitespace, HTML entities, and stray linebreaks."""
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = re.sub(r"\[[0-9]+\]", "", cleaned)  # strip Wikipedia-style citations
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_sentences(text: str) -> List[str]:
    """Split English or Arabic prose cleanly into sentences."""
    cleaned = clean_article_text(text)
    if not cleaned:
        return []
    # Split on English/Arabic sentence terminators followed by space
    raw = re.split(r"(?<=[.!?؟])\s+", cleaned)
    sentences = [s.strip() for s in raw if len(s.strip().split()) >= 4]
    if not sentences and cleaned:
        return [cleaned]
    return sentences


def tokenize_sentence(sentence: str) -> List[str]:
    """Extract lowercase English/Arabic word tokens excluding stopwords."""
    tokens = re.findall(r"[A-Za-z0-9\u0600-\u06FF]+", sentence.lower())
    return [t for t in tokens if len(t) > 1 and t not in ALL_STOPWORDS]


def preprocess_article(text: str) -> Tuple[List[str], List[str]]:
    """
    Returns:
        original_sentences: readable original sentences for output summary
        normalized_sentences: cleaned token-joined sentences for TF-IDF / TextRank scoring
    """
    sentences = split_sentences(text)
    normalized = [" ".join(tokenize_sentence(s)) for s in sentences]
    return sentences, normalized
