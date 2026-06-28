"""
features/statistical_features.py
================================
Statistical and readability feature extractors.

Readability scores use :mod:`textstat` when available; otherwise a small
built-in approximation is used so the pipeline never hard-fails.  Sentence
segmentation uses spaCy when present and falls back to a regex splitter.
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

# --- optional heavy dependencies (graceful fallback) -----------------------
try:  # readability metrics
    import textstat  # type: ignore
    _HAS_TEXTSTAT = True
except Exception:  # pragma: no cover
    textstat = None
    _HAS_TEXTSTAT = False

try:  # NER + sentence segmentation
    import spacy  # type: ignore
    _HAS_SPACY = True
except Exception:  # pragma: no cover
    spacy = None
    _HAS_SPACY = False


@lru_cache(maxsize=1)
def _get_spacy():
    """Lazily load the small English spaCy model (cached)."""
    if not _HAS_SPACY:
        return None
    try:
        return spacy.load("en_core_web_sm", disable=["lemmatizer", "tagger"])
    except Exception:
        try:
            # Blank pipeline + sentencizer still gives sentence boundaries.
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
            return nlp
        except Exception:
            return None


_SENT_SPLIT_RE = re.compile(r"[.!?]+\s")
_CODE_RE = re.compile(r"```|</?code>|def\s|class\s|import\s|function\s|=>|\{\s*\}|;\s*$")


def sentence_count(text: str) -> int:
    """Number of sentences (spaCy if available, else regex)."""
    text = text.strip()
    if not text:
        return 0
    nlp = _get_spacy()
    if nlp is not None:
        try:
            return max(1, len(list(nlp(text).sents)))
        except Exception:
            pass
    parts = [p for p in _SENT_SPLIT_RE.split(text) if p.strip()]
    return max(1, len(parts))


def named_entity_count(text: str) -> int:
    """Number of named entities (0 when spaCy/NER unavailable)."""
    nlp = _get_spacy()
    if nlp is None or "ner" not in getattr(nlp, "pipe_names", []):
        return 0
    try:
        return len(nlp(text).ents)
    except Exception:
        return 0


def flesch_kincaid_grade(text: str) -> float:
    if _HAS_TEXTSTAT and text.strip():
        try:
            return float(textstat.flesch_kincaid_grade(text))
        except Exception:
            pass
    return _approx_grade(text)


def gunning_fog(text: str) -> float:
    if _HAS_TEXTSTAT and text.strip():
        try:
            return float(textstat.gunning_fog(text))
        except Exception:
            pass
    return _approx_grade(text)


def _approx_grade(text: str) -> float:
    """Crude grade-level proxy used when textstat is unavailable."""
    words = text.split()
    if not words:
        return 0.0
    sents = max(1, sentence_count(text))
    avg_sentence_len = len(words) / sents
    long_words = sum(1 for w in words if len(w) >= 7)
    return 0.4 * (avg_sentence_len + 100 * long_words / len(words))


def code_snippet_count(text: str) -> int:
    """Heuristic count of code-like fragments in the text."""
    fenced = text.count("```") // 2
    if fenced:
        return fenced
    return 1 if _CODE_RE.search(text) else 0


def basic_text_stats(text: str) -> dict:
    """Cheap word/character statistics."""
    words = text.split()
    n_words = len(words)
    n_chars = len(text)
    avg_word_len = float(np.mean([len(w) for w in words])) if words else 0.0
    digit_count = sum(c.isdigit() for c in text)
    upper_count = sum(c.isupper() for c in text)
    return {
        "word_count": n_words,
        "char_count": n_chars,
        "avg_word_len": avg_word_len,
        "digit_count": digit_count,
        "upper_ratio": (upper_count / n_chars) if n_chars else 0.0,
        "question_mark_count": text.count("?"),
    }


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def option_similarity(options: list[str]) -> float:
    """Mean pairwise Jaccard similarity between answer options (0..1).

    Lexical Jaccard is fast, deterministic and dependency-free.  Highly similar
    options are harder to tell apart, which signals a more difficult question.
    """
    sets = []
    for opt in options:
        toks = set(_TOKEN_RE.findall(str(opt).lower()))
        if toks:
            sets.append(toks)
    if len(sets) < 2:
        return 0.0
    sims, pairs = 0.0, 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = len(sets[i] & sets[j])
            union = len(sets[i] | sets[j])
            if union:
                sims += inter / union
                pairs += 1
    return sims / pairs if pairs else 0.0


def num_options(options: list[str]) -> int:
    return sum(1 for o in options if str(o).strip())
