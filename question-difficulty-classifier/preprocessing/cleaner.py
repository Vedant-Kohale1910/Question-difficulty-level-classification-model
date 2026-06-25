"""
preprocessing/cleaner.py
========================
Data loading, validation, text cleaning, domain canonicalisation and
stratified train/val/test splitting for the Question Difficulty
Classification Model.

The raw CSVs contain a few data-quality problems (a stray ``B`` value and
``NaN`` values inside the ``domain`` column, missing option cells, and
duplicate questions).  Rather than trusting the dirty ``domain`` column we
derive the canonical domain from the *source file* when merging, which is far
more reliable.
"""
from __future__ import annotations

import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Canonical domains
# ---------------------------------------------------------------------------
# The technical-approach document references six domains.  Only five ship with
# data today (DSA is reserved for the future), but we keep DSA in the canonical
# list so the one-hot encoding stays stable if DSA data is added later.
CANONICAL_DOMAINS = [
    "Full Stack",
    "Data Analyst",
    "AIML",
    "DevOps",
    "Aptitude",
    "DSA",
]

# Maps each shipped CSV (by file-name stem) to its canonical domain.
DOMAIN_FILE_MAP = {
    "fullstack_questions": "Full Stack",
    "data_analyst_questions": "Data Analyst",
    "aiml_questions": "AIML",
    "devops_questions": "DevOps",
    "aptitude_questions": "Aptitude",
    "dsa_questions": "DSA",
}

# Maps the (messy) raw domain strings found inside the CSVs to canonical names.
_RAW_DOMAIN_ALIASES = {
    "full stack mern": "Full Stack",
    "full stack": "Full Stack",
    "fullstack": "Full Stack",
    "data analytics": "Data Analyst",
    "data analyst": "Data Analyst",
    "ai/ml": "AIML",
    "aiml": "AIML",
    "ai ml": "AIML",
    "machine learning": "AIML",
    "devops": "DevOps",
    "aptitude": "Aptitude",
    "dsa": "DSA",
    "data structures": "DSA",
    "data structures and algorithms": "DSA",
}

# Required columns in every input CSV.
REQUIRED_COLUMNS = [
    "question",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "domain",
    "difficulty_level",
]


def canonicalize_domain(value: str | float | None) -> str | None:
    """Return a canonical domain name for a raw/messy domain string.

    Returns ``None`` when the value cannot be confidently mapped (e.g. the
    stray ``"B"`` value or ``NaN``) so callers can decide how to handle it.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    key = str(value).strip().lower()
    return _RAW_DOMAIN_ALIASES.get(key)


def clean_text(text) -> str:
    """Normalise a piece of question text.

    Steps: cast to str, lower-case, strip HTML tags, drop characters that are
    not useful for difficulty (keeping question-relevant punctuation), and
    collapse whitespace.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text)
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)                 # remove HTML tags
    text = re.sub(r"[^\w\s\?\.\,\;\:\-\+\*/=\(\)\[\]]", " ", text)  # keep useful punctuation
    text = re.sub(r"\s+", " ", text).strip()             # collapse whitespace
    return text


def _file_stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def load_single_csv(file_path: str, domain: str | None = None) -> pd.DataFrame:
    """Load one CSV, assign/repair its canonical ``domain`` column.

    The domain is resolved with the following priority:
    1. an explicit ``domain`` argument,
    2. the ``DOMAIN_FILE_MAP`` entry for the file name,
    3. row-level canonicalisation of the existing ``domain`` column.
    """
    df = pd.read_csv(file_path)

    file_domain = domain or DOMAIN_FILE_MAP.get(_file_stem(file_path))
    if file_domain is not None:
        df["domain"] = file_domain
    else:
        df["domain"] = df.get("domain").map(canonicalize_domain)

    return df


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, coerce types and drop unusable rows."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    # Fill missing option/question cells with empty strings (so feature
    # extraction never crashes on NaN).
    for col in ["question", "option_a", "option_b", "option_c", "option_d"]:
        df[col] = df[col].fillna("").astype(str)

    # Coerce the target to numeric and drop rows where it is missing/out of range.
    df["difficulty_level"] = pd.to_numeric(df["difficulty_level"], errors="coerce")
    df = df.dropna(subset=["difficulty_level"])
    df = df[(df["difficulty_level"] >= 0) & (df["difficulty_level"] <= 100)]
    df["difficulty_level"] = df["difficulty_level"].round().astype(int)

    # Drop rows with empty questions.
    df = df[df["question"].str.strip() != ""]
    return df


def load_and_merge_csvs(file_paths: list[str]) -> pd.DataFrame:
    """Load all domain CSVs, repair domains, clean and merge into one frame.

    Returns a DataFrame with a guaranteed ``question`` (cleaned),
    ``clean_question`` column, canonical ``domain`` and integer
    ``difficulty_level`` target, with duplicates removed.
    """
    frames = [load_single_csv(fp) for fp in file_paths]
    merged = pd.concat(frames, ignore_index=True)
    merged = _validate(merged)

    # Cleaned text used by the feature extractor.
    merged["clean_question"] = merged["question"].map(clean_text)

    # De-duplicate on the cleaned question text (788 dupes exist in raw data).
    merged = merged.drop_duplicates(subset=["clean_question"])
    merged = merged[merged["clean_question"].str.strip() != ""]
    merged = merged.reset_index(drop=True)
    return merged


def prepare_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Clean & validate an *uploaded* frame for inference (no target needed).

    Used by the inference module / web app.  Ensures the expected columns
    exist, fills option NaNs, canonicalises the domain and adds the cleaned
    question column.
    """
    df = df.copy()
    # Some uploads name the body 'question_text' instead of 'question'.
    if "question" not in df.columns and "question_text" in df.columns:
        df["question"] = df["question_text"]

    for col in ["option_a", "option_b", "option_c", "option_d"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    if "question" not in df.columns:
        raise ValueError("Uploaded CSV must contain a 'question' (or 'question_text') column.")
    df["question"] = df["question"].fillna("").astype(str)

    if "domain" not in df.columns:
        df["domain"] = None
    df["domain"] = df["domain"].map(canonicalize_domain)

    df["clean_question"] = df["question"].map(clean_text)
    return df


def stratified_split(
    df: pd.DataFrame,
    target_col: str = "difficulty_level",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    n_bins: int = 20,
):
    """70/15/15 stratified split.

    Stratifying on 101 raw integer levels is brittle (some levels are sparse),
    so we stratify on coarse *difficulty bins* which preserves the overall
    distribution while remaining robust.
    """
    strata = pd.cut(df[target_col], bins=n_bins, labels=False, include_lowest=True)

    temp_fraction = test_size + val_size
    train, temp = train_test_split(
        df, test_size=temp_fraction, stratify=strata, random_state=random_state
    )
    temp_strata = pd.cut(temp[target_col], bins=n_bins, labels=False, include_lowest=True)
    # Proportion of `temp` that becomes the test set.
    rel_test = test_size / temp_fraction
    val, test = train_test_split(
        temp, test_size=rel_test, stratify=temp_strata, random_state=random_state
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
