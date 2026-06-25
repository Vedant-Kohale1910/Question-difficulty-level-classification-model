"""
features/extractor.py
=====================
The :class:`FeatureExtractor` turns a cleaned questions DataFrame into the
combined numeric feature matrix consumed by the model.

Feature composition (matches the technical-approach document, ~899 dims):

* **Sentence embeddings** ......... 384  (all-MiniLM-L6-v2, optional)
* **TF-IDF vectors** .............. up to 500  (word n-grams)
* **Engineered features** ......... ~17  (statistical + linguistic + Bloom's +
  jargon + option similarity + domain one-hot)

The extractor is *stateful*: the TF-IDF vocabulary and the StandardScaler for
engineered features are fit on the training split only and reused at inference,
which eliminates train/serve skew.  It is fully picklable — the (large, frozen)
sentence-transformer is dropped on pickle and lazily reloaded by name, keeping
the serialized artifact small.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from preprocessing.cleaner import CANONICAL_DOMAINS
from features import statistical_features as sf
from features import text_features as tf

# optional embeddings -------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    _HAS_ST = True
except Exception:  # pragma: no cover
    SentenceTransformer = None
    _HAS_ST = False


# Ordered list of engineered numeric feature names (excluding domain one-hots).
_ENGINEERED_NUMERIC = [
    "word_count",
    "char_count",
    "avg_word_len",
    "digit_count",
    "upper_ratio",
    "question_mark_count",
    "sentence_count",
    "named_entity_count",
    "flesch_kincaid_grade",
    "gunning_fog",
    "code_snippet_count",
    "bloom_level",
    "difficulty_keyword_count",
    "jargon_density",
    "option_similarity",
    "num_options",
]


@dataclass
class FeatureConfig:
    use_embeddings: bool = True
    embedding_model: str = "all-MiniLM-L6-v2"
    tfidf_max_features: int = 500
    tfidf_ngram_range: tuple = (1, 2)
    tfidf_min_df: int = 3


class FeatureExtractor:
    """Stateful feature pipeline: ``fit_transform`` on train, ``transform`` later."""

    def __init__(self, config: FeatureConfig | None = None):
        self.config = config or FeatureConfig()
        self.tfidf: TfidfVectorizer | None = None
        self.scaler: StandardScaler | None = None
        self.domains = list(CANONICAL_DOMAINS)
        self.feature_names_: list[str] = []
        self._embedder = None  # lazily created / dropped on pickle

    # ------------------------------------------------------------------ utils
    @property
    def embedder(self):
        if not self.config.use_embeddings or not _HAS_ST:
            return None
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.config.embedding_model)
        return self._embedder

    def _engineered_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute the dense engineered numeric features for every row."""
        rows = []
        questions = df["clean_question"].tolist()
        opt_cols = ["option_a", "option_b", "option_c", "option_d"]
        options_all = df[opt_cols].astype(str).values.tolist() if all(
            c in df.columns for c in opt_cols
        ) else [[] for _ in range(len(df))]

        for text, options in zip(questions, options_all):
            stats = sf.basic_text_stats(text)
            row = {
                **stats,
                "sentence_count": sf.sentence_count(text),
                "named_entity_count": sf.named_entity_count(text),
                "flesch_kincaid_grade": sf.flesch_kincaid_grade(text),
                "gunning_fog": sf.gunning_fog(text),
                "code_snippet_count": sf.code_snippet_count(text),
                "bloom_level": tf.bloom_level(text),
                "difficulty_keyword_count": tf.difficulty_keyword_count(text),
                "jargon_density": tf.jargon_density(text),
                "option_similarity": sf.option_similarity(options),
                "num_options": sf.num_options(options),
            }
            rows.append(row)
        return pd.DataFrame(rows, columns=_ENGINEERED_NUMERIC)

    def _domain_onehot(self, df: pd.DataFrame) -> np.ndarray:
        """One-hot encode the canonical domain (stable column order)."""
        dom = df["domain"] if "domain" in df.columns else pd.Series([None] * len(df))
        mat = np.zeros((len(df), len(self.domains)), dtype=np.float32)
        index = {d: i for i, d in enumerate(self.domains)}
        for r, value in enumerate(dom.tolist()):
            if value in index:
                mat[r, index[value]] = 1.0
        return mat

    def _embed(self, df: pd.DataFrame) -> np.ndarray | None:
        emb = self.embedder
        if emb is None:
            return None
        vectors = emb.encode(
            df["clean_question"].tolist(),
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vectors.astype(np.float32)

    # ----------------------------------------------------------------- public
    def fit_transform(self, df: pd.DataFrame):
        # 1) engineered numeric (fit scaler)
        eng = self._engineered_frame(df)
        self.scaler = StandardScaler()
        eng_scaled = self.scaler.fit_transform(eng.values.astype(np.float32))

        # 2) domain one-hot
        dom = self._domain_onehot(df)

        # 3) tf-idf (fit)
        self.tfidf = TfidfVectorizer(
            max_features=self.config.tfidf_max_features,
            ngram_range=self.config.tfidf_ngram_range,
            min_df=self.config.tfidf_min_df,
            sublinear_tf=True,
        )
        tfidf_mat = self.tfidf.fit_transform(df["clean_question"].tolist())

        # 4) embeddings
        emb = self._embed(df)

        self._build_feature_names(eng.columns, tfidf_mat.shape[1], emb)
        return self._stack(eng_scaled, dom, tfidf_mat, emb)

    def transform(self, df: pd.DataFrame):
        if self.tfidf is None or self.scaler is None:
            raise RuntimeError("FeatureExtractor must be fit before calling transform().")
        eng = self._engineered_frame(df)
        eng_scaled = self.scaler.transform(eng.values.astype(np.float32))
        dom = self._domain_onehot(df)
        tfidf_mat = self.tfidf.transform(df["clean_question"].tolist())
        emb = self._embed(df)
        return self._stack(eng_scaled, dom, tfidf_mat, emb)

    # ----------------------------------------------------------------- helpers
    def _stack(self, eng_scaled, dom, tfidf_mat, emb):
        blocks = [sparse.csr_matrix(eng_scaled), sparse.csr_matrix(dom), tfidf_mat]
        if emb is not None:
            blocks.append(sparse.csr_matrix(emb))
        return sparse.hstack(blocks).tocsr()

    def _build_feature_names(self, eng_cols, n_tfidf, emb):
        names = list(eng_cols)
        names += [f"domain_{d}" for d in self.domains]
        try:
            tfidf_names = [f"tfidf_{t}" for t in self.tfidf.get_feature_names_out()]
        except Exception:
            tfidf_names = [f"tfidf_{i}" for i in range(n_tfidf)]
        names += tfidf_names
        if emb is not None:
            names += [f"emb_{i}" for i in range(emb.shape[1])]
        self.feature_names_ = names

    @property
    def n_features(self) -> int:
        return len(self.feature_names_)

    # --------------------------------------------------- pickling (drop model)
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_embedder"] = None  # never pickle the heavy transformer
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._embedder = None
