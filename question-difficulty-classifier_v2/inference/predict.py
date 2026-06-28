"""
inference/predict.py
====================
Prediction interface for the trained Question Difficulty Classification Model.

Designed for the backend team *and* reused by the FastAPI web app.  Loads the
serialized bundle (model + fitted feature extractor + config) once and exposes:

* :func:`predict_difficulty` — single question  -> dict (matches API contract)
* :func:`predict_dataframe`  — a pandas DataFrame of questions -> DataFrame

Example (single question)::

    from inference.predict import predict_difficulty
    predict_difficulty(
        question_text="Explain the difference between useMemo and useCallback.",
        options=["useMemo caches values ...", "They are identical",
                 "useMemo is for class only", "useCallback prevents re-renders"],
        domain="Full Stack",
    )
    # -> {"predicted_level": 38, "difficulty_band": "Intermediate", "domain": "Full Stack"}
"""
from __future__ import annotations

import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from utils import band_for_level, get_bands, load_config, resolve_path
from preprocessing.cleaner import (
    canonicalize_domain,
    clean_text,
    prepare_inference_frame,
)


class DifficultyPredictor:
    """Wraps the serialized bundle and performs difficulty prediction."""

    def __init__(self, model_path: str | None = None):
        if model_path is None:
            cfg = load_config()
            model_path = resolve_path(cfg["paths"]["model_file"])
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. "
                "Train the model first:  python -m training.train"
            )
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.extractor = bundle["extractor"]
        self.config = bundle.get("config", load_config())
        self.bands = get_bands(self.config)
        self.metadata = bundle.get("metadata", {})

    # -------------------------------------------------------------- internals
    @staticmethod
    def _levels(raw) -> np.ndarray:
        return np.clip(np.round(np.asarray(raw, dtype=float)), 0, 100).astype(int)

    def _result(self, level: int, domain) -> dict:
        band = band_for_level(level, self.bands)
        return {
            "predicted_level": int(level),
            "difficulty_band": band["name"],
            "band_color": band.get("color"),
            "domain": domain,
        }

    # ----------------------------------------------------------------- public
    def predict_one(self, question_text: str, options=None, domain=None) -> dict:
        options = options or []
        row = {
            "question": question_text,
            "clean_question": clean_text(question_text),
            "domain": canonicalize_domain(domain),
        }
        for i, key in enumerate(["option_a", "option_b", "option_c", "option_d"]):
            row[key] = options[i] if i < len(options) else ""
        df = pd.DataFrame([row])
        X = self.extractor.transform(df)
        level = int(self._levels(self.model.predict(X))[0])
        return self._result(level, canonicalize_domain(domain) or domain)

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for a whole DataFrame of questions; returns an annotated copy."""
        prepared = prepare_inference_frame(df)
        X = self.extractor.transform(prepared)
        levels = self._levels(self.model.predict(X))

        out = prepared.copy()
        out["predicted_level"] = levels
        out["difficulty_band"] = [band_for_level(l, self.bands)["name"] for l in levels]
        out["band_color"] = [band_for_level(l, self.bands)["color"] for l in levels]
        return out


# ----------------------------------------------------------- module-level API
@lru_cache(maxsize=1)
def get_predictor(model_path: str | None = None) -> DifficultyPredictor:
    """Return a cached predictor (model is loaded only once)."""
    return DifficultyPredictor(model_path)


def predict_difficulty(question_text: str, options=None, domain=None,
                       model_path: str | None = None) -> dict:
    """Single-question prediction matching the documented API contract."""
    return get_predictor(model_path).predict_one(question_text, options, domain)


def predict_dataframe(df: pd.DataFrame, model_path: str | None = None) -> pd.DataFrame:
    """Batch prediction for a DataFrame of questions."""
    return get_predictor(model_path).predict_frame(df)


if __name__ == "__main__":  # quick smoke test
    demo = predict_difficulty(
        "Design an optimized distributed cache with eventual consistency.",
        options=["Use a single server", "Use consistent hashing across nodes",
                 "Store everything in memory", "Disable caching"],
        domain="Full Stack",
    )
    print(demo)
