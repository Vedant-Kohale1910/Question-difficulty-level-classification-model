"""
training/tune_hyperparams.py
============================
Bayesian hyper-parameter optimisation for the XGBoost regressor using Optuna.

The search space is deliberately biased towards *regularised* models (depth,
subsample, colsample, L1/L2, min_child_weight) so the optimiser is pushed away
from the overfitting corner of the space.  Each trial uses early stopping on
the validation set, and the objective is validation RMSE.

Run standalone::

    python -m training.tune_hyperparams --trials 40

or import :func:`tune` from the training script.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import mean_squared_error


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def tune(X_train, y_train, X_val, y_val, n_trials=40, timeout=None,
         random_state=42) -> dict:
    """Run Optuna and return the best hyper-parameter dict."""

    def objective(trial: optuna.Trial) -> float:
        # Search space biased towards *regularised* (shallow, sub-sampled,
        # penalised) models to combat the memorisation seen with the
        # high-dimensional TF-IDF + embedding features.
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 400, 3000),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 0.9),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.8),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.3, 0.9),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 30.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 50.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 3, 30),
            "gamma": trial.suggest_float("gamma", 0.0, 8.0),
        }
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            early_stopping_rounds=50,
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        preds = model.predict(X_val)
        return _rmse(y_val, preds)

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, timeout=timeout,
                   show_progress_bar=False)

    print(f"[tune] best validation RMSE: {study.best_value:.3f}")
    print(f"[tune] best params: {study.best_params}")
    return study.best_params


def save_best_params(params: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)


if __name__ == "__main__":  # pragma: no cover
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from utils import load_config, resolve_path
    from preprocessing.cleaner import load_and_merge_csvs, stratified_split
    from features.extractor import FeatureExtractor, FeatureConfig

    parser = argparse.ArgumentParser(description="Tune XGBoost with Optuna")
    parser.add_argument("--trials", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    files = [resolve_path(f) for f in cfg["data"]["files"]]
    df = load_and_merge_csvs(files)
    train, val, test = stratified_split(
        df,
        target_col=cfg["data"]["target_column"],
        test_size=cfg["split"]["test_size"],
        val_size=cfg["split"]["val_size"],
        random_state=cfg["project"]["random_state"],
        n_bins=cfg["split"]["n_bins"],
    )
    fc = FeatureConfig(
        use_embeddings=cfg["features"]["use_embeddings"],
        embedding_model=cfg["features"]["embedding_model"],
        tfidf_max_features=cfg["features"]["tfidf_max_features"],
        tfidf_ngram_range=tuple(cfg["features"]["tfidf_ngram_range"]),
        tfidf_min_df=cfg["features"]["tfidf_min_df"],
    )
    extractor = FeatureExtractor(fc)
    X_train = extractor.fit_transform(train)
    X_val = extractor.transform(val)
    y_train = train[cfg["data"]["target_column"]].values
    y_val = val[cfg["data"]["target_column"]].values

    n_trials = args.trials or cfg["tuning"]["n_trials"]
    best = tune(X_train, y_train, X_val, y_val, n_trials=n_trials,
                timeout=cfg["tuning"].get("timeout"),
                random_state=cfg["project"]["random_state"])
    out = resolve_path(os.path.join(cfg["paths"]["model_dir"], "best_params.json"))
    save_best_params(best, out)
    print(f"[tune] saved best params -> {out}")
