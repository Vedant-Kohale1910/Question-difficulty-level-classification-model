"""
training/train.py
=================
End-to-end training entry point for the Question Difficulty Classification
Model.

Pipeline
--------
1. Load + clean + merge the domain CSVs.
2. Stratified 70/15/15 train/val/test split.
3. Fit the :class:`FeatureExtractor` on the *training* split only.
4. (Optional) Optuna hyper-parameter search on the validation split.
5. Train an XGBoost regressor with early stopping on validation.
6. Evaluate on the held-out test set + generate plots/reports.
7. Serialize a single self-contained bundle (model + extractor + config) to
   ``models/question_difficulty_model.pkl`` and, best-effort, an ONNX file.

Usage
-----
    python -m training.train                 # train with config/best params
    python -m training.train --tune          # run Optuna first, then train
    python -m training.train --tune --trials 60
    python -m training.train --no-embeddings # faster, TF-IDF + engineered only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import xgboost as xgb

# Allow running both as a module (-m training.train) and as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import load_config, resolve_path  # noqa: E402
from preprocessing.cleaner import load_and_merge_csvs, stratified_split  # noqa: E402
from features.extractor import FeatureExtractor, FeatureConfig  # noqa: E402
from evaluation.metrics import evaluate_and_report, compute_metrics  # noqa: E402
from training.tune_hyperparams import tune, save_best_params  # noqa: E402


def build_model(params: dict, random_state: int) -> xgb.XGBRegressor:
    p = dict(params)
    early = p.pop("early_stopping_rounds", 50)
    p.pop("objective", None)
    p.pop("eval_metric", None)
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        early_stopping_rounds=early,
        random_state=random_state,
        n_jobs=-1,
        **p,
    )


def export_onnx(model, n_features: int, out_path: str) -> bool:
    """Best-effort ONNX export.  Never fatal — returns True/False."""
    try:
        from onnxmltools.convert import convert_xgboost
        from onnxconverter_common.data_types import FloatTensorType
        onnx_model = convert_xgboost(
            model, initial_types=[("input", FloatTensorType([None, n_features]))]
        )
        with open(out_path, "wb") as fh:
            fh.write(onnx_model.SerializeToString())
        return True
    except Exception as exc:  # pragma: no cover
        print(f"[train] ONNX export skipped ({exc.__class__.__name__}: {exc}).")
        return False


def main():
    parser = argparse.ArgumentParser(description="Train difficulty classifier")
    parser.add_argument("--tune", action="store_true", help="run Optuna tuning first")
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="disable sentence embeddings (faster)")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)
    rs = cfg["project"]["random_state"]
    target = cfg["data"]["target_column"]

    # 1) data ---------------------------------------------------------------
    files = [resolve_path(f) for f in cfg["data"]["files"]]
    print(f"[train] loading {len(files)} CSVs ...")
    df = load_and_merge_csvs(files)
    print(f"[train] merged dataset: {len(df):,} questions across "
          f"{df['domain'].nunique()} domains")

    # 2) split --------------------------------------------------------------
    train, val, test = stratified_split(
        df, target_col=target,
        test_size=cfg["split"]["test_size"],
        val_size=cfg["split"]["val_size"],
        random_state=rs, n_bins=cfg["split"]["n_bins"],
    )
    print(f"[train] split -> train={len(train):,} val={len(val):,} test={len(test):,}")

    # 3) features -----------------------------------------------------------
    fc = FeatureConfig(
        use_embeddings=cfg["features"]["use_embeddings"] and not args.no_embeddings,
        embedding_model=cfg["features"]["embedding_model"],
        tfidf_max_features=cfg["features"]["tfidf_max_features"],
        tfidf_ngram_range=tuple(cfg["features"]["tfidf_ngram_range"]),
        tfidf_min_df=cfg["features"]["tfidf_min_df"],
    )
    extractor = FeatureExtractor(fc)
    print(f"[train] extracting features (embeddings={fc.use_embeddings}) ...")
    X_train = extractor.fit_transform(train)
    X_val = extractor.transform(val)
    X_test = extractor.transform(test)
    y_train = train[target].values
    y_val = val[target].values
    y_test = test[target].values
    print(f"[train] feature matrix: {X_train.shape[1]} dimensions")

    # 4) hyper-parameters ---------------------------------------------------
    best_params_path = resolve_path(os.path.join(cfg["paths"]["model_dir"], "best_params.json"))
    if args.tune:
        n_trials = args.trials or cfg["tuning"]["n_trials"]
        print(f"[train] running Optuna ({n_trials} trials) ...")
        params = tune(X_train, y_train, X_val, y_val, n_trials=n_trials,
                      timeout=cfg["tuning"].get("timeout"), random_state=rs)
        save_best_params(params, best_params_path)
        params["early_stopping_rounds"] = cfg["model"]["early_stopping_rounds"]
    elif os.path.exists(best_params_path):
        print(f"[train] using saved best params from {best_params_path}")
        with open(best_params_path, encoding="utf-8") as fh:
            params = json.load(fh)
        params["early_stopping_rounds"] = cfg["model"]["early_stopping_rounds"]
    else:
        print("[train] using baseline params from config.yaml")
        params = {k: v for k, v in cfg["model"].items()}

    # 5) train --------------------------------------------------------------
    model = build_model(params, rs)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    best_iter = getattr(model, "best_iteration", None)
    print(f"[train] trained (best_iteration={best_iter})")

    # 6) evaluate -----------------------------------------------------------
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    train_metrics = compute_metrics(y_train, model.predict(X_train))
    val_metrics = compute_metrics(y_val, model.predict(X_val))
    test_metrics = evaluate_and_report(
        model, X_test, y_test,
        feature_names=extractor.feature_names_,
        domains=test["domain"].tolist(),
        reports_dir=reports_dir, prefix="test",
    )
    print("\n================ EVALUATION ================")
    print(f"  TRAIN : RMSE={train_metrics['rmse']:.2f}  R2={train_metrics['r2']:.3f}  "
          f"within5={train_metrics['within_5_acc']:.1f}%")
    print(f"  VAL   : RMSE={val_metrics['rmse']:.2f}  R2={val_metrics['r2']:.3f}  "
          f"within5={val_metrics['within_5_acc']:.1f}%")
    print(f"  TEST  : RMSE={test_metrics['rmse']:.2f}  MAE={test_metrics['mae']:.2f}  "
          f"R2={test_metrics['r2']:.3f}")
    print(f"          within5={test_metrics['within_5_acc']:.1f}%  "
          f"within10={test_metrics['within_10_acc']:.1f}%  "
          f"band_acc={test_metrics['band_acc']:.1f}%")
    gap = train_metrics["rmse"] - test_metrics["rmse"]
    print(f"  OVERFIT CHECK: train-test RMSE gap = {abs(gap):.2f} "
          f"({'OK' if abs(gap) < 4 else 'watch'})")
    print("============================================\n")

    # 7) serialise ----------------------------------------------------------
    model_dir = resolve_path(cfg["paths"]["model_dir"])
    os.makedirs(model_dir, exist_ok=True)
    bundle = {
        "model": model,
        "extractor": extractor,
        "config": cfg,
        "feature_names": extractor.feature_names_,
        "metadata": {
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_features": int(X_train.shape[1]),
            "n_train": int(len(train)),
            "best_iteration": int(best_iter) if best_iter is not None else None,
            "params": params,
            "metrics": {"train": train_metrics, "val": val_metrics, "test": test_metrics},
        },
    }
    model_path = resolve_path(cfg["paths"]["model_file"])
    joblib.dump(bundle, model_path, compress=3)
    print(f"[train] saved model bundle -> {model_path}")

    # Persist a human-readable metrics report too.
    with open(os.path.join(reports_dir, "evaluation_report.json"), "w", encoding="utf-8") as fh:
        json.dump(bundle["metadata"]["metrics"], fh, indent=2)

    if export_onnx(model, X_train.shape[1], resolve_path(cfg["paths"]["onnx_file"])):
        print(f"[train] saved ONNX -> {resolve_path(cfg['paths']['onnx_file'])}")

    print(f"[train] done in {time.time() - t0:.1f}s")
    return test_metrics


if __name__ == "__main__":
    main()
