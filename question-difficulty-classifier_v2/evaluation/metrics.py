"""
evaluation/metrics.py
=====================
Regression metrics tailored to the L0-L100 difficulty task plus the standard
diagnostic plots (actual-vs-predicted, error histogram, band confusion matrix,
feature importance, domain-wise RMSE).

All plots are written to the ``reports/`` directory.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils import band_name_for_level


def _to_levels(arr) -> np.ndarray:
    """Clip + round continuous predictions into integer levels 0..100."""
    return np.clip(np.round(np.asarray(arr, dtype=float)), 0, 100).astype(int)


def compute_metrics(y_true, y_pred) -> dict:
    """Compute all evaluation metrics from the technical-approach document."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred_levels = _to_levels(y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_levels)))
    mae = float(mean_absolute_error(y_true, y_pred_levels))
    r2 = float(r2_score(y_true, y_pred_levels))

    abs_err = np.abs(y_true - y_pred_levels)
    within_5 = float(np.mean(abs_err <= 5) * 100)
    within_10 = float(np.mean(abs_err <= 10) * 100)

    true_bands = np.array([band_name_for_level(v) for v in y_true.astype(int)])
    pred_bands = np.array([band_name_for_level(v) for v in y_pred_levels])
    band_acc = float(np.mean(true_bands == pred_bands) * 100)

    return {
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "r2": round(r2, 4),
        "within_5_acc": round(within_5, 2),
        "within_10_acc": round(within_10, 2),
        "band_acc": round(band_acc, 2),
        "n_samples": int(len(y_true)),
    }


# --------------------------------------------------------------------- plots
def plot_actual_vs_predicted(y_true, y_pred, out_path):
    y_pred = _to_levels(y_pred)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.25, s=10, edgecolor="none")
    plt.plot([0, 100], [0, 100], "r--", linewidth=1.5)
    plt.xlabel("Actual difficulty (L0-L100)")
    plt.ylabel("Predicted difficulty (L0-L100)")
    plt.title("Actual vs Predicted Difficulty")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_error_histogram(y_true, y_pred, out_path):
    err = _to_levels(y_pred) - np.asarray(y_true, dtype=float)
    plt.figure(figsize=(7, 4))
    sns.histplot(err, bins=40, kde=True, color="#2563eb")
    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Prediction error (predicted - actual)")
    plt.title("Error Distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_band_confusion(y_true, y_pred, out_path):
    from utils import DEFAULT_BANDS
    order = [b["name"] for b in DEFAULT_BANDS]
    y_pred = _to_levels(y_pred)
    t = [band_name_for_level(v) for v in np.asarray(y_true, dtype=int)]
    p = [band_name_for_level(v) for v in y_pred]
    cm = pd.crosstab(
        pd.Categorical(t, categories=order),
        pd.Categorical(p, categories=order),
        dropna=False,
    )
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=order, yticklabels=order)
    plt.xlabel("Predicted band")
    plt.ylabel("Actual band")
    plt.title("Band-wise Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_feature_importance(model, feature_names, out_path, top_n=25):
    try:
        importances = model.feature_importances_
    except Exception:
        return
    names = np.array(feature_names) if feature_names is not None else np.array(
        [f"f{i}" for i in range(len(importances))]
    )
    if len(names) != len(importances):
        names = np.array([f"f{i}" for i in range(len(importances))])
    idx = np.argsort(importances)[::-1][:top_n]
    plt.figure(figsize=(8, 8))
    sns.barplot(x=importances[idx], y=names[idx], color="#7c3aed")
    plt.xlabel("Importance")
    plt.title(f"Top {top_n} Feature Importances")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_domain_rmse(df_results, out_path):
    if "domain" not in df_results.columns:
        return
    rows = []
    for dom, g in df_results.groupby("domain"):
        rmse = np.sqrt(mean_squared_error(g["actual"], g["predicted"]))
        rows.append({"domain": dom, "rmse": rmse, "n": len(g)})
    dom_df = pd.DataFrame(rows).sort_values("rmse")
    plt.figure(figsize=(7, 4))
    sns.barplot(data=dom_df, x="rmse", y="domain", color="#0891b2")
    plt.xlabel("RMSE")
    plt.title("Domain-wise RMSE")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    return dom_df


def evaluate_and_report(model, X_test, y_test, feature_names=None,
                        domains=None, reports_dir="reports", prefix="test"):
    """Compute metrics, write plots + a JSON summary, and return the metrics."""
    os.makedirs(reports_dir, exist_ok=True)
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)

    results = pd.DataFrame({
        "actual": np.asarray(y_test, dtype=int),
        "predicted": _to_levels(y_pred),
    })
    if domains is not None:
        results["domain"] = list(domains)

    plot_actual_vs_predicted(y_test, y_pred, os.path.join(reports_dir, f"{prefix}_actual_vs_pred.png"))
    plot_error_histogram(y_test, y_pred, os.path.join(reports_dir, f"{prefix}_error_hist.png"))
    plot_band_confusion(y_test, y_pred, os.path.join(reports_dir, f"{prefix}_band_confusion.png"))
    plot_feature_importance(model, feature_names, os.path.join(reports_dir, f"{prefix}_feature_importance.png"))
    dom_df = plot_domain_rmse(results, os.path.join(reports_dir, f"{prefix}_domain_rmse.png"))

    if dom_df is not None:
        metrics["domain_rmse"] = {
            r["domain"]: round(float(r["rmse"]), 3) for _, r in dom_df.iterrows()
        }

    with open(os.path.join(reports_dir, f"{prefix}_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics
