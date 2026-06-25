"""
evaluation/make_report.py
=========================
Render a human-readable Markdown evaluation report from the metrics produced by
``training.train`` (``reports/evaluation_report.json``) and embed the generated
diagnostic plots.

Usage::

    python -m evaluation.make_report
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import resolve_path  # noqa: E402

PLOTS = [
    ("Actual vs Predicted", "test_actual_vs_pred.png"),
    ("Error Distribution", "test_error_hist.png"),
    ("Band Confusion Matrix", "test_band_confusion.png"),
    ("Feature Importance", "test_feature_importance.png"),
    ("Domain-wise RMSE", "test_domain_rmse.png"),
]


def _row(metrics: dict) -> str:
    return (f"| {metrics['rmse']} | {metrics['mae']} | {metrics['r2']} | "
            f"{metrics['within_5_acc']}% | {metrics['within_10_acc']}% | "
            f"{metrics['band_acc']}% |")


def main():
    reports_dir = resolve_path("reports")
    with open(os.path.join(reports_dir, "evaluation_report.json"), encoding="utf-8") as fh:
        m = json.load(fh)

    lines = [
        "# Evaluation Report — Question Difficulty Classification Model",
        "",
        "Metrics across the stratified 70/15/15 splits.",
        "",
        "| Split | RMSE | MAE | R² | Within-5 | Within-10 | Band acc |",
        "|---|---|---|---|---|---|---|",
        f"| **Train** | {m['train']['rmse']} | {m['train']['mae']} | {m['train']['r2']} | {m['train']['within_5_acc']}% | {m['train']['within_10_acc']}% | {m['train']['band_acc']}% |",
        f"| **Validation** | {m['val']['rmse']} | {m['val']['mae']} | {m['val']['r2']} | {m['val']['within_5_acc']}% | {m['val']['within_10_acc']}% | {m['val']['band_acc']}% |",
        f"| **Test** | {m['test']['rmse']} | {m['test']['mae']} | {m['test']['r2']} | {m['test']['within_5_acc']}% | {m['test']['within_10_acc']}% | {m['test']['band_acc']}% |",
        "",
        f"**Overfitting check** — train↔test RMSE gap: "
        f"`{abs(m['train']['rmse'] - m['test']['rmse']):.2f}`.",
        "",
    ]
    if m["test"].get("domain_rmse"):
        lines += ["## Domain-wise RMSE (test)", "",
                  "| Domain | RMSE |", "|---|---|"]
        for dom, rmse in m["test"]["domain_rmse"].items():
            lines.append(f"| {dom} | {rmse} |")
        lines.append("")

    lines.append("## Diagnostic plots")
    lines.append("")
    for title, fname in PLOTS:
        if os.path.exists(os.path.join(reports_dir, fname)):
            lines += [f"### {title}", "", f"![{title}]({fname})", ""]

    out = os.path.join(reports_dir, "EVALUATION_REPORT.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"[report] wrote {out}")


if __name__ == "__main__":
    main()
