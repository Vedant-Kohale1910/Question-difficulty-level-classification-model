"""
webapp/app.py
=============
Flask demo for the Question Difficulty Classification Model.

Purpose (for the project-manager demo): upload a CSV of *new* questions and
instantly see how the trained model classifies every question by difficulty
level (L0-L100) and difficulty band — broken down **domain-wise** with charts,
summary cards and a colour-coded, filterable table.

Run::

    cd question-difficulty-classifier
    python -m webapp.app
    # open http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import os
import sys
import uuid

import pandas as pd
from flask import (
    Flask, render_template, request, redirect, url_for, flash,
    send_file, session,
)

# Make the project root importable when run as `python -m webapp.app`
# or directly as `python webapp/app.py`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import get_bands, load_config, band_for_level  # noqa: E402
from inference.predict import get_predictor  # noqa: E402

app = Flask(__name__)
app.config["SECRET_KEY"] = "qdc-demo-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
RESULT_DIR = os.path.join(UPLOAD_DIR, "results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

CFG = load_config()
BANDS = get_bands(CFG)
BAND_ORDER = [b["name"] for b in BANDS]
BAND_COLORS = {b["name"]: b["color"] for b in BANDS}


def _model_available() -> bool:
    model_path = os.path.join(PROJECT_ROOT, CFG["paths"]["model_file"])
    return os.path.exists(model_path)


def _build_summary(df: pd.DataFrame) -> dict:
    """Aggregate predictions into everything the results page needs."""
    total = len(df)
    avg_level = round(float(df["predicted_level"].mean()), 1) if total else 0

    # Band distribution (overall).
    band_counts = (
        df["difficulty_band"].value_counts().reindex(BAND_ORDER, fill_value=0)
    )
    band_dist = [
        {"band": b, "count": int(band_counts[b]), "color": BAND_COLORS[b]}
        for b in BAND_ORDER
    ]

    # Domain-wise breakdown: count, avg level, band split.
    domains = []
    domain_band_matrix = []  # for the stacked bar chart
    group_col = df["domain"].fillna("Unknown")
    for domain, g in df.assign(_d=group_col).groupby("_d"):
        counts = g["difficulty_band"].value_counts().reindex(BAND_ORDER, fill_value=0)
        domains.append({
            "domain": domain,
            "count": int(len(g)),
            "avg_level": round(float(g["predicted_level"].mean()), 1),
            "bands": {b: int(counts[b]) for b in BAND_ORDER},
        })
        domain_band_matrix.append({
            "domain": domain,
            **{b: int(counts[b]) for b in BAND_ORDER},
        })
    domains.sort(key=lambda d: d["avg_level"], reverse=True)

    return {
        "total": total,
        "avg_level": avg_level,
        "n_domains": int(group_col.nunique()),
        "hardest": df.loc[df["predicted_level"].idxmax()].to_dict() if total else {},
        "easiest": df.loc[df["predicted_level"].idxmin()].to_dict() if total else {},
        "band_dist": band_dist,
        "domains": domains,
        "domain_band_matrix": domain_band_matrix,
        "band_order": BAND_ORDER,
        "band_colors": BAND_COLORS,
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_ready=_model_available(),
        bands=BANDS,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if not _model_available():
        flash("No trained model found. Run `python -m training.train` first.", "error")
        return redirect(url_for("index"))

    file = request.files.get("file")
    if not file or file.filename == "":
        flash("Please choose a CSV file to upload.", "error")
        return redirect(url_for("index"))
    if not file.filename.lower().endswith(".csv"):
        flash("Only .csv files are supported.", "error")
        return redirect(url_for("index"))

    try:
        raw = file.read()
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        flash(f"Could not read the CSV: {exc}", "error")
        return redirect(url_for("index"))

    if df.empty:
        flash("The uploaded CSV has no rows.", "error")
        return redirect(url_for("index"))
    if "question" not in df.columns and "question_text" not in df.columns:
        flash("CSV must contain a 'question' (or 'question_text') column.", "error")
        return redirect(url_for("index"))

    try:
        predictor = get_predictor()
        result = predictor.predict_frame(df)
    except Exception as exc:
        flash(f"Prediction failed: {exc}", "error")
        return redirect(url_for("index"))

    # Persist results so they can be downloaded.
    token = uuid.uuid4().hex[:12]
    keep_cols = [c for c in ["question", "domain", "topic", "predicted_level",
                             "difficulty_band"] if c in result.columns]
    download_df = result[keep_cols].copy()
    download_path = os.path.join(RESULT_DIR, f"{token}.csv")
    download_df.to_csv(download_path, index=False)
    session["last_result"] = token

    summary = _build_summary(result)

    # Build a lightweight records list for the table (cap to keep page snappy).
    table_rows = result.assign(domain=result["domain"].fillna("Unknown"))[
        [c for c in ["question", "domain", "topic", "predicted_level",
                     "difficulty_band", "band_color"] if c in result.columns]
    ].to_dict(orient="records")

    return render_template(
        "results.html",
        summary=summary,
        rows=table_rows,
        token=token,
        filename=file.filename,
    )


@app.route("/download/<token>")
def download(token):
    safe = "".join(c for c in token if c.isalnum())
    path = os.path.join(RESULT_DIR, f"{safe}.csv")
    if not os.path.exists(path):
        flash("That result file has expired. Please re-upload.", "error")
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True,
                     download_name="classified_questions.csv",
                     mimetype="text/csv")


@app.route("/sample")
def sample():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "sample_data", "sample_questions.csv")
    return send_file(path, as_attachment=True,
                     download_name="sample_questions.csv",
                     mimetype="text/csv")


@app.errorhandler(413)
def too_large(_):
    flash("File too large (max 16 MB).", "error")
    return redirect(url_for("index"))


def _warmup():
    """Load the model + embedder once in the background so the first upload
    responds quickly instead of paying the ~10s cold-start on the request."""
    try:
        if _model_available():
            predictor = get_predictor()
            # Run a real dummy prediction so the embedder + spaCy models are
            # fully loaded now (they load lazily on the first transform).
            predictor.predict_one("What is a variable?", options=["a", "b"],
                                  domain="Full Stack")
            print("[webapp] model + NLP pipeline warmed up and ready.")
    except Exception as exc:  # pragma: no cover
        print(f"[webapp] warmup skipped: {exc}")


if __name__ == "__main__":
    import threading
    port = int(os.environ.get("PORT", 5000))
    # Warm up only in the actual serving process (avoid the reloader's parent).
    if not app.debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        threading.Thread(target=_warmup, daemon=True).start()
    # Threaded so the loading page/overlay stays responsive during prediction.
    app.run(host="127.0.0.1", port=port, debug=True, threaded=True)
