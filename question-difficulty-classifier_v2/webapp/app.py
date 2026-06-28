"""
webapp/app.py
=============
FastAPI demo for the Question Difficulty Classification Model.

Purpose (for the project-manager demo): upload a CSV of *new* questions and
instantly see how the trained model classifies every question by difficulty
level (L0-L100) and difficulty band — broken down **domain-wise** with charts,
summary cards and a colour-coded, filterable table.

Run::

    cd question-difficulty-classifier
    python -m webapp.app
    # open http://127.0.0.1:5000

(equivalently: ``uvicorn webapp.app:app --host 127.0.0.1 --port 5000 --reload``)
"""
from __future__ import annotations

import io
import os
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

# Make the project root importable when run as `python -m webapp.app`
# or directly as `python webapp/app.py`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import get_bands, load_config, band_for_level  # noqa: E402
from inference.predict import get_predictor  # noqa: E402

APP_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
RESULT_DIR = os.path.join(UPLOAD_DIR, "results")
STATIC_DIR = os.path.join(APP_DIR, "static")
TEMPLATES_DIR = os.path.join(APP_DIR, "templates")
SAMPLE_DIR = os.path.join(APP_DIR, "sample_data")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB upload cap

CFG = load_config()
BANDS = get_bands(CFG)
BAND_ORDER = [b["name"] for b in BANDS]
BAND_COLORS = {b["name"]: b["color"] for b in BANDS}


def _model_available() -> bool:
    model_path = os.path.join(PROJECT_ROOT, CFG["paths"]["model_file"])
    return os.path.exists(model_path)


def _warmup() -> None:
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up in a background thread so the server starts accepting
    # connections immediately while the model/NLP pipeline loads.
    threading.Thread(target=_warmup, daemon=True).start()
    yield


app = FastAPI(title="Question Difficulty Classifier", lifespan=lifespan)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


# --------------------------------------------------------------------- flash
def flash(request: Request, message: str, category: str = "message") -> None:
    request.session.setdefault("_flashes", []).append([category, message])


def _pop_flashes(request: Request) -> list:
    return request.session.pop("_flashes", [])


def render(request: Request, name: str, context: dict, status_code: int = 200) -> HTMLResponse:
    ctx = {"messages": _pop_flashes(request), **context}
    return templates.TemplateResponse(request, name, ctx, status_code=status_code)


def redirect_to(request: Request, route_name: str, status_code: int = 303, **path_params) -> RedirectResponse:
    """303 redirect so a fetch()/browser follow-up turns into a GET (matches
    the behaviour of Flask's `redirect(url_for(...))` after a POST)."""
    return RedirectResponse(str(request.url_for(route_name, **path_params)), status_code=status_code)


# -------------------------------------------------------------- 16 MB upload cap
@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method == "POST":
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_CONTENT_LENGTH:
            flash(request, "File too large (max 16 MB).", "error")
            return redirect_to(request, "index")
    return await call_next(request)


# Signed-cookie sessions, used for one-shot flash messages (mirrors Flask's
# `flash()` + `get_flashed_messages()`). Registered *after* the middleware
# above on purpose: Starlette makes the most-recently-added middleware the
# outermost layer, so this must come last in the source to run first at
# request time — making `request.session` available before `limit_upload_size`
# (or any route) needs it.
app.add_middleware(SessionMiddleware, secret_key="qdc-demo-secret-key")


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


@app.get("/", name="index", response_class=HTMLResponse)
async def index(request: Request):
    return render(request, "index.html", {
        "model_ready": _model_available(),
        "bands": BANDS,
    })


@app.post("/predict", name="predict", response_class=HTMLResponse)
async def predict(request: Request, file: Optional[UploadFile] = File(None)):
    if not _model_available():
        flash(request, "No trained model found. Run `python -m training.train` first.", "error")
        return redirect_to(request, "index")

    if file is None or not file.filename:
        flash(request, "Please choose a CSV file to upload.", "error")
        return redirect_to(request, "index")
    if not file.filename.lower().endswith(".csv"):
        flash(request, "Only .csv files are supported.", "error")
        return redirect_to(request, "index")

    raw = await file.read()
    if len(raw) > MAX_CONTENT_LENGTH:
        flash(request, "File too large (max 16 MB).", "error")
        return redirect_to(request, "index")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        flash(request, f"Could not read the CSV: {exc}", "error")
        return redirect_to(request, "index")

    if df.empty:
        flash(request, "The uploaded CSV has no rows.", "error")
        return redirect_to(request, "index")
    if "question" not in df.columns and "question_text" not in df.columns:
        flash(request, "CSV must contain a 'question' (or 'question_text') column.", "error")
        return redirect_to(request, "index")

    try:
        predictor = get_predictor()
        result = predictor.predict_frame(df)
    except Exception as exc:
        flash(request, f"Prediction failed: {exc}", "error")
        return redirect_to(request, "index")

    # Persist results so they can be downloaded.
    token = uuid.uuid4().hex[:12]
    keep_cols = [c for c in ["question", "domain", "topic", "predicted_level",
                             "difficulty_band"] if c in result.columns]
    download_df = result[keep_cols].copy()
    download_path = os.path.join(RESULT_DIR, f"{token}.csv")
    download_df.to_csv(download_path, index=False)
    request.session["last_result"] = token

    summary = _build_summary(result)

    # Build a lightweight records list for the table (cap to keep page snappy).
    table_rows = result.assign(domain=result["domain"].fillna("Unknown"))[
        [c for c in ["question", "domain", "topic", "predicted_level",
                     "difficulty_band", "band_color"] if c in result.columns]
    ].to_dict(orient="records")

    return render(request, "results.html", {
        "summary": summary,
        "rows": table_rows,
        "token": token,
        "filename": file.filename,
    })


@app.get("/download/{token}", name="download")
async def download(request: Request, token: str):
    safe = "".join(c for c in token if c.isalnum())
    path = os.path.join(RESULT_DIR, f"{safe}.csv")
    if not os.path.exists(path):
        flash(request, "That result file has expired. Please re-upload.", "error")
        return redirect_to(request, "index")
    return FileResponse(path, filename="classified_questions.csv", media_type="text/csv")


@app.get("/sample", name="sample")
async def sample():
    path = os.path.join(SAMPLE_DIR, "sample_questions.csv")
    return FileResponse(path, filename="sample_questions.csv", media_type="text/csv")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 5000))
    reload = os.environ.get("RELOAD", "false").lower() == "true"
    uvicorn.run("webapp.app:app", host="127.0.0.1", port=port, reload=reload)
