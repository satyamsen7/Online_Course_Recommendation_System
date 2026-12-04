"""FastAPI service for the course recommendation system.

Run with: python app.py
Then open http://127.0.0.1:8000/docs for interactive API docs.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "outputs" / "models"
METRICS_DIR = BASE_DIR / "outputs" / "metrics"
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Online Course Recommendation System",
    description="Content-based, collaborative-filtering, and hybrid course recommendations.",
    version="1.0.0",
)

# Local dev UI may be opened as a file:// page or served separately, so allow
# any origin rather than hardcoding a port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

_content_model = None
_cf_model = None
_hybrid_model = None


def get_content_model():
    global _content_model
    if _content_model is None:
        _content_model = joblib.load(MODELS_DIR / "content_model.joblib")
    return _content_model


def get_cf_model():
    global _cf_model
    if _cf_model is None:
        _cf_model = joblib.load(MODELS_DIR / "cf_model.joblib")
    return _cf_model


def get_hybrid_model():
    global _hybrid_model
    if _hybrid_model is None:
        _hybrid_model = joblib.load(MODELS_DIR / "hybrid_model.joblib")
    return _hybrid_model


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <h1>Online Course Recommendation System</h1>
    <p>See <a href="/docs">/docs</a> for interactive API documentation,
    or <a href="/app/">/app/</a> for the frontend UI.</p>
    <ul>
        <li><code>GET /recommend/content/{course_id}?top_n=10</code></li>
        <li><code>GET /recommend/collaborative/{user_id}?top_n=10</code></li>
        <li><code>GET /recommend/hybrid/{user_id}?top_n=10</code></li>
    </ul>
    """


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/models/comparison")
def models_comparison():
    path = METRICS_DIR / "model_comparison.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="model_comparison.csv not found — run `python main.py --train` first")
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


@app.get("/api/courses/sample")
def sample_courses(n: int = 12):
    model = get_content_model()
    sample = model.profile.sample(min(n, len(model.profile)), random_state=None)
    return sample[["course_id", "course_name", "instructor", "difficulty_level", "avg_rating"]].to_dict(orient="records")


@app.get("/api/users/sample")
def sample_users(n: int = 12):
    model = get_cf_model()
    ids = pd.Series(model.df["user_id"].unique()).sample(min(n, model.df["user_id"].nunique()))
    return {"user_ids": ids.tolist()}


@app.get("/recommend/search")
def recommend_search(
    query: str,
    top_n: int = 10,
    difficulty: str | None = None,
    max_price: float | None = None,
):
    model = get_content_model()
    try:
        result = model.search_by_text(query, top_n=top_n, difficulty=difficulty, max_price=max_price)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"query": query, "recommendations": result.to_dict(orient="records")}


@app.get("/recommend/content/{course_id}")
def recommend_content(course_id: int, top_n: int = 10):
    model = get_content_model()
    try:
        result = model.similar_courses(course_id, top_n=top_n)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"course_id": course_id, "recommendations": result.to_dict(orient="records")}


@app.get("/recommend/collaborative/{user_id}")
def recommend_collaborative(user_id: int, top_n: int = 10):
    model = get_cf_model()
    try:
        result = model.recommend_for_user(user_id, top_n=top_n)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"user_id": user_id, "recommendations": result.to_dict(orient="records")}


@app.get("/recommend/hybrid/{user_id}")
def recommend_hybrid(user_id: int, top_n: int = 10):
    model = get_hybrid_model()
    try:
        result = model.recommend_for_user(user_id, top_n=top_n)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"user_id": user_id, "recommendations": result.to_dict(orient="records")}


if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
