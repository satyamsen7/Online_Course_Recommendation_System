# Online Course Recommendation System (V2)

A complete ML pipeline — EDA, rating-prediction models, and a 3-strategy
recommendation engine — built on the **Online Course Recommendation System
Dataset V2**, served through a FastAPI JSON API.

---

## 1. Business Objective

Build an online course recommendation system that suggests relevant courses
to learners based on their interests, past enrollments, and engagement
levels — suitable for collaborative filtering, content-based filtering, or
hybrid approaches.

## 2. Dataset

File: `data/course_data.xlsx` — **100,000 rows × 14 columns**, no missing
values.

| Variable | Type | Description |
|---|---|---|
| `user_id` | Integer | Unique identifier for each learner (43,242 unique users) |
| `course_id` | Integer | Unique identifier for each online course (9,998 unique courses) |
| `course_name` | String | Name of the course (20 distinct names) |
| `instructor` | String | Instructor teaching the course (20 distinct instructors) |
| `course_duration_hours` | Float (5–100) | Duration of the course in hours |
| `certification_offered` | String (Yes/No) | Whether a certificate is given on completion |
| `difficulty_level` | String | Beginner / Intermediate / Advanced |
| `rating` | Float (1–5) | User-provided course rating |
| `enrollment_numbers` | Integer | Total students enrolled |
| `course_price` | Float (20–500) | Course price |
| `feedback_score` | Float (0–1) | Normalized sentiment score from feedback |
| `study_material_available` | String (Yes/No) | Whether extra study material is available |
| `time_spent_hours` | Float (1–100) | Average time a student spent in the course |
| `previous_courses_taken` | Integer | Number of prior courses the learner has taken |

Each user has on average ~2.3 ratings, and each `course_id` averages ~8
different `course_name` values across its rows (see [§7](#7-important-finding-from-eda--modeling)).

## 3. Hardware target

Built and tuned to run comfortably on:

- Ryzen 5 5600H (6 cores / 12 threads)
- 16 GB RAM
- GTX 1650 (4 GB VRAM) — **not used**

Everything here is classic ML (linear/tree models, TF-IDF, SVD) — no deep
learning, no GPU dependency. At 100k rows this trains in seconds to tens of
seconds on CPU alone; a GPU would add setup complexity for zero benefit at
this data size.

## 4. Project structure

```
Anuj_project/
├── data/
│   └── course_data.xlsx            # raw dataset
├── src/
│   ├── data_prep.py                 # load, encode, feature matrix, course profile
│   ├── eda.py                       # exploratory analysis → plots + stats
│   ├── train_models.py              # trains & compares 5 rating-prediction models
│   └── recommender.py               # content-based, CF, hybrid recommenders
├── outputs/
│   ├── plots/                       # EDA charts (PNG)
│   ├── metrics/                     # summary stats, model comparison, best model info
│   └── models/                      # trained models + recommenders (joblib)
├── frontend/                        # vanilla HTML/CSS/JS UI, served by app.py at /app
│   ├── index.html
│   ├── css/styles.css
│   └── js/app.js
├── notebooks/                        # interactive, already-executed companions to src/
│   ├── 01_eda.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_recommenders.ipynb
├── main.py                          # pipeline entry point (--eda/--train/--recommend/--all)
├── app.py                           # FastAPI service, run with `python app.py`
├── requirements.txt
├── API.md                           # full API endpoint reference
└── README.md
```

## 5. Setup

```powershell
.venv\Scripts\activate
pip install -r requirements.txt
```

Key pinned dependencies: `fastapi==0.115.6`, `uvicorn[standard]==0.32.1`
(a newer `fastapi` release, 0.165.1, shipped a broken telemetry middleware
that 500'd on every request — pinned to a known-good version instead).

## 6. Running the pipeline

```powershell
python main.py --all        # EDA + model training + recommender build (default if no flag given)
python main.py --eda        # just EDA → outputs/plots, outputs/metrics
python main.py --train      # just the 5 rating-prediction models → outputs/models, outputs/metrics
python main.py --recommend  # just builds & saves the 3 recommenders → outputs/models
```

### 6.1 `src/data_prep.py`

- `load_raw()` — reads `data/course_data.xlsx`.
- `encode_categoricals()` — label-encodes `course_name`, `instructor`,
  `certification_offered`, `difficulty_level`, `study_material_available`.
- `build_feature_matrix()` — assembles the numeric + encoded-categorical
  feature matrix `X` and target `y = rating` used by `train_models.py`.
- `build_course_profile()` — aggregates the 100k rows down to one row per
  `course_id` (mode for categoricals, mean/sum for numerics), used as the
  item catalog for both recommenders.

### 6.2 `src/eda.py`

Generates and saves:

- `outputs/metrics/summary_stats.csv` — `df.describe()` across all columns
- `outputs/plots/rating_distribution.png`
- `outputs/plots/correlation_heatmap.png` — numeric features vs. `rating`
- `outputs/plots/rating_by_difficulty.png` — boxplot by difficulty level
- `outputs/plots/enrollment_vs_price.png` — scatter, colored by certification

### 6.3 `src/train_models.py` — 5 ML models

Trains and compares 5 regression models predicting `rating` from the other
course/learner features (80/20 train/test split, `StandardScaler`d
features):

| Model | Library |
|---|---|
| Linear Regression | scikit-learn |
| Random Forest Regressor | scikit-learn (`n_estimators=150, max_depth=12`) |
| Gradient Boosting Regressor | scikit-learn (`n_estimators=150, max_depth=4`) |
| XGBoost Regressor | xgboost (`tree_method="hist"`, CPU) |
| LightGBM Regressor | lightgbm (`num_leaves=31`) |

All hyperparameters are deliberately modest (shallow trees, moderate
estimator counts, `n_jobs=-1`) to keep training fast on a laptop CPU.

Only the **best model by RMSE** is persisted (the others are evaluated and
logged, not individually saved):

- `outputs/models/best_rating_model.joblib` — winning model
- `outputs/models/scaler.joblib`, `label_encoders.joblib`, `feature_cols.joblib` — preprocessing needed to reuse it
- `outputs/metrics/model_comparison.csv` — RMSE/MAE/R²/train time for all 5
- `outputs/metrics/best_model.json` — `{"best_model": ..., "rmse": ...}`

**Actual results from this dataset:**

| Model | RMSE | MAE | R² | Train time |
|---|---|---|---|---|
| Linear Regression | 0.7364 | 0.6045 | -0.0002 | 0.01s |
| Random Forest | 0.7366 | 0.6044 | -0.0008 | 5.14s |
| Gradient Boosting | 0.7371 | 0.6048 | -0.0020 | 22.67s |
| XGBoost | 0.7384 | 0.6054 | -0.0056 | 1.56s |
| LightGBM | 0.7388 | 0.6059 | -0.0068 | 0.37s |

**Winner: Linear Regression** (lowest RMSE) — see [§7](#7-important-finding-from-eda--modeling)
for why this "win" doesn't mean much here.

### 6.4 `src/recommender.py` — 3 recommenders

- **`ContentBasedRecommender`** — builds a text "soup" per course (name +
  instructor + difficulty + certification), vectorizes with `TfidfVectorizer`,
  blends in normalized numeric features (duration, price, feedback score),
  and ranks other courses by cosine similarity. `similar_courses(course_id, top_n)`.
- **`CollaborativeFilteringRecommender`** — builds a **sparse** user × course
  rating matrix (`scipy.sparse.csr_matrix`, avoiding a dense pivot table that
  would blow up memory at 43k users × 10k courses) and factorizes it with
  `TruncatedSVD` (20 latent factors) to predict scores for unseen courses.
  `recommend_for_user(user_id, top_n)` — automatically excludes courses the
  user already rated.
- **`HybridRecommender`** — takes the user's most recent course as a seed,
  blends its content-similarity scores with the CF model's predicted scores
  (default 50/50 weight, configurable via `content_weight`).
- **`ContentBasedRecommender.search_by_text(query, top_n, difficulty, max_price)`**
  — free-text search: reuses the same TF-IDF space as `similar_courses`, but
  transforms a user-typed description ("I want a beginner Python course")
  into the same vector space and ranks the catalog against it, with optional
  difficulty/price filters. Powers the frontend's "Describe It" tab and the
  `/recommend/search` API endpoint.

Saved to `outputs/models/content_model.joblib`, `cf_model.joblib`,
`hybrid_model.joblib`.

**Edge cases handled and tested:**
- Unknown `course_id` / `user_id` → clean `ValueError` → API returns `404`
- User with only 1 rating → hybrid model falls back to CF-only recommendations
- `top_n` larger than the catalog → capped, no error
- CF recommendations never repeat a course the user already rated

## 7. Important finding from EDA / modeling

All 5 regression models trained on `rating` came back with **R² ≈ 0** (RMSE
≈ 0.74, barely better than guessing the mean every time). This means
`rating` has essentially **no learnable relationship** with the other
columns in this dataset.

Supporting evidence: a given `course_id` maps to **~8 different
`course_name` values** on average (and `course_name` only has 20 distinct
values total across 9,998 course IDs). This strongly suggests the dataset's
fields were generated largely independently/randomly rather than from a
consistent underlying course catalog with real signal.

**Practical implications:**
- The rating-prediction models here are correct and would pick up a real
  signal if one existed in the data — this is a property of the dataset,
  not a bug in the pipeline.
- The recommenders are still structurally sound (similarity and latent
  factors are computed correctly), but their recommendation *quality* is
  capped by the same lack of real signal in the underlying ratings.
- If you swap in a dataset where rating genuinely depends on course
  quality/instructor/etc., rerun `python main.py --all` — you should see R²
  and recommendation quality both improve.

## 8. Demo API (`app.py`)

Run directly — no separate server command needed:

```powershell
python app.py
```

This calls `uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)`
internally, so `python app.py` is enough; it still auto-reloads on file
changes just like running `uvicorn app:app --reload` would.

Open **http://127.0.0.1:8000/app/** for the frontend UI, or
**http://127.0.0.1:8000/docs** for interactive Swagger docs. Full endpoint
reference: [API.md](API.md).

| Endpoint | Description |
|---|---|
| `GET /` | HTML landing page with links |
| `GET /health` | Health check, used by the frontend's status indicator |
| `GET /recommend/search?query=...&top_n=10` | Free-text course search ("I want a beginner Python course") |
| `GET /recommend/content/{course_id}?top_n=10` | Courses similar to `course_id` |
| `GET /recommend/collaborative/{user_id}?top_n=10` | CF-based picks for `user_id` |
| `GET /recommend/hybrid/{user_id}?top_n=10` | Hybrid (content + CF) picks for `user_id` |
| `GET /api/models/comparison` | The 5-model comparison table, as JSON (feeds the dashboard chart) |
| `GET /api/courses/sample` / `GET /api/users/sample` | Random IDs, used by the frontend's "try random" buttons |

Example:

```powershell
curl "http://127.0.0.1:8000/recommend/hybrid/15796?top_n=5"
```

```json
{
  "user_id": 15796,
  "recommendations": [
    {
      "course_id": 131,
      "course_name": "Advanced Machine Learning",
      "instructor": "Charlotte King",
      "difficulty_level": "Beginner",
      "avg_rating": 4.23,
      "hybrid_score": 0.4999999738576800
    }
  ]
}
```

An unknown ID returns a clean error instead of a crash:

```powershell
curl "http://127.0.0.1:8000/recommend/content/999999"
# → 404 {"detail": "course_id 999999 not found"}
```

## 9. Frontend (`frontend/`)

A dark/light-themed vanilla HTML/CSS/JS dashboard, served by `app.py` at
`/app` (same-origin, so no CORS setup is needed to use it):

- **Dashboard** — live stats, a Chart.js bar chart of the 5-model RMSE
  comparison (pulled from `/api/models/comparison`), and the dataset-signal
  finding from §7.
- **Describe It** — free-text search: type what you want in plain words
  (or click a topic chip), optionally filter by difficulty/max price, and
  get matching courses from `/recommend/search`.
- **Content-Based** — look up courses similar to a given `course_id`.
- **Collaborative** — latent-factor picks for a given `user_id`.
- **Hybrid** — blended picks for a given `user_id`.

All three ID-based tabs have a "try random" button (backed by
`/api/courses/sample` / `/api/users/sample`) so you don't need to look up
IDs manually.

## 10. Notebooks (`notebooks/`)

Interactive, already-executed companions to the `src/` pipeline — see
[notebooks/README.md](notebooks/README.md) for details. Covers the same EDA,
model comparison, and recommender demos as the scripts, with markdown
commentary and inline charts.

## 11. Outputs reference

- `outputs/plots/` — `rating_distribution.png`, `correlation_heatmap.png`, `rating_by_difficulty.png`, `enrollment_vs_price.png`
- `outputs/metrics/` — `summary_stats.csv`, `model_comparison.csv`, `best_model.json`
- `outputs/models/` — `best_rating_model.joblib`, `scaler.joblib`, `label_encoders.joblib`, `feature_cols.joblib`, `content_model.joblib`, `cf_model.joblib`, `hybrid_model.joblib`

## 12. Possible next steps

- Persist all 5 trained models individually (not just the winner) if you
  want to load/compare any of them later rather than just the champion.
- Replace or augment this dataset with one where `rating` has real signal,
  to see the model comparison actually differentiate.
- Add a `/predict/rating` endpoint exposing `best_rating_model.joblib` for
  on-demand rating prediction.
- Swap `TruncatedSVD` for an explicit matrix-factorization library (e.g.
  `surprise`'s SVD with bias terms) if richer collaborative filtering is
  needed later.
