# API Reference

FastAPI service exposing the course recommendation engine as JSON endpoints.

## Starting the server

```powershell
.venv\Scripts\activate
python app.py
```

Starts at **http://127.0.0.1:8000** with auto-reload enabled (edits to `app.py`
restart the server automatically). Interactive Swagger docs are available at:

- **http://127.0.0.1:8000/docs** — try requests directly from the browser

> Requires the `.joblib` recommenders in `outputs/models/` to already exist.
> If missing, run `python main.py --recommend` (or `--all`) first.

---

## Endpoints

### `GET /`

Landing page with links to the available endpoints. Returns HTML.

```powershell
curl http://127.0.0.1:8000/
```

---

### `GET /recommend/search`

Free-text course search: describe what you want in plain words (e.g. "I
want a beginner-friendly Python course") and get back the best-matching
courses, ranked by cosine similarity against the same TF-IDF space used for
content-based recommendations. Optional difficulty and max-price filters.

**Query parameters**

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `query` | string | yes | — | Free-text description of what you're looking for |
| `top_n` | int | no | 10 | How many recommendations to return |
| `difficulty` | string | no | — | `Beginner` / `Intermediate` / `Advanced` |
| `max_price` | float | no | — | Only return courses at or under this price |

**Example request**

```powershell
curl -G "http://127.0.0.1:8000/recommend/search" \
  --data-urlencode "query=I want a beginner-friendly course to learn Python programming" \
  --data-urlencode "top_n=3"
```

**Example response (200 OK)**

```json
{
  "query": "I want a beginner-friendly course to learn Python programming",
  "recommendations": [
    {
      "course_id": 6829,
      "course_name": "Python for Beginners",
      "instructor": "Alexander Young",
      "difficulty_level": "Beginner",
      "course_price": 224.16,
      "avg_rating": 4.14,
      "match_score": 0.6021515294705575
    }
  ]
}
```

**Error (400)** — empty query:

```json
{ "detail": "query must not be empty" }
```

No matches (e.g. a gibberish query, or filters too strict) return `200` with
an empty `recommendations` list rather than an error.

---

### `GET /recommend/content/{course_id}`

Content-based recommendations: other courses most similar to `course_id`,
ranked by cosine similarity over course name, instructor, difficulty,
certification, and normalized duration/price/feedback score.

**Path parameters**

| Name | Type | Required | Description |
|---|---|---|---|
| `course_id` | int | yes | A course ID from the dataset |

**Query parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `top_n` | int | 10 | How many recommendations to return |

**Example request**

```powershell
curl "http://127.0.0.1:8000/recommend/content/1?top_n=3"
```

**Example response (200 OK)**

```json
{
  "course_id": 1,
  "recommendations": [
    {
      "course_id": 2001,
      "course_name": "Data Visualization with Tableau",
      "instructor": "Jessica Martinez",
      "difficulty_level": "Intermediate",
      "avg_rating": 3.95,
      "similarity_score": 0.9905648790100983
    },
    {
      "course_id": 7892,
      "course_name": "Data Visualization with Tableau",
      "instructor": "Jessica Martinez",
      "difficulty_level": "Intermediate",
      "avg_rating": 3.8066666666666666,
      "similarity_score": 0.9893577265049486
    }
  ]
}
```

**Error (404)** — unknown `course_id`:

```json
{ "detail": "course_id 999999 not found" }
```

---

### `GET /recommend/collaborative/{user_id}`

Collaborative-filtering recommendations: courses predicted to score highest
for this learner, based on latent factors learned from the full user×course
rating matrix (`TruncatedSVD`). Courses the user already rated are
automatically excluded.

**Path parameters**

| Name | Type | Required | Description |
|---|---|---|---|
| `user_id` | int | yes | A user ID from the dataset |

**Query parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `top_n` | int | 10 | How many recommendations to return |

**Example request**

```powershell
curl "http://127.0.0.1:8000/recommend/collaborative/15796?top_n=3"
```

**Example response (200 OK)**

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
      "predicted_score": 0.023189094276017137
    }
  ]
}
```

**Error (404)** — unknown `user_id`:

```json
{ "detail": "user_id 999999999 not found" }
```

---

### `GET /recommend/hybrid/{user_id}`

Hybrid recommendations: blends the user's collaborative-filtering scores
with content similarity to their most recently rated course (50/50 weight
by default). Falls back to collaborative-filtering-only results if the user
has just one rating.

**Path parameters**

| Name | Type | Required | Description |
|---|---|---|---|
| `user_id` | int | yes | A user ID from the dataset |

**Query parameters**

| Name | Type | Default | Description |
|---|---|---|---|
| `top_n` | int | 10 | How many recommendations to return |

**Example request**

```powershell
curl "http://127.0.0.1:8000/recommend/hybrid/15796?top_n=3"
```

**Example response (200 OK)**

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
      "hybrid_score": 0.49999997385768
    }
  ]
}
```

**Error (404)** — unknown `user_id`:

```json
{ "detail": "user_id 999999999 not found" }
```

---

## Finding valid IDs to test with

```powershell
python -c "
import pandas as pd
df = pd.read_excel('data/course_data.xlsx')
print('Sample course_ids:', df['course_id'].sample(5).tolist())
print('Sample user_ids:', df['user_id'].sample(5).tolist())
"
```

## Calling it from Python

```python
import requests

resp = requests.get(
    "http://127.0.0.1:8000/recommend/hybrid/15796",
    params={"top_n": 5},
)
resp.raise_for_status()
print(resp.json())
```

## Notes

- All endpoints are `GET`-only, read-only, and side-effect free.
- Responses are plain JSON — no auth, no rate limiting (local dev tool, not
  hardened for public deployment).
- Recommendation quality is capped by the dataset itself having no real
  learnable signal in `rating` — see `README.md` §7. The API and models work
  correctly; the input data is the limiting factor.
