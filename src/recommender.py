"""Course recommendation engine: content-based, collaborative filtering, and hybrid.

Kept lightweight on purpose (sparse matrices + TruncatedSVD, no deep learning)
so it runs comfortably on a CPU-only laptop (Ryzen 5 5600H, 16GB RAM).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from data_prep import build_course_profile, load_raw

MODELS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


class ContentBasedRecommender:
    """Recommends courses similar to a given course using a TF-IDF text profile
    (name + instructor + difficulty) blended with normalized numeric features."""

    def __init__(self, df: pd.DataFrame):
        self.profile = build_course_profile(df)
        self._initialize_text_search()

        numeric_cols = ["course_duration_hours", "course_price", "avg_feedback_score"]
        scaler = MinMaxScaler()
        numeric_matrix = scaler.fit_transform(self.profile[numeric_cols])

        self.feature_matrix = np.hstack([self.text_matrix.toarray(), numeric_matrix])
        self.similarity = cosine_similarity(self.feature_matrix)
        self.course_index = pd.Series(
            self.profile.index.values, index=self.profile["course_id"]
        )

    def _initialize_text_search(self) -> None:
        """Build the text-search state from the persisted course profile.

        Older saved models predate the text-search endpoint and therefore do
        not contain ``tfidf`` or ``text_matrix`` after being unpickled.
        Keeping this initialization separate lets those models serve search
        requests without requiring an immediate retrain.
        """
        soup = (
            self.profile["course_name"] + " "
            + self.profile["instructor"] + " "
            + self.profile["difficulty_level"] + " "
            + self.profile["certification_offered"]
        )
        self.tfidf = TfidfVectorizer(stop_words="english")
        self.text_matrix = self.tfidf.fit_transform(soup)

    def similar_courses(self, course_id: int, top_n: int = 10) -> pd.DataFrame:
        if course_id not in self.course_index:
            raise ValueError(f"course_id {course_id} not found")
        idx = self.course_index[course_id]
        scores = list(enumerate(self.similarity[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]
        result_idx = [s[0] for s in scores]
        result = self.profile.iloc[result_idx][
            ["course_id", "course_name", "instructor", "difficulty_level", "avg_rating"]
        ].copy()
        result["similarity_score"] = [s[1] for s in scores]
        return result.reset_index(drop=True)

    def search_by_text(
        self,
        query: str,
        top_n: int = 10,
        difficulty: str | None = None,
        max_price: float | None = None,
    ) -> pd.DataFrame:
        """Free-text course search: ranks the catalog by cosine similarity to
        the query against the same TF-IDF space used for course-to-course
        similarity, with optional difficulty/price filters."""
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")

        if not hasattr(self, "tfidf") or not hasattr(self, "text_matrix"):
            self._initialize_text_search()

        query_vec = self.tfidf.transform([query])
        scores = cosine_similarity(query_vec, self.text_matrix).ravel()

        mask = pd.Series(True, index=self.profile.index)
        if difficulty:
            mask &= self.profile["difficulty_level"].str.lower() == difficulty.strip().lower()
        if max_price is not None:
            mask &= self.profile["course_price"] <= max_price

        scores = np.where(mask.values, scores, -1.0)
        order = np.argsort(scores)[::-1][:top_n]
        order = [i for i in order if scores[i] > 0]

        result = self.profile.iloc[order][
            ["course_id", "course_name", "instructor", "difficulty_level", "course_price", "avg_rating"]
        ].copy()
        result["match_score"] = scores[order]
        return result.reset_index(drop=True)


class CollaborativeFilteringRecommender:
    """User-based latent factor recommender using TruncatedSVD on the sparse
    user x course rating matrix (memory-friendly vs. a dense pivot table)."""

    def __init__(self, df: pd.DataFrame, n_factors: int = 20):
        self.df = df
        self.user_ids = df["user_id"].astype("category")
        self.course_ids = df["course_id"].astype("category")

        self.user_cat = self.user_ids.cat.categories
        self.course_cat = self.course_ids.cat.categories

        rows = self.user_ids.cat.codes.values
        cols = self.course_ids.cat.codes.values
        vals = df["rating"].values

        n_users = len(self.user_cat)
        n_courses = len(self.course_cat)
        self.matrix = csr_matrix((vals, (rows, cols)), shape=(n_users, n_courses))

        n_factors = min(n_factors, min(self.matrix.shape) - 1)
        self.svd = TruncatedSVD(n_components=n_factors, random_state=42)
        self.user_factors = self.svd.fit_transform(self.matrix)
        self.course_factors = self.svd.components_.T

        self.predicted = self.user_factors @ self.course_factors.T

    def recommend_for_user(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        if user_id not in self.user_cat:
            raise ValueError(f"user_id {user_id} not found")
        user_pos = self.user_cat.get_loc(user_id)

        scores = self.predicted[user_pos]
        already_seen = set(self.matrix[user_pos].indices)

        ranked = np.argsort(scores)[::-1]
        picks = [i for i in ranked if i not in already_seen][:top_n]

        course_ids = self.course_cat[picks]
        profile = build_course_profile(self.df).set_index("course_id")
        result = profile.loc[course_ids, ["course_name", "instructor", "difficulty_level", "avg_rating"]].copy()
        result["predicted_score"] = scores[picks]
        return result.reset_index()


class HybridRecommender:
    """Blends content-based similarity and collaborative-filtering scores."""

    def __init__(self, df: pd.DataFrame, content_weight: float = 0.5):
        self.content_model = ContentBasedRecommender(df)
        self.cf_model = CollaborativeFilteringRecommender(df)
        self.content_weight = content_weight

    def recommend_for_user(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        cf_recs = self.cf_model.recommend_for_user(user_id, top_n=50)

        user_courses = self.cf_model.df.loc[
            self.cf_model.df["user_id"] == user_id, "course_id"
        ]
        if user_courses.empty:
            return cf_recs.head(top_n)
        seed_course = user_courses.iloc[-1]

        try:
            content_recs = self.content_model.similar_courses(seed_course, top_n=50)
        except ValueError:
            return cf_recs.head(top_n)

        cf_recs["cf_score_norm"] = (cf_recs["predicted_score"] - cf_recs["predicted_score"].min()) / (
            cf_recs["predicted_score"].max() - cf_recs["predicted_score"].min() + 1e-9
        )
        merged = cf_recs.merge(
            content_recs[["course_id", "similarity_score"]], on="course_id", how="left"
        ).fillna({"similarity_score": 0})

        merged["hybrid_score"] = (
            self.content_weight * merged["similarity_score"]
            + (1 - self.content_weight) * merged["cf_score_norm"]
        )
        merged = merged.sort_values("hybrid_score", ascending=False).head(top_n)
        return merged[
            ["course_id", "course_name", "instructor", "difficulty_level", "avg_rating", "hybrid_score"]
        ].reset_index(drop=True)


def build_and_save_recommenders() -> None:
    df = load_raw()
    content_model = ContentBasedRecommender(df)
    cf_model = CollaborativeFilteringRecommender(df)
    hybrid_model = HybridRecommender(df)

    joblib.dump(content_model, MODELS_DIR / "content_model.joblib")
    joblib.dump(cf_model, MODELS_DIR / "cf_model.joblib")
    joblib.dump(hybrid_model, MODELS_DIR / "hybrid_model.joblib")
    print(f"Recommenders saved to {MODELS_DIR}")


if __name__ == "__main__":
    build_and_save_recommenders()
