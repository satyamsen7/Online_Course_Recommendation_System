"""Load and preprocess the course recommendation dataset."""
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "course_data.xlsx"

CATEGORICAL_COLS = [
    "course_name",
    "instructor",
    "certification_offered",
    "difficulty_level",
    "study_material_available",
]
NUMERIC_COLS = [
    "course_duration_hours",
    "enrollment_numbers",
    "course_price",
    "feedback_score",
    "time_spent_hours",
    "previous_courses_taken",
]
TARGET_COL = "rating"


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    df = df.copy()
    encoders: dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        encoders[col] = le
    return df, encoders


def build_feature_matrix(df: pd.DataFrame):
    """Return X (features) and y (rating) ready for modelling."""
    encoded_cols = [c + "_enc" for c in CATEGORICAL_COLS]
    feature_cols = NUMERIC_COLS + encoded_cols
    X = df[feature_cols]
    y = df[TARGET_COL]
    return X, y, feature_cols


def build_course_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate rows into one profile per course_id for content-based filtering."""
    agg = df.groupby("course_id").agg(
        course_name=("course_name", lambda s: s.mode().iat[0]),
        instructor=("instructor", lambda s: s.mode().iat[0]),
        difficulty_level=("difficulty_level", lambda s: s.mode().iat[0]),
        certification_offered=("certification_offered", lambda s: s.mode().iat[0]),
        study_material_available=("study_material_available", lambda s: s.mode().iat[0]),
        course_duration_hours=("course_duration_hours", "mean"),
        course_price=("course_price", "mean"),
        avg_rating=("rating", "mean"),
        avg_feedback_score=("feedback_score", "mean"),
        enrollment_numbers=("enrollment_numbers", "sum"),
    ).reset_index()
    return agg


if __name__ == "__main__":
    data = load_raw()
    print(data.shape)
    print(data.head())
