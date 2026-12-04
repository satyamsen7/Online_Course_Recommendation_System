"""Train and compare 5 ML models that predict a course rating from its features.

Hardware target: Ryzen 5 5600H / 16GB RAM / GTX 1650 (4GB).
All models here are lightweight, CPU-only tree/linear models — this dataset
(100k rows, 14 columns) does not need a GPU or deep learning, so we avoid
them to keep training fast and memory-light.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from data_prep import build_feature_matrix, encode_categoricals, load_raw

MODELS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"
METRICS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "metrics"

RANDOM_STATE = 42


def get_models() -> dict:
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=150, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08, random_state=RANDOM_STATE
        ),
        "xgboost": XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.08,
            tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=250, max_depth=-1, num_leaves=31, learning_rate=0.08,
            n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        ),
    }


def evaluate(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def train_all() -> pd.DataFrame:
    df = load_raw()
    df_enc, encoders = encode_categoricals(df)
    X, y, feature_cols = build_feature_matrix(df_enc)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []
    best_name, best_rmse, best_model = None, float("inf"), None

    for name, model in get_models().items():
        start = time.time()
        # Linear model benefits from scaled features; tree models are scale-invariant
        # but using the same scaled input keeps the pipeline simple and consistent.
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        elapsed = time.time() - start

        metrics = evaluate(y_test, preds)
        metrics.update({"model": name, "train_seconds": round(elapsed, 2)})
        results.append(metrics)
        print(f"{name}: RMSE={metrics['rmse']:.4f} MAE={metrics['mae']:.4f} "
              f"R2={metrics['r2']:.4f} ({elapsed:.1f}s)")

        if metrics["rmse"] < best_rmse:
            best_rmse, best_name, best_model = metrics["rmse"], name, model

    results_df = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
    results_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    # Persist best model + preprocessing artifacts needed to reuse it.
    joblib.dump(best_model, MODELS_DIR / "best_rating_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(encoders, MODELS_DIR / "label_encoders.joblib")
    joblib.dump(feature_cols, MODELS_DIR / "feature_cols.joblib")

    with open(METRICS_DIR / "best_model.json", "w") as f:
        json.dump({"best_model": best_name, "rmse": best_rmse}, f, indent=2)

    print(f"\nBest model: {best_name} (RMSE={best_rmse:.4f}) saved to {MODELS_DIR}")
    return results_df


if __name__ == "__main__":
    train_all()
