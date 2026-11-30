"""Training, evaluation, and artifact export pipeline for Cricket Score Prediction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CricketDataset.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

CATEGORICAL_FEATURES = ["batting_team", "bowling_team", "city"]
NUMERICAL_FEATURES = [
    "current_score",
    "pp",
    "balls_left",
    "wickets_left",
    "crr",
    "Top_Order",
    "Middle_Order",
    "Lower_Order",
    "Tail",
    "Pressure",
    "Aggression_Mode",
    "last_five",
    "Death_Overs",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COL = "runs_x"


def load_and_clean_data(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load dataset, drop index leakage column, and construct innings group IDs."""
    df = pd.read_csv(data_path)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    missing = set(ALL_FEATURES + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df[ALL_FEATURES + [TARGET_COL]].dropna().reset_index(drop=True)
    # Reconstruct match-innings groups to prevent ball-by-ball leakage across splits
    groups = df.groupby(["batting_team", "bowling_team", "city", TARGET_COL]).ngroup()
    return df, groups


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric scaling and one-hot encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def evaluate_predictions(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics for model comparison."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 3), "mae": round(mae, 3), "r2": round(r2, 4)}


def get_candidate_models() -> dict[str, Any]:
    """Return candidate regression estimators to benchmark."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=10,
            n_jobs=1,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=45,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=42,
        ),
    }


def train_and_save(
    data_path: Path = DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Train candidate models with group splitting, evaluate, and persist best artifacts."""
    df, groups = load_and_clean_data(data_path)
    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    gkf = GroupKFold(n_splits=3)
    comparison_rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for name, estimator in get_candidate_models().items():
        print(f"Training {name}...", flush=True)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=gkf,
            groups=groups_train,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred)

        comparison_rows.append(
            {
                "model": name,
                "cv_rmse": round(float(-cv_scores.mean()), 3),
                "test_rmse": metrics["rmse"],
                "test_mae": metrics["mae"],
                "test_r2": metrics["r2"],
            }
        )
        fitted_pipelines[name] = pipeline
        test_predictions[name] = y_pred

    comparison_rows.sort(key=lambda row: row["test_rmse"])
    best_model_name = comparison_rows[0]["model"]
    best_pipeline = fitted_pipelines[best_model_name]
    best_y_pred = test_predictions[best_model_name]

    # Train 10th and 90th percentile quantile models for an 80% prediction interval
    lower_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.10,
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=30,
                    l2_regularization=2.0,
                    random_state=42,
                ),
            ),
        ]
    )
    upper_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.90,
                    max_iter=250,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=30,
                    l2_regularization=2.0,
                    random_state=42,
                ),
            ),
        ]
    )
    lower_pipeline.fit(X_train, y_train)
    upper_pipeline.fit(X_train, y_train)

    # Permutation importance on original columns (interpretable at feature level)
    sample_n = min(3000, len(X_test))
    X_imp = X_test.iloc[:sample_n]
    y_imp = y_test.iloc[:sample_n]
    perm = permutation_importance(
        best_pipeline,
        X_imp,
        y_imp,
        n_repeats=5,
        random_state=42,
        scoring="neg_root_mean_squared_error",
    )
    feature_importance = sorted(
        [
            {
                "feature": col,
                "importance_rmse": round(float(mean), 3),
                "std": round(float(std), 3),
            }
            for col, mean, std in zip(
                ALL_FEATURES, perm.importances_mean, perm.importances_std
            )
        ],
        key=lambda item: item["importance_rmse"],
        reverse=True,
    )

    # Downsample test residuals for lightweight interactive plotting in Streamlit
    rng = np.random.default_rng(42)
    plot_n = min(1500, len(y_test))
    plot_idx = rng.choice(len(y_test), size=plot_n, replace=False)
    eval_sample = {
        "actual": [int(v) for v in y_test.to_numpy()[plot_idx]],
        "predicted": [round(float(v), 2) for v in best_y_pred[plot_idx]],
    }

    metadata = {
        "best_model": best_model_name,
        "dataset_rows": int(len(df)),
        "unique_innings_groups": int(groups.nunique()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_innings": int(groups_train.nunique()),
        "test_innings": int(groups.iloc[test_idx].nunique()),
        "teams": sorted(df["batting_team"].unique().tolist()),
        "cities": sorted(df["city"].unique().tolist()),
        "target_stats": {
            "min": int(y.min()),
            "median": float(y.median()),
            "mean": round(float(y.mean()), 2),
            "max": int(y.max()),
        },
        "model_comparison": comparison_rows,
        "feature_importance": feature_importance,
        "eval_sample": eval_sample,
    }

    bundle = {
        "best_model_name": best_model_name,
        "pipeline": best_pipeline,
        "lower_pipeline": lower_pipeline,
        "upper_pipeline": upper_pipeline,
        "features": ALL_FEATURES,
        "teams": metadata["teams"],
        "cities": metadata["cities"],
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifacts_dir / "model_bundle.joblib", compress=3)
    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {"bundle": bundle, "metadata": metadata}


if __name__ == "__main__":
    result = train_and_save()
    meta = result["metadata"]
    print(f"Best model: {meta['best_model']}")
    print(
        f"Split: {meta['train_rows']} train ({meta['train_innings']} innings) | "
        f"{meta['test_rows']} test ({meta['test_innings']} innings)"
    )
    print("\nModel Comparison (Group-Split Evaluation):")
    print(pd.DataFrame(meta["model_comparison"]).to_string(index=False))
