"""Streamlit application for T20 Cricket First-Innings Score Prediction."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from train import (
    ALL_FEATURES,
    DATA_PATH,
    METRICS_PATH,
    MODEL_BUNDLE_PATH,
    load_and_clean_data,
    train_and_save,
)


@st.cache_resource(show_spinner="Loading trained model artifacts...")
def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load persisted model bundle and evaluation metrics, training if missing."""
    if MODEL_BUNDLE_PATH.exists() and METRICS_PATH.exists():
        bundle = joblib.load(MODEL_BUNDLE_PATH)
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return bundle, metadata

    result = train_and_save()
    return result["bundle"], result["metadata"]


@st.cache_data(show_spinner=False)
def load_eda_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load cleaned dataset for exploratory charts."""
    df, _ = load_and_clean_data(data_path)
    return df


def derive_match_features(
    batting_team: str,
    bowling_team: str,
    city: str,
    current_score: int,
    overs_completed: int,
    balls_in_over: int,
    wickets_lost: int,
    last_five: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert intuitive match state inputs into the exact model feature schema."""
    balls_bowled = overs_completed * 6 + balls_in_over
    balls_left = max(0, 120 - balls_bowled)
    wickets_left = max(0, 10 - wickets_lost)
    crr = (current_score * 6 / balls_bowled) if balls_bowled > 0 else 0.0

    pp = 1 if balls_left >= 84 else 0
    death_overs = 1 if balls_left <= 29 else 0

    top_order = 1 if wickets_left >= 9 else 0
    middle_order = 1 if wickets_left in (7, 8) else 0
    lower_order = 1 if wickets_left in (5, 6) else 0
    tail = 1 if wickets_left <= 4 else 0

    pressure = 1 if crr <= 7.0 else 0
    aggression_mode = 1 if last_five >= 45 else 0

    feature_row = {
        "batting_team": batting_team,
        "bowling_team": bowling_team,
        "city": city,
        "current_score": current_score,
        "pp": pp,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "crr": round(crr, 4),
        "Top_Order": top_order,
        "Middle_Order": middle_order,
        "Lower_Order": lower_order,
        "Tail": tail,
        "Pressure": pressure,
        "Aggression_Mode": aggression_mode,
        "last_five": float(last_five),
        "Death_Overs": death_overs,
    }

    if pp == 1:
        phase = "Powerplay"
    elif death_overs == 1:
        phase = "Death Overs"
    else:
        phase = "Middle Overs"

    if top_order:
        order_tier = "Top Order (9-10 wkts left)"
    elif middle_order:
        order_tier = "Middle Order (7-8 wkts left)"
    elif lower_order:
        order_tier = "Lower Order (5-6 wkts left)"
    else:
        order_tier = "Tail (0-4 wkts left)"

    context = {
        "balls_bowled": balls_bowled,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "crr": crr,
        "phase": phase,
        "order_tier": order_tier,
        "pressure": bool(pressure),
        "aggression_mode": bool(aggression_mode),
    }
    return feature_row, context


def predict_with_interval(
    bundle: dict[str, Any], feature_row: dict[str, Any]
) -> tuple[int, int, int]:
    """Predict point estimate and 80% quantile interval, enforcing match floor."""
    input_df = pd.DataFrame([feature_row], columns=bundle["features"])
    current_score = int(feature_row["current_score"])

    point_raw = float(bundle["pipeline"].predict(input_df)[0])
    low_raw = float(bundle["lower_pipeline"].predict(input_df)[0])
    high_raw = float(bundle["upper_pipeline"].predict(input_df)[0])

    point = max(current_score, round(point_raw))
    low = max(current_score, min(point, round(low_raw)))
    high = max(point, round(high_raw))
    return point, low, high


def render_sidebar(teams: list[str], cities: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Render sidebar controls and return derived feature row + readable context."""
    st.sidebar.header("Match Situation")

    default_bat = teams.index("India") if "India" in teams else 0
    default_bowl = teams.index("Australia") if "Australia" in teams else min(1, len(teams) - 1)
    default_city = cities.index("Mumbai") if "Mumbai" in cities else 0

    batting_team = st.sidebar.selectbox("Batting Team", teams, index=default_bat)
    bowling_team = st.sidebar.selectbox("Bowling Team", teams, index=default_bowl)
    city = st.sidebar.selectbox("Venue City", cities, index=default_city)

    col_ov, col_b = st.sidebar.columns(2)
    overs_completed = col_ov.number_input("Overs Completed", min_value=5, max_value=19, value=12, step=1)
    balls_in_over = col_b.number_input("Balls in Over", min_value=0, max_value=5, value=0, step=1)

    current_score = st.sidebar.number_input("Current Score", min_value=0, max_value=300, value=105, step=1)
    wickets_lost = st.sidebar.slider("Wickets Lost", min_value=0, max_value=10, value=3)
    last_five = st.sidebar.number_input(
        "Runs in Last 5 Overs",
        min_value=0,
        max_value=150,
        value=min(42, current_score),
        step=1,
    )

    feature_row, context = derive_match_features(
        batting_team=batting_team,
        bowling_team=bowling_team,
        city=city,
        current_score=int(current_score),
        overs_completed=int(overs_completed),
        balls_in_over=int(balls_in_over),
        wickets_lost=int(wickets_lost),
        last_five=int(last_five),
    )

    st.sidebar.divider()
    st.sidebar.subheader("Auto-Derived Context")
    st.sidebar.caption(
        f"**Balls Left:** {context['balls_left']} | **Wickets Left:** {context['wickets_left']}  \n"
        f"**Current Run Rate:** {context['crr']:.2f}  \n"
        f"**Phase:** {context['phase']}  \n"
        f"**Lineup:** {context['order_tier']}"
    )
    return feature_row, context


def main() -> None:
    st.set_page_config(
        page_title="CricForecast | T20 Score & Uncertainty Predictor",
        page_icon="🏏",
        layout="wide",
    )
    bundle, metadata = load_artifacts()
    teams: list[str] = metadata["teams"]
    cities: list[str] = metadata["cities"]

    st.title("CricForecast: T20 Score & Uncertainty Predictor")
    st.caption(
        f"Trained on {metadata['dataset_rows']:,} ball-by-ball records across "
        f"{metadata['unique_innings_groups']} innings using match-grouped train/test splitting "
        "to prevent data leakage."
    )

    best_row = next(
        row for row in metadata["model_comparison"] if row["model"] == metadata["best_model"]
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected Model", metadata["best_model"])
    k2.metric("Test RMSE", f"{best_row['test_rmse']:.2f} runs")
    k3.metric("Test MAE", f"{best_row['test_mae']:.2f} runs")
    k4.metric("Test R²", f"{best_row['test_r2']:.3f}")

    feature_row, context = render_sidebar(teams, cities)

    tab_pred, tab_eval, tab_eda = st.tabs(
        ["Score Prediction", "Model Benchmark & Explainability", "Dataset EDA"]
    )

    with tab_pred:
        if feature_row["batting_team"] == feature_row["bowling_team"]:
            st.warning("Batting team and bowling team are identical. Choose two different teams.")
        if feature_row["last_five"] > feature_row["current_score"]:
            st.warning("Runs in the last 5 overs exceeds the current score.")

        point, low, high = predict_with_interval(bundle, feature_row)
        additional_runs = point - int(feature_row["current_score"])
        proj_rr = (additional_runs * 6 / context["balls_left"]) if context["balls_left"] > 0 else 0.0

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Final Score", f"{point} runs", delta=f"+{additional_runs} remaining")
        c2.metric("80% Prediction Interval", f"{low} – {high} runs")
        c3.metric("Projected Finish Run Rate", f"{proj_rr:.2f} RPO")

        st.subheader("Tactical State Summary")
        flags = {
            "Innings Phase": context["phase"],
            "Batting Order": context["order_tier"],
            "Pressure (CRR ≤ 7.0)": "Yes" if context["pressure"] else "No",
            "Aggression Mode (Last 5 ≥ 45)": "Yes" if context["aggression_mode"] else "No",
        }
        st.table(pd.DataFrame([flags]))

        st.subheader("What-If Sensitivity: Impact of Wickets Lost")
        scenarios = []
        for w_lost in range(0, 10):
            row_copy, _ = derive_match_features(
                batting_team=feature_row["batting_team"],
                bowling_team=feature_row["bowling_team"],
                city=feature_row["city"],
                current_score=int(feature_row["current_score"]),
                overs_completed=context["balls_bowled"] // 6,
                balls_in_over=context["balls_bowled"] % 6,
                wickets_lost=w_lost,
                last_five=int(feature_row["last_five"]),
            )
            p_w, l_w, h_w = predict_with_interval(bundle, row_copy)
            scenarios.append({"wickets_lost": w_lost, "predicted": p_w, "low": l_w, "high": h_w})
        scen_df = pd.DataFrame(scenarios)

        fig_whatif, ax_whatif = plt.subplots(figsize=(8, 3.2))
        ax_whatif.plot(scen_df["wickets_lost"], scen_df["predicted"], marker="o", label="Predicted Score")
        ax_whatif.fill_between(
            scen_df["wickets_lost"], scen_df["low"], scen_df["high"], alpha=0.2, label="80% Interval"
        )
        ax_whatif.axvline(10 - context["wickets_left"], color="crimson", linestyle="--", label="Current Wickets")
        ax_whatif.set_xlabel("Wickets Lost")
        ax_whatif.set_ylabel("Projected Final Score")
        ax_whatif.set_title("Projected Final Score vs. Wickets Lost (Holding Current State Constant)")
        ax_whatif.legend()
        ax_whatif.grid(alpha=0.25)
        st.pyplot(fig_whatif)
        plt.close(fig_whatif)

    with tab_eval:
        st.subheader("Model Benchmark (Match-Grouped Split)")
        comp_df = pd.DataFrame(metadata["model_comparison"]).copy()
        comp_df["cv_rmse"] = comp_df["cv_rmse"].apply(
            lambda v: "Unstable (collinear)" if v > 1000 else f"{v:.3f}"
        )
        comp_df = comp_df.rename(
            columns={
                "model": "Model",
                "cv_rmse": "3-Fold Group CV RMSE",
                "test_rmse": "Test RMSE (runs)",
                "test_mae": "Test MAE (runs)",
                "test_r2": "Test R²",
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        col_imp, col_scatter = st.columns(2)
        with col_imp:
            st.subheader("Permutation Feature Importance")
            imp_df = pd.DataFrame(metadata["feature_importance"]).head(10).iloc[::-1]
            fig_imp, ax_imp = plt.subplots(figsize=(6, 4.2))
            ax_imp.barh(imp_df["feature"], imp_df["importance_rmse"], xerr=imp_df["std"], color="#2b6cb0")
            ax_imp.set_xlabel("RMSE Increase When Shuffled (runs)")
            ax_imp.set_title("Top 10 Most Influential Features")
            ax_imp.grid(axis="x", alpha=0.25)
            st.pyplot(fig_imp)
            plt.close(fig_imp)

        with col_scatter:
            st.subheader("Actual vs. Predicted (Test Set Sample)")
            actual = np.array(metadata["eval_sample"]["actual"])
            predicted = np.array(metadata["eval_sample"]["predicted"])
            fig_sc, ax_sc = plt.subplots(figsize=(6, 4.2))
            ax_sc.scatter(actual, predicted, alpha=0.35, s=18)
            min_v, max_v = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
            ax_sc.plot([min_v, max_v], [min_v, max_v], "k--", lw=1.5, label="Ideal Fit")
            ax_sc.set_xlabel("Actual Final Score")
            ax_sc.set_ylabel("Predicted Final Score")
            ax_sc.set_title(f"{metadata['best_model']} Predictions vs. Actuals")
            ax_sc.legend()
            ax_sc.grid(alpha=0.25)
            st.pyplot(fig_sc)
            plt.close(fig_sc)

        st.subheader("Residual Error Distribution")
        residuals = actual - predicted
        fig_res, ax_res = plt.subplots(figsize=(8, 2.8))
        ax_res.hist(residuals, bins=35, color="#4a5568", edgecolor="white")
        ax_res.axvline(0, color="crimson", linestyle="--", lw=1.5)
        ax_res.set_xlabel("Prediction Error (Actual - Predicted Runs)")
        ax_res.set_ylabel("Count")
        ax_res.grid(alpha=0.25)
        st.pyplot(fig_res)
        plt.close(fig_res)

    with tab_eda:
        df_eda = load_eda_data()
        st.subheader("Dataset Snapshot & Target Distribution")
        e1, e2, e3 = st.columns(3)
        e1.metric("Total Rows", f"{len(df_eda):,}")
        e2.metric("Teams", str(len(teams)))
        e3.metric("Venues", str(len(cities)))

        col_hist, col_team = st.columns(2)
        with col_hist:
            fig_h, ax_h = plt.subplots(figsize=(6, 4))
            ax_h.hist(df_eda["runs_x"], bins=30, color="#2f855a", edgecolor="white")
            ax_h.set_xlabel("Final First-Innings Score (runs_x)")
            ax_h.set_ylabel("Number of Ball Snapshots")
            ax_h.set_title("Distribution of Final Scores")
            ax_h.grid(alpha=0.25)
            st.pyplot(fig_h)
            plt.close(fig_h)

        with col_team:
            team_avg = (
                df_eda.groupby("batting_team")["runs_x"]
                .mean()
                .sort_values(ascending=True)
            )
            fig_t, ax_t = plt.subplots(figsize=(6, 4))
            ax_t.barh(team_avg.index, team_avg.values, color="#3182ce")
            ax_t.set_xlabel("Mean Final Score")
            ax_t.set_title("Average First-Innings Score by Batting Team")
            ax_t.grid(axis="x", alpha=0.25)
            st.pyplot(fig_t)
            plt.close(fig_t)

        with st.expander("Preview Cleaned Training Columns"):
            st.dataframe(df_eda[ALL_FEATURES + ["runs_x"]].head(20), use_container_width=True)


if __name__ == "__main__":
    main()
