# CricForecast: T20 Score & Uncertainty Predictor

An end-to-end machine learning web application that predicts T20 cricket first-innings final scores and 80% prediction intervals from live match state inputs.

## Key Engineering Highlights

- **Leakage-Free Match-Level Splitting:** Reconstructs 464 distinct match innings (`batting_team`, `bowling_team`, `city`, `runs_x`) from 43,183 ball-by-ball snapshots and evaluates models using `GroupShuffleSplit` (371 train innings / 93 held-out test innings) and 3-fold `GroupKFold` cross-validation.
- **Scikit-Learn Preprocessing Pipeline:** Replaces ad-hoc `pd.get_dummies` encoding with a reproducible `ColumnTransformer` (`StandardScaler` for numeric features, `OneHotEncoder(handle_unknown="ignore")` for teams and venues) and drops the raw CSV index column (`Unnamed: 0`).
- **Multi-Model Benchmarking:** Compares `LinearRegression`, `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` on held-out innings.
- **Uncertainty Estimation:** Trains 10th and 90th percentile `HistGradientBoostingRegressor` quantile models to surface an 80% predicted score range alongside the point prediction.
- **Explainability & Interactive What-If Analysis:** Displays permutation feature importance, residual distributions, actual-vs-predicted diagnostics, and real-time sensitivity curves as wickets fall.
- **Consistent Domain Feature Derivation:** Automatically derives `crr`, `pp`, `Death_Overs`, `Top_Order`/`Middle_Order`/`Lower_Order`/`Tail`, `Pressure`, and `Aggression_Mode` from intuitive match inputs instead of exposing contradictory manual toggles.

## Model Benchmark (Held-Out Match Innings)

| Model | 3-Fold Group CV RMSE | Test RMSE (runs) | Test MAE (runs) | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression** | **22.12** | **17.36** | **13.19** | **0.700** |
| Linear Regression | Unstable (multicollinear OHE) | 17.43 | 13.24 | 0.697 |
| Random Forest | 22.18 | 19.11 | 14.34 | 0.636 |
| HistGradientBoosting | 23.79 | 19.63 | 14.92 | 0.616 |

## Project Structure

```text
├── CricketDataset.csv       # 43,183 ball-by-ball T20 innings snapshots
├── train.py                 # Group-split training, benchmarking, quantile models & artifact export
├── InternProject.py         # Cached Streamlit web app (prediction, explainability, EDA)
├── artifacts/
│   ├── model_bundle.joblib  # Persisted best pipeline + quantile interval pipelines
│   └── metrics.json         # Evaluation metrics, feature importances & test sample diagnostics
└── requirements.txt
```

## Setup & Usage

1. Install dependencies (or activate the existing `.venv`):
   ```powershell
   pip install -r requirements.txt
   ```
2. *(Optional)* Re-run training and regenerate `artifacts/`:
   ```powershell
   python train.py
   ```
3. Launch the Streamlit application:
   ```powershell
   streamlit run InternProject.py
   ```
