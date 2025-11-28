"""
main.py
Orchestrates the pipeline end-to-end.
"""

import argparse
import pandas as pd
import numpy as np
import os
import joblib
import warnings
from sklearn.exceptions import ConvergenceWarning

# local modules
from data_load import load_sales_csv
from eda import run_eda
from features import build_features, drop_initial_na_rows
from preprocess import temporal_train_val_test_split, build_preprocessor
from baselines import naive_lag_predict, ridge_baseline
from model_mlp import build_pipeline, grid_search_time_series
from evaluate import regression_metrics, plot_pred_vs_actual, plot_residuals_hist, plot_residuals_vs_pred

# suppress MLP convergence warnings to reduce noisy output (optional)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--date_col", default="Date")
    parser.add_argument("--target_col", default="Units_Sold")
    parser.add_argument("--freq", default="D")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--run_eda", action="store_true")
    return parser.parse_args()


def main(args):
    # 1) Load
    df = load_sales_csv(args.data_path, date_col=args.date_col, target_col=args.target_col, freq=args.freq, dayfirst=True)
    print(f"Loaded data with {len(df)} rows from {args.data_path}")

    # 2) Optional EDA
    numeric_cols = ["Price", "Discount", "Marketing_Spend"]
    cat_cols = ["Product_Category", "Customer_Segment"]
    if args.run_eda:
        run_eda(df, target_col=args.target_col,
                numeric_cols=[c for c in numeric_cols if c in df.columns],
                cat_cols=[c for c in cat_cols if c in df.columns])

    # 3) Feature engineering
    df_feat = build_features(df, target_col=args.target_col, lags=[1, 7, 14], windows=[7, 14, 28])

    # drop rows before lags/rolling stats valid
    required = [f"{args.target_col}_lag_1", f"{args.target_col}_roll_mean_7"]
    df_feat = drop_initial_na_rows(df_feat, required)

    # assemble feature list
    raw_numeric = [c for c in numeric_cols if c in df_feat.columns]
    categorical = [c for c in cat_cols if c in df_feat.columns]
    engineered = [c for c in df_feat.columns if ("lag" in c) or ("roll" in c) or (c in ["day_of_week", "is_weekend", "month", "week_of_year", "is_month_start", "is_month_end"])]
    feature_cols = raw_numeric + categorical + engineered

    df_model = df_feat[[args.target_col] + feature_cols].copy()
    os.makedirs("data/processed", exist_ok=True)
    df_model.to_csv("data/processed/processed_features.csv", index=False)

    # 4) Train/Val/Test split (chronological)
    train_df, val_df, test_df = temporal_train_val_test_split(df_model, val_size=args.val_size, test_size=args.test_size)
    print("Split sizes - Train: %d, Val: %d, Test: %d" % (len(train_df), len(val_df), len(test_df)))

    X_train = train_df[feature_cols]
    y_train = train_df[args.target_col]
    X_val = val_df[feature_cols]
    y_val = val_df[args.target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[args.target_col]

    # 5) Baselines
    naive = naive_lag_predict(y_train, y_val, horizon=args.horizon)
    print("Naive baseline (lag-%d) on validation: MAE=%.4f RMSE=%.4f R2=%.4f" % (args.horizon, naive["mae"], naive["rmse"], naive["r2"]))

    # Ridge baseline (safe: get_dummies + align + fillna)
    X_train_r = pd.get_dummies(X_train, drop_first=True).fillna(0)
    X_val_r = pd.get_dummies(X_val, drop_first=True).reindex(columns=X_train_r.columns, fill_value=0).fillna(0)
    ridge = ridge_baseline(X_train_r, y_train, X_val_r, y_val)
    print("Ridge baseline on validation: MAE=%.4f RMSE=%.4f R2=%.4f" % (ridge["mae"], ridge["rmse"], ridge["r2"]))

    # 6) Preprocessor + MLP pipeline
    categorical_cols = [c for c in categorical if c in feature_cols]
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    preprocessor = build_preprocessor(feature_cols, categorical=categorical_cols, numeric=numeric_cols)
    pipe = build_pipeline(preprocessor)

    # tighter, sensible grid to control run time
    param_grid = {
        "est__hidden_layer_sizes": [(32,), (64,)],
        "est__alpha": [1e-4, 1e-3],
        "est__learning_rate_init": [1e-3],
        "est__max_iter": [300, 500]
    }

    # 7) GridSearch with TimeSeriesSplit
    print("Starting GridSearchCV with TimeSeriesSplit on training set...")
    grid = grid_search_time_series(pipe, X_train, y_train, param_grid=param_grid, n_splits=5, verbose=2)
    print("Best params:", grid.best_params_)
    print("Best CV score (neg MAE):", grid.best_score_)
    best_pipeline = grid.best_estimator_

    # 8) Fit final model on train+val
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    print("Fitting final model on train+val...")
    best_pipeline.fit(X_train_val, y_train_val)

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_pipeline, "models/best_model.joblib")
    print("Saved best model to models/best_model.joblib")

    # 9) Evaluate on test
    y_pred_test = pd.Series(best_pipeline.predict(X_test), index=X_test.index)
    metrics = regression_metrics(y_test, y_pred_test)
    print("Test metrics:", metrics)

    # 10) Save + show plots
    os.makedirs("figures", exist_ok=True)
    plot_pred_vs_actual(y_test, y_pred_test, out_path="figures/pred_vs_actual.png")
    plot_residuals_hist(y_test, y_pred_test, out_path="figures/residuals_hist.png")
    plot_residuals_vs_pred(y_test, y_pred_test, out_path="figures/res_vs_pred.png")
    print("Saved figures to figures/")

    # Summary for README/PPT
    print("\nSummary:")
    print(f"Naive val MAE: {naive['mae']:.3f}")
    print(f"Ridge val MAE: {ridge['mae']:.3f}")
    print(f"Final Test MAE: {metrics['MAE']:.3f}, RMSE: {metrics['RMSE']:.3f}, R2: {metrics['R2']:.3f}, MAPE: {metrics['MAPE(%)']:.2f}%")

    # 11) Save final numbers to CSV for PPT convenience
    stats = {
        "model": ["naive", "ridge", "mlp_test"],
        "mae": [naive["mae"], ridge["mae"], metrics["MAE"]],
        "rmse": [naive["rmse"], ridge["rmse"], metrics["RMSE"]],
        "r2": [naive["r2"], ridge["r2"], metrics["R2"]],
        "mape": [None, None, metrics["MAPE(%)"]]
    }
    pd.DataFrame(stats).to_csv("figures/summary_metrics.csv", index=False)
    print("Saved summary_metrics.csv to figures/ -- use in PPT.")

if __name__ == "__main__":
    args = parse_args()
    main(args)
