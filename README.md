📘 E-Commerce Sales Forecasting using Neural Networks (MLP)

End-to-End Machine Learning Pipeline | Time-Series Forecasting | Python | scikit-learn

This project builds a complete forecasting pipeline to predict daily e-commerce sales using a Neural Network (MLP), along with baselines, engineered features, EDA, and evaluation plots.
It follows all requirements of the assignment, including:

Data preprocessing

Exploratory Data Analysis

Lag & rolling window feature engineering

Time-aware train/val/test split

Baseline models (Naive, Ridge Regression)

Hyperparameter tuning using TimeSeriesSplit

Final MLP regressor

Evaluation on hold-out test data

Exported metrics and figures for PPT/report

📂 Dataset

This project uses the Kaggle dataset:
➡️ E-Commerce Sales Prediction Dataset
https://www.kaggle.com/datasets/nevildhinoja/e-commerce-sales-prediction-dataset

The dataset includes:

Date

Product_Category

Customer_Segment

Price

Discount

Marketing_Spend

Units_Sold (target variable)

🚀 Project Features
✔ Complete E2E ML Pipeline

Train, validate, evaluate, and generate plots in one script.

✔ Time-Series Aware

No data leakage — chronological split, lag features, rolling mean features.

✔ Baselines

Naive (lag-1)

Ridge Regression

✔ MLP Neural Network

StandardScaler + OneHotEncoder

GridSearchCV with TimeSeriesSplit

Hidden-layer tuning

Learning rate & regularization tuning

✔ Automatic Plot Generation

Saved under the figures/ directory:

pred_vs_actual.png

residuals_hist.png

res_vs_pred.png

eda_trend.png

eda_histograms.png

eda_categories.png

✔ Clean Output Summary

All metrics saved to:

figures/summary_metrics.csv

🧠 Modeling Approach
1. Baseline Models
Naive Forecasting

Predicts yesterday’s sales as today’s.
Used to check whether ML adds value.

Ridge Regression

Fast linear baseline using dummy-encoded features.

2. Neural Network (MLP)

Final model is an MLPRegressor wrapped in a scikit-learn Pipeline:

Preprocessing:

Numeric → StandardScaler

Categorical → OneHotEncoder

Model: Multi-Layer Perceptron

Hyperparameters tuned:

Parameter	Values
Hidden Layers	(32,), (64,)
Alpha (L2)	1e-4, 1e-3
Learning Rate	1e-3
Max Iter	300, 500

Cross-validation:
Uses TimeSeriesSplit(n_splits=5) for temporal consistency.

📊 Evaluation Metrics

The project computes the following metrics:

MAE – Mean Absolute Error

RMSE – Root Mean Squared Error

R² Score

MAPE (%)

All metrics are saved in:

figures/summary_metrics.csv

🛠 Project Structure
ecommerce-sales-prediction/
│
├── data/
│   ├── raw/
│   │   └── Ecommerce_Sales_Prediction_Dataset.csv
│   └── processed/
│       └── processed_features.csv
│
├── figures/
│   ├── eda_trend.png
│   ├── eda_histograms.png
│   ├── eda_categories.png
│   ├── pred_vs_actual.png
│   ├── residuals_hist.png
│   ├── res_vs_pred.png
│   └── summary_metrics.csv
│
├── models/
│   └── best_model.joblib
│
├── src/
│   ├── main.py
│   ├── data_load.py
│   ├── features.py
│   ├── preprocess.py
│   ├── baselines.py
│   ├── model_mlp.py
│   ├── evaluate.py
│   └── eda.py
│
├── requirements.txt
├── .gitignore
└── README.md

▶️ How to Run the Project
1. Create & activate virtual environment
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.venv\Scripts\activate         # Windows
2. Install Dependencies
pip install -r requirements.txt

3. Run Full Pipeline (with EDA)
python src/main.py --data_path data/raw/Ecommerce_Sales_Prediction_Dataset.csv --run_eda

4. Run Pipeline Without EDA
python src/main.py --data_path data/raw/Ecommerce_Sales_Prediction_Dataset.csv

📈 Example Output Summary
Naive val MAE: 8.033
Ridge val MAE: 5.758

MLP Test Performance:
MAE = 5.703
RMSE = 7.013
R2   = -0.056
MAPE = 20.40%

📑 Key Files Explained
🔹 main.py

Main orchestrator script — runs everything end-to-end.

🔹 features.py

Adds calendar, lag, and rolling window features.

🔹 preprocess.py

Builds preprocessing pipeline and performs time-based splitting.

🔹 model_mlp.py

Defines neural network model and hyperparameter search.

🔹 evaluate.py

Computes regression metrics & generates plots.

🔹 eda.py

Trend plots, histograms, category counts (with plt.show() included).

🧪 Reproducibility

All preprocessing & model selection steps are deterministic.

No data leakage (strict chronological split).

Hyperparameter tuning uses TimeSeriesSplit.

Final model saved as:

models/best_model.joblib

🙌 Acknowledgements

Dataset provided by:
Nevil Dhinoja – E-Commerce Sales Prediction Dataset (Kaggle)
https://www.kaggle.com/datasets/nevildhinoja/e-commerce-sales-prediction-dataset