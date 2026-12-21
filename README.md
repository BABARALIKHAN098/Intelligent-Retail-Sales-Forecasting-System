
# RetailIQ — End-to-End Retail Demand Forecasting System

## Project Overview

RetailIQ is an end-to-end Machine Learning project designed to forecast future retail product sales using historical sales data, product prices, seasonal patterns, holidays, and special events.

The project aims to help retail businesses make data-driven inventory decisions, reduce operational costs, and improve product availability.

Beyond model development, this project focuses on building a scalable, modular, and production-ready ML system using MLOps best practices.

## Problem Statement

Retail businesses manage thousands of products across multiple stores. Accurately predicting future product demand is challenging due to changing customer behavior, seasonal trends, pricing fluctuations, and special events.

Inaccurate demand forecasting can lead to:

- **Overstocking:** Excess inventory and increased storage costs.
- **Understocking:** Product shortages and lost sales opportunities.
- **Financial Losses:** Unsold inventory and inefficient resource allocation.
- **Poor Inventory Planning:** Difficulty determining future stock requirements.
- **Customer Dissatisfaction:** Unavailability of products when customers need them.

### Proposed Solution

Develop an end-to-end Machine Learning system capable of forecasting daily product sales for the next 28 days across multiple retail stores, enabling businesses to make more informed inventory planning decisions.

## Dataset Description

This project uses the M5 Forecasting – Accuracy dataset, which contains historical Walmart retail sales data from 2011 to 2016.

**Dataset Source:** [Kaggle — M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

### Dataset Statistics

| Attribute | Description |
|---|---|
| Data Source | Walmart |
| Unique Products | 3,049 |
| Retail Stores | 10 |
| Product-Store Time Series | 30,490 |
| States | California, Texas, Wisconsin |
| Product Categories | Foods, Household, Hobbies |
| Historical Period | 2011–2016 |
| Forecast Horizon | 28 Days |
| Problem Type | Time-Series Forecasting / Regression |

### Dataset Files

| File Name | Description |
|---|---|
| `sales_train_validation.csv` | Historical daily product sales |
| `sales_train_evaluation.csv` | Extended historical sales data |
| `calendar.csv` | Calendar information, holidays, and special events |
| `sell_prices.csv` | Weekly product selling prices across stores |
| `sample_submission.csv` | Expected forecast submission format |

### Input Features

- Product ID
- Store ID
- State ID
- Category ID
- Department ID
- Historical daily sales
- Product selling prices
- Calendar information
- Holidays and special events
- SNAP program indicators
- Lag features
- Rolling statistics
- Seasonal features

### Target Variable

The target variable is the number of product units sold per day.

The model will forecast daily product sales for the next 28 days.

## Project Objectives

- Build an automated data ingestion pipeline.
- Implement data validation and quality checks.
- Perform exploratory data analysis (EDA).
- Develop a robust data preprocessing pipeline.
- Implement time-series feature engineering.
- Train and compare multiple Machine Learning models.
- Perform hyperparameter optimization.
- Prevent data leakage using time-based validation.
- Track experiments and model performance.
- Develop a modular training and prediction pipeline.
- Deploy the trained model through a REST API.
- Implement containerization and CI/CD.
- Monitor model performance and data drift.

## Planned Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Experiment Tracking | MLflow |
| API Development | FastAPI |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Version Control | Git, GitHub |
| Configuration Management | YAML |
| Testing | Pytest |

## Machine Learning Workflow

1. Data Ingestion
2. Data Validation
3. Exploratory Data Analysis
4. Data Transformation
5. Feature Engineering
6. Model Training
7. Hyperparameter Optimization
8. Model Evaluation
9. Prediction Pipeline
10. Model Deployment
11. Monitoring

## Evaluation Metrics

The forecasting models will be evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Weighted Root Mean Squared Scaled Error (WRMSSE)

## Expected Business Impact

- Improved demand forecasting.
- Better inventory planning.
- Reduced risk of overstocking and stock shortages.
- More informed retail business decisions.
- Improved operational efficiency.

## Project Scope and Limitations

The original dataset contains historical sales data rather than
actual inventory levels, supplier lead times, or unmet customer
demand. Inventory optimization is therefore considered a potential
extension requiring additional data or documented assumptions.

## Forecast training

Run `python -m pytest -q` for offline checks. The trainer tests use synthetic
series and mock remote calls. Run `python main.py` for the full pipeline.
The full pipeline creates a DagsHub run in the project configured in
`config/config.yaml`. Set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`
and `MLFLOW_TRACKING_PASSWORD` in the environment or the project-root
`.env`. Existing environment values take precedence.

The trainer stages at most 128 series per input batch in temporary Parquet
shards. It fits one store and category at a time, rejecting partitions above
the row limit in `params.yaml`. LightGBM bins a float32 matrix in a native
Dataset. XGBoost uses a QuantileDMatrix for histogram training. The seasonal
baseline reads the 28-day lag directly. Allow temporary disk space for the
staged predictors and memory for one partition, its encoded matrix and the
current estimator's working data.

The boosters learn category codes separately on each fitting window.
Unseen categories and missing history become NaN. Predictions are clipped
at zero. All training scores exclude the first 28 days per series, where
the baseline lacks history. Validation and holdout require complete coverage.
The lowest validation MAE wins, with ties settled alphabetically. The
winner is refitted through validation before the holdout is scored.

Use only a completed `artifacts/model_trainer/<snapshot>/<run>/training_report.json`.
Training and validation metrics describe selection. Test metrics describe
the saved refit. The trainer compares downloaded model files byte for byte
and checks predictions on the first three holdout rows per partition with
relative tolerance 1e-5 and absolute tolerance 1e-6. The report is published
after MLflow confirms successful closure. A failure report may include a
remote run ID for troubleshooting.

## Project Status

Currently under development.

## Author

**Babar Ali Khan**

BS Artificial Intelligence | Aspiring AI Engineer

[LinkedIn](https://www.linkedin.com/in/babar-ali-khan-ai-326343346/)
