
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
The full pipeline trains a model and creates linked training and evaluation
runs in the DagsHub project configured in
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

## Evaluate a saved forecast

To replay a completed training run without rebuilding features or fitting any
models, supply its local report path. Replace both placeholders with the
IDs from the saved run.

```powershell
.\venv\python.exe main.py --evaluate-report "artifacts/model_trainer/<snapshot>/<trainer_run>/training_report.json"
```

Keep the original feature parts, trainer folder and DagsHub credentials
available. The evaluator verifies the remote model against the local files,
replays the same 28-day holdout, and checks that the results agree with the
trainer. This is a reproducibility check on the original test window.
Each invocation creates one evaluation run linked to the finished trainer.

In MLflow, compare `model_mae` with `baseline_mae` and check
`mae_improvement_pct`. The baseline repeats sales from 28 days earlier.
Positive bias means overforecasting. See `horizon.json`, `slices.json` and
the plots for errors by day, store and category. Undefined ratios have a
reason in the JSON report and are omitted from numeric MLflow metrics.

| Decision | Meaning | Exit code |
|---|---|---|
| `diagnostic_only` | Sample replay. The full hierarchy is unavailable. | 0 |
| `accepted` | Full run with valid WRMSSE and strictly lower MAE meeting the minimum improvement in `params.yaml`. | 0 |
| `rejected` | Evaluation completed, but the full run missed a requirement. | 2 |
| Execution failure | Verification, inference or publication failed. | 1 |

After successful remote closure, read the local report at
`artifacts/model_evaluation/<snapshot>/<trainer_run>/<evaluation_run>/evaluation_report.json`.
Full-history scoring uses temporary disk space for daily aggregates across
12 hierarchy levels. Evaluation never automatically deploys a model.

## Local prediction API

Start the FastAPI service from the project root in the project environment.
This command serves the pinned local model without starting training or
contacting DagsHub.

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the endpoints.

| Route | Purpose |
|---|---|
| `GET /health` | Check readiness, loaded model, evaluation decision, series count and replay dates. |
| `POST /predict` | Replay the saved 28-day holdout for one store and item. |
| `POST /predict/features` | Predict units for 1–28 supplied feature rows in request order. |

Try the saved sample in PowerShell.

```powershell
$body = @{ store_id = 'CA_1'; item_id = 'HOBBIES_1_001' } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/predict' -ContentType 'application/json' -Body $body
$result.predictions
```

The configured sample covers store `CA_1` and items `HOBBIES_1_001` through
`HOBBIES_1_004`. The replay returns dates from March 28 through April 24,
2016. Each `predicted_sales` value is expected demand in units. The
`diagnostic_only` decision applies to both routes.

For other target dates, send a JSON object with a `rows` array to
`/predict/features`. Supply all 38 fields listed under `FeatureRow` in Swagger
for each row, including explicit nulls for unavailable nullable fields.
Generate lags and rolling features using the target date minus 28 days as
the cutoff. The caller supplies these features and tracks the target dates.
Omit actual sales, contemporaneous prices and audit columns.

The `prediction` section of `config/config.yaml` selects a completed local
evaluation report and pins the SHA-256 of its trainer's
`model/artifacts/forecast.zip`. Keep the original evaluation, trainer and
feature files available. Update both settings and restart to change the
model. Rejected models and inconsistent artifacts leave the service
unavailable (HTTP 503). Unknown products or hierarchy mismatches return
404. Invalid request fields return 422. This local demo has no authentication.

## CI/CD for the forecast API

[GitHub Actions](.github/workflows/ci.yaml) runs the following jobs in order.

| Trigger | What runs |
|---|---|
| Pull request to `main` or manual workflow dispatch | Run the Python 3.12 tests, build the Linux x86-64 Docker image and test the running API with a disposable synthetic model. |
| Push to `main` | Run the same checks, then publish the exact tested image to GitHub Container Registry (GHCR) with the commit SHA as its tag. The job summary includes the digest. |
| Successful push pipeline with deployment enabled | Pull the image by digest on the production runner, verify the candidate, then switch the service and check it again. |

The test fixture uses one synthetic series and mocked tracking. CI requires
no DagsHub credentials, datasets or saved models. Publication uses the
workflow's `GITHUB_TOKEN` with `packages: write` on the publish job. Allow the
repository to write its GHCR package. The container includes the application
and configuration. Supply evaluation, training and feature artifacts as
read-only mounts. The application runs as UID 10001.

### Test a local image on Linux x86-64

With Docker and Python 3.12 available, run these commands in a clean
environment from the project root. The temporary directory contains only
synthetic test data and can be discarded afterwards.

```bash
python -m pip install -r requirements/ci-linux.txt
python -m pytest -q
docker build -t forecast:local .
fixture="$(mktemp -d)/fixture"
python -m scripts.ci_fixture "$fixture"
python scripts/rollout.py smoke forecast:local "$fixture"
```

To update dependencies, edit the direct requirements in `requirements/`
and regenerate both Linux dependency lists with uv. Commit the resulting
files together.

```bash
for group in ci serve; do
  uv pip compile "requirements/$group.txt" --python-version 3.12 \
    --python-platform x86_64-manylinux_2_36 --only-binary :all: \
    --no-annotate --output-file "requirements/$group-linux.txt"
done
```

### Enable deployment

Deployment is disabled by default. The current diagnostic sample can pass
CI but cannot replace the production service.

1. Select a completed **full, accepted** evaluation and its bundle digest in
   `config/config.yaml`. Stage its artifacts on the deployment host, keeping
   the same directory structure and earlier releases for rollback.
2. Configure a trusted GitHub Actions Linux x64 runner with the custom label
   `retail-forecast`, Python 3.12 and access to the local Docker daemon.
   Restrict the runner to trusted deployments. Protect the `production`
   environment and limit deployment to `main`.
3. Set the following GitHub Actions variables. Enable deployment last.

| Variable | Value |
|---|---|
| `FORECAST_ARTIFACTS_DIR` | Absolute host directory containing `model_trainer`, `model_evaluation` and `data_feature_engineering`, readable by UID 10001 |
| `FORECAST_STORE_ID`, `FORECAST_ITEM_ID` | A valid store and product for the production prediction check |
| `FORECAST_DEPLOY_ENABLED` | Repository variable set to `true` to deploy on pushes to `main` |

The [rollout script](scripts/rollout.py) checks readiness, model acceptance
and 28 predictions on an ephemeral loopback port before stopping the old
container. There is a short interruption while the replacement starts on
`127.0.0.1:8000`. If that check fails, the script removes the candidate and
restarts the previous managed container. It refuses to replace an unmanaged
container with the service name. Keep the API on loopback unless an
authenticated proxy is configured.

## Project Status

Currently under development.

## Author

**Babar Ali Khan**

BS Artificial Intelligence | Aspiring AI Engineer

[LinkedIn](https://www.linkedin.com/in/babar-ali-khan-ai-326343346/)
