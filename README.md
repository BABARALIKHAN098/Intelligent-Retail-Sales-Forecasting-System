# RetailIQ — Retail demand forecasting and MLOps

RetailIQ lets a retail planner select a store and product, inspect 28 daily sales estimates, and see how the model performed against a simple seasonal forecast. The same repository contains the Python pipeline that prepares the data, trains competing models, records experiments, and verifies the model served by the web application.

> **Historical demonstration.** The configured LightGBM model replays March 28 through April 24, 2016 for four products at store `CA_1`. The sample is marked `diagnostic_only`. These estimates cover past dates and must not be used to place orders.

[Product walkthrough](#product-walkthrough) · [Architecture](#architecture) · [Data and modeling](#data-and-modeling) · [Local setup](#retailiq-local-workspace) · [Training](#forecast-training) · [Deployment](#cicd-for-the-forecast-api)

## Product walkthrough

### 1. Sign in to the workspace

RetailIQ is an invitation-only workspace. Staff sign in with a work email and password. Administrators complete an authenticator challenge, and organizations can require it for all roles. On first access, users review the applicable policies before opening forecasts. Declining optional data use leaves forecasting available.

![RetailIQ sign-in page with work email, password, recovery and administrator contact options](picture_of_project/login_page.png)

### 2. Explore daily demand

Select an assigned **Store** and **Item**, then choose **View forecast**. The chart shows the shape of daily demand. Switch to **Table** to inspect each date, weekday and predicted quantity. Changing the selection clears the previous result.

![Demand forecast for CA_1 and HOBBIES_1_001 showing the replay warning, summary figures and daily line chart](picture_of_project/forecasts.png)

For `HOBBIES_1_001` at `CA_1`, the model estimates **30.40 units** over 28 days, averaging **1.09 units per day**. The highest estimate is **2.38 units on April 11**. Fractional units represent expected sales. RetailIQ computes the summary from the original predictions before rounding the displayed values.

### 3. Compare the model with a seasonal baseline

The performance screen answers a different question from the item chart. It measures errors across **four store–item series × 28 days = 112 holdout observations**. The seasonal baseline predicts each day's sales by repeating the value observed 28 days earlier.

![Model performance screen comparing LightGBM and the seasonal baseline across 112 holdout observations](picture_of_project/performance.png)

| Holdout measure | LightGBM | Seasonal baseline | What it tells the planner |
|---|---:|---:|---|
| Mean absolute error (MAE) | 0.886 | 1.045 | Average absolute error in units per item per day |
| Root mean squared error (RMSE) | 1.249 | 1.606 | Error in units with greater weight on large misses |
| Weighted absolute percentage error (WAPE) | 103.35% | 121.88% | Total absolute error divided by total observed sales |
| Signed bias | +0.143 | +0.080 | Average predicted units minus observed units |
| Coverage | 100% | 100% | Share of holdout observations scored |

**LightGBM reduced MAE by 15.20% on this holdout.** It also overpredicted by more units on average than the baseline. WAPE above 100% means the sum of absolute errors exceeded total observed sales. Together, these results show why a relative improvement alone cannot establish future accuracy.

The sample lacks the complete M5 hierarchy, so weighted root mean squared scaled error (WRMSSE) is unavailable. A full evaluation must meet the [acceptance criteria](#evaluate-a-saved-forecast) before deployment.

### 4. Manage sessions and privacy

Users can check session expiry, end other sessions, sign out, inspect policy decisions and submit privacy requests. Each request has a reference and status. The pictured account has optional tracking disabled.

![Account and privacy page showing the planner's active session, sign-out controls, optional data use and decision history](picture_of_project/account%20and%20privacy.png)

### Workspace roles

| Role | Available actions |
|---|---|
| Planner | View assigned store–item forecasts, compare aggregate performance and manage personal settings. |
| Analyst | Use planner features, inspect forecast-day errors and score up to 28 ordered feature rows per request. |
| Administrator | Invite staff, assign access, suspend accounts, publish policy versions, review requests and inspect audit events. Forecast access requires explicit assignments. |

FastAPI checks the session, policy decisions, role and relevant assignments on protected requests. The application stores password hashes using Argon2 and manages sessions on the server. Each deployment uses a separate workspace database and forecast bundle.

## Architecture

Training and serving have separate entry points. [`main.py`](main.py) builds or evaluates a model. [`app.py`](app.py) serves the compiled React application and loads an explicitly selected local model. Opening the dashboard requires neither retraining nor an MLflow login.

```mermaid
flowchart TD
    A[M5 CSV files] --> B[Ingestion and validation]
    B --> C[Transformation and feature engineering]
    C --> D[Time-based model selection and refit]
    D --> E[Holdout evaluation]
    D --> F[MLflow on DagsHub]
    E --> F
    E --> G[Local evaluation report and model bundle]
    C --> H[Holdout features]
    G --> I[FastAPI prediction pipeline]
    H --> I
    J[React workspace] <-->|Same-origin HTTP API| I
    I <--> K[(Accounts, sessions and policy records)]
```

| Layer | Implementation | Where to look |
|---|---|---|
| Web interface | React, TypeScript, Vite, Tailwind CSS, Recharts and Lucide | [Frontend](frontend/) |
| HTTP API | FastAPI, Pydantic and Uvicorn | [Routes and request schemas](app.py) |
| Identity and privacy | SQLAlchemy, Alembic, PostgreSQL or local SQLite, Argon2 and TOTP | [Workspace services](workspace.py), [database](workspace_db.py), [migrations](migrations/) |
| Data and modeling | Python, pandas, NumPy, PyArrow, LightGBM and XGBoost | [Pipeline stages](src/retail_forecasting/components/), [orchestration](src/retail_forecasting/pipeline/) |
| Experiment tracking | MLflow and DagsHub | [Training and evaluation configuration](config/config.yaml) |
| Testing and delivery | pytest, Vitest, Playwright, Docker, GitHub Actions and GitHub Container Registry | [Tests](tests/), [workflow](.github/workflows/ci.yaml), [rollout](scripts/rollout.py) |

## Data and modeling

### Source and scope

The [M5 Forecasting – Accuracy dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) contains Walmart sales histories from 2011 to 2016. The full dataset covers 3,049 products across 10 stores in California, Texas and Wisconsin, giving 30,490 store–item series. Products belong to Foods, Household or Hobbies. The dashboard sample covers only a small subset of this population.

The target is **units sold for one product at one store on one day**. Sales records alone cannot reveal unmet demand during stockouts. Reorder quantities would also require inventory levels, supplier lead times and replenishment rules.

For a new training run, place the five CSV files in the project-root `dataset/` directory. The dataset and generated `artifacts/` are excluded from Git.

| File | Contents |
|---|---|
| `sales_train_validation.csv` | Daily unit sales and product hierarchy identifiers |
| `sales_train_evaluation.csv` | Extended sales history |
| `calendar.csv` | Dates, weeks, events and state-specific SNAP indicators |
| `sell_prices.csv` | Weekly selling prices by store and item |
| `sample_submission.csv` | Competition identifiers and forecast column layout |

### From sales history to a verified forecast

1. **Ingest and validate.** Read the configured files, record a dataset snapshot and check inputs against the [schema](schema.yaml). Validation reports help locate data problems before training.
2. **Transform.** Organize sales by store, product and day, then join calendar and price information. Batch processing limits how much data each stage handles at once.
3. **Build features.** Use product hierarchy, calendar events, SNAP indicators, price history and sales patterns. The [feature settings](params.yaml) include lags of 28, 35, 42, 56 and 364 days and rolling windows of 7, 28 and 56 days.
4. **Respect the forecast cutoff.** For a target day, use sales history only through that day minus 28 days. For example, the April 24 replay can use sales through March 27. This keeps outcomes from the replay window out of its history features.
5. **Select and refit.** Compare LightGBM, XGBoost and the seasonal baseline on a chronological 28-day validation window. Refit the lowest-MAE candidate through validation and score the separate 28-day holdout.
6. **Evaluate and serve.** Record the model and evaluation as linked MLflow runs. The API checks the selected report, model identity, scope and bundle digest before serving predictions. Publishing an evaluation does not change the active model automatically.

### Choose a starting point

| Goal | Start here | Required inputs |
|---|---|---|
| Explore the interface | [Local workspace](#retailiq-local-workspace) | A matching local evaluation, trained bundle and feature artifacts |
| Build a model from source | [Forecast training](#forecast-training) | M5 CSVs, Python dependencies and DagsHub credentials |
| Recheck a saved model | [Evaluate a saved forecast](#evaluate-a-saved-forecast) | Training report, original artifacts and tracking credentials |
| Test without the full dataset | [Local image smoke test](#test-a-local-image-on-linux-x86-64) | Docker and a Python environment for the synthetic fixture |

## Forecast training

Install the project dependencies with `python -m pip install -r requirements.txt` in a Python 3.12 environment. Run `python -m pytest -q` for offline checks. The trainer tests use synthetic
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

## RetailIQ local workspace

For a fresh clone, first restore the matching artifacts or train and evaluate a model and update the report path and digest in `config/config.yaml`. The UI build alone does not include a trained model.
Run from the project root with Node.js 24+ and the activated Python 3.12
environment. Keep the three configured model artifact directories available.

```powershell
python -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
$env:RETAIL_LOCAL = "1"
python retail_setup.py planner@example.org planner --grant CA_1 HOBBIES_1_001
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The setup command prompts for a password. Run it once per local account.
Repeat the grant flag for each additional store and item. Sign in at
[RetailIQ](http://127.0.0.1:8000/), read the preview policies and choose
**View forecast**. On subsequent starts set the local flag and run uvicorn.
Local mode enables HTTP cookies for loopback review and seeds draft English
policies. The local SQLite database is ignored by Git. Keep it private.

For local PostgreSQL, set `RETAIL_DB_PASSWORD` to a random URL-safe password
and `RETAIL_KEY` to a persistent Fernet key. Generate a key once with
`python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`.
Keep it in a secret store. Run `docker compose up --build -d`, followed by
`docker compose exec web python retail_setup.py admin@example.org administrator --grant CA_1 HOBBIES_1_001`.
Enroll the authenticator on first sign-in. Configure SMTP for invitations.
Use the analyst role for the advanced feature input screen.

| Route | Purpose |
|---|---|
| `GET /health` | Public readiness. The rollout process uses a separate credential to inspect model details. |
| `GET /api/catalog` | Assigned pairs, active model identity and replay dates |
| `POST /predict` | Replay the saved 28-day holdout for one authorized pair |
| `GET /api/evaluation` | Whole evaluation population and aggregate comparison |
| `POST /predict/features` | Score 1 to 28 ordered rows as an analyst |

Use the same-origin client. State changes require the session cookie where
applicable and the `X-Retail: 1` header. Interactive API docs are disabled.

The configured sample covers store `CA_1` and items `HOBBIES_1_001` through
`HOBBIES_1_004`. The replay returns dates from March 28 through April 24,
2016. Each `predicted_sales` value is expected demand in units. The
`diagnostic_only` decision applies to both routes.

For other target dates, send a JSON object with a `rows` array to
`/predict/features`. Supply all fields in the analyst feature contract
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
404. Invalid request fields return 422.

### Browser regression

Run `npm --prefix frontend test` for the calculation and response checks.
To run the full local Edge walkthrough with the pinned sample, build the
frontend, then set `BROWSER_PASSWORD` to the same throwaway random value
in two local shells. Start `python -m scripts.browser_fixture` in the first
shell. In the second, enter `frontend` and run
`npx playwright test browser.spec.mjs --timeout=60000`.
The fixture creates a temporary database. Stop it after testing.
The walkthrough checks the replay, comparison and mobile withdrawal at
360, 768 and 1440 pixels. Review keyboard and screen-reader interaction
with representative planners and analysts before release.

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

### Workspace provisioning

Configure a dedicated PostgreSQL database and a private
`/etc/retailiq/production.env` readable by the deployment runner. Set
`RETAIL_DATABASE` to a SQLAlchemy `postgresql+psycopg://` URL,
`RETAIL_WORKSPACE`, `RETAIL_KEY`, `RETAIL_ORIGIN` (HTTPS origin without
a trailing slash), `RETAIL_SUPPORT`, `RETAIL_SMTP` (SMTP over TLS on port
465), `RETAIL_FROM` (also the SMTP login) and `RETAIL_SMTP_PASSWORD`.
Leave `RETAIL_LOCAL` unset. Set `RETAIL_MFA=1` to challenge all roles.
Do not forward client-supplied X-Probe headers through the reverse proxy.

With these settings in the operator environment, run
`python -m alembic upgrade head`. Bootstrap the first administrator with
`python retail_setup.py EMAIL administrator --policies approved.json`.
Use a JSON object with keys `Terms of Use`, `Acceptable Use` and
`Privacy Notice`. Each value must contain approved English strings for
`body`, `summary` and `version`. Bootstrap publishes them immediately.
Keep policy approvals and secrets outside the source tree. The production
probe checks configuration, current documents and administrator presence.
Verify actual delivery, backups and restoration before enabling deployment.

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

RetailIQ currently serves a historical sample. The automated workflow tests a synthetic model, and the production rollout requires a full, accepted evaluation. Before organizational use, verify PostgreSQL migrations, email delivery, HTTPS, backup restoration, accessibility and approved privacy policies in the intended environment.

## Author

**Babar Ali Khan**

BS Artificial Intelligence | Aspiring AI Engineer

[LinkedIn](https://www.linkedin.com/in/babar-ali-khan-ai-326343346/)
