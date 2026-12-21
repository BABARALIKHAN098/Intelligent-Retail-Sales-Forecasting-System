FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit
COPY frontend/ ./
RUN npm test && npm run build

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin forecast \
    && mkdir -p artifacts/model_trainer artifacts/model_evaluation artifacts/data_feature_engineering

COPY requirements/serve-linux.txt requirements/
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements/serve-linux.txt \
    && python -m pip check

COPY app.py workspace.py workspace_db.py retail_setup.py alembic.ini schema.yaml params.yaml ./
COPY migrations/ migrations/
COPY --from=ui /ui/dist frontend/dist
COPY config/config.yaml config/
COPY src/retail_forecasting/ src/retail_forecasting/
USER forecast
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
