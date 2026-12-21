"""DagsHub-backed MLflow operations. Never persist credentials or remote error bodies."""

import os
import re
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from ..constants import PROJECT_ROOT
from ..exceptions import ModelTrainerError


def load_environment(repository, env_path=None):
    load_dotenv(env_path or PROJECT_ROOT / ".env", override=False, interpolate=False)
    keys = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")
    missing = [key for key in keys if not os.environ.get(key, "").strip()]
    if missing:
        raise ModelTrainerError("Missing tracking settings: " + ", ".join(missing))
    uri = os.environ[keys[0]].rstrip("/")
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", repository)
        or uri.lower() != f"https://dagshub.com/{repository}.mlflow".lower()
    ):
        raise ModelTrainerError("Tracking must use the configured DagsHub project over HTTPS")
    if os.getenv("MLFLOW_TRACKING_INSECURE_TLS", "false").lower() not in (
        "false",
        "0",
    ) or os.getenv("MLFLOW_TRACKING_TOKEN"):
        raise ModelTrainerError("Unsafe or conflicting MLflow authentication settings")
    return uri


@contextmanager
def remote(operation):
    # Remote exception bodies can contain authentication material. Only surface a safe category.
    try:
        yield
    except Exception as exc:
        raise ModelTrainerError(f"MLflow {operation} failed ({type(exc).__name__})") from None


class Tracking:
    def __init__(self, cfg):
        uri = load_environment(cfg.dagshub_repository)
        with remote("connection"):
            import mlflow

            mlflow.set_tracking_uri(uri)
            self.client = mlflow.MlflowClient(tracking_uri=uri)
            old = self.client.get_experiment_by_name(cfg.experiment_name)
            self.experiment_id = (
                old.experiment_id if old else self.client.create_experiment(cfg.experiment_name)
            )
            self.run_id = None

    def start(self, local_id, tags):
        with remote("run creation"):
            result = self.client.create_run(
                self.experiment_id, run_name=f"retail-{local_id}", tags=tags
            )
            self.run_id = result.info.run_id
            if not re.fullmatch("[a-zA-Z0-9_-]+", self.run_id):
                raise ValueError("Invalid run identifier")
            location = urlsplit(result.info.artifact_uri)
            if location.scheme not in ("mlflow-artifacts", "https") or (
                location.netloc and location.hostname != "dagshub.com"
            ):
                raise ValueError("Unexpected artifact store")

    def log_values(self, params, metrics, step=0):
        import time

        from mlflow.entities import Metric, Param

        now = int(time.time() * 1000)
        values = [Metric(k, float(v), now, step) for k, v in metrics.items() if v is not None]
        with remote("parameter and metric logging"):
            if params:
                self.client.log_batch(self.run_id, params=[Param(k, str(v)) for k, v in params.items()])
            for i in range(0, len(values), 100):
                self.client.log_batch(self.run_id, metrics=values[i : i + 100])

    def upload(self, path, subdir=None):
        with remote(f"upload of {path.name}"):
            if path.is_dir():
                self.client.log_artifacts(self.run_id, str(path), artifact_path=subdir)
            else:
                self.client.log_artifact(self.run_id, str(path), artifact_path=subdir)

    def verify(self, metrics, params, files):
        with remote("remote verification"):
            run = self.client.get_run(self.run_id)
            if run.info.run_id != self.run_id or run.info.experiment_id != self.experiment_id:
                raise ValueError("Incorrect remote run")
            import math

            for name, value in metrics.items():
                if value is not None and not math.isclose(
                    run.data.metrics[name], float(value), rel_tol=1e-6, abs_tol=1e-7
                ):
                    raise ValueError("Metric mismatch")
            if any(run.data.params[k] != str(v) for k, v in params.items()):
                raise ValueError("Parameter mismatch")
            for prefix in (None, "model", "plots"):
                if not any((f.rpartition("/")[0] or None) == prefix for f in files):
                    continue
                actual = {i.path for i in self.client.list_artifacts(self.run_id, prefix)}
                if not {f for f in files if (f.rpartition("/")[0] or None) == prefix} <= actual:
                    raise ValueError("Incomplete artifact inventory")

    def download(self, folder):
        with remote("model download"):
            return Path(self.client.download_artifacts(self.run_id, "model", str(folder)))

    def finish(self, status):
        with remote(f"run closure {status}"):
            self.client.set_terminated(self.run_id, status)
            if self.client.get_run(self.run_id).info.status != status:
                raise ValueError("Run closure mismatch")
