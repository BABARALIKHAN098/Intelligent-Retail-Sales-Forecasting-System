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


def check_store(uri):
    location = urlsplit(uri)
    if (location.scheme not in ("mlflow-artifacts", "https")
            or (location.scheme == "https" and not location.netloc)
            or (location.netloc and location.netloc != "dagshub.com")):
        raise ValueError("Unexpected artifact store")


class Tracking:
    def __init__(self, cfg, *, existing_only=False):
        uri = load_environment(cfg.dagshub_repository)
        # MLflow prints emoji before submitting the status update. Legacy Windows
        # consoles can reject that output and leave an evaluated run RUNNING.
        os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
        with remote("connection"):
            import mlflow

            mlflow.set_tracking_uri(uri)
            self.client = mlflow.MlflowClient(tracking_uri=uri)
            old = self.client.get_experiment_by_name(cfg.experiment_name)
            if existing_only and old is None:
                raise ValueError("Missing trainer experiment")
            self.experiment_id = (
                old.experiment_id if old else self.client.create_experiment(cfg.experiment_name)
            )
            self.run_id = None

    def start(self, local_id, tags, *, prefix=None):
        with remote("run creation"):
            if prefix is None:
                prefix = "retail-sample" if "data_scope" in tags else "retail"
            result = self.client.create_run(
                self.experiment_id, run_name=f"{prefix}-{local_id}", tags=tags
            )
            run_id = result.info.run_id
            if not re.fullmatch("[a-zA-Z0-9_-]+", run_id) or run_id == tags.get("mlflow.parentRunId"):
                raise ValueError("Invalid run identifier")
            self.run_id = run_id
            check_store(result.info.artifact_uri)

    def parent_model(self, trainer, tags, folder):
        """Read the parent explicitly, without assigning it as the writable run."""
        with remote("trainer verification"):
            parent = self.client.get_run(trainer.mlflow_run_id)
            if (parent.info.run_id != trainer.mlflow_run_id
                    or parent.info.status != "FINISHED"
                    or parent.info.experiment_id != trainer.experiment_id
                    or trainer.experiment_id != self.experiment_id
                    or parent.data.params["selected_model"] != trainer.best_model
                    or parent.data.tags.get("data_scope") != tags.get("data_scope")
                    or any(parent.data.tags.get(k) != v for k, v in tags.items())):
                raise ValueError("Inconsistent parent")
            check_store(parent.info.artifact_uri)
            path = Path(self.client.download_artifacts(parent.info.run_id, "model", str(folder)))
            if not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Unexpected download destination")
            return path

    def tag(self, tags):
        with remote("decision tags"):
            for key, value in tags.items():
                self.client.set_tag(self.run_id, key, value)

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

    def verify(self, metrics, params, files, *, tags=None):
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
            if tags and any(run.data.tags.get(k) != v for k, v in tags.items()):
                raise ValueError("Run tags mismatch")
            for prefix in {f.rpartition("/")[0] or None for f in files}:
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
