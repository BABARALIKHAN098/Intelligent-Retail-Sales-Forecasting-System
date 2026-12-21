from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionArtifact:
    snapshot_id: str
    manifest_path: Path
    status: str
    training: dict[str, Path]
    backtest: Path
    reference: Path


@dataclass(frozen=True)
class DataValidationArtifact:
    snapshot_id: str
    status: str
    report_path: Path
    warning_count: int


@dataclass(frozen=True)
class DataTransformationArtifact:
    snapshot_id: str
    status: str
    report_path: Path
    output_dir: Path
    rows: int


@dataclass(frozen=True)
class FeatureEngineeringArtifact:
    snapshot_id: str
    transformation_run_id: str
    run_id: str
    status: str
    output_dir: Path
    report_path: Path
    dictionary_path: Path
    rows: int
    predictor_count: int


@dataclass(frozen=True)
class ModelTrainerArtifact:
    snapshot_id: str
    feature_run_id: str
    run_id: str
    status: str
    model_path: Path
    report_path: Path
    best_model: str
    metrics: dict
    comparison_path: Path
    experiment_id: str
    mlflow_run_id: str
    model_uri: str


@dataclass(frozen=True)
class ModelEvaluationArtifact:
    snapshot_id: str
    feature_run_id: str
    trainer_run_id: str
    run_id: str
    status: str
    scope: str
    decision: str
    reasons: tuple[str, ...]
    best_model: str
    model_uri: str
    metrics: dict
    report_path: Path
    experiment_id: str
    trainer_mlflow_run_id: str
    mlflow_run_id: str
