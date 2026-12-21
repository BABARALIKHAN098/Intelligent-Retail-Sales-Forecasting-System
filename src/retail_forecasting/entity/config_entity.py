from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InputFile:
    name: str
    role: str
    rows: int
    columns: list[str]


@dataclass(frozen=True)
class DataIngestionConfig:
    source_dir: Path
    output_dir: Path
    files: dict[str, InputFile]
    version: str
    buffer_size: int
    batch_size: int
    reserve_mb: int


@dataclass(frozen=True)
class DataValidationConfig:
    report_dir: Path
    files: dict[str, InputFile]
    sales_batch_size: int
    price_batch_size: int
    max_examples: int
    version: str
    series_key: list[str]
    week_key: str
    snap_values: list[str]
    snapshot_root: Path


@dataclass(frozen=True)
class DataTransformationConfig:
    output_dir: Path
    series_batch_size: int
    validation: DataValidationConfig


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    input_dir: Path
    output_dir: Path
    version: str
    series_key: tuple[str, str]
    week_key: str
    target: str
    audit: tuple[str, ...]
    columns: tuple[tuple[str, str, bool], ...]
    series_batch_size: int
    horizon: int
    lags: tuple[int, ...]
    rolling_windows: tuple[int, ...]
    zero_sales_window: int
    trend_window: int
    compression: str
    log_every_parts: int

    @property
    def predictors(self) -> tuple[str, ...]:
        return tuple(k for k, _, _ in self.columns if k != self.target and k not in self.audit)


@dataclass(frozen=True)
class ModelTrainerConfig:
    features: FeatureEngineeringConfig
    output_dir: Path
    experiment_name: str
    dagshub_repository: str
    forecast_horizon: int
    validation_days: int
    test_days: int
    random_state: int
    primary_metric: str
    partition_by: tuple[str, ...]
    max_partition_rows: int
    threads: int
    categorical: tuple[str, ...]
    models: tuple[tuple[str, tuple[tuple[str, int | float], ...]], ...]


@dataclass(frozen=True)
class ModelEvaluationConfig:
    trainer: ModelTrainerConfig
    output_dir: Path
    series_batch_size: int
    min_mae_improvement_pct: float
    rtol: float
    atol: float
