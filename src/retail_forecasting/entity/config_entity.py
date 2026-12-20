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
