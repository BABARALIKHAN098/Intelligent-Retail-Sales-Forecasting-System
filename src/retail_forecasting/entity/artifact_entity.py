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
