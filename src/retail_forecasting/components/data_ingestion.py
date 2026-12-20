import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from ..entity.artifact_entity import DataIngestionArtifact
from ..entity.config_entity import DataIngestionConfig, InputFile
from ..exceptions import IngestionError
from ..utils.common import file_hash
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def _count_rows(self, path: Path, spec: InputFile) -> int:
        with path.open("rb") as file:
            header = file.readline(65536).decode("utf-8-sig")
            columns = next(csv.reader([header], strict=True))
            if columns != spec.columns:
                raise ValueError(f"Unexpected header in {path.name}. Expected {len(spec.columns)} "
                                 f"ordered columns, found {len(columns)}. Check schema.yaml")

            # M5 evaluation records occupy one line each. Never decode target values.
            if spec.role == "backtest":
                rows = 0
                last = b""
                while chunk := file.read(self.config.buffer_size):
                    rows += chunk.count(b"\n")
                    last = chunk[-1:]
                return rows + int(last not in (b"", b"\n"))

        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, strict=True)
            next(reader)
            rows = 0
            while batch := list(islice(reader, self.config.batch_size)):
                for row in batch:
                    rows += 1
                    if len(row) != len(columns):
                        raise ValueError(f"{path.name} record {rows} has {len(row)} fields, "
                                         f"expected {len(columns)}")
            return rows

    def _inspect(self, spec: InputFile) -> dict:
        path = self.config.source_dir / spec.name
        if not path.is_file() or path.resolve().parent != self.config.source_dir:
            raise FileNotFoundError(f"Missing or invalid input {path}")
        before = path.stat()
        if not before.st_size:
            raise ValueError(f"Empty file {path}")
        try:
            rows = self._count_rows(path, spec)
        except (csv.Error, UnicodeError) as error:
            raise ValueError(f"Invalid CSV in {path.name}") from error
        if rows != spec.rows:
            raise ValueError(f"{path.name} expected {spec.rows} rows, found {rows}")
        checksum = file_hash(path, self.config.buffer_size)
        if before.st_mtime_ns != path.stat().st_mtime_ns:
            raise ValueError(f"Source changed during inspection {path}")
        logger.info("Checked %s (%d rows)", spec.name, rows)
        return {
            "source_filename": spec.name,
            "relative_destination": f"{spec.role}/{spec.name}",
            "role": spec.role,
            "row_count": rows,
            "column_count": len(spec.columns),
            "size_bytes": before.st_size,
            "sha256": checksum,
        }

    def _manifest(self) -> dict:
        specs = sorted(self.config.files.values(), key=lambda item: item.name)
        entries = [self._inspect(spec) for spec in specs]
        # Match the research notebook's identity regardless of paths and run time.
        pairs = [(entry["source_filename"], entry["sha256"]) for entry in entries]
        identity = {"contract_version": self.config.version, "files": pairs}
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return {
            "snapshot_id": hashlib.sha256(payload.encode()).hexdigest(),
            "contract_version": self.config.version,
            "files": entries,
        }

    def _verify_files(self, folder: Path, entries: list[dict], source=False):
        key = "source_filename" if source else "relative_destination"
        for entry in entries:
            path = folder / entry[key]
            if (path.resolve() != path or not path.is_file()
                    or path.stat().st_size != entry["size_bytes"]
                    or file_hash(path, self.config.buffer_size) != entry["sha256"]):
                raise ValueError(f"File verification failed for {path}")

    def _reuse(self, folder: Path, manifest: dict):
        path = folder / "manifest.json"
        try:
            if path.resolve() != path:
                raise ValueError("Unexpected link")
            saved = json.loads(path.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(saved.pop("created_at_utc"))
            if created.utcoffset() != timezone.utc.utcoffset(None) or saved != manifest:
                raise ValueError("Snapshot metadata mismatch")
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            raise ValueError(f"Invalid manifest {path}") from error
        self._verify_files(folder, manifest["files"])
        self._verify_files(self.config.source_dir, manifest["files"], source=True)

    def _publish(self, folder: Path, manifest: dict) -> str:
        if folder.exists():
            self._reuse(folder, manifest)
            return "reused"

        entries = manifest["files"]
        needed = sum(item["size_bytes"] for item in entries) + self.config.reserve_mb * 1024**2
        free = shutil.disk_usage(folder.parent).free
        if free < needed:
            raise OSError(f"{folder.parent} needs {needed} bytes, only {free} available")

        # Keep incomplete copies out of the final directory.
        with TemporaryDirectory(dir=folder.parent, prefix=".stage-") as temporary:
            stage = Path(temporary)
            for item in entries:
                source = self.config.source_dir / item["source_filename"]
                destination = stage / item["relative_destination"]
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, destination)

            self._verify_files(stage, entries)
            self._verify_files(self.config.source_dir, entries, source=True)
            saved = dict(manifest, created_at_utc=datetime.now(timezone.utc).isoformat())
            path = stage / "manifest.json"
            path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            if json.loads(path.read_text(encoding="utf-8")) != saved:
                raise ValueError(f"Manifest verification failed for {path}")
            try:
                stage.rename(folder)
            except OSError:
                if not folder.exists():
                    raise
                # A concurrent run may have published the same snapshot.
                self._reuse(folder, manifest)
                return "reused"
        return "created"

    def run(self) -> DataIngestionArtifact:
        logger.info("Starting ingestion of %d files from %s", len(self.config.files), self.config.source_dir)
        try:
            return self._ingest()
        except Exception as exc:
            # Build the custom error inside the handler so it captures the original line.
            error = IngestionError(f"Ingestion failed in {self.config.source_dir}: {exc}")
            logger.error("%s", error)
            raise error from exc

    def _ingest(self) -> DataIngestionArtifact:
        # Recompute source hashes before deciding whether the existing snapshot is reusable.
        manifest = self._manifest()
        folder = self.config.output_dir / manifest["snapshot_id"]
        folder.parent.mkdir(parents=True, exist_ok=True)
        status = self._publish(folder, manifest)
        paths = {key: folder / spec.role / spec.name for key, spec in self.config.files.items()}
        logger.info("Snapshot %s at %s", status, folder)
        return DataIngestionArtifact(
            snapshot_id=folder.name,
            manifest_path=folder / "manifest.json",
            status=status,
            training={key: paths[key] for key in ("sales", "calendar", "prices")},
            backtest=paths["evaluation"],
            reference=paths["submission"],
        )
