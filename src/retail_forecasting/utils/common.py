import hashlib
from pathlib import Path

import yaml


def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def file_hash(path: Path, buffer_size: int) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(buffer_size):
            checksum.update(chunk)
    return checksum.hexdigest()
