from pathlib import Path

from ..constants import CONFIG_PATH, PARAMS_PATH, PROJECT_ROOT, SCHEMA_PATH
from ..entity.config_entity import DataIngestionConfig, DataValidationConfig, DataTransformationConfig, InputFile
from ..utils.common import read_yaml


class ConfigurationManager:
    def __init__(self, config_path=CONFIG_PATH, params_path=PARAMS_PATH, schema_path=SCHEMA_PATH):
        config = read_yaml(config_path)
        params = read_yaml(params_path)
        schema = read_yaml(schema_path)
        self.transformation = config.get("data_transformation", {})
        self.transformation_params = params.get("data_transformation", {})
        self.config = config["data_ingestion"]
        self.params = params["data_ingestion"]
        self.schema = schema["data_ingestion"]
        self.validation = config.get("data_validation", {})
        self.validation_params = params.get("data_validation", {})
        self.validation_schema = schema.get("data_validation", {})

    def get_data_validation_config(self) -> DataValidationConfig:
        ingestion = self.get_data_ingestion_config()
        report_dir = (PROJECT_ROOT / self.validation["report_dir"]).resolve()
        for folder in (ingestion.source_dir, ingestion.output_dir):
            if report_dir.is_relative_to(folder):
                raise ValueError("Keep validation reports outside the input directories")

        for key in ("sales_batch_size", "price_batch_size", "max_examples"):
            value = self.validation_params[key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")

        return DataValidationConfig(
            report_dir=report_dir, snapshot_root=ingestion.output_dir,
            files={key: ingestion.files[key] for key in ("sales", "calendar", "prices")},
            **self.validation_params,
            **self.validation_schema,
        )

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        source = (PROJECT_ROOT / self.config["source_dir"]).resolve()
        output = (PROJECT_ROOT / self.config["output_dir"]).resolve()
        if source.is_relative_to(output) or output.is_relative_to(source):
            raise ValueError("Source and output directories must be separate")

        for key in ("batch_size", "buffer_size", "reserve_mb"):
            value = self.params[key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")

        roles = {"sales": "training", "calendar": "training", "prices": "training",
                 "evaluation": "backtest", "submission": "reference"}
        names = self.config["files"]
        tables = self.schema["tables"]
        if names.keys() != roles.keys() or tables.keys() != roles.keys():
            raise ValueError("Expected all five M5 inputs in config and schema")
        if len({name.casefold() for name in names.values()}) != len(names):
            raise ValueError("Each input needs a distinct filename")

        files = {}
        for key, role in roles.items():
            name = names[key]
            if Path(name).name != name or not name.endswith(".csv"):
                raise ValueError(f"Invalid CSV filename for {key}")
            table = tables[key]
            columns = list(table["columns"])
            if key in ("sales", "evaluation"):
                columns.extend(f"d_{i}" for i in range(1, table["days"] + 1))
            if key == "submission":
                columns.extend(f"F{i}" for i in range(1, table["horizon"] + 1))
            if len(set(columns)) != len(columns) or table["rows"] <= 0:
                raise ValueError(f"Invalid schema for {name}")
            files[key] = InputFile(name, role, table["rows"], columns)

        return DataIngestionConfig(
            source_dir=source, output_dir=output, files=files,
            version=self.schema["version"], **self.params
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        validation = self.get_data_validation_config()
        output = (PROJECT_ROOT / self.transformation["output_dir"]).resolve()
        batch = self.transformation_params["series_batch_size"]
        if type(batch) is not int or batch <= 0:
            raise ValueError("series_batch_size must be a positive integer")
        for folder in (validation.report_dir, validation.snapshot_root,
                       self.get_data_ingestion_config().source_dir):
            if output.is_relative_to(folder):
                raise ValueError("Keep transformed data separate from inputs and validation reports")
        return DataTransformationConfig(output, batch, validation)
