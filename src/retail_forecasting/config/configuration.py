import math
from pathlib import Path

from ..constants import CONFIG_PATH, PARAMS_PATH, PROJECT_ROOT, SCHEMA_PATH
from ..entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    FeatureEngineeringConfig,
    InputFile,
    ModelEvaluationConfig,
    ModelTrainerConfig,
)
from ..exceptions import FeatureEngineeringError, ModelEvaluationError, ModelTrainerError
from ..utils.common import read_yaml


class ConfigurationManager:
    def __init__(self, config_path=CONFIG_PATH, params_path=PARAMS_PATH, schema_path=SCHEMA_PATH):
        config = read_yaml(config_path)
        params = read_yaml(params_path)
        schema = read_yaml(schema_path)
        self.trainer = config.get("model_trainer", {})
        self.evaluation = config.get("model_evaluation", {})
        self.prediction = config.get("prediction", {})
        self.evaluation_params = params.get("model_evaluation", {})
        self.trainer_params = params.get("model_trainer", {})
        self.trainer_schema = schema.get("model_trainer", {})
        self.features = config.get("feature_engineering", {})
        self.feature_params = params.get("feature_engineering", {})
        self.feature_schema = schema.get("feature_engineering", {})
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
            report_dir=report_dir,
            snapshot_root=ingestion.output_dir,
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

        roles = {
            "sales": "training",
            "calendar": "training",
            "prices": "training",
            "evaluation": "backtest",
            "submission": "reference",
        }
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
            source_dir=source,
            output_dir=output,
            files=files,
            version=self.schema["version"],
            **self.params,
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        validation = self.get_data_validation_config()
        output = (PROJECT_ROOT / self.transformation["output_dir"]).resolve()
        batch = self.transformation_params["series_batch_size"]
        if type(batch) is not int or batch <= 0:
            raise ValueError("series_batch_size must be a positive integer")
        for folder in (
            validation.report_dir,
            validation.snapshot_root,
            self.get_data_ingestion_config().source_dir,
        ):
            if output.is_relative_to(folder):
                raise ValueError(
                    "Keep transformed data separate from inputs and validation reports"
                )
        return DataTransformationConfig(output, batch, validation)

    def get_feature_engineering_config(self) -> FeatureEngineeringConfig:
        """Resolve and validate the feature contract before any stage writes data."""
        try:
            transform = self.get_data_transformation_config()
            validation = transform.validation
            output = (PROJECT_ROOT / self.features["output_dir"]).resolve()
            for folder in (
                transform.output_dir,
                validation.snapshot_root,
                validation.report_dir,
                self.get_data_ingestion_config().source_dir,
            ):
                if output.is_relative_to(folder) or folder.is_relative_to(output):
                    raise ValueError(f"Feature output overlaps {folder}")

            p = self.feature_params.copy()
            schema = self.feature_schema
            for name in (
                "series_batch_size",
                "horizon",
                "zero_sales_window",
                "trend_window",
                "log_every_parts",
            ):
                if type(p[name]) is not int or p[name] <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            for name in ("lags", "rolling_windows"):
                values = p[name]
                if (
                    not isinstance(values, list)
                    or not values
                    or any(type(n) is not int or n <= 0 for n in values)
                    or len(set(values)) != len(values)
                ):
                    raise ValueError(f"{name} requires unique positive integers")
                p[name] = tuple(values)
            if min(p["lags"]) < p["horizon"]:
                raise ValueError("A lag shorter than the horizon leaks future demand")
            if p["horizon"] != self.schema["tables"]["submission"]["horizon"]:
                raise ValueError("Forecast horizon mismatch")
            # The version pins the meaning of each named column, independent of batch size.
            if (
                schema["version"] != "m5-features-v1"
                or p["horizon"] != 28
                or p["lags"] != (28, 35, 42, 56, 364)
                or p["rolling_windows"] != (7, 28, 56)
                or p["zero_sales_window"] != 28
                or p["trend_window"] != 7
            ):
                raise ValueError("Feature definitions do not match m5-features-v1")
            if p["compression"] != "snappy":
                raise ValueError("Expected snappy compression")
            columns = tuple((k, v["type"], v["nullable"]) for k, v in schema["columns"].items())
            if any(type(nullable) is not bool for _, _, nullable in columns):
                raise ValueError("Column nullability must be a boolean")
            cfg = FeatureEngineeringConfig(
                input_dir=transform.output_dir,
                output_dir=output,
                version=schema["version"],
                series_key=tuple(validation.series_key),
                week_key=validation.week_key,
                target=schema["target"],
                audit=tuple(schema["audit"]),
                columns=columns,
                **p,
            )
            if (
                cfg.target != "sales"
                or cfg.audit != ("id", "d", "date", cfg.week_key)
                or len(columns) != 43
                or len(cfg.predictors) != 38
                or "sell_price" in cfg.predictors
            ):
                raise ValueError("Invalid target, audit columns or predictors")
            return cfg
        except (KeyError, ValueError, TypeError, AttributeError, OSError) as exc:
            raise FeatureEngineeringError(f"Invalid feature configuration: {exc}") from exc

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        features = self.get_feature_engineering_config()
        try:
            p = self.trainer_params.copy()
            s = self.trainer_schema
            output = (PROJECT_ROOT / self.trainer["output_dir"]).resolve()
            for folder in (
                features.output_dir,
                features.input_dir,
                self.get_data_ingestion_config().source_dir,
                self.get_data_ingestion_config().output_dir,
                self.get_data_validation_config().report_dir,
            ):
                if output.is_relative_to(folder) or folder.is_relative_to(output):
                    raise ValueError("Trainer output must be separate from input directories")
            if (
                s["feature_version"] != features.version
                or s["target"] != features.target
                or s["metrics"] != ["MAE", "RMSE", "WAPE"]
                or p["primary_metric"] != "MAE"
            ):
                raise ValueError("Model schema does not match the feature and metric contract")
            if any(
                p[k] != features.horizon or type(p[k]) is not int
                for k in ("forecast_horizon", "validation_days", "test_days")
            ):
                raise ValueError("Each split window must match the forecast horizon")
            for key in ("threads", "max_partition_rows", "random_state"):
                if type(p[key]) is not int or p[key] <= 0:
                    raise ValueError(f"Invalid {key}")
            expected = {
                k for k, t, _ in features.columns if t == "string" and k in features.predictors
            }
            if set(s["categorical"]) != expected or p["partition_by"] != ["store_id", "cat_id"]:
                raise ValueError("Incorrect categorical or partition columns")
            candidates = p.pop("models")
            if set(candidates) != {"lightgbm", "xgboost"}:
                raise ValueError("Both tree candidates are required")
            for name, values in candidates.items():
                shape = "num_leaves" if name == "lightgbm" else "max_depth"
                if (
                    set(values) != {"n_estimators", "learning_rate", shape, "max_bin"}
                    or any(
                        type(values[k]) is not int or values[k] <= 0
                        for k in ("n_estimators", shape, "max_bin")
                    )
                    or not 0 < values["learning_rate"] <= 1
                ):
                    raise ValueError(f"Invalid parameters for {name}")
            p["partition_by"] = tuple(p["partition_by"])
            return ModelTrainerConfig(
                features,
                output,
                self.trainer["experiment_name"],
                self.trainer["dagshub_repository"],
                categorical=tuple(s["categorical"]),
                models=tuple((k, tuple(v.items())) for k, v in candidates.items()),
                **p,
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ModelTrainerError(f"Invalid model trainer configuration: {exc}") from exc

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        trainer = self.get_model_trainer_config()
        try:
            output = (PROJECT_ROOT / self.evaluation["output_dir"]).resolve()
            ingestion = self.get_data_ingestion_config()
            for root in (
                trainer.output_dir, trainer.features.output_dir, trainer.features.input_dir,
                ingestion.source_dir, ingestion.output_dir, self.get_data_validation_config().report_dir,
            ):
                if output.is_relative_to(root) or root.is_relative_to(output):
                    raise ValueError("Evaluation output overlaps an input directory")
            cfg = ModelEvaluationConfig(trainer, output, **self.evaluation_params)
            size = cfg.series_batch_size
            if type(size) is not int or not 0 < size <= trainer.features.series_batch_size:
                raise ValueError("Invalid evaluation batch size")
            for key in ("rtol", "atol", "min_mae_improvement_pct"):
                value = getattr(cfg, key)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {key}")
            if cfg.min_mae_improvement_pct > 100:
                raise ValueError("Improvement threshold exceeds 100%")
            return cfg
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ModelEvaluationError(f"Invalid evaluation configuration: {exc}") from exc
