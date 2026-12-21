import logging

from ..components.data_ingestion import DataIngestion
from ..components.data_transformation import DataTransformation
from ..components.data_validation import DataValidation
from ..components.feature_engineering import FeatureEngineering
from ..components.model_trainer import ModelTrainer
from ..components.evaluation_inputs import resolve_artifacts
from ..components.model_evaluation import ModelEvaluation
from ..config.configuration import ConfigurationManager
from ..entity.artifact_entity import FeatureEngineeringArtifact, ModelEvaluationArtifact
from ..exceptions import FeatureEngineeringError, ModelEvaluationError, ValidationError

logger = logging.getLogger(__name__)


class TrainingPipeline:
    def run(self) -> ModelEvaluationArtifact:
        cfg = ConfigurationManager().get_model_evaluation_config()
        features = self.build_features()
        trained = ModelTrainer(cfg.trainer).run(features)
        return ModelEvaluation(cfg).run(trained, features)

    def evaluate_existing(self, report_path) -> ModelEvaluationArtifact:
        cfg = ConfigurationManager().get_model_evaluation_config()
        try:
            trainer, features = resolve_artifacts(cfg, report_path)
        except Exception as exc:
            raise ModelEvaluationError("Cannot resolve completed trainer report") from exc
        return ModelEvaluation(cfg).run(trainer, features)

    def build_features(self) -> FeatureEngineeringArtifact:
        manager = ConfigurationManager()
        features = FeatureEngineering(manager.get_feature_engineering_config())
        artifact = DataIngestion(manager.get_data_ingestion_config()).run()
        validation = DataValidation(manager.get_data_validation_config())
        result = validation.run(artifact.snapshot_id, artifact.training)
        # Only the current snapshot and its successful decision can release training data.
        if result.status != "passed" or result.snapshot_id != artifact.snapshot_id:
            raise ValidationError(f"Validation {result.status}. See {result.report_path}")
        logger.info("Releasing validated snapshot %s for transformation", artifact.snapshot_id)
        transformation = DataTransformation(manager.get_data_transformation_config())
        transformed = transformation.run(result, artifact.training)
        if transformed.snapshot_id != artifact.snapshot_id:
            raise FeatureEngineeringError("Transformation returned a different snapshot")
        return features.run(transformed)
