import logging

from ..components.data_ingestion import DataIngestion
from ..components.data_transformation import DataTransformation
from ..components.data_validation import DataValidation
from ..components.feature_engineering import FeatureEngineering
from ..components.model_trainer import ModelTrainer
from ..config.configuration import ConfigurationManager
from ..entity.artifact_entity import FeatureEngineeringArtifact, ModelTrainerArtifact
from ..exceptions import FeatureEngineeringError, ValidationError

logger = logging.getLogger(__name__)


class TrainingPipeline:
    def run(self) -> ModelTrainerArtifact:
        manager = ConfigurationManager()
        trainer = ModelTrainer(manager.get_model_trainer_config())
        return trainer.run(self.build_features())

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
