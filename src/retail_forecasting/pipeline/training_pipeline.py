import logging

from ..components.data_ingestion import DataIngestion
from ..components.data_transformation import DataTransformation
from ..components.data_validation import DataValidation
from ..config.configuration import ConfigurationManager
from ..entity.artifact_entity import DataTransformationArtifact
from ..exceptions import ValidationError

logger = logging.getLogger(__name__)


class TrainingPipeline:
    def run(self) -> DataTransformationArtifact:
        manager = ConfigurationManager()
        artifact = DataIngestion(manager.get_data_ingestion_config()).run()
        validation = DataValidation(manager.get_data_validation_config())
        result = validation.run(artifact.snapshot_id, artifact.training)
        # Only the current snapshot and its successful decision can release training data.
        if result.status != "passed" or result.snapshot_id != artifact.snapshot_id:
            raise ValidationError(f"Validation {result.status}. See {result.report_path}")
        logger.info("Releasing validated snapshot %s for transformation", artifact.snapshot_id)
        transformation = DataTransformation(manager.get_data_transformation_config())
        return transformation.run(result, artifact.training)
