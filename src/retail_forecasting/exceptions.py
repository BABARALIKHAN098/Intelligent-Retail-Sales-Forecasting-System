"""Custom exceptions shared by the pipeline stages."""

import sys


class CustomException(Exception):
    def __init__(self, error_message, error_detail=sys):
        super().__init__(error_message)

        _, _, exc_tb = error_detail.exc_info()

        if exc_tb is not None:
            while exc_tb.tb_next is not None:
                exc_tb = exc_tb.tb_next

            file_name = exc_tb.tb_frame.f_code.co_filename
            line_number = exc_tb.tb_lineno

            self.error_message = (
                f"Error occurred in Python script: [{file_name}] "
                f"at line number: [{line_number}] "
                f"Error message: [{error_message}]"
            )
        else:
            self.error_message = str(error_message)

    def __str__(self):
        return self.error_message


class PipelineError(CustomException):
    """Base for failures that stop the training pipeline."""


class IngestionError(PipelineError):
    """Source inspection or snapshot publication failed."""


class ValidationError(PipelineError, RuntimeError):
    """Validation blocked the handoff or failed to save its report."""


class TransformationError(PipelineError):
    """The daily dataset could not be built or verified."""


class FeatureEngineeringError(PipelineError):
    """Feature configuration, computation or verified publication failed."""


class ModelTrainerError(PipelineError):
    """A fit, evaluation or required remote tracking operation failed."""


class ModelEvaluationError(PipelineError):
    """A frozen forecast could not be verified, replayed or published."""
