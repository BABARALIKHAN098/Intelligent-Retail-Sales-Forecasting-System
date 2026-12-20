import logging

from src.retail_forecasting.pipeline.training_pipeline import TrainingPipeline
from src.retail_forecasting.utils.logger import configure_logging

logger = logging.getLogger("src.retail_forecasting.main")


def main() -> int:
    log_path = configure_logging()
    logger.info("Pipeline log %s", log_path)
    try:
        result = TrainingPipeline().run()
    except Exception:
        # Log the exception chain once and signal failure to the calling process.
        logger.exception("Training pipeline stopped")
        return 1
    logger.info(
        "Completed %d rows with %d predictors. Report %s",
        result.rows,
        result.predictor_count,
        result.report_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
