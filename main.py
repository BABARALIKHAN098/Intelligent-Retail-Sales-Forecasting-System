import argparse
import logging
from pathlib import Path

from src.retail_forecasting.pipeline.training_pipeline import TrainingPipeline
from src.retail_forecasting.utils.logger import configure_logging

logger = logging.getLogger("src.retail_forecasting.main")


def main(evaluate_report: Path | None = None) -> int:
    log_path = configure_logging()
    logger.info("Pipeline log %s", log_path)
    try:
        pipeline = TrainingPipeline()
        result = (pipeline.run() if evaluate_report is None
                  else pipeline.evaluate_existing(evaluate_report))
    except Exception:
        # Log the exception chain once and signal failure to the calling process.
        logger.exception("Forecast pipeline stopped")
        return 1
    logger.info(
        "Evaluated %s scope=%s decision=%s reasons=%s metrics=%s remote=%s report=%s",
        result.best_model, result.scope, result.decision, result.reasons, result.metrics,
        result.mlflow_run_id, result.report_path,
    )
    return 2 if result.decision == "rejected" else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a retail forecast")
    parser.add_argument("--evaluate-report", type=Path, metavar="PATH",
                        help="Replay a completed training_report.json without retraining")
    raise SystemExit(main(parser.parse_args().evaluate_report))
