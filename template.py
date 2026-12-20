
import os
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s]: %(message)s:"
)

project_name = "retail_forecasting"

list_of_files = [

    # CI/CD
    ".github/workflows/ci.yaml",

    # Configuration
    "config/config.yaml",
    "params.yaml",
    "schema.yaml",

    # Artifacts
    "artifacts/.gitkeep",

    # Research
    "research/EDA.ipynb",
    "research/model_experiment.ipynb",

    # Source package
    f"src/{project_name}/__init__.py",

    # Components
    f"src/{project_name}/components/__init__.py",
    f"src/{project_name}/components/data_ingestion.py",
    f"src/{project_name}/components/data_validation.py",
    f"src/{project_name}/components/data_transformation.py",
    f"src/{project_name}/components/feature_engineering.py",
    f"src/{project_name}/components/model_trainer.py",
    f"src/{project_name}/components/model_evaluation.py",

    # Configuration manager
    f"src/{project_name}/config/__init__.py",
    f"src/{project_name}/config/configuration.py",

    # Entities
    f"src/{project_name}/entity/__init__.py",
    f"src/{project_name}/entity/config_entity.py",

    # Constants
    f"src/{project_name}/constants/__init__.py",

    # Utilities
    f"src/{project_name}/utils/__init__.py",
    f"src/{project_name}/utils/common.py",

    # Pipelines
    f"src/{project_name}/pipeline/__init__.py",
    f"src/{project_name}/pipeline/training_pipeline.py",
    f"src/{project_name}/pipeline/prediction_pipeline.py",

    # Testing
    "tests/__init__.py",
    "tests/test_data_validation.py",
    "tests/test_prediction.py",

    # Deployment and project files
    "main.py",
    "app.py",
    "Dockerfile",
    "requirements.txt",
    "setup.py",
    "README.md",
    ".gitignore",
    ".dockerignore",
]

for filepath in list_of_files:

    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)

    if filedir != "":
        os.makedirs(filedir, exist_ok=True)

        logging.info(
            f"Creating directory: {filedir}"
        )

    if not filepath.exists():

        with open(filepath, "w") as f:
            if filepath.suffix == ".ipynb":
                f.write(
                    '{"cells": [], "metadata": {}, '
                    '"nbformat": 4, "nbformat_minor": 5}'
                )

        logging.info(f"Creating file: {filepath}")

    else:
        logging.info(f"File already exists: {filepath}")
