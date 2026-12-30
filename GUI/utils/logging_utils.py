import logging
import os
import sys
from pathlib import Path


def setup_logging(log_file):
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("medical_waste_gui")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info("Program started")
    logger.info("Python: %s", sys.executable)
    logger.info("Current working directory: %s", os.getcwd())
    logger.info("CONDA_DEFAULT_ENV: %s", os.environ.get("CONDA_DEFAULT_ENV"))
    return logger

