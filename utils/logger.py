import logging
import sys
from datetime import datetime
from logging import Logger

from colorlog import ColoredFormatter

from utils.save import get_output_path

color_fmt = ColoredFormatter(
        "%(log_color)s%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'green',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'bold_red'
        }
    )
import logging
import sys
import os
from datetime import datetime

def setup_root_logger(log_file: str = None, level=logging.INFO, reset=False):
    """
    Sets up (or resets) the global root logger.
    If reset=True, all existing handlers are removed so that a new training run
    starts with a clean logger.
    """
    # Default logfile
    if log_file is None:
        os.makedirs("logs", exist_ok=True)
        log_file = f"logs/train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # If reset requested OR no handlers exist
    if reset or not root_logger.handlers:
        # Remove all existing handlers (full reset)
        for h in root_logger.handlers[:]:
            root_logger.removeHandler(h)
            h.close()

        # Quiet down matplotlib
        logging.getLogger("matplotlib").setLevel(logging.WARNING)
        logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)

        # Formats
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(fmt)  # ← change if you want colors
        root_logger.addHandler(console_handler)

        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(fmt)
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Returns a child logger that inherits the current root logger handlers.
    """
    return logging.getLogger(name)


def format_duration(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:d}h {minutes:02d}m {secs:02d}s"

def log_metrics(metrics: dict, duration: float, epoch: int, partition: str, logger: Logger):

    logger.info(f"Finished epoch {epoch} on {partition}-set || Duration: {format_duration(duration)}")
    indent = " " * 4
    for key, value in metrics.items():
        logger.info(f"{indent}{key}: {value}")

    



