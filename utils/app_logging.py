import logging
from pathlib import Path

# Central logging setup for the finance assistant.
# It writes app events and internal errors to logs/app.log with timestamps.

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
LOG_FILE = LOG_DIR / "app.log"


# Configure file logging once, even when Streamlit reruns the app.
# The returned path is useful for tests and for confirming where logs are stored.
def setup_logging():
    LOG_DIR.mkdir(exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    log_file_path = str(LOG_FILE)
    has_file_handler = any(
        isinstance(handler, logging.FileHandler)
        and getattr(handler, "baseFilename", None) == log_file_path
        for handler in root_logger.handlers
    )

    if not has_file_handler:
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        ))
        root_logger.addHandler(file_handler)

    return LOG_FILE
