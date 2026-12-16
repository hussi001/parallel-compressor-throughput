"""Run log and CSV output."""
import csv
import logging
from pathlib import Path


def setup_logging(logfile: Path | None = None) -> None:
    """Log INFO messages to the console and, if given, to ``logfile``."""
    handlers = [logging.StreamHandler()]
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, "w", "utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=handlers)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    """Write a list of dicts as CSV; columns from the first row unless given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """Read a CSV written by ``write_csv`` (all values as strings)."""
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
