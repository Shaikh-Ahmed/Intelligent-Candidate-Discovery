"""
Utility helpers shared across modules.
"""
import json
import logging
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from functools import wraps
from datetime import datetime, date

logger = logging.getLogger("redrob_ranker")


def setup_logging(level: str = "INFO") -> None:
    """Configure structured logging for the application."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def timer(func):
    """Decorator to log execution time of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def read_docx_text(path: str | Path) -> str:
    """Extract raw text from a .docx file without external dependencies."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    paragraphs = []
    with zipfile.ZipFile(path) as z:
        xml_content = z.read("word/document.xml")
    tree = ET.fromstring(xml_content)
    for p in tree.iter(f"{{{ns}}}p"):
        texts = [t.text for t in p.iter(f"{{{ns}}}t") if t.text]
        if texts:
            paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def load_json(path: str | Path) -> dict | list:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict | list, path: str | Path) -> None:
    """Save data to a JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def normalize_text(text: str) -> str:
    """Lowercase and strip whitespace for comparison."""
    return text.strip().lower() if text else ""


def parse_date(date_str: str | None) -> date | None:
    """Parse a date string (YYYY-MM-DD) to a date object."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def days_between(d1: date | None, d2: date | None) -> int | None:
    """Calculate days between two dates."""
    if d1 is None or d2 is None:
        return None
    return abs((d2 - d1).days)


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division with default on zero denominator."""
    if denominator == 0:
        return default
    return numerator / denominator


def clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamp a value between min and max."""
    return max(min_val, min(max_val, value))


def gaussian_score(value: float, ideal_min: float, ideal_max: float,
                   sigma: float = 3.0) -> float:
    """
    Score based on proximity to an ideal range.
    Returns 1.0 if within [ideal_min, ideal_max], decays Gaussian-like outside.
    """
    import math
    if ideal_min <= value <= ideal_max:
        return 1.0
    if value < ideal_min:
        dist = ideal_min - value
    else:
        dist = value - ideal_max
    return math.exp(-0.5 * (dist / sigma) ** 2)
