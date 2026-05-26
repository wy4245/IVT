from pathlib import Path
import os

PROJECT_DIR = Path(__file__).resolve().parent.parent   # configs/ → IVT/

DEFAULT_STORAGE_DIR = Path(r"S:\파트타이머\@@개발_파트타이머\최우영\Request\IVT")

DATA_DIR = Path(os.environ.get(
    "IVT_DATA_DIR",
    str(DEFAULT_STORAGE_DIR / "data"),
))
RAW_DIR = Path(os.environ.get(
    "IVT_RAW_DIR",
    str(DEFAULT_STORAGE_DIR / "raw"),
))
CACHE_DIR = Path(os.environ.get(
    "IVT_CACHE_DIR",
    str(DATA_DIR / "raw"),
))
OUTPUT_DIR = Path(os.environ.get(
    "IVT_OUTPUT_DIR",
    str(DATA_DIR / "result"),
))
REFERENCE_DIR = Path(os.environ.get(
    "IVT_REFERENCE_DIR",
    str(DATA_DIR / "reference" if (DATA_DIR / "reference").exists() else CACHE_DIR),
))
