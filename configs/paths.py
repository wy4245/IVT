from pathlib import Path
import os

PROJECT_DIR = Path(__file__).resolve().parent.parent   # configs/ → IVT/
RAW_DIR = Path(os.environ.get("IVT_RAW_DIR", str(PROJECT_DIR / "raw")))
CACHE_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "result"
