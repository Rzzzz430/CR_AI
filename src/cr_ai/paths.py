"""Project path helpers. All tools should resolve paths from PROJECT_ROOT."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEOS_DIR = PROJECT_ROOT / "videos"
FRAMES_DIR = PROJECT_ROOT / "frames"
DATA_DIR = PROJECT_ROOT / "data"
CONFIGS_DIR = PROJECT_ROOT / "configs"
REPORTS_DIR = PROJECT_ROOT / "reports"

CARDS_DIR = DATA_DIR / "cards"
CARDS_RAW_JSON = CARDS_DIR / "cards_raw.json"
CARDS_CATALOG_JSON = CARDS_DIR / "catalog.json"

NOTATION_DIR = DATA_DIR / "notation"
FRAME_INDEX_CSV = DATA_DIR / "frame_index.csv"
