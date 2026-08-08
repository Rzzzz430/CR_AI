#!/usr/bin/env python3
"""Thin launcher: build dynamic 棋谱 from frame_index.csv."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cr_ai.notation.build_notation import main

if __name__ == "__main__":
    raise SystemExit(main())
