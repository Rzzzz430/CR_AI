#!/usr/bin/env python3
"""Thin launcher: sync card stats into data/cards/catalog.json."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cr_ai.cards.sync_cards import main

if __name__ == "__main__":
    raise SystemExit(main())
