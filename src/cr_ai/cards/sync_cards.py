#!/usr/bin/env python3
"""
Download Clash Royale card stats and build a compact catalog for the AI.

Source:
    ClashStrategic/stats cards.json (combat numbers used by the game).
    Official Clash Royale API only returns name/id/icon without full combat stats,
    so we keep this community mirror as the numeric source of truth for now.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Allow `python src/cr_ai/cards/sync_cards.py` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cr_ai.paths import CARDS_CATALOG_JSON, CARDS_DIR, CARDS_RAW_JSON, CONFIGS_DIR


def _load_yaml_simple(path: Path) -> dict:
    """Minimal YAML subset loader (key: value) to avoid extra dependencies."""
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        result[key.strip()] = value.strip()
    return result


def download_cards(url: str, dest: Path) -> None:
    """Download remote JSON to dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "CR_AI/0.5 (card-catalog-sync)"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    dest.write_bytes(payload)


def _level_value(stat: object, level_key: str) -> float | int | None:
    if not isinstance(stat, dict):
        return None
    value = stat.get(level_key)
    if value is None:
        # fallback: first numeric value
        for item in stat.values():
            if isinstance(item, (int, float)):
                return item
        return None
    return value


def normalize_card(card: dict, reference_level: str) -> dict:
    """Flatten one raw card into AI-friendly fields."""
    return {
        "id": card.get("id"),
        "name": card.get("name"),
        "key": str(card.get("name", "")).strip().lower().replace(" ", "_"),
        "elixir": card.get("elixirCost"),
        "rarity": card.get("rarity"),
        "type": card.get("type"),  # Troop / Spell / Building ...
        "targets": card.get("targets") or [],
        "units": card.get("units"),
        "flying": bool(card.get("flying")),
        "evolution": bool(card.get("evolution")),
        "hero": bool(card.get("hero")),
        "hitspeed": card.get("hitspeed"),
        "speed": card.get("speed"),
        "range": card.get("range"),
        "deploy_time": card.get("deployTime"),
        "hitpoints": _level_value(card.get("hitpoints"), reference_level),
        "damage": _level_value(card.get("damage"), reference_level),
        "tower_damage": _level_value(card.get("towerDamage"), reference_level),
        "reference_level": reference_level,
        "skills": card.get("skills") or {},
        "evo_cycles": (card.get("evoStats") or {}).get("cycles"),
    }


def build_catalog(raw: dict, reference_level: str, source_url: str) -> dict:
    """Build compact catalog JSON from raw download."""
    cards = [normalize_card(card, reference_level) for card in raw.get("cards", [])]
    towers = [normalize_card(card, reference_level) for card in raw.get("towerCards", [])]
    cards.sort(key=lambda c: (c.get("elixir") is None, c.get("elixir") or 0, c["name"] or ""))
    by_name = {c["name"]: c for c in cards if c.get("name")}
    by_key = {c["key"]: c for c in cards if c.get("key")}
    return {
        "schema_version": 1,
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "source_url": source_url,
        "reference_level": reference_level,
        "card_count": len(cards),
        "tower_card_count": len(towers),
        "cards": cards,
        "tower_cards": towers,
        "by_name": by_name,
        "by_key": by_key,
    }


def main() -> int:
    cfg = _load_yaml_simple(CONFIGS_DIR / "cards.yaml")
    source_url = cfg.get("source_url", "")
    fallback_url = cfg.get("fallback_url", source_url)
    reference_level = cfg.get("reference_level", "level11")

    print(f"Downloading cards from: {source_url}")
    try:
        download_cards(source_url, CARDS_RAW_JSON)
        used_url = source_url
    except Exception as primary_error:
        print(f"[warn] primary source failed: {primary_error}")
        print(f"Trying fallback: {fallback_url}")
        download_cards(fallback_url, CARDS_RAW_JSON)
        used_url = fallback_url

    raw = json.loads(CARDS_RAW_JSON.read_text(encoding="utf-8"))
    catalog = build_catalog(raw, reference_level=reference_level, source_url=used_url)
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    CARDS_CATALOG_JSON.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Quick sanity print for miner deck staples
    must_have = ["Miner", "Wall Breakers", "Little Prince", "The Log"]
    missing = [name for name in must_have if name not in catalog["by_name"]]
    print(f"Saved catalog: {CARDS_CATALOG_JSON}")
    print(f"Cards: {catalog['card_count']} | Tower troops: {catalog['tower_card_count']}")
    if missing:
        print(f"[warn] missing cards: {missing}")
        return 1
    miner = catalog["by_name"]["Miner"]
    wb = catalog["by_name"]["Wall Breakers"]
    print(
        f"Miner: elixir={miner['elixir']} hp={miner['hitpoints']} dmg={miner['damage']} "
        f"speed={miner['speed']}"
    )
    print(
        f"Wall Breakers: elixir={wb['elixir']} hp={wb['hitpoints']} dmg={wb['damage']} "
        f"speed={wb['speed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
