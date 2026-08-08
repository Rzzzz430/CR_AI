#!/usr/bin/env python3
"""
Build a dynamic 棋谱 skeleton from existing frame_index.csv.

This stage does NOT detect cards yet.
It converts "a folder of jpgs" into "a time-ordered board state sequence"
that later vision modules can fill (units / hands / elixir / actions).

Output:
    data/notation/{match_id}.json     full notation
    data/notation/{match_id}.jsonl    one tick per line (training-friendly)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cr_ai.board.grid import load_board_config
from cr_ai.notation.schema import BoardTick, MatchNotation, TilePos, TowerState
from cr_ai.paths import (
    CARDS_CATALOG_JSON,
    CONFIGS_DIR,
    FRAME_INDEX_CSV,
    NOTATION_DIR,
    PROJECT_ROOT,
)


YOUTUBE_ID_RE = re.compile(r"\[([A-Za-z0-9_-]{6,})\]\s*$")


def make_match_id(video_name: str) -> str:
    """
    Build a stable match_id from a video name.

    Prefer embedded YouTube id if present in the filename.
    Do NOT use Path.stem here: titles like "2.9 deck [id]" would be truncated.
    """
    name = video_name
    lower = name.lower()
    for ext in (".mp4", ".mov", ".mkv", ".webm"):
        if lower.endswith(ext):
            name = name[: -len(ext)]
            break

    yt = YOUTUBE_ID_RE.search(name)
    if yt:
        return f"cr_{yt.group(1)}"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return f"cr_{cleaned[:48]}"


def infer_phase(t: float, duration: float) -> str:
    """Rough phase prior from match clock. Vision/OCR can override later."""
    # Typical ladder: double elixir ~2:00 left in 3:00, overtime after 0:00.
    # Without OCR we only approximate from absolute timestamp.
    if duration <= 0:
        return "unknown"
    remaining_ratio = 1.0 - (t / duration)
    if t >= duration:
        return "overtime"
    # Heuristic placeholders until we read the in-game timer.
    if remaining_ratio < 0.34:
        return "double_elixir"
    return "single_elixir"


def default_towers(board_cfg) -> list[TowerState]:
    towers = []
    mapping = {
        "our_king": ("our", "king"),
        "our_left": ("our", "left_princess"),
        "our_right": ("our", "right_princess"),
        "enemy_king": ("enemy", "king"),
        "enemy_left": ("enemy", "left_princess"),
        "enemy_right": ("enemy", "right_princess"),
    }
    for key, (side, name) in mapping.items():
        pos = (board_cfg.towers or {}).get(key) or {}
        towers.append(
            TowerState(
                name=name,
                side=side,  # type: ignore[arg-type]
                tile=TilePos(x=float(pos.get("x", 0.0)), y=float(pos.get("y", 0.0))),
                alive=True,
            )
        )
    return towers


def read_frame_index(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run src/build_frame_index.py first."
        )
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def group_by_video(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["video_name"]].append(row)
    for video_name in groups:
        groups[video_name].sort(key=lambda r: int(float(r["timestamp_sec"])))
    return groups


def build_match_notation(
    video_name: str,
    rows: list[dict[str, str]],
    board_cfg,
    catalog_version: str,
) -> MatchNotation:
    match_id = make_match_id(video_name)
    duration = float(rows[-1]["timestamp_sec"]) if rows else 0.0
    source_video = rows[0].get("source_video_path", "") if rows else ""
    towers = default_towers(board_cfg)

    ticks: list[BoardTick] = []
    for row in rows:
        t = float(row["timestamp_sec"])
        ticks.append(
            BoardTick(
                t=t,
                frame_id=row.get("frame_id"),
                frame_path=row.get("frame_path"),
                phase=infer_phase(t, duration),  # type: ignore[arg-type]
                towers=[TowerState(**{**tower.__dict__, "tile": TilePos(tower.tile.x, tower.tile.y)}) for tower in towers],
                units=[],  # filled by vision later
                our_hand=[],
                actions=[],
                notes={
                    "units_status": "pending_detection",
                    "elixir_status": "pending_ocr",
                    "hand_status": "pending_detection",
                },
            )
        )

    return MatchNotation(
        schema_version=1,
        match_id=match_id,
        source_video=source_video,
        board={
            "width_tiles": board_cfg.width_tiles,
            "height_tiles": board_cfg.height_tiles,
            "river_y_min": board_cfg.river_y_min,
            "river_y_max": board_cfg.river_y_max,
            "towers": board_cfg.towers,
            "arena_roi": {
                "x0": board_cfg.arena_roi.x0,
                "y0": board_cfg.arena_roi.y0,
                "x1": board_cfg.arena_roi.x1,
                "y1": board_cfg.arena_roi.y1,
            }
            if board_cfg.arena_roi
            else None,
        },
        card_catalog_version=catalog_version,
        ticks=ticks,
        meta={
            "video_name": video_name,
            "tick_count": len(ticks),
            "duration_sec": duration,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "representation": "dynamic_cr_notation",
            "purpose": "Convert video frames into AI-readable board states (棋谱).",
        },
    )


def write_notation(notation: MatchNotation) -> tuple[Path, Path]:
    NOTATION_DIR.mkdir(parents=True, exist_ok=True)
    json_path = NOTATION_DIR / f"{notation.match_id}.json"
    jsonl_path = NOTATION_DIR / f"{notation.match_id}.jsonl"

    payload = notation.to_dict()
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with jsonl_path.open("w", encoding="utf-8") as f:
        for tick in payload["ticks"]:
            line = {
                "match_id": notation.match_id,
                **tick,
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return json_path, jsonl_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build dynamic CR 棋谱 from frame index.")
    parser.add_argument(
        "--interval",
        type=int,
        default=1,
        help="Keep one tick every N seconds from frame_index (default: 1 = all).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    board_cfg = load_board_config(CONFIGS_DIR / "board.yaml")

    if not CARDS_CATALOG_JSON.exists():
        print(f"[error] missing card catalog: {CARDS_CATALOG_JSON}")
        print("Run: python src/cr_ai/cards/sync_cards.py")
        return 1

    catalog = json.loads(CARDS_CATALOG_JSON.read_text(encoding="utf-8"))
    catalog_version = catalog.get("synced_at", "unknown")

    rows = read_frame_index(FRAME_INDEX_CSV)
    if args.interval > 1:
        rows = [r for r in rows if int(float(r["timestamp_sec"])) % args.interval == 0]

    groups = group_by_video(rows)
    if not groups:
        print("[error] frame_index is empty.")
        return 1

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Frame index  : {FRAME_INDEX_CSV}")
    print(f"Videos found : {len(groups)}")

    for video_name, video_rows in groups.items():
        notation = build_match_notation(
            video_name=video_name,
            rows=video_rows,
            board_cfg=board_cfg,
            catalog_version=catalog_version,
        )
        json_path, jsonl_path = write_notation(notation)
        print(f"\nMatch {notation.match_id}")
        print(f"  video   : {video_name}")
        print(f"  ticks   : {len(notation.ticks)}")
        print(f"  json    : {json_path}")
        print(f"  jsonl   : {jsonl_path}")
        print("  units   : pending_detection (next: vision)")

    print("\nDone. Dynamic 棋谱 skeleton is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
