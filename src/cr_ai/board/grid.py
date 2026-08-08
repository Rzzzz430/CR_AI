"""
Clash Royale arena grid helpers.

The board is modeled as an 18 x 32 tile grid (community standard):
- x: 0 (left) -> 17 (right)
- y: 0 (our back) -> 31 (enemy back)

Pixel <-> tile conversion depends on an arena ROI inside the video frame.
ROI will be calibrated later per video source; defaults live in configs/board.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArenaROI:
    """Normalized rectangle of the playable arena inside a video frame."""

    x0: float
    y0: float
    x1: float
    y1: float

    def clamp(self) -> "ArenaROI":
        return ArenaROI(
            x0=max(0.0, min(1.0, self.x0)),
            y0=max(0.0, min(1.0, self.y0)),
            x1=max(0.0, min(1.0, self.x1)),
            y1=max(0.0, min(1.0, self.y1)),
        )


@dataclass(frozen=True)
class BoardConfig:
    width_tiles: int = 18
    height_tiles: int = 32
    river_y_min: int = 15
    river_y_max: int = 16
    towers: dict | None = None
    arena_roi: ArenaROI | None = None


def _parse_simple_yaml(path: Path) -> dict:
    """Tiny YAML reader for our board config subset."""
    text = path.read_text(encoding="utf-8")
    root: dict = {}
    current_map: dict | None = None
    current_map_key: str | None = None

    for raw in text.splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if indent == 0 and line.endswith(":") and ":" == line[-1]:
            key = line[:-1]
            root[key] = {}
            current_map = root[key]
            current_map_key = key
            continue
        if indent == 0 and ":" in line:
            key, value = line.split(":", 1)
            root[key.strip()] = _auto_cast(value.strip())
            current_map = None
            current_map_key = None
            continue
        if indent == 2 and current_map is not None and ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value.startswith("{") and value.endswith("}"):
                current_map[key] = _parse_inline_map(value)
            else:
                current_map[key] = _auto_cast(value)
            continue
        # nested under arena_roi style maps already handled
        _ = current_map_key
    return root


def _auto_cast(value: str):
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def _parse_inline_map(text: str) -> dict:
    body = text.strip()[1:-1]
    result = {}
    for part in body.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        result[k.strip()] = _auto_cast(v.strip())
    return result


def load_board_config(path: Path) -> BoardConfig:
    raw = _parse_simple_yaml(path)
    roi_raw = raw.get("arena_roi") or {}
    roi = ArenaROI(
        x0=float(roi_raw.get("x0", 0.08)),
        y0=float(roi_raw.get("y0", 0.12)),
        x1=float(roi_raw.get("x1", 0.92)),
        y1=float(roi_raw.get("y1", 0.78)),
    ).clamp()
    return BoardConfig(
        width_tiles=int(raw.get("width_tiles", 18)),
        height_tiles=int(raw.get("height_tiles", 32)),
        river_y_min=int(raw.get("river_y_min", 15)),
        river_y_max=int(raw.get("river_y_max", 16)),
        towers=raw.get("towers") or {},
        arena_roi=roi,
    )


def pixel_to_tile(
    px: float,
    py: float,
    frame_w: int,
    frame_h: int,
    board: BoardConfig,
) -> tuple[float, float]:
    """
    Convert absolute pixel coordinates to floating tile coordinates.

    Returns (tile_x, tile_y). Values may be slightly outside [0, max]
    if the point is outside the configured arena ROI.
    """
    assert board.arena_roi is not None
    roi = board.arena_roi
    nx = px / frame_w
    ny = py / frame_h
    rel_x = (nx - roi.x0) / max(1e-6, (roi.x1 - roi.x0))
    rel_y = (ny - roi.y0) / max(1e-6, (roi.y1 - roi.y0))
    # Image y grows downward; board y grows toward enemy (up the screen),
    # so invert rel_y.
    tile_x = rel_x * board.width_tiles
    tile_y = (1.0 - rel_y) * board.height_tiles
    return tile_x, tile_y


def tile_to_pixel(
    tile_x: float,
    tile_y: float,
    frame_w: int,
    frame_h: int,
    board: BoardConfig,
) -> tuple[float, float]:
    """Inverse of pixel_to_tile."""
    assert board.arena_roi is not None
    roi = board.arena_roi
    rel_x = tile_x / board.width_tiles
    rel_y = 1.0 - (tile_y / board.height_tiles)
    nx = roi.x0 + rel_x * (roi.x1 - roi.x0)
    ny = roi.y0 + rel_y * (roi.y1 - roi.y0)
    return nx * frame_w, ny * frame_h


def clamp_tile(tile_x: float, tile_y: float, board: BoardConfig) -> tuple[float, float]:
    return (
        max(0.0, min(float(board.width_tiles), tile_x)),
        max(0.0, min(float(board.height_tiles), tile_y)),
    )
