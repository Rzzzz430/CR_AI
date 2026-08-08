"""
Dynamic chess-notation (棋谱) schema for Clash Royale.

A match notation is a time-ordered sequence of board states.
Vision modules fill units/hands/elixir later; this schema is the AI's
language for the game.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


Side = Literal["our", "enemy", "neutral"]
Phase = Literal["single_elixir", "double_elixir", "overtime", "unknown"]


@dataclass
class TilePos:
    x: float
    y: float


@dataclass
class UnitState:
    """One unit currently on the arena."""

    unit_id: str
    card_key: str
    card_name: str
    side: Side
    tile: TilePos
    hp: float | None = None
    hp_max: float | None = None
    evolved: bool = False
    conf: float | None = None  # detector confidence when available


@dataclass
class TowerState:
    name: str
    side: Side
    tile: TilePos
    alive: bool = True
    hp: float | None = None
    hp_max: float | None = None


@dataclass
class HandCard:
    card_key: str | None = None
    card_name: str | None = None
    slot: int | None = None  # 0-3 visible hand slots
    conf: float | None = None


@dataclass
class ActionEvent:
    """A detected or inferred play action at this tick."""

    side: Side
    card_key: str | None
    card_name: str | None
    tile: TilePos | None
    event_type: str = "place_card"  # place_card / spell / ability / unknown


@dataclass
class BoardTick:
    """One snapshot of the dynamic 棋谱."""

    t: float
    frame_id: str | None = None
    frame_path: str | None = None
    phase: Phase = "unknown"
    our_elixir: float | None = None
    enemy_elixir: float | None = None
    our_hand: list[HandCard] = field(default_factory=list)
    enemy_cards_seen: list[str] = field(default_factory=list)
    towers: list[TowerState] = field(default_factory=list)
    units: list[UnitState] = field(default_factory=list)
    actions: list[ActionEvent] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MatchNotation:
    """Whole-match dynamic notation file."""

    schema_version: int
    match_id: str
    source_video: str
    board: dict
    card_catalog_version: str
    ticks: list[BoardTick] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "match_id": self.match_id,
            "source_video": self.source_video,
            "board": self.board,
            "card_catalog_version": self.card_catalog_version,
            "meta": self.meta,
            "ticks": [tick.to_dict() for tick in self.ticks],
        }
