"""Lineup analysis from Sidearm basketball play-by-play pages."""

from .aggregate import lineup_table, segment_rows
from .boxscore import parse_game
from .lineups import build_segments

__all__ = ["parse_game", "build_segments", "segment_rows", "lineup_table"]
