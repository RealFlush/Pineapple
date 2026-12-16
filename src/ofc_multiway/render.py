"""Standalone HTML rendering of hands and OFC boards, styled after the table view."""

from __future__ import annotations

import html
from typing import Sequence

from ofc.board import Board
from ofc.cards import Card, format_card

_SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
_RED_SUITS = {"h", "d"}

_CSS = """
body {
  margin: 0; padding: 20px; font-family: Arial, Helvetica, sans-serif;
  background: repeating-linear-gradient(90deg, #e9c39a 0 60px, #dcae7e 60px 120px);
}
.hand {
  display: inline-flex; align-items: center; gap: 12px;
  background: rgba(255,255,255,0.7); border-radius: 8px; padding: 12px 16px; margin-bottom: 20px;
}
.hand .label { font-weight: bold; margin-right: 8px; }
.options { display: flex; flex-wrap: wrap; gap: 24px; }
.option { min-width: 460px; }
.option h3 { margin: 0 0 6px 0; font-size: 15px; color: #3a2a1a; }
.table {
  background: #f9a9a6; border-radius: 8px; padding: 12px;
  display: flex; flex-direction: column; align-items: center; gap: 10px;
}
.row { display: flex; gap: 10px; justify-content: center; }
.card, .slot {
  width: 74px; height: 104px; box-sizing: border-box; border-radius: 6px;
}
.card {
  background: #fff; border: 1px solid #999; box-shadow: 1px 2px 3px rgba(0,0,0,0.3);
  display: flex; flex-direction: column; justify-content: space-between; padding: 6px;
  font-weight: bold; font-size: 20px;
}
.card .r { line-height: 1; }
.card .s { font-size: 34px; align-self: center; line-height: 1; }
.slot { border: 2px dashed #777; background: rgba(255,255,255,0.15); }
"""


def card_html(card: Card) -> str:
    token = format_card(card)
    rank = token[:-1].replace("T", "10")
    suit = token[-1]
    color = "#d00" if suit in _RED_SUITS else "#111"
    symbol = _SUIT_SYMBOL[suit]
    return (
        f'<div class="card" style="color:{color}">'
        f'<span class="r">{rank}</span><span class="s">{symbol}</span>'
        f"</div>"
    )


def _row(cards: Sequence[Card], capacity: int) -> str:
    items = [card_html(c) for c in cards]
    items += ['<div class="slot"></div>'] * (capacity - len(cards))
    return f'<div class="row">{"".join(items)}</div>'


def board_html(board: Board) -> str:
    """Three rows (top 3, middle 5, bottom 5) with dashed empty slots."""

    return (
        '<div class="table">'
        f"{_row(board.top, 3)}"
        f"{_row(board.middle, 5)}"
        f"{_row(board.bottom, 5)}"
        "</div>"
    )


def render_page(
    title: str,
    hand: Sequence[Card],
    entries: Sequence[tuple[str, Board]],
) -> str:
    """A page with the hand on top and one board per entry (label, board)."""

    hand_html = "".join(card_html(c) for c in hand)
    options = "".join(
        f'<section class="option"><h3>{html.escape(label)}</h3>{board_html(board)}</section>'
        for label, board in entries
    )
    return (
        "<!DOCTYPE html>"
        '<html lang="ru"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title>"
        f"<style>{_CSS}</style></head><body>"
        f'<div class="hand"><span class="label">Моя рука</span>{hand_html}</div>'
        f'<div class="options">{options}</div>'
        "</body></html>"
    )


def write_page(path: str, title: str, hand: Sequence[Card], entries: Sequence[tuple[str, Board]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(render_page(title, hand, entries))
