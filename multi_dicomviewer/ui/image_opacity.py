"""画像の不透明度 — how opaque the IMAGE itself is drawn in every pane.

User 2026-12-11: a slider right of 「Text size」 in the top bar fades the
image (CT slice / slab MIP, XA, IVUS …) toward the black background, while
everything drawn on it — CPR / tree lines, measures, texts, tags — stays
fully visible: the Draw Point lines are seen clearly without touching the
WW/WL (hard to get back). 100 % = as usual, 0 % = no image. Not saved: every
start begins at 100 %, so a faded image never greets the next session.
"""
from __future__ import annotations

PCT_MIN = 0
PCT_MAX = 100

_pct: int = PCT_MAX


def clamp(pct) -> int:
    return max(PCT_MIN, min(PCT_MAX, int(pct)))


def pct(owner=None) -> int:
    """The opacity (%); with *owner* (a widget): its pane's own when it has
    one (ペイン別の表示, ui.pane_disp)."""
    if owner is not None:
        from multi_dicomviewer.ui import pane_disp
        v = pane_disp.lookup(owner, "op")
        if v is not None:
            return clamp(v)
    return int(_pct)


def set_pct(value) -> int:
    global _pct
    _pct = clamp(value)
    return _pct


def alpha(owner=None) -> float:
    """The image's opacity 0…1 (of *owner*'s pane when given)."""
    return float(pct(owner)) / 100.0
