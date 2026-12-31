"""Zoom-drag limits shared by the CT viewers (user 2026-12-31: a Zoom drag
sometimes magnified enormously — the image no longer showed anything one
could recognise).

The cause: the drag factor was ``1 - dy * 0.005``; when rendering lags, the
mouse moves arrive merged — one move of 200 px or more — and the factor went
to zero or below, so the view's half-height dropped to its 0.001 mm floor in
one step. Now:

* the factor is ``exp(-dy * 0.005)`` (the same for small moves, never 0 or
  negative), at most ×1.25 / ÷1.25 per mouse move;
* the view is never zoomed in past :data:`ZOOM_MIN_HALF_MM` of half-height
  (10 mm shown top to bottom — about 25 voxels of a 0.4 mm CT).
"""
from __future__ import annotations

import math

#: the smallest half-height (mm) a zoom-in drag reaches
ZOOM_MIN_HALF_MM = 5.0
#: the most one mouse move changes the zoom (× / ÷)
ZOOM_STEP_MAX = 1.25
#: drag pixels → zoom (as before: 0.5 % per pixel)
ZOOM_PER_PX = 0.005


def drag_factor(dy: float) -> float:
    """The half-height multiplier for a vertical drag of *dy* px: drag DOWN
    (dy > 0) → < 1 = zoom in, UP → > 1 = zoom out; always positive and
    within [1/ZOOM_STEP_MAX, ZOOM_STEP_MAX]."""
    try:
        f = math.exp(-float(dy) * ZOOM_PER_PX)
    except OverflowError:
        f = ZOOM_STEP_MAX
    return min(ZOOM_STEP_MAX, max(1.0 / ZOOM_STEP_MAX, f))


def zoom_half(half: float, factor: float,
              min_half: float = ZOOM_MIN_HALF_MM) -> float:
    """*half* (the view's half-height, mm) × *factor*, not zoomed in below
    *min_half* — a view already below it (set some other way) is not made
    smaller, nor pushed out by a zoom-in."""
    h = float(half)
    new = h * float(factor)
    if factor < 1.0:
        new = max(new, min(h, float(min_half)))
    return max(1e-3, new)
