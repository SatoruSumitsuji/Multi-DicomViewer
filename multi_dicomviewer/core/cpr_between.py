"""Draw(範囲内) / Draw(延長) for 一括描出 (user 2026-11-29): a start,
optional middle points and an end are placed and saved (SaveNext); the
batch later draws each line between its points.

- trace_range: the line through the points in order, by the same lumen
  path search the Auto toggle runs when a Draw trace is finished
  (core.cpr_autotrack.trace_vessel) — both ends are known, so it never
  has to decide where to stop; nothing is drawn beyond the end.
- extend_from_end: Draw(延長) — the same, then traced on FROM THE END in
  the drawn direction by the Auto-Track until it meets another line (it
  ends there, a junction) or stops."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from multi_dicomviewer.core import cpr_autoextend as ax


@dataclass
class RangeResult:
    ctrl: np.ndarray                  # edit points start → end
    path: np.ndarray                  # dense centreline
    ok: bool
    stop: str                         # "ok" | "cancel" | "error: …" | "short"
    gaps: list = field(default_factory=list)   # [(s0, s1)] mm not followed
    gap_mm: float = 0.0


def trace_range(vol, dims, pts, cancel=None, progress=None) -> RangeResult:
    """The centreline through the user's points *pts* (start, middle
    points, end; world mm). *progress(stage, i, n, frac)*."""
    from multi_dicomviewer.core.cpr_autotrack import (TraceCancelled,
                                                      trace_vessel)
    P = np.asarray(pts, float).reshape(-1, 3)
    if len(P) < 2:
        return RangeResult(P, P, False, "short")

    def prog(stage, i, n, frac):
        if progress is not None:
            progress(stage, i, n, frac)
        if cancel is not None and cancel():
            return False
        return True

    try:
        r = trace_vessel(vol, dims, [p for p in P], progress=prog)
    except TraceCancelled:
        return RangeResult(P, P, False, "cancel")
    except Exception as exc:                             # noqa: BLE001
        return RangeResult(P, P, False, f"error: {type(exc).__name__}")
    if not r.ok or r.ctrl_mm is None or len(r.ctrl_mm) < 2:
        return RangeResult(P, P, False, r.message or "error")
    gaps = [tuple(map(float, g)) for g in (r.gaps or [])]
    gap_mm = float(sum(max(0.0, b - a) for a, b in gaps))
    # the ends are the user's start / end moved to their lumen centre (a
    # click on the lumen's edge is not kept there)
    ctrl = np.asarray(r.ctrl_mm, float)
    return RangeResult(ctrl, np.asarray(r.path_mm, float), True, "ok",
                       gaps, gap_mm)


def extend_from_end(vol, dims, path, targets, cancel=None, progress=None,
                    log=None):
    """Draw(延長): the line *path* (start → end) traced on FROM ITS END in
    the drawn direction by the Auto-Track, until it meets one of *targets*
    (other lines: it ends ON / beside it, a junction) or stops. Returns
    (ctrl start → new end, ToTreeResult)."""
    r = ax.trace_to_tree(vol, dims, np.asarray(path, float), targets,
                         cancel=cancel, progress=progress, log=log,
                         from_end=True)
    return np.asarray(r.ctrl, float)[::-1], r
