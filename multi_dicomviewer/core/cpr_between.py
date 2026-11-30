"""Draw(範囲内) / Draw(延長) for 側枝抽出 (user 2026-11-29): a start,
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
    kept_mm: float = 0.0              # left as the drawn line (not clear)


# 側枝抽出 (user 2026-11-29): a stretch the trace cannot follow CLEARLY is
# left as the line the user drew. Unclear = the centre clearly darker than
# the line's own lumen (below bg + UNCLEAR_FRAC·(lumen − bg), the lumen =
# the line's brighter quarter), or a gap the trace reported.
UNCLEAR_FRAC = 0.5
UNCLEAR_BG = 50.0
UNCLEAR_MIN_MM = 1.5          # shorter dips are kept traced
UNCLEAR_PAD_MM = 1.0
UNCLEAR_JOIN_MM = 3.0         # unclear stretches this close: one stretch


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
    path = np.asarray(r.path_mm, float)
    ctrl, path, kept = keep_unclear(vol, dims, P, ctrl, path, gaps)
    return RangeResult(ctrl, path, True, "ok", gaps, gap_mm, kept)


def unclear_stretches(vol, dims, path, gaps=()):
    """[(s0, s1)] arc mm of *path* the trace did not follow clearly (see
    UNCLEAR_FRAC), padded and joined."""
    from scipy import ndimage
    P = np.asarray(path, float).reshape(-1, 3)
    if len(P) < 3:
        return []
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                                        axis=1))])
    sx, sy, sz = (float(v) for v in dims)
    hu = ndimage.map_coordinates(
        np.asarray(vol, np.float32), [P[:, 2] / sz, P[:, 1] / sy,
                                      P[:, 0] / sx], order=1, mode="nearest")
    ds = max(1e-3, float(np.median(np.diff(s))))
    hu = ndimage.gaussian_filter1d(hu, 0.4 / ds)
    lum = float(np.percentile(hu, 75))
    low = hu < UNCLEAR_BG + UNCLEAR_FRAC * (lum - UNCLEAR_BG)
    runs = []
    i = 0
    while i < len(low):
        if low[i]:
            j = i
            while j + 1 < len(low) and low[j + 1]:
                j += 1
            if s[j] - s[i] >= UNCLEAR_MIN_MM:
                runs.append([float(s[i]), float(s[j])])
            i = j + 1
        else:
            i += 1
    for a, b in gaps or ():
        if b - a >= UNCLEAR_MIN_MM:
            runs.append([float(a), float(b)])
    runs = sorted([max(0.0, a - UNCLEAR_PAD_MM), min(s[-1], b + UNCLEAR_PAD_MM)]
                  for a, b in runs)
    out = []
    for a, b in runs:
        if out and a - out[-1][1] <= UNCLEAR_JOIN_MM:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def keep_unclear(vol, dims, clicks, ctrl, path, gaps=()):
    """The traced line with each unclear stretch replaced by the line the
    user drew there (the spline through their points). Returns (ctrl,
    path, kept_mm); unchanged when all of it is clear."""
    from multi_dicomviewer.core.centerline import CenterLine
    P = np.asarray(path, float)
    C = np.asarray(ctrl, float)
    st = unclear_stretches(vol, dims, P, gaps)
    if not st or len(clicks) < 2:
        return C, P, 0.0
    try:
        drawn = CenterLine.from_points([np.asarray(q, float) for q in clicks],
                                       step_mm=0.25).points
    except Exception:                                    # noqa: BLE001
        return C, P, 0.0
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                                        axis=1))])

    def at(a):
        return np.array([np.interp(a, s, P[:, k]) for k in range(3)])

    def near_drawn(q):
        return int(np.argmin(np.linalg.norm(drawn - q, axis=1)))
    sc = np.array([s[int(np.argmin(np.linalg.norm(P - q, axis=1)))]
                   for q in C])
    out_c, out_p = [], []
    kept = 0.0
    pos = 0.0
    for a, b in st:
        if b - a < 1e-6:
            continue
        # traced part before the stretch
        m = (s >= pos) & (s < a)
        out_p.extend(P[m]); out_p.append(at(a))
        out_c.extend(C[(sc >= pos) & (sc < a)])
        out_c.append(at(a))
        # the drawn line across it (from where the trace leaves to where
        # it comes back)
        i0, i1 = near_drawn(at(a)), near_drawn(at(b))
        if i1 > i0 + 1:
            seg = drawn[i0:i1 + 1]
            # the drawn shape, joined to where the trace leaves and comes
            # back (no step at either end)
            ls = np.concatenate([[0.0], np.cumsum(np.linalg.norm(
                np.diff(seg, axis=0), axis=1))])
            t = (ls / max(ls[-1], 1e-6))[:, None]
            seg = seg + (1.0 - t) * (at(a) - seg[0]) + t * (at(b) - seg[-1])
            out_p.extend(seg)
            # its edit points: every ~3 mm of the drawn line
            ls = np.concatenate([[0.0], np.cumsum(np.linalg.norm(
                np.diff(seg, axis=0), axis=1))])
            n = max(1, int(round(ls[-1] / 3.0)))
            for t in np.linspace(0.0, ls[-1], n + 1)[1:-1]:
                out_c.append(np.array([np.interp(t, ls, seg[:, k])
                                       for k in range(3)]))
            kept += float(ls[-1])
        out_c.append(at(b)); out_p.append(at(b))
        pos = b
    m = s > pos
    out_p.extend(P[m])
    out_c.extend(C[sc > pos])
    if not len(out_c) or np.linalg.norm(out_c[-1] - C[-1]) > 1e-6:
        out_c.append(C[-1])
    if np.linalg.norm(out_c[0] - C[0]) > 1e-6:
        out_c.insert(0, C[0])
    oc = [out_c[0]]
    for q in out_c[1:]:                      # no duplicated points
        if np.linalg.norm(q - oc[-1]) > 0.3:
            oc.append(q)
    return np.asarray(oc, float), np.asarray(out_p, float), kept


def extend_params(ctrl_mm: float = 5.0):
    """The Auto-Track for Draw(延長) in 側枝抽出 (user 2026-11-29: not into
    the fine detail — only what it follows clearly): no bridging over a
    narrowing, no faint-peak / round-lumen rescue, a thin vessel (< 0.8 mm
    radius) or a low contrast ends it."""
    return ax.ExtendParams(bridge_steps=0, peak_rescue=False,
                           round_rescue=False, min_radius_mm=0.8,
                           min_contrast_hu=150.0, ctrl_mm=float(ctrl_mm))


def extend_from_end(vol, dims, path, targets, cancel=None, progress=None,
                    log=None, ctrl_mm: float = 5.0):
    """Draw(延長): the line *path* (start → end) traced on FROM ITS END in
    the drawn direction by the Auto-Track, until it meets one of *targets*
    (other lines: it ends ON / beside it, a junction) or stops. Returns
    (ctrl start → new end, ToTreeResult)."""
    r = ax.trace_to_tree(vol, dims, np.asarray(path, float), targets,
                         prm=extend_params(ctrl_mm), cancel=cancel,
                         progress=progress, log=log, from_end=True)
    return np.asarray(r.ctrl, float)[::-1], r
