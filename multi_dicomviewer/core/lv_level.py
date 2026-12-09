"""SyncCT 按分 (level fraction) between the LV landmarks (user 2026-12-07).

The 按分 level of a CT is where its short-axis plane lies between ITS OWN
Apex point (0) and MV-AoV point (1), so two phases with different LV
lengths (end-systole vs mid-diastole) show the MV-AoV plane on both sides
together, the Apex plane on both sides together, and the levels between
divided in proportion. The position is measured along the short-axis
plane's normal: the plane at 1 passes exactly through the MV-AoV point and
at 0 exactly through the Apex point, even when the plane is not exactly
perpendicular to the long axis.

Works on both CT viewers (VTK / pygfx): they share ``_lv_apex``,
``_lv_valves``, ``_frame``, ``_pc``, ``_center``, ``_lv_cosync_axis()`` and
``lv_cosync_set_level_mm()``. None = a landmark is missing (the caller
falls back to the Epi extent).
"""
from __future__ import annotations

import numpy as np


def _point(v, which: str):
    try:
        if which == "apex":
            p = getattr(v, "_lv_apex", None)
        else:
            mv = (getattr(v, "_lv_valves", None) or {}).get("mitral")
            p = None if mv is None else mv[0]
        return None if p is None else np.asarray(p, float).reshape(3)
    except Exception:                                    # noqa: BLE001
        return None


def _plane(v):
    """(axis unit, plane normal n (n·axis > 0: + = toward the base), plane
    point, n·axis) of *v*'s short-axis-like pane, or None (no axis)."""
    info = v._lv_cosync_axis()
    if info is None:
        return None
    axis = np.asarray(info[1], float)
    best = None
    for k in ("A", "B"):
        try:
            n = np.asarray(v._frame[k][2], float)
            n = n / float(np.linalg.norm(n))
            c = float(n @ axis)
            if best is None or abs(c) > abs(best[1]):
                best = (k, c, n)
        except Exception:                                # noqa: BLE001
            continue
    if best is not None and abs(best[1]) >= 0.7:        # a short-axis-like pane
        k, c, n = best
        if c < 0:
            n, c = -n, -c
        p = np.asarray(v._pc[k], float)
    else:
        n, c, p = axis, 1.0, np.asarray(v._center, float)
    return axis, n, p, c


def _frame(v):
    """(apex point, MV-AoV point, axis unit, plane normal n (n·axis > 0),
    plane point, n·axis) or None."""
    A, M = _point(v, "apex"), _point(v, "mv")
    pl = _plane(v)
    if pl is None or A is None or M is None:
        return None
    axis, n, p, c = pl
    if abs(float((M - A) @ n)) < 1.0:                   # < 1 mm apart: no span
        return None
    return A, M, axis, n, p, c


def landmark_fraction(v):
    """The short-axis plane's 按分 level: 0 = through the Apex point, 1 =
    through the MV-AoV point. None when a landmark / the axis is missing."""
    f = _frame(v)
    if f is None:
        return None
    A, M, _axis, n, p, _c = f
    return float((p - A) @ n) / float((M - A) @ n)


def set_landmark_fraction(v, frac, silent: bool = False) -> bool:
    """Page *v* so its short-axis plane is at 按分 level *frac*. False when
    a landmark / the axis is missing (nothing moved)."""
    f = _frame(v)
    if f is None:
        return False
    A, M, _axis, n, p, c = f
    want = float(frac) * float((M - A) @ n)
    cur = float((p - A) @ n)
    lvl = v.lv_cosync_level_mm()
    if lvl is None:
        return False
    if abs(want - cur) < 1e-6:                  # already there: no re-slice
        return True
    # the level moves the centre ALONG the axis; each plane slides along its
    # own normal by (n·axis) per mm, so this lands the plane exactly
    v.lv_cosync_set_level_mm(float(lvl) + (want - cur) / c, silent=silent)
    return True


# ---- the "mm" level link (user 2026-12-07) --------------------------------
# Same mm from each CT's reference point plane (the MV-AoV point, or the
# Apex point when the images were aligned on it), measured along the
# short-axis plane's normal (+ = toward the base). Measured along the Epi
# long axis from its own origin instead, a pair matched on the MV-AoV plane
# put the shorter LV's plane ~7 mm BASAL of its Apex when the longer one
# showed its Apex plane — it must go past (apical to) it.
def landmark_offset_mm(v, which: str):
    """mm of the short-axis plane from the *which* ("mv" / "apex") point's
    plane, + toward the base. None when the point / axis is missing."""
    P, pl = _point(v, which), _plane(v)
    if P is None or pl is None:
        return None
    _axis, n, p, _c = pl
    return float((p - P) @ n)


def set_landmark_offset_mm(v, which: str, mm, silent: bool = False) -> bool:
    """Page *v* so its short-axis plane is *mm* from the *which* point's
    plane (+ toward the base). False when the point / axis is missing."""
    P, pl = _point(v, which), _plane(v)
    if P is None or pl is None:
        return False
    _axis, n, p, c = pl
    lvl = v.lv_cosync_level_mm()
    if lvl is None:
        return False
    cur = float((p - P) @ n)
    if abs(float(mm) - cur) < 1e-6:             # already there: no re-slice
        return True
    v.lv_cosync_set_level_mm(float(lvl) + (float(mm) - cur) / c,
                             silent=silent)
    return True


# ---- SyncCT 位置合わせ on an LV point (user 2026-12-07) ---------------------
# The right pane (B) becomes the long axis with the Apex→MV-AoV line vertical
# (base up) and the left pane (A) the short axis ⟂ that line through the chosen
# point, so the level link pages straight along the line between the two
# points (no tilt between the short-axis plane and the paging direction).
def axis_frames(v, which: str):
    """(point, {"A": (u, v, n), "B": (u, v, n)}) for aligning *v* on the
    *which* ("mv" / "apex" / "mid") point, or None when a point is missing. The long
    axis keeps the current right pane's horizontal direction as far as
    possible (only rotated so the line is vertical)."""
    A, M = _point(v, "apex"), _point(v, "mv")
    if A is None or M is None:
        return None
    axis = M - A
    L = float(np.linalg.norm(axis))
    if L < 1.0:
        return None
    axis = axis / L
    cands = []
    try:
        cands.append(np.asarray(v._frame["B"][0], float))
    except Exception:                                    # noqa: BLE001
        pass
    try:
        cands.append(np.asarray(v._lvv_epi_surf.axis.radial0, float))
    except Exception:                                    # noqa: BLE001
        pass
    cands += [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
    r = None
    for c in cands:
        c = c - float(c @ axis) * axis
        nc = float(np.linalg.norm(c))
        if nc > 0.3:
            r = c / nc
            break
    b = np.cross(axis, r)
    frames = {
        # long axis: across = r, up = the line (apex → base)
        "B": (r.copy(), axis.copy(), np.cross(r, axis)),
        # short axis, cardiology view (LV right, RV left) like the SAX pane
        "A": (-r, b, -axis),
    }
    # "mid" (MultiPhase-LV): centred between the two points, so the long axis
    # shows the whole LV
    P = A if which == "apex" else (0.5 * (A + M) if which == "mid" else M)
    return P.copy(), frames


def landmark_axis(v):
    """(apex point, unit Apex→MV-AoV, |MV-AoV − Apex|) or None."""
    A, M = _point(v, "apex"), _point(v, "mv")
    if A is None or M is None:
        return None
    d = M - A
    L = float(np.linalg.norm(d))
    if L < 1.0:
        return None
    return A, d / L, L
