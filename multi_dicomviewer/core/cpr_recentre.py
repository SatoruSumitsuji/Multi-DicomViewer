"""中心点補正 (user 2026-11-30): every CPR line (LM / LAD / LCX / RCA and
the branches) moved onto the centre of its own lumen, automatically —
but never forced (user 2026-11-29/30: 無理して修正しない, ルートが分かり
づらい所に点を増やさない).

The line is sampled densely, each sample goes to the centre of the lumen
it is in (core.lumen_centre.centre_points, *climb* mode: never over a
waist into a neighbouring vessel / a vein; at most the lumen's radius
+ 0.5 mm; a section where the lumen is much wider than the line's own —
a junction, the aorta at the ostium — or no lumen at all is left as it
is). Then:

* a stretch the line cannot follow CLEARLY (the same test as 側枝抽出:
  core.cpr_between.unclear_stretches — the centre clearly darker than the
  line's own lumen) keeps the drawn line AND its edit points exactly;
* a clear stretch whose correction is tiny (< MIN_MOVE_MM everywhere —
  image noise) is left as it is too;
* only the remaining (clear, really moved) stretches are replaced, joined
  to the unchanged parts without a step, and get new edit points about
  ctrl_mm apart — inside those stretches only.
A line with nothing to correct comes back unchanged (moved 0).
"""
from __future__ import annotations

import numpy as np

#: the dense sampling step of the line (mm)
STEP_MM = 0.25
#: a sample moves at most this far (mm) — the line is ON its vessel
#: already, it is only brought to the centre
MOVE_MAX_MM = 1.5
#: a clear stretch whose samples all move less than this is left as drawn
MIN_MOVE_MM = 0.3
#: the correction fades in over this arc (mm) next to an unchanged part
RAMP_MM = 1.0
#: new edit points closer than this (arc mm) to a kept one are dropped
DEDUP_MM = 1.0


def _runs(mask):
    """[(i0, i1)] index runs (inclusive) where *mask* is True."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def recentre_line(vol, dims, ctrl, keep_start=False, ctrl_mm=3.0):
    """The line through the edit points *ctrl* (N, 3 world mm) moved to
    its lumen's centre where it is clearly seen (see the module doc).
    *keep_start*: the first point stays (it lies on the parent line).
    Returns (new ctrl (M, 3), dense path, max move mm, corrected mm);
    max move 0 = nothing changed (the ctrl given back as it was)."""
    from scipy import ndimage

    from multi_dicomviewer.core.centerline import CenterLine
    from multi_dicomviewer.core.cpr_autotrack import _smooth, _tangents
    from multi_dicomviewer.core.cpr_between import unclear_stretches
    from multi_dicomviewer.core.lumen_centre import centre_points
    C = np.asarray(ctrl, float).reshape(-1, 3)
    if len(C) < 2:
        return C.copy(), C.copy(), 0.0, 0.0
    Pd = CenterLine.from_points(C, step_mm=STEP_MM).points
    if len(Pd) < 3:
        return C.copy(), Pd.copy(), 0.0, 0.0
    volf = vol if vol.dtype == np.float32 else vol.astype(np.float32)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Pd, axis=0),
                                                        axis=1))])
    T = _tangents(_smooth(Pd, 2.0 / STEP_MM, keep_ends=False))
    # the line's own lumen radius (every 5 mm): a much wider lumen (a
    # junction, an ostium) moves nothing
    k5 = max(1, int(round(5.0 / STEP_MM)))
    rr = []
    centre_points(volf, dims, Pd[::k5], T[::k5], move_max=0.0, radii=rr)
    rr = np.asarray(rr, float)
    r_line = float(np.nanmedian(rr)) if np.isfinite(rr).any() else 1.5
    moved = centre_points(volf, dims, Pd, T, move_max=MOVE_MAX_MM,
                          radius_cap=True, climb=True,
                          big_mm=min(3.0, 1.4 * r_line + 0.2))
    moved = _smooth(moved, 1.0 / STEP_MM, keep_ends=True)
    D = moved - Pd
    # ---- where the line stays exactly as drawn --------------------------
    fixed = np.zeros(len(Pd), bool)
    for a, b in unclear_stretches(volf, dims, moved):    # not clearly seen
        fixed |= (s >= a) & (s <= b)
    if keep_start:
        fixed[0] = True                                  # on its parent
    # a clear stretch whose correction is only noise
    for i0, i1 in _runs(~fixed):
        if float(np.linalg.norm(D[i0:i1 + 1], axis=1).max()) < MIN_MOVE_MM:
            fixed[i0:i1 + 1] = True
    if fixed.all():
        return C.copy(), Pd, 0.0, 0.0
    # the correction fades in next to an unchanged part (no step)
    if fixed.any():
        # samples are STEP_MM apart along the line
        near = ndimage.distance_transform_edt(~fixed) * STEP_MM
        w = np.clip(near / RAMP_MM, 0.0, 1.0)
    else:
        w = np.ones(len(Pd))
    out = Pd + D * w[:, None]
    mv = float(np.linalg.norm(out - Pd, axis=1).max())
    if mv < 1e-6:
        return C.copy(), Pd, 0.0, 0.0
    # ---- edit points: the drawn ones where the line is unchanged, new ones
    # (~ctrl_mm apart) only inside the corrected stretches
    changed = w > 0.0
    sc = np.array([s[int(np.argmin(np.linalg.norm(Pd - q, axis=1)))]
                   for q in C])
    ci = np.clip(np.searchsorted(s, sc), 0, len(s) - 1)
    pts = []                                             # (arc, point)
    for k, q in enumerate(C):
        if not changed[ci[k]]:
            pts.append((float(sc[k]), q.copy()))
    corr_mm = 0.0
    for i0, i1 in _runs(changed):
        a = s[max(i0 - 1, 0)]                            # last unchanged
        b = s[min(i1 + 1, len(s) - 1)]                   # first unchanged
        corr_mm += float(s[i1] - s[i0])
        n = max(1, int(round((b - a) / max(ctrl_mm, 0.5))))
        for t in np.linspace(a, b, n + 1):
            j = int(np.clip(np.searchsorted(s, t), 0, len(s) - 1))
            pts.append((float(s[j]), out[j].copy()))
    # the line's two ends always
    pts.append((0.0, out[0].copy()))
    pts.append((float(s[-1]), out[-1].copy()))
    pts.sort(key=lambda e: e[0])
    kept_arcs = [float(sc[k]) for k in range(len(C)) if not changed[ci[k]]]
    nc = []
    for arc, q in pts:
        if nc and abs(arc - nc[-1][0]) < 1e-6:
            continue
        # a new point right next to a kept drawn point: the drawn one wins
        if any(abs(arc - ka) < DEDUP_MM and abs(arc - ka) > 1e-6
               for ka in kept_arcs) and arc not in kept_arcs \
                and 0.0 < arc < float(s[-1]):
            continue
        nc.append((arc, q))
    nc = np.asarray([q for _a, q in nc], float)
    if len(nc) < 2:
        return C.copy(), Pd, 0.0, 0.0
    return nc, out, mv, corr_mm


def recentre_points(vol, dims, ctrl, keep_start=False, on_point=None):
    """中心点補正 on a line still waiting for 側枝抽出 (user 2026-11-30): the
    line is only the points the user clicked, so only THOSE are brought to
    their lumen's centre - none added, none dropped (側枝抽出 traces
    between them later). The same restraint as recentre_line: a point
    where the lumen is not clearly seen (the same test along the line), a
    much wider lumen, no lumen, or a move < MIN_MOVE_MM stays exactly;
    *keep_start*: the first point stays (on its parent). Returns (new
    points (N, 3), max move mm); max move 0 = nothing changed."""
    from multi_dicomviewer.core.centerline import CenterLine
    from multi_dicomviewer.core.cpr_autotrack import _smooth, _tangents
    from multi_dicomviewer.core.cpr_between import unclear_stretches
    from multi_dicomviewer.core.lumen_centre import (CAP_TIERS,
                                                     centre_points)
    C = np.asarray(ctrl, float).reshape(-1, 3)
    if len(C) < 2:
        return C.copy(), 0.0
    Pd = CenterLine.from_points(C, step_mm=STEP_MM).points
    if len(Pd) < 3:
        return C.copy(), 0.0
    volf = vol if vol.dtype == np.float32 else vol.astype(np.float32)
    Td = _tangents(_smooth(Pd, 2.0 / STEP_MM, keep_ends=False))
    ki = np.array([int(np.argmin(np.linalg.norm(Pd - q, axis=1))) for q in C])
    T = Td[ki]
    k5 = max(1, int(round(5.0 / STEP_MM)))
    rr = []
    centre_points(volf, dims, Pd[::k5], Td[::k5], move_max=0.0, radii=rr)
    rr = np.asarray(rr, float)
    r_line = float(np.nanmedian(rr)) if np.isfinite(rr).any() else 1.5
    # (HU over 250 — else 150 — counted as that tier: a point the user
    # set on a calcification still finds its lumen, user 2026-12-14)
    moved = centre_points(volf, dims, C, T, move_max=MOVE_MAX_MM,
                          radius_cap=True, climb=True,
                          big_mm=min(3.0, 1.4 * r_line + 0.2),
                          on_point=on_point, cap_tiers=CAP_TIERS)
    # not clearly seen: tested along the line through the CENTRED points
    try:
        Pm = CenterLine.from_points(moved, step_mm=STEP_MM).points
        sm = np.concatenate([[0.0], np.cumsum(np.linalg.norm(
            np.diff(Pm, axis=0), axis=1))])
        st = unclear_stretches(volf, dims, Pm)
        km = np.array([int(np.argmin(np.linalg.norm(Pm - q, axis=1)))
                       for q in moved])
        unclear = np.array([any(a <= sm[k] <= b for a, b in st)
                            for k in km], bool)
    except Exception:                                    # noqa: BLE001
        unclear = np.zeros(len(C), bool)
    out = C.copy()
    for i in range(len(C)):
        if keep_start and i == 0:
            continue
        if unclear[i]:
            continue
        if float(np.linalg.norm(moved[i] - C[i])) < MIN_MOVE_MM:
            continue
        out[i] = moved[i]
    mv = float(np.linalg.norm(out - C, axis=1).max())
    return out, mv


def split_points(ctrl, ctrl_mm=5.0):
    """The edit points *ctrl* with new ones only where two neighbours are
    *ctrl_mm* or more apart (user 2026-11-30): that gap is cut into the
    number of equal pieces whose length is nearest to *ctrl_mm* (6 mm stays
    one piece, 8 mm becomes two of 4 mm), the new points on the line as it
    runs now (its smooth curve through the points). Every point given is
    kept. Returns (points (M, 3), number added)."""
    from multi_dicomviewer.core.centerline import CenterLine
    P = np.asarray(ctrl, float).reshape(-1, 3)
    if len(P) < 2 or ctrl_mm <= 0:
        return P.copy(), 0
    Pd = CenterLine.from_points(P, step_mm=STEP_MM).points
    if len(Pd) < 2:
        return P.copy(), 0
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Pd, axis=0),
                                                        axis=1))])
    ci = [int(np.argmin(np.linalg.norm(Pd - q, axis=1))) for q in P]
    for k in range(1, len(ci)):                   # along the line, in order
        ci[k] = max(ci[k], ci[k - 1])
    out = [P[0].copy()]
    added = 0
    for k in range(len(P) - 1):
        a, b = float(s[ci[k]]), float(s[ci[k + 1]])
        gap = b - a
        if gap >= ctrl_mm:
            n = max(1, int(round(gap / ctrl_mm)))
            for j in range(1, n):
                t_ = a + gap * j / n
                i = int(np.clip(np.searchsorted(s, t_), 0, len(s) - 1))
                out.append(Pd[i].copy())
                added += 1
        out.append(P[k + 1].copy())
    return np.asarray(out, float), added


def recentre_split(vol, dims, ctrl, keep_start=False, ctrl_mm=5.0,
                   on_point=None):
    """中心点補正 (user 2026-11-30): within the line, no extension — two
    neighbouring points *ctrl_mm* or more apart get new points between
    them (split_points), then EVERY point is brought to its lumen's centre
    with recentre_points' restraint (a point where the lumen is not clearly
    seen, a much wider lumen or a tiny move stays). Returns (points, dense
    path, max move mm, points added); nothing moved and none added = the
    points given back as they were."""
    from multi_dicomviewer.core.centerline import CenterLine
    P = np.asarray(ctrl, float).reshape(-1, 3)
    dense, added = split_points(P, ctrl_mm)
    pts, mv = recentre_points(vol, dims, dense, keep_start=keep_start,
                              on_point=on_point)
    if mv <= 0.0 and not added:
        return P.copy(), None, 0.0, 0
    path = CenterLine.from_points(pts, step_mm=STEP_MM).points
    return pts, path, float(mv), int(added)
