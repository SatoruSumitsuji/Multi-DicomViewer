"""Draw Line/Point — a 「series」 of points (user 2026-12-16).

Draw Line and Draw Point are one tool: one click = a single point (grown
both ways, core.coronary_seedtrace); Shift + clicks on ONE image (no
paging / rotation while they are set) = a series. A series is the user's
own path: a spline through its points, with a band 2.5 mm to each side
(5 mm wide, like the Epi line's width) in the image plane and the slab
MIP's thickness in depth. Inside it a point is set every ctrl_mm (3 mm):
the lumen centre within the band —

1. across the band (in the plane, perpendicular to the spline): the
   middle of the longest stretch over 250 HU (else 150 HU,
   lumen_centre.depth_run_centre) of the slab MIP's profile;
2. along the line of sight at that place: the middle of the longest such
   stretch within the slab;
3. once more, the across-profile now read at that depth (±0.5 mm).

No lumen in the band (a stenosis / occlusion, or the spline off the
vessel): the spline's own point is kept and marked a gap point — the line
is still made. The series' ends are then grown on outward by the
Auto-Track (coronary_seedtrace.trace_from_seeds, *series*).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: half the band's width (mm): the band is 5 mm wide
BAND_R_MM = 2.5
#: across-band / depth sample steps (mm)
_DU = 0.1
_DD = 0.25


@dataclass
class Plane:
    """The image the series was set on: a point of the plane, its unit
    normal (the line of sight) and half the slab thickness (mm)."""
    origin: np.ndarray
    normal: np.ndarray
    half: float = 0.5

    @staticmethod
    def make(origin, normal, thick_mm: float = 0.0) -> "Plane":
        n = np.asarray(normal, float).reshape(3)
        nn = float(np.linalg.norm(n)) or 1.0
        return Plane(np.asarray(origin, float).reshape(3).copy(), n / nn,
                     max(0.5, 0.5 * float(thick_mm or 0.0)))

    def depth(self, P) -> float:
        return float((np.asarray(P, float).reshape(3) - self.origin)
                     @ self.normal)

    def onto(self, P) -> np.ndarray:
        """*P* moved along the line of sight onto the plane."""
        P = np.asarray(P, float).reshape(3)
        return P - self.depth(P) * self.normal


@dataclass
class SeriesLine:
    ctrl: np.ndarray                         # (N, 3): the clicks + 3 mm points
    click_idx: list = field(default_factory=list)  # each click's index
    gap_idx: list = field(default_factory=list)    # points with no lumen
    gaps: list = field(default_factory=list)       # their (3,) points


def spline(clicks, ds: float = 0.25):
    """A smooth curve through *clicks* (N ≥ 2, world mm), chord-length
    parameter (a natural cubic spline; 2 points: the straight line).
    → (pts (M, 3), arc (M,), knot arc of each click (N,))."""
    C = np.asarray(clicks, float).reshape(-1, 3)
    if len(C) < 2:
        return C.copy(), np.zeros(len(C)), np.zeros(len(C))
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-6]
    C = C[keep]
    if len(C) < 2:
        return C.copy(), np.zeros(len(C)), np.zeros(len(C))
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    n = max(2, int(math.ceil(u[-1] / ds)) + 1)
    uu = np.linspace(0.0, u[-1], n)
    uu = np.unique(np.r_[uu, u])
    if len(C) == 2:
        P = C[0][None] + (uu / u[-1])[:, None] * (C[1] - C[0])[None]
    else:
        from scipy.interpolate import CubicSpline
        P = CubicSpline(u, C, axis=0, bc_type="natural")(uu)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    knots = np.array([arc[int(np.argmin(np.abs(uu - k)))] for k in u])
    return P, arc, knots


def _at(P, arc, s):
    """The curve's point and unit tangent at arc length *s*."""
    i = int(np.clip(np.searchsorted(arc, s), 1, len(arc) - 1))
    a0, a1 = arc[i - 1], arc[i]
    f = 0.0 if a1 - a0 < 1e-9 else (s - a0) / (a1 - a0)
    Q = P[i - 1] + f * (P[i] - P[i - 1])
    t = P[i] - P[i - 1]
    nt = float(np.linalg.norm(t))
    return Q, (t / nt if nt > 1e-9 else np.array([1.0, 0.0, 0.0]))


def across(plane: Plane, t) -> np.ndarray | None:
    """The in-plane unit vector across a curve of tangent *t*."""
    n = plane.normal
    tp = np.asarray(t, float) - float(np.asarray(t, float) @ n) * n
    w = np.cross(n, tp)
    nw = float(np.linalg.norm(w))
    return None if nw < 1e-6 else w / nw


def band_centre(vol, dims, S, t, plane: Plane, r: float = BAND_R_MM,
                tiers=None):
    """The lumen centre in the band at the curve's point *S* (tangent *t*)
    — see the module doc. → (point (3,), True) or (S, False) (no lumen in
    the band: a gap)."""
    from multi_dicomviewer.core.cpr_autoextend import _Vol
    from multi_dicomviewer.core.lumen_centre import (CAP_TIERS,
                                                     depth_run_centre)
    tiers = CAP_TIERS if tiers is None else tiers
    V = _Vol(vol, dims)
    w = across(plane, t)
    S = np.asarray(S, float).reshape(3)
    if w is None:
        return S.copy(), False
    n = plane.normal
    B = plane.onto(S)
    U = np.arange(-r, r + 1e-9, _DU)
    D = np.arange(-plane.half, plane.half + 1e-9, _DD)

    def samp(Q):
        Q = np.asarray(Q, float).reshape(-1, 3)
        ok = np.array([V.inside(q) for q in Q])
        out = np.full(len(Q), -1e9)
        if ok.any():
            out[ok] = V.sample(Q[ok])
        return out

    def across_prof(dlo, dhi):
        dd = D[(D >= dlo - 1e-9) & (D <= dhi + 1e-9)]
        if not len(dd):
            dd = np.array([0.5 * (dlo + dhi)])
        Q = (B[None, None] + U[:, None, None] * w[None, None]
             + dd[None, :, None] * n[None, None])
        return samp(Q.reshape(-1, 3)).reshape(len(U), len(dd)).max(axis=1)

    u = d = None
    lo, hi = -plane.half, plane.half
    for _ in range(2):
        ru = depth_run_centre(across_prof(lo, hi), U, tiers)
        if ru is None:
            break
        u = float(ru[0])
        rd = depth_run_centre(samp(B[None] + u * w[None]
                                   + D[:, None] * n[None]), D, tiers)
        if rd is None:
            d = None
            break
        d = float(rd[0])
        lo, hi = d - 0.5, d + 0.5
    if u is None or d is None:
        return S.copy(), False
    return B + u * w + d * n, True


def series_line(vol, dims, clicks, plane: Plane, step: float = 3.0,
                r: float = BAND_R_MM, tiers=None) -> SeriesLine:
    """A series' line: the clicks (as given — Center-Corrected by the
    caller when it is on) and, between each two, points every *step* mm
    or less (evenly spaced) at the lumen centre in the band
    (band_centre)."""
    C = np.asarray(clicks, float).reshape(-1, 3)
    if len(C) < 2:
        return SeriesLine(C.copy(), list(range(len(C))))
    P, arc, knots = spline(C)
    if len(knots) != len(C):                     # (duplicate clicks)
        C = np.array([P[int(np.argmin(np.abs(arc - k)))] for k in knots])
    out, cidx, gidx, gaps = [], [], [], []
    for k in range(len(C)):
        cidx.append(len(out))
        out.append(C[k].copy())
        if k == len(C) - 1:
            break
        L = float(knots[k + 1] - knots[k])
        m = max(0, int(math.ceil(L / max(0.5, float(step)) - 1e-6)) - 1)
        for j in range(1, m + 1):
            s = knots[k] + L * j / (m + 1)
            Q, t = _at(P, arc, s)
            R, ok = band_centre(vol, dims, Q, t, plane, r, tiers)
            if not ok:
                gidx.append(len(out))
                gaps.append(R.copy())
            out.append(R)
    return SeriesLine(np.asarray(out, float), cidx, gidx, gaps)


def band_edges(clicks, plane: Plane, r: float = BAND_R_MM,
               ds: float = 0.5):
    """For drawing: the spline through *clicks* and the band's two edges
    (each (M, 3), in the image plane, ±*r* across). Fewer than 2 clicks:
    three empty arrays."""
    C = np.asarray(clicks, float).reshape(-1, 3)
    if len(C) < 2:
        e = np.zeros((0, 3))
        return e, e, e
    P, _arc, _k = spline([plane.onto(c) for c in C], ds)
    L, R = [], []
    for i in range(len(P)):
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        w = across(plane, t)
        if w is None:
            w = np.zeros(3)
        L.append(P[i] + r * w)
        R.append(P[i] - r * w)
    return P, np.asarray(L, float), np.asarray(R, float)


def series_has_gap(vol, dims, clicks, plane: Plane, step: float = 3.0,
                   r: float = BAND_R_MM) -> bool:
    """Shift released: is there a stretch with no lumen in the band?"""
    try:
        return bool(series_line(vol, dims, clicks, plane, step, r).gap_idx)
    except Exception:                                    # noqa: BLE001
        return False


def insert_index(clicks, P) -> int:
    """Where a point added to a series goes (user 2026-12-16): into the
    nearest segment (between its two points), else onto the nearer end.
    → the index to insert at."""
    C = np.asarray(clicks, float).reshape(-1, 3)
    P = np.asarray(P, float).reshape(3)
    if len(C) == 0:
        return 0
    if len(C) == 1:
        return 1
    best, at = None, len(C)
    for k in range(len(C) - 1):
        a, b = C[k], C[k + 1]
        ab = b - a
        L2 = float(ab @ ab)
        f = 0.0 if L2 < 1e-12 else float((P - a) @ ab) / L2
        if 0.0 < f < 1.0:
            d = float(np.linalg.norm(P - (a + f * ab)))
            if best is None or d < best:
                best, at = d, k + 1
    d0 = float(np.linalg.norm(P - C[0]))
    d1 = float(np.linalg.norm(P - C[-1]))
    if best is None or min(d0, d1) < best:
        return 0 if d0 <= d1 else len(C)
    return at
