"""Epi 推定点 — Shift+left-click on the Epi long-axis trace (user 2026-12-27
spec, resumed 2026-12-31): where AutoTrack cannot follow the epicardium
(the septum: bright LV blood inside, bright RV blood outside) the LV side of
the wall is still clear, so an Epi point is ESTIMATED from it:

1. the LV cavity on the plane = the contrast blood (above the threshold
   halfway between the blood's median on the long axis and the
   myocardium's median just inside the Epi points), the connected region on
   the long axis, its holes filled (papillary muscles enclosed in it);
2. at the click's level (along) and side of the long axis, the cavity's
   boundary: walking from the axis perpendicular to it, outward;
3. + the wall thickness MEDIAN (user 2026-12-27: the median), the thickness
   of an Epi point being its distance from the axis minus the cavity
   boundary at its level, taken in this order (user 2026-12-31):
   ① the trace's own points on the same side within ±10 mm of the level
      (±20 mm when none) — the estimated points excluded;
   ② the Epi lines finished on the neighbouring planes, the wall of the
      same direction, at the same level (±10 / ±20 mm);
   ③ the trace's points on the opposite wall at the same level.
   None of them → no point: 「Endo からの推測ができません。いくつかの
   Epi 線の点を指定してください。」; no cavity at the level (apical of
   it) → no point either.

The click only gives the level and the side; the point is placed at the
estimated distance (a hand point: placed as it is, the AutoTrack guard does
not refuse it). Pure numpy + scipy.ndimage; plane coordinates (along, s)
with P = apex + along·axis + s·e_s.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lv_epi_autocontour import sample_hu

#: the thickness window round the click's level (mm), then the wider one
WIN_MM = (10.0, 20.0)
#: a thickness outside this is not one (mm)
T_MIN, T_MAX = 1.0, 25.0
#: the plane's grid: half-width across the axis (mm), the slab (± mm)
HALF_W_MM = 80.0
THICK_MM = 1.0
#: the blood's median on the long axis between these fractions of L
AXIS_U = (0.3, 0.8)
#: no contrast blood below this (HU)
BLOOD_MIN_HU = 150.0
#: the myocardium sampled this far inside the Epi points (mm)
MYO_IN_MM = (1.5, 3.0)
MYO_DEFAULT_HU = 100.0
#: ② the neighbouring planes: walls within this × the plane step of the
#: clicked wall's direction
NEIGH_STEPS = 1.5
#: ② levels sampled on a neighbouring wall, round the click (× the window)
NEIGH_FRACS = (-1.0, -0.5, 0.0, 0.5, 1.0)

SRC_SAME, SRC_NEIGH, SRC_OPP = "same", "neigh", "opp"


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


class PlaneCavity:
    """The LV cavity on one long-axis plane (apex, axis, e_s), apex … L."""

    def __init__(self, vol, dims, apex, axis_dir, e_s, L, thr_hu):
        self.apex = np.asarray(apex, float).reshape(3)
        self.ax = _unit(axis_dir)
        es = np.asarray(e_s, float).reshape(3)
        self.es = _unit(es - self.ax * float(es @ self.ax))
        pn = _unit(np.cross(self.ax, self.es))
        self.h = h = float(np.clip(min(float(d) for d in dims), 0.5, 1.0))
        self.aa = np.arange(0.0, float(L) + 1e-9, h)
        self.ss = np.arange(-HALF_W_MM, HALF_W_MM + 1e-9, h)
        A, S = np.meshgrid(self.aa, self.ss, indexing="ij")
        th = np.array([-THICK_MM, 0.0, THICK_MM])
        P = (self.apex[None, None, :] + A.reshape(1, -1, 1) * self.ax
             + S.reshape(1, -1, 1) * self.es
             + th[:, None, None] * pn[None, None, :])
        hu = sample_hu(vol, dims, P.reshape(-1, 3))
        self.hu = hu.reshape(len(th), -1).mean(axis=0).reshape(A.shape)
        self.thr = float(thr_hu)
        self.cav = self._cavity()

    def _cavity(self):
        from scipy import ndimage
        m = self.hu > self.thr
        lab, n = ndimage.label(m)
        if n == 0:
            return np.zeros_like(m)
        j0 = int(np.argmin(np.abs(self.ss)))
        L = self.aa[-1]
        rows = np.where((self.aa >= AXIS_U[0] * L)
                        & (self.aa <= AXIS_U[1] * L))[0]
        hit = lab[rows, j0]
        hit = hit[hit > 0]
        if not len(hit):
            return np.zeros_like(m)
        cav = lab == int(np.bincount(hit).argmax())
        return ndimage.binary_fill_holes(cav)

    def boundary(self, along, side):
        """The cavity's boundary distance (mm) from the axis at *along* on
        *side* (+1 / −1), or None (the axis not in the cavity there)."""
        i = int(round(float(along) / self.h))
        if not 0 <= i < len(self.aa):
            return None
        j0 = int(np.argmin(np.abs(self.ss)))
        row = self.cav[i]
        if not row[j0]:
            return None
        step = 1 if side > 0 else -1
        j = j0
        while 0 <= j + step < len(row) and row[j + step]:
            j += step
        if not 0 <= j + step < len(row):
            return None                  # no wall within the grid
        return abs(float(self.ss[j])) + 0.5 * self.h


def blood_hu(vol, dims, apex, axis_dir, L):
    """The blood's median on the long axis (AXIS_U of L)."""
    ax = _unit(axis_dir)
    a = np.linspace(AXIS_U[0] * L, AXIS_U[1] * L, 25)
    P = np.asarray(apex, float)[None, :] + a[:, None] * ax[None, :]
    return float(np.median(sample_hu(vol, dims, P)))


def myo_hu(vol, dims, apex, axis_dir, pts3d):
    """The myocardium's median just inside the Epi points *pts3d* (toward
    the long axis, perpendicular to it), or MYO_DEFAULT_HU."""
    ax = _unit(axis_dir)
    apex = np.asarray(apex, float).reshape(3)
    out = []
    for Q in pts3d or ():
        Q = np.asarray(Q, float).reshape(3)
        d = Q - apex
        rad = d - ax * float(d @ ax)
        r = float(np.linalg.norm(rad))
        if r < 5.0:
            continue
        u = rad / r
        for k in np.linspace(MYO_IN_MM[0], MYO_IN_MM[1], 3):
            out.append(Q - k * u)
    if not out:
        return MYO_DEFAULT_HU
    return float(np.median(sample_hu(vol, dims, np.asarray(out))))


@dataclass
class EstResult:
    point: np.ndarray | None = None
    reason: str = ""          # "" ok / "noblood" / "nothick" / "nocontrast"
    boundary: float = float("nan")
    thick: float = float("nan")
    source: str = ""          # same / neigh / opp
    n: int = 0


def _to2(P, apex, ax, es):
    d = np.asarray(P, float).reshape(3) - apex
    return float(d @ ax), float(d @ es)


def _thick_points(cav, pts2, side, a0, win):
    """Thicknesses of the plane points *pts2* ((along, s)) on *side* within
    *win* of *a0*."""
    out = []
    for a, s in pts2:
        if s * side <= 0.5 or abs(a - a0) > win:
            continue
        rb = cav.boundary(a, side)
        if rb is None:
            continue
        t = abs(s) - rb
        if T_MIN <= t <= T_MAX:
            out.append(t)
    return out


def estimate(vol, dims, apex, axis_dir, L, phi, meridian, click_along,
             side, trace_pts3d=(), est_mask=(), finished=None,
             n_planes=6):
    """The Epi point estimated at *click_along* on *side* of the plane at
    model angle *phi* (*meridian*(φ) → e_s). *trace_pts3d*: the trace's
    points; *est_mask*: True for those that were estimated (left out of
    the thicknesses); *finished*: {φ: (N, 3)} the Epi lines finished on
    other planes. → EstResult."""
    from .lv_epi_guide import plane_walls
    apex = np.asarray(apex, float).reshape(3)
    ax = _unit(axis_dir)
    L = float(L)
    side = 1 if side > 0 else -1
    res = EstResult()
    pts = [np.asarray(q, float).reshape(3) for q in trace_pts3d or ()]
    msk = list(est_mask or ()) + [False] * len(pts)
    real = [q for q, e in zip(pts, msk) if not e]
    fin = {float(k): np.asarray(v, float).reshape(-1, 3)
           for k, v in (finished or {}).items()
           if len(np.asarray(v, float).reshape(-1, 3)) >= 3}
    blood = blood_hu(vol, dims, apex, ax, L)
    myo = myo_hu(vol, dims, apex, ax,
                 real + [q for v in fin.values() for q in v])
    if blood < BLOOD_MIN_HU or blood - myo < 60.0:
        res.reason = "nocontrast"
        return res
    thr = 0.5 * (blood + myo)
    cache = {}

    def cav_of(ph):
        key = round(float(ph) % 360.0, 6)
        if key not in cache:
            cache[key] = PlaneCavity(vol, dims, apex, ax, meridian(ph), L,
                                     thr)
        return cache[key]

    cur = cav_of(phi)
    es = cur.es
    a0 = float(click_along)
    rb0 = cur.boundary(a0, side)
    if rb0 is None:
        res.reason = "noblood"
        return res
    res.boundary = rb0
    pts2 = [_to2(q, apex, ax, es) for q in real]
    step = 180.0 / max(int(n_planes), 1)
    th_cur = (float(phi) + (0.0 if side > 0 else 180.0)) % 360.0
    tk, src = [], ""
    for win in WIN_MM:
        tk = _thick_points(cur, pts2, side, a0, win)          # ①
        if tk:
            src = SRC_SAME
            break
    if not tk:
        for win in WIN_MM:                                    # ②
            for ph, P in fin.items():
                if abs(((ph - float(phi)) + 180.0) % 360.0 - 180.0) < 1e-3:
                    continue
                W = plane_walls(P, apex, ax, meridian(ph))
                for sd, (aa, rr) in W.items():
                    th = (ph + (0.0 if sd > 0 else 180.0)) % 360.0
                    dth = abs(((th - th_cur) + 180.0) % 360.0 - 180.0)
                    if dth > NEIGH_STEPS * step + 1e-6:
                        continue
                    cv = cav_of(ph)
                    for f in NEIGH_FRACS:
                        a = a0 + f * win
                        if not aa[0] <= a <= aa[-1]:
                            continue
                        rb = cv.boundary(a, sd)
                        if rb is None:
                            continue
                        t = float(np.interp(a, aa, rr)) - rb
                        if T_MIN <= t <= T_MAX:
                            tk.append(t)
            if tk:
                src = SRC_NEIGH
                break
    if not tk:
        for win in WIN_MM:                                    # ③
            tk = _thick_points(cur, pts2, -side, a0, win)
            if tk:
                src = SRC_OPP
                break
    if not tk:
        res.reason = "nothick"
        return res
    t = float(np.median(tk))
    res.thick, res.source, res.n = t, src, len(tk)
    res.point = apex + a0 * ax + side * (rb0 + t) * es
    return res
