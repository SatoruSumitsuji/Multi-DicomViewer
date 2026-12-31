"""Epi AutoTrack (user 2026-12-25) — extend the Epi trace of a long-axis plane
along the epicardial edge, as the CPR AutoTrack extends a coronary line.

The user clicks the first Epi points by hand (the myocardium start, the
next one); AutoTrack learns the CT values across the edge between the last
two points (inside = myocardium, outside = pericardial fat / lung) and walks
on along the edge in the plane:

1. Predict: the course = the direction of the last stretch.
2. Search: candidate points on an arc of radius ``step_mm`` round the last
   point (± ``arc_deg`` of the course). At each, the CT profile across the
   edge (the plane normal to the candidate direction, inside toward the LV
   centre) is read and the point is moved along it onto the edge (the
   strongest rise outside → inside within ± ``snap_mm``). A candidate counts
   while its inside / outside CT values stay like the learned ones (the
   inside like the myocardium, the outside no brighter than learned, the
   difference ≥ ``keep_ratio`` × the learned one); the best match (least
   turn) is taken.
3. Stop when no candidate counts (the difference faded: the inferior wall
   against the liver, the septum against the bright right ventricle), when a
   stop point (the myocardium start, the apex, the MV-AoV point, a point
   already set) lies ahead within the circle of ``stop_r`` round the current
   point, at the plane's ends (past the apex / the MV plane), before
   crossing the long axis, or when the line turns back on itself.
4. Epi範囲極限 (user 2026-12-25): with the plane's two points farthest from
   the long axis given (*s_limit*: per side, their distance), the track
   stops where its next step would lie farther out than its side's limit
   (+ ``limit_tol_mm``) — no point lands outside them, and the track does
   not creep along the limit either ("limit").
5. 心臓の連続領域 (user 2026-12-26): the plane's CT values (as the long-axis
   pane shows it, at the CT's own voxel size) above ``heart_hu`` (0 HU: fat
   and lung below) are split into connected regions after everything past
   the MV-AoV point's line across the long axis (the side away from the
   apex: the LA, the great vessels, the pulmonary veins) and outside the
   apex … MV-AoV / Epi範囲極限 (+ margin) box is cleared; the one holding the
   seed edge's inside is the heart. A candidate counts only while its
   inside lies in the heart — a lung vessel (PA / PV branch) apart from the
   heart is never followed. What touches the heart (the LAA, the RVOT, the
   liver below) is the same region: no help there, no harm.
6. Apex通過 (user 2026-12-27): a stop point given in *through* (the apex)
   that comes within the stop circle ahead is not a stop — the track goes
   straight to it (it becomes an edit point as it is, whatever the CT
   values there) and carries on round onto the other wall towards the base
   (the learned values kept), so one run can trace both walls.
7. 心基部心筋端 (user 2026-12-27): with the plane's base ends given
   (*s_top*: per side, their along), no point lies basal of its side's
   base end — the track stops there ("base").
8. 大外れ防止 (user 2026-12-31): with a *guide* (core.lv_epi_guide — the
   plane's predicted Epi line, from the template; it replaces the
   Epi範囲極限, which is no longer set) a candidate that leaves the line
   grossly (> 12 mm off, or turning > 35° from its direction) is not
   taken, whatever its CT values; when that is what leaves no candidate,
   the track stops ("guide"). The usual tracking is not changed — on the
   user's 27 cases the guard stopped 2 of 332 correct traces. The
   trace's own points (the clicks) are never refused: the line is resized
   through them.

The edge is followed in fine steps (``step_mm``) but edit points are placed
only every ``spacing_mm`` along it, each ``inward_mm`` (0.5 mm) to the
inside of the edge — the brighter side (user 2026-12-25: on the edge itself
they sat toward the dark side) (user 2026-12-25: 10 mm by default, few
points to correct; 5 mm optional). Pure numpy, both viewers; plane
coordinates (along, s) with P = apex + along·axis + s·e_s.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from multi_dicomviewer.core.lv_epi_autocontour import sample_hu

#: the edit-point spacing choices (mm) and the default
SPACING_CHOICES = (5.0, 10.0)
SPACING_DEFAULT = 10.0
#: the inward-correction choices (mm) and the default (user 2026-12-25: set
#: from the AutoTrack button's right-click while it is being tried out)
INWARD_CHOICES = (0.0, 0.3, 0.5, 0.8, 1.0)
INWARD_DEFAULT = 0.5


@dataclass
class EpiTrackParams:
    step_mm: float = 2.5          # the fine step along the edge
    spacing_mm: float = SPACING_DEFAULT   # one edit point every …
    arc_deg: float = 45.0         # search ± this round the course
    arc_n: int = 19               # candidates on the arc
    prof_mm: float = 4.0          # the profile across the edge: ± this
    prof_step: float = 0.5
    side_lo: float = 1.0          # inside / outside means from …
    side_hi: float = 3.5          # … to this far from the edge
    snap_mm: float = 1.5          # a candidate moves onto the edge within ±
    seed_snap_mm: float = 3.0     # the clicked points: within ±
    thick_mm: float = 1.0         # average ± this off the plane (noise)
    min_contrast_hu: float = 60.0  # learned difference below → no tracking
    keep_ratio: float = 0.5       # a candidate's difference ≥ this × learned
    inner_tol_hu: float = 60.0    # inside within ± max(this, 0.45 × learned)
    outer_tol_hu: float = 80.0    # outside ≤ learned + max(this, 0.5 × learned)
    turn_w: float = 0.6           # score penalty for turning (at arc_deg)
    stop_r_mm: float | None = None  # stop circle (None = spacing_mm, ≥ 8)
    limit_tol_mm: float = 1.5     # Epi範囲極限: allowed past the limit
    inward_mm: float = INWARD_DEFAULT  # edit points moved this far inside
    #: CT values below this read as this (None = off): lung / air outside a
    #: thin epicardial fat layer reads as fat, so the fat→lung step (~800 HU)
    #: no longer outshines the myocardium→fat edge (~200 HU) — the track
    #: followed the lung's edge instead of the epicardium (user 2026-12-26)
    floor_hu: float | None = -100.0
    #: 心臓の連続領域 (user 2026-12-26): tissue above this CT value, joined
    #: to the seed edge's inside, is the heart (None = no check)
    heart_hu: float | None = 0.0
    heart_margin_mm: float = 5.0  # the box round apex … MV / the limits
    heart_half_mm: float = 90.0   # the box's half-width with no limit given
    heart_frac: float = 0.5       # a candidate's inside in the heart: ≥ this
    max_len_mm: float = 260.0


@dataclass
class EpiTrackResult:
    points: list = field(default_factory=list)   # new edit points (3-D)
    path: np.ndarray | None = None               # the fine path (3-D)
    reason: str = ""      # weak / landmark / edge / axis / loop / length /
    #                       limit / base / guide / seed_weak / seeds
    stop_idx: int = -1    # landmark: the index in *stops* run into
    passed: int = -1      # the index in *stops* passed through (the apex)
    stop_side: int = 0    # base: the side (+1 / -1) whose base end it met
    #: why the last step found nothing (weak): the candidates, how many
    #: failed each test (first failed: nan / heart / contrast / inside /
    #: outside)
    #: and their inside / outside CT values (median) — user 2026-12-26
    diag: dict | None = None
    #: the heart region's check was on (the seed edge's inside found in it)
    heart: bool = False
    hu_in: float = float("nan")
    hu_out: float = float("nan")
    contrast: float = float("nan")


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _rot(v, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class _Plane:
    """(along, s) ↔ world on one long-axis plane, and its CT profiles."""

    def __init__(self, vol, dims, apex, axis_dir, e_s, prm):
        self.vol, self.dims, self.prm = vol, dims, prm
        self.apex = np.asarray(apex, float).reshape(3)
        self.ax = _unit(axis_dir)
        es = np.asarray(e_s, float).reshape(3)
        es = es - self.ax * float(es @ self.ax)
        self.es = _unit(es)
        self.pn = _unit(np.cross(self.ax, self.es))
        self.offs = np.arange(-prm.prof_mm, prm.prof_mm + 1e-9, prm.prof_step)
        self.th = (np.array([-prm.thick_mm, 0.0, prm.thick_mm])
                   if prm.thick_mm > 0 else np.zeros(1))

    def to2(self, P):
        d = np.asarray(P, float).reshape(3) - self.apex
        return np.array([float(d @ self.ax), float(d @ self.es)])

    def to3(self, q):
        return self.apex + q[0] * self.ax + q[1] * self.es

    def profile(self, q, n):
        """CT values at q + o·n (o = offs), averaged across the plane."""
        pts2 = q[None, :] + self.offs[:, None] * n[None, :]
        P = (self.apex[None, None, :]
             + pts2[None, :, 0:1] * self.ax[None, None, :]
             + pts2[None, :, 1:2] * self.es[None, None, :]
             + self.th[:, None, None] * self.pn[None, None, :])
        hu = sample_hu(self.vol, self.dims, P.reshape(-1, 3))
        if self.prm.floor_hu is not None:
            hu = np.maximum(hu, self.prm.floor_hu)      # NaN stays NaN
        return hu.reshape(len(self.th), len(self.offs)).mean(axis=0)

    def sides(self, prof, o0=0.0):
        """(inside mean, outside mean) of a profile round edge offset o0."""
        p = self.prm
        o = self.offs - o0
        ins = (o >= p.side_lo) & (o <= p.side_hi)
        out = (o <= -p.side_lo) & (o >= -p.side_hi)
        if not ins.any() or not out.any():
            return float("nan"), float("nan")
        return float(prof[ins].mean()), float(prof[out].mean())

    def snap(self, prof, lim):
        """The edge offset within ± lim: the strongest outside → inside rise
        (mean of 1.5 mm inside minus 1.5 mm outside)."""
        best, bo = -np.inf, 0.0
        for o0 in self.offs[np.abs(self.offs) <= lim + 1e-9]:
            o = self.offs - o0
            a = prof[(o > 0) & (o <= 1.5)]
            b = prof[(o < 0) & (o >= -1.5)]
            if len(a) and len(b):
                g = float(a.mean() - b.mean())
                if g > best:
                    best, bo = g, float(o0)
        return bo


class _Heart:
    """心臓の連続領域 (user 2026-12-26) on one long-axis plane: the plane's CT
    values above ``heart_hu`` (fat / lung below), past the MV-AoV point's
    line (along > L) and outside the box cleared, split into connected
    regions; the heart = the region holding the seed edge's inside."""

    def __init__(self, pl, dims, L, lim, prm):
        p = prm
        self.h = h = float(np.clip(min(float(d) for d in dims), 0.25, 1.0))
        m = p.heart_margin_mm
        w_pos = lim.get(1, p.heart_half_mm) + m
        w_neg = lim.get(-1, p.heart_half_mm) + m
        self.a0, self.s0 = -m, -w_neg
        aa = np.arange(-m, L + 1e-9, h)            # nothing past the MV line
        ss = np.arange(-w_neg, w_pos + 1e-9, h)
        A, S = np.meshgrid(aa, ss, indexing="ij")
        P = (pl.apex[None, None, :] + A.reshape(1, -1, 1) * pl.ax[None, None]
             + S.reshape(1, -1, 1) * pl.es[None, None]
             + pl.th[:, None, None] * pl.pn[None, None, :])
        hu = sample_hu(pl.vol, dims, P.reshape(-1, 3))
        hu = hu.reshape(len(pl.th), -1).mean(axis=0).reshape(A.shape)
        from scipy import ndimage
        self.lab, _n = ndimage.label(hu > p.heart_hu)
        self.mask = None

    def labels(self, Q):
        """The region label at plane points Q ((N, 2)); 0 = none / outside."""
        Q = np.asarray(Q, float).reshape(-1, 2)
        i = np.rint((Q[:, 0] - self.a0) / self.h).astype(int)
        j = np.rint((Q[:, 1] - self.s0) / self.h).astype(int)
        ok = ((i >= 0) & (i < self.lab.shape[0])
              & (j >= 0) & (j < self.lab.shape[1]))
        out = np.zeros(len(Q), int)
        out[ok] = self.lab[i[ok], j[ok]]
        return out

    def choose(self, Q):
        """The heart = the most frequent region at the seed edge's inside
        points Q. False when none of them lies in a region (check off)."""
        lb = self.labels(Q)
        lb = lb[lb > 0]
        if not len(lb):
            return False
        self.mask = self.lab == int(np.bincount(lb).argmax())
        return True

    def frac(self, Q):
        """The share of plane points Q in the heart."""
        Q = np.asarray(Q, float).reshape(-1, 2)
        i = np.rint((Q[:, 0] - self.a0) / self.h).astype(int)
        j = np.rint((Q[:, 1] - self.s0) / self.h).astype(int)
        ok = ((i >= 0) & (i < self.mask.shape[0])
              & (j >= 0) & (j < self.mask.shape[1]))
        if not len(Q):
            return 0.0
        return float(self.mask[i[ok], j[ok]].sum()) / len(Q)


def track_epi(vol, dims, apex, axis_dir, e_s, length_mm, seeds, stops=(),
              prm: EpiTrackParams | None = None,
              s_limit=None, through=(), s_top=None,
              guide=None) -> EpiTrackResult:
    """Extend the Epi trace *seeds* (its points in order, ≥ 2; world mm) on
    the plane through the long axis (*apex*, *axis_dir*) and its meridian
    direction *e_s*, *length_mm* = apex → MV-AoV point along the axis.
    *stops*: points the track must not run into (within the stop circle,
    ahead). *s_limit*: {+1 / -1: mm} — the farthest a point may lie from the
    axis on that side of the plane (s > 0 / s < 0; Epi範囲極限); a side not
    given has none. *through*: indices in *stops* passed through instead
    of stopped at (the apex: once; it becomes an edit point and the track
    carries on onto the other wall). *s_top*: {+1 / -1: along} — the base
    end's level on that side: no point basal of it ("base"). *guide*:
    an lv_epi_guide.EpiGuide of this plane (same apex / axis / e_s) or
    None — a candidate grossly off its predicted line is not taken
    ("guide"). → EpiTrackResult (its points exclude the seeds)."""
    prm = prm or EpiTrackParams()
    res = EpiTrackResult()
    seeds = [np.asarray(s, float).reshape(3) for s in seeds]
    if len(seeds) < 2 or vol is None:
        res.reason = "seeds"
        return res
    pl = _Plane(vol, dims, apex, axis_dir, e_s, prm)
    L = float(length_mm)
    seeds2 = np.array([pl.to2(s) for s in seeds])
    q1, q2 = pl.to2(seeds[-2]), pl.to2(seeds[-1])
    t = _unit(q2 - q1)
    if float(np.linalg.norm(q2 - q1)) < 1e-6:
        res.reason = "seeds"
        return res
    centre = np.array([0.4 * L, 0.0])
    sig = 1.0 if float(_rot(t, 90.0) @ (centre - q2)) >= 0 else -1.0

    def nrm(d):
        return sig * _rot(d, 90.0)

    # learn: the CT values across the edge between the last two points
    ins, outs, seed_in = [], [], []
    n0 = nrm(t)
    o_in = pl.offs[(pl.offs >= prm.side_lo) & (pl.offs <= prm.side_hi)]
    for f in np.linspace(0.15, 0.85, 7):
        q = q1 + f * (q2 - q1)
        pr = pl.profile(q, n0)
        o0 = pl.snap(pr, prm.seed_snap_mm)
        a, b = pl.sides(pl.profile(q + o0 * n0, n0))
        if np.isfinite(a) and np.isfinite(b):
            ins.append(a)
            outs.append(b)
            seed_in.extend(q + (o0 + o) * n0 for o in o_in)
    if not ins:
        res.reason = "seed_weak"
        return res
    hu_in, hu_out = float(np.median(ins)), float(np.median(outs))
    con = hu_in - hu_out
    res.hu_in, res.hu_out, res.contrast = hu_in, hu_out, con
    if con < prm.min_contrast_hu:
        res.reason = "seed_weak"
        return res
    in_tol = max(prm.inner_tol_hu, 0.45 * con)
    out_tol = max(prm.outer_tol_hu, 0.5 * con)
    stop_r = (prm.stop_r_mm if prm.stop_r_mm
              else max(prm.spacing_mm, 8.0))
    st2 = [pl.to2(s) for s in stops]
    lim = {}
    for k, v in (s_limit or {}).items():
        if v is not None and np.isfinite(float(v)):
            lim[1 if float(k) > 0 else -1] = float(v) + prm.limit_tol_mm
    side0 = np.sign(q2[1]) or np.sign(q1[1]) or 1.0
    top = {}
    for k, v in (s_top or {}).items():
        if v is not None and np.isfinite(float(v)):
            top[1 if float(k) > 0 else -1] = float(v)
    heart = None
    if prm.heart_hu is not None and L > 0:
        heart = _Heart(pl, dims, L, lim, prm)
        if not heart.choose(seed_in):
            heart = None                 # the seed edge not in tissue: off
    res.heart = heart is not None

    # start on the edge at the last point
    pr = pl.profile(q2, nrm(t))
    P = q2 + pl.snap(pr, prm.snap_mm) * nrm(t)
    path = [q2.copy(), P.copy()] if np.linalg.norm(P - q2) > 1e-6 else [P]
    total = 0.0
    reason = "length"
    thr = {int(i) for i in (through or ()) if 0 <= int(i) < len(st2)}
    gone, mark, A_ = set(), None, None
    while total < prm.max_len_mm:
        # a stop point ahead within the circle → no further this way
        hit = -1
        for si, S in enumerate(st2):
            if si in gone:
                continue
            v = S - P
            dv = float(np.linalg.norm(v))
            if dv <= stop_r and dv > 1e-6 and float(v @ t) > 0.2 * dv:
                hit = si
                break
        if hit >= 0 and hit in thr and mark is None:
            # Apex通過 (user 2026-12-27): straight to it, then on round
            A_ = st2[hit].copy()
            total += float(np.linalg.norm(A_ - P))
            t = _unit(A_ - P)
            path.append(A_.copy())
            mark = len(path) - 1
            gone = {i for i in thr
                    if float(np.linalg.norm(st2[i] - A_)) <= stop_r}
            res.passed = hit
            side0 = -side0
            P = A_
            continue
        if hit >= 0:
            reason = "landmark"
            res.stop_idx = hit
            break
        best, best_sc = None, -np.inf
        dg = {"n": 0, "nan": 0, "heart": 0, "contrast": 0, "inside": 0,
              "outside": 0, "guide": 0}
        off_ok = False                   # a candidate only the guide refused
        if guide is not None:
            # the predicted line resized to the trace so far (the clicks:
            # always on it)
            guide.fit(np.vstack([seeds2[:-1], np.asarray(path, float)]),
                      trusted=seeds2)
        av, bv = [], []
        for th in np.linspace(-prm.arc_deg, prm.arc_deg, prm.arc_n):
            d = _rot(t, th)
            X = P + prm.step_mm * d
            n = nrm(d)
            o0 = pl.snap(pl.profile(X, n), prm.snap_mm)
            X = X + o0 * n
            a, b = pl.sides(pl.profile(X, n))
            dg["n"] += 1
            if not (np.isfinite(a) and np.isfinite(b)):
                dg["nan"] += 1
                continue
            av.append(a)
            bv.append(b)
            if heart is not None and heart.frac(
                    X[None, :] + o_in[:, None] * n[None, :]) < prm.heart_frac:
                dg["heart"] += 1         # its inside is not the heart
                continue
            if (a - b) < prm.keep_ratio * con:
                dg["contrast"] += 1
                continue
            if abs(a - hu_in) > in_tol:
                dg["inside"] += 1
                continue
            if b > hu_out + out_tol:
                dg["outside"] += 1
                continue
            if guide is not None and guide.check(X, d):
                dg["guide"] += 1         # a gross miss of the predicted line
                off_ok = True
                continue
            sc = (-(abs(a - hu_in) + max(0.0, b - hu_out)) / con
                  - prm.turn_w * (th / prm.arc_deg) ** 2
                  + 0.3 * min(1.0, (a - b) / con))
            if sc > best_sc:
                best, best_sc = X, sc
        if best is None and off_ok:
            reason = "guide"             # the edge leaves the predicted line
            res.diag = dg
            break
        if best is None:
            reason = "weak"
            dg["hu_in"] = float(np.median(av)) if av else float("nan")
            dg["hu_out"] = float(np.median(bv)) if bv else float("nan")
            dg["in_tol"], dg["out_tol"] = float(in_tol), float(out_tol)
            dg["along"] = float(P[0])
            res.diag = dg
            break
        sd = 1 if best[1] >= 0 else -1
        if sd in lim and abs(float(best[1])) > lim[sd]:
            reason = "limit"             # outside the Epi範囲極限
            break
        if sd in top and float(best[0]) > top[sd] + 0.5:
            reason = "base"              # basal of its side's base end
            res.stop_side = sd
            break
        # round the apex just passed: the axis is crossed there and the
        # dome may lie a little apical of the apex point
        near = A_ is not None and float(
            np.linalg.norm(best - A_)) < stop_r + prm.step_mm
        if not ((-3.0 if near else 0.0) < best[0] < L):
            reason = "edge"
            break
        if not near and best[1] * side0 <= 0.5:
            reason = "axis"
            break
        if len(path) > 4 and min(float(np.linalg.norm(best - q))
                                 for q in path[:-4]) < 0.8 * prm.step_mm:
            reason = "loop"
            break
        total += float(np.linalg.norm(best - P))
        path.append(best.copy())
        back = path[-3] if len(path) >= 3 else path[0]
        t_new = _unit(best - back)
        t = t_new if float(np.linalg.norm(t_new)) > 0 else t
        P = best
    res.reason = reason
    pa = np.asarray(path, float)
    res.path = np.array([pl.to3(q) for q in pa])
    # edit points every spacing along the path (from the last seed); the
    # apex passed is a point as it is, the spacing starts again from it
    out = []
    if mark is None:
        out = _spaced(pa, prm, nrm, False)
    else:
        out = _spaced(pa[:mark + 1], prm, nrm, True)
        if len(pa) - mark >= 2:
            out += _spaced(pa[mark:], prm, nrm, False)
    res.points = [pl.to3(q) for q in out]
    return res


def _spaced(pa, prm, nrm, end_exact):
    """Edit points every ``spacing_mm`` along the fine path *pa* (from its
    first point, excluded), each ``inward_mm`` inside; the path's end as a
    point when the rest is long enough — or, *end_exact*, the end itself
    (the apex passed: no inward shift, none closer than 0.4 spacing)."""
    out = []
    if len(pa) < 2:
        return out
    seg = np.linalg.norm(np.diff(pa, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    def put(i, f):
        # user 2026-12-25: the points sat on the dark side of the edge —
        # each goes inward_mm to the inside (the higher CT values: the
        # learned inside is the brighter side), across the path there
        q = pa[i] + f * (pa[i + 1] - pa[i])
        d = _unit(pa[i + 1] - pa[i])
        if prm.inward_mm and float(np.linalg.norm(d)) > 0:
            q = q + prm.inward_mm * nrm(d)
        out.append(q)
    k = 1
    stop_at = cum[-1] - (0.4 * prm.spacing_mm if end_exact else 0.0)
    while k * prm.spacing_mm <= stop_at + 1e-9:
        s = k * prm.spacing_mm
        i = int(np.searchsorted(cum, s) - 1)
        i = max(0, min(i, len(pa) - 2))
        put(i, (s - cum[i]) / max(seg[i], 1e-9))
        k += 1
    if end_exact:
        out.append(np.asarray(pa[-1], float).copy())
        return out
    last = (k - 1) * prm.spacing_mm
    if cum[-1] - last >= 0.4 * prm.spacing_mm:
        put(len(pa) - 2, 1.0)
    return out
