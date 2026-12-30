"""Draw Point — coronary centrelines grown from points the user set on the
vessels (user 2026-12-11).

The user clicks points on the coronaries (5 mm slab MIP, the brightest
point on the line of sight); then, for each point in turn — in the order
they were set (user 2026-12-13; it was nearest the AoRoute点 first) — a
centreline is grown from it in
BOTH directions with the CPR Auto-Track (core.cpr_autoextend, as 自動延長).
Which end is proximal is not decided here: the user sets the trunks and
the parents afterwards (the Coronary Tree tab), and that orients them.

A direction ends:
- on a centreline that is already there (a tree line, or one grown
  earlier in this run) — there is only ever ONE centreline in a vessel's
  section;
- at the aorta / a chamber / a sudden widening (the Auto-Track's own
  stops: aorta, widening, edge);
- when the Auto-Track cannot go on twice in a row (it is started again
  once from the section it stopped at);
- at the limits: AUTOTRACK_MAX_PTS edit points per direction, the time
  limit, the LV Epi search space (when an Epi is given).

Each point is first moved to its lumen centre (Center Correction, user
2026-12-14): the click is the brightest voxel near the cursor — on a
bright rim or a calcified spot (HU ~950) the line's first steps read
far brighter than the lumen beyond, the vein check (below) then took
the ordinary lumen further on for a vein and the line ended ~20 mm
down a mid RCA; from the centre the same vessel was traced to its end.

A line reaching a point that has not been grown from yet STOPS on it
(user 2026-12-15: at that point's section, its end put on the point);
the point then grows its own line, only away from that line's end — two
lines joined at the point, each with its own point's group, never two
lines in one lumen. A point already on a line (of an earlier run, or of
this run other than the one that stopped on it) is skipped.

A dark (vein-like) continuation ends the line (as the tree tracker: the
lumen falls below the line's own recent lumen by dark_rel_frac of the
contrast) — but a point of bg_hu + min_contrast_hu (150 HU) or more is
ALWAYS lumen, whatever the line's lumen before it (user 2026-12-14: a
clearly bright vessel that is not traced cannot be foreseen, so the
points cannot be placed for it).

Volumes are ``vol[z, y, x]`` with ``dims = (sx, sy, sz)`` mm, world =
voxel · spacing (origin 0) — the convention of ``viewers/cpr_mixin.py``.
No patient data in the log.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from multi_dicomviewer.core import cpr_autoextend as ax

#: a point this near (mm) to a line is ON that line — refused when set,
#: skipped in the run (user 2026-12-30: was 2.5 mm, the same as a line's
#: stop reach meet_mm; a point is set near a line now: the way to the line
#: stops on it within meet_mm — joined there — the other way grows on)
ON_LINE_MM = 0.5


@dataclass
class SeedTraceParams:
    max_pts: int = ax.AUTOTRACK_MAX_PTS   # edit points per direction
    ctrl_mm: float = 3.0
    meet_mm: float = 2.5          # reach of "an existing centreline"
    # a not-yet-grown point this near: the line stops ON it, the point
    # grows its own line on from there (user 2026-12-15)
    seed_reach_mm: float = 3.0
    fails: int = 2                # Auto-Track runs in a row adding nothing
    dir_seconds: float = 60.0     # per direction
    max_seconds: float = 600.0    # the whole run
    # Center Correction of each point before it is grown from: at most
    # this far (mm), in centre_passes passes (the course re-read after each)
    centre_move_mm: float = 2.0
    centre_passes: int = 2
    # Center Correction on (user 2026-12-15: the button is an on / off
    # switch): off → the points are grown from as they are
    centre: bool = True
    # a lumen: ≥ bg_hu + min_contrast_hu = 150 HU (user 2026-12-11/12) —
    # the point check of the run and its Auto-Track, as 自動延長 (the same
    # since 2026-12-12); not lower: enhanced myocardium is ~100-150 HU
    min_contrast_hu: float = 100.0
    bg_hu: float = 50.0
    # a vein met: the line's lumen below its recent lumen by this share of
    # the contrast for dark_steps steps → it ends before them
    dark_rel_frac: float = 0.35
    dark_steps: int = 3
    # … unless one of the next dark_recover points is lumen again: a
    # short dim stretch (a narrowing / motion, the line off its centre
    # there) with lumen beyond is no vein (user 2026-12-14: a mid RCA
    # ended at one, 240 / 214 HU with 400+ HU right after it)
    dark_recover: int = 3
    # LV Epi search space (with an Epi): deeper than inside_mm inside the
    # Epi, more than out_mm outside it (beyond ao_free_mm of the aortic
    # root) or more than below_apex_mm below the apex → the line ends
    inside_mm: float = 5.0
    out_mm: float = 45.0
    ao_free_mm: float = 45.0
    below_apex_mm: float = 15.0


@dataclass
class SeedLine:
    ctrl: np.ndarray                      # edit points (one end → other)
    seeds: list                           # the points on it (indices)
    stops: tuple = ("", "")               # why each end ended
    # a series' 3 mm points with no lumen in its band (Draw Line/Point,
    # user 2026-12-16): kept on the spline, shown as gap points
    gaps: list = field(default_factory=list)


@dataclass
class SeedTraceResult:
    lines: list = field(default_factory=list)      # [SeedLine]
    skipped: list = field(default_factory=list)    # [(index, reason)]
    order: list = field(default_factory=list)      # the run order
    stop: str = ""                                 # "" / "cancel" / "time"
    centred: list = field(default_factory=list)    # each point, centred
    log: list = field(default_factory=list)


def order_by_ao(seeds, ao_root) -> list:
    """The run order: nearest the AoRoute点 first (as set without one)."""
    S = np.asarray(seeds, float).reshape(-1, 3)
    if ao_root is None or not len(S):
        return list(range(len(S)))
    d = np.linalg.norm(S - np.asarray(ao_root, float)[None], axis=1)
    return [int(i) for i in np.argsort(d, kind="stable")]


def seed_direction(vol, dims, P, bg_hu: float = 50.0,
                   min_contrast_hu: float = 100.0):
    """The vessel's course through *P* (a unit vector, either sense): the
    direction whose ±1…6 mm stay brightest (the lumen runs both ways), or
    None when there is no contrast lumen at *P* (judged on ±1…3 mm).

    ±1…6 mm, not 1…3 (user 2026-12-12): across a THICK vessel (Ø 5-6 mm)
    ±3 mm is still lumen, so the course was taken ~50° off and a thick
    RCA's Draw Point did not grow at all."""
    V = ax._Vol(vol, dims)
    P = np.asarray(P, float).reshape(3)
    D = ax._DIRS[ax._DIRS[:, 2] >= 0.0]          # one per ± pair
    ts = np.arange(1.0, 6.01, 1.0)
    plus = V.sample(P[None, None] + ts[None, :, None] * D[:, None, :])
    minus = V.sample(P[None, None] - ts[None, :, None] * D[:, None, :])
    score = np.minimum(plus, minus).mean(axis=1)     # the course: ±1…6 mm
    k = int(np.argmax(score))
    hu0 = float(V.sample(P[None])[0])
    near = np.minimum(plus[:, :3].mean(axis=1), minus[:, :3].mean(axis=1))
    s = D[k] / float(np.linalg.norm(D[k]))
    if max(hu0, float(near.max())) - bg_hu < min_contrast_hu:
        # a lumen in fat (user 2026-12-14): ≥ 50 HU, all fat round it
        # from 1 mm on — lumen too (a vein may be taken)
        if ax.island_at(V, P, s) is None:
            return None
    return s


def has_lumen(vol, dims, P, bg_hu: float = 50.0,
              min_contrast_hu: float = 100.0) -> bool:
    """A contrast lumen at *P* (Draw Point: the click is refused if not)."""
    return seed_direction(vol, dims, P, bg_hu, min_contrast_hu) is not None


def _ball(radius_mm: float, step_mm: float) -> np.ndarray:
    r = np.arange(-radius_mm, radius_mm + 1e-6, step_mm)
    g = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    return g[np.linalg.norm(g, axis=1) <= radius_mm + 1e-6]


def depth_on_ray(vol, dims, P, n, depth_mm: float):
    """Center Correction OFF on a slab MIP (user 2026-12-16): the click
    kept in the plane, only its DEPTH found — along the line of sight at
    the clicked pixel (±*depth_mm*, half the slab) the middle of the
    longest stretch over 250 HU (else 150; lumen_centre.depth_run_centre),
    else the brightest sample. → the point, or None (nothing inside the
    volume / nothing brighter than fat)."""
    V = ax._Vol(vol, dims)
    P = np.asarray(P, float).reshape(3)
    n = np.asarray(n, float).reshape(3)
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        return None
    n = n / nn
    D = np.arange(-max(0.0, float(depth_mm)), max(0.0, float(depth_mm))
                  + 1e-6, 0.25)
    if not len(D):
        D = np.zeros(1)
    pts = P[None] + D[:, None] * n[None]
    ok = np.array([V.inside(q) for q in pts])
    if not ok.any():
        return None
    prof = np.where(ok, V.sample(pts), -1e9)
    from multi_dicomviewer.core.lumen_centre import depth_run_centre
    dr = depth_run_centre(prof, D)
    if dr is not None:
        return P + float(dr[0]) * n
    i = int(np.argmax(prof))
    if prof[i] <= 50.0:
        return None
    return P + float(D[i]) * n


def pick_lumen(vol, dims, P, n, radius_mm: float = 0.5,
               depth_mm: float = 0.5, floor_hu: float = 50.0):
    """Draw Point's click (user 2026-12-12): the HIGHEST-HU point of the
    cylinder round the click — radius *radius_mm* in the shown plane,
    ±*depth_mm* along its normal (half the slab MIP thickness, the depth
    the MIP shows) — taken as the point as it is (no centring; the user
    clicks a point clearly brighter than its surroundings, so one below
    150 HU is taken too; no chamber check: a chamber / the aorta is not
    clicked). Ties go to the point nearest the click. None only when the
    brightest is no brighter than the fixed background (*floor_hu*, fat /
    air) or outside the volume.

    The depth by the tiers (user 2026-12-14): along the line of sight the
    LONGEST stretch over 250 HU (else over 150 HU; 12-15: was the one
    holding the brightest sample) —
    all its samples counted equal — and its MIDDLE is the point (the click
    in the plane, at that depth): a calcification on the line no longer
    takes the point (it moves the middle by half its width at most). Only
    with nothing over 150 HU the highest-HU point as above.

    *P* is the clicked point on the shown plane, *n* its normal."""
    V = ax._Vol(vol, dims)
    P = np.asarray(P, float).reshape(3)
    n = np.asarray(n, float).reshape(3)
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        return None
    n = n / nn
    a = (np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9
         else np.array([0.0, 1.0, 0.0]))
    u = a - float(np.dot(a, n)) * n
    u /= float(np.linalg.norm(u))
    w = np.cross(n, u)
    st = 0.125
    r = np.arange(-radius_mm, radius_mm + 1e-6, st)
    A, B = np.meshgrid(r, r, indexing="ij")
    keep = np.hypot(A, B) <= radius_mm + 1e-6
    A, B = A[keep], B[keep]
    depth_mm = max(0.0, float(depth_mm))
    D = np.arange(-depth_mm, depth_mm + 1e-6, 0.25)
    if not len(D):
        D = np.zeros(1)
    inpl = A[:, None] * u[None] + B[:, None] * w[None]       # (M, 3)
    pts = (P[None, None] + inpl[:, None, :]
           + D[None, :, None] * n[None, None, :]).reshape(-1, 3)
    ok = np.array([V.inside(q) for q in pts])
    if not ok.any():
        return None
    hu = V.sample(pts)
    # the depth by the tiers (user 2026-12-14): along the line of sight
    # (each depth: the brightest of its disc) the stretch over 250 HU
    # (else 150) holding the brightest sample, its middle — not the
    # brightest sample (a calcification on the line was taken)
    from multi_dicomviewer.core.lumen_centre import depth_run_centre
    okd = ok.reshape(len(A), len(D)).all(axis=0)
    if okd.any():
        prof = np.where(ok, hu, -np.inf).reshape(len(A), len(D)).max(
            axis=0)
        dr = depth_run_centre(np.where(okd, prof, -1e9), D)
        if dr is not None:
            # … and in the plane likewise: at that depth the samples over
            # the tier (within 1.5 mm), the patch holding the brightest of
            # the click's disc, its middle — the click itself may be on
            # the vessel's edge (a thin vessel; user 2026-12-14 「HU 300
            # なのに Track しない」: the point was put at the click's own
            # spot, 70–160 HU, and nothing was traced from it)
            j = int(np.argmin(np.abs(D - dr[0])))
            hd = np.where(ok.reshape(len(A), len(D))[:, j],
                          hu.reshape(len(A), len(D))[:, j], -np.inf)
            m0 = inpl[int(np.argmax(hd))]
            Pd = P + dr[0] * n
            r2 = np.arange(-1.5, 1.5 + 1e-6, st)
            A2, B2 = np.meshgrid(r2, r2, indexing="ij")
            q2 = (Pd[None, None] + A2[..., None] * u + B2[..., None] * w)
            ins = np.array([V.inside(q) for q in q2.reshape(-1, 3)]
                           ).reshape(A2.shape)
            h2 = np.where(ins, V.sample(q2.reshape(-1, 3)).reshape(
                A2.shape), -np.inf)
            from scipy import ndimage as _ndi
            lab, _nl = _ndi.label((h2 > dr[1])
                                  & (np.hypot(A2, B2) <= 1.5 + 1e-6))
            i0 = int(np.argmin(np.hypot(A2 - float(np.dot(m0, u)),
                                        B2 - float(np.dot(m0, w)))))
            k0 = int(lab.reshape(-1)[i0])
            if k0 > 0:
                sel = lab == k0
                return Pd + float(A2[sel].mean()) * u \
                    + float(B2[sel].mean()) * w
            return Pd + m0
    dist = (np.hypot(A, B)[:, None] + 0.0 * D[None, :]).reshape(-1)
    dep = (0.0 * A[:, None] + np.abs(D)[None, :]).reshape(-1)
    # the highest HU; a tie (within 1 HU) → nearest the click
    score = np.where(ok, hu - 1.0 * dist - 0.25 * dep, -np.inf)
    k = int(np.argmax(score))
    if float(hu[k]) <= floor_hu:
        return None
    return pts[k].copy()


def centre_seed(vol, dims, P, move_mm: float = 2.0, passes: int = 2,
                bg_hu: float = 50.0, min_contrast_hu: float = 100.0):
    """Center Correction of a Draw Point (user 2026-12-14): *P* moved to
    the centre of its lumen (core.lumen_centre.centre_points — the
    largest circle inside the half-maximum outline, calcium left out) in
    the section across the vessel's course, at most *move_mm*; the
    course is read again from the moved point and the step repeated
    (*passes*). A point with no lumen round it, or in a lumen wider than
    a coronary (the aorta / a chamber), stays. Returns (3,) world mm."""
    from multi_dicomviewer.core.lumen_centre import (CAP_TIERS,
                                                     centre_points)
    Q = np.asarray(P, float).reshape(3).copy()
    V = ax._Vol(vol, dims)
    for _ in range(max(0, int(passes))):
        s = seed_direction(vol, dims, Q, bg_hu, min_contrast_hu)
        if s is None:
            break
        isl = ax.island_at(V, Q, s)
        if isl is not None and isl["hu"] - bg_hu < min_contrast_hu:
            # a faint lumen in fat: its patch's middle
            Q2 = np.asarray(isl["c"], float)
            done = float(np.linalg.norm(Q2 - Q)) < 0.05
            Q = Q2
            if done:
                break
            continue
        try:
            Q2 = centre_points(vol, dims, Q[None], s[None],
                               move_max=float(move_mm),
                               radius_cap=True, climb=[True],
                               cap_tiers=CAP_TIERS)[0]
        except Exception:                                # noqa: BLE001
            break
        Q2 = np.asarray(Q2, float)
        if not np.all(np.isfinite(Q2)):
            break
        # never farther than move_mm from the click in all
        d = Q2 - np.asarray(P, float).reshape(3)
        dn = float(np.linalg.norm(d))
        if dn > move_mm:
            Q2 = np.asarray(P, float).reshape(3) + d * (move_mm / dn)
        done = float(np.linalg.norm(Q2 - Q)) < 0.05
        Q = Q2
        if done:
            break
    return Q


def _stop_info(lg) -> dict:
    """Why an Auto-Track run of Draw Point ended, in numbers (for
    drawpoint_log.json, user 2026-12-12; no patient data): the last step's
    event, the radius found / the running radius / the limit, the lumen
    and threshold HU, the stop section's regions and why each was not
    taken (chamber / big with radius and area …)."""
    steps = [e for e in (lg or []) if e.get("line") == 0 and "step" in e]
    head = next((e for e in (lg or []) if "start" in e and "lumen" in e),
                {})
    if not steps:
        return {"steps": 0, "lumen0": head.get("lumen"),
                "r0": head.get("r0")}
    e = steps[-1]
    out = {"steps": len(steps), "event": e.get("event", ""),
           "why": e.get("why", ""), "rn": e.get("rn"), "r": e.get("r"),
           "limit": e.get("limit"), "lumen": e.get("lumen"),
           "thr": e.get("thr"), "regions": e.get("regions"),
           "lumen0": head.get("lumen"), "r0": head.get("r0")}
    rej = [{k: x.get(k) for k in ("why", "r", "hu", "area", "off_mm", "ang")
            if x.get(k) is not None} for x in e.get("rejected", [])[:6]]
    if rej:
        out["rejected"] = rej
    return {k: v for k, v in out.items() if v not in (None, "")}


def _arc(P) -> float:
    P = np.asarray(P, float)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) \
        if len(P) > 1 else 0.0


class _Space:
    """The LV Epi search space (core.coronary_tracktree._EpiMap)."""

    def __init__(self, epi, prm, ao_root):
        self.prm = prm
        self.ao = None if ao_root is None else np.asarray(ao_root, float)
        self.em = None
        self.apex = self.axis = None
        if epi is None:
            return
        try:
            from multi_dicomviewer.core.coronary_tracktree import _EpiMap
            mask, origin, apex, axis, dims = epi
            self.em = _EpiMap(mask, origin, dims, 1.0, pad_mm=prm.out_mm + 5,
                              apex=apex, axis=axis)
            if apex is not None and axis is not None:
                self.apex = np.asarray(apex, float)
                a = np.asarray(axis, float)
                self.axis = a / float(np.linalg.norm(a))
        except Exception:                                # noqa: BLE001
            self.em = None

    def hit(self, P) -> str:
        if self.em is None:
            return ""
        P = np.asarray(P, float)
        sd = float(self.em(P)[0])
        if sd < -self.prm.inside_mm:
            return "space:inside"
        near_ao = (self.ao is not None and float(np.linalg.norm(P - self.ao))
                   <= self.prm.ao_free_mm)
        if sd > self.prm.out_mm and not near_ao:
            return "space:outside"
        if self.apex is not None and float((P - self.apex) @ self.axis) \
                < -self.prm.below_apex_mm:
            return "space:apex"
        return ""


def trace_from_seeds(vol, dims, seeds, ao_root=None, lines=(), epi=None,
                     prm: SeedTraceParams | None = None, cancel=None,
                     progress=None, groups=None,
                     series=None) -> SeedTraceResult:
    """Grow a centreline from each point of *seeds* (world mm) — see the
    module doc. *lines*: the centrelines already there (world mm
    polylines). *epi*: (mask zyx, origin mm xyz, apex, axis, dims) or None.
    *progress*(i, n, mm) after each step; *cancel*() → stop. *groups*:
    each point's LAD / LCX / RCA (its line stops ON its own ostium,
    before another's — the LMend registered for *vol* is the LAD / LCX
    lines' own).

    *series* (Draw Line/Point, user 2026-12-16): [{"idx": [point indices
    in their order], "plane": coronary_drawline.Plane or (origin, normal,
    thick mm), "planes" (optional, user 2026-12-20): each point's own image
    the same way — Paging / Rotation between the clicks}] — points set
    with Shift. Each series' line
    is made first (core.coronary_drawline.series_line: the points and,
    between them, a lumen point every ctrl_mm in the 5 mm band; no lumen
    → a gap point) and counts as a line already there; then, at the place
    of its first point in the set order, it is grown on from BOTH ends
    outward (away from its other points) with the same stops as a single
    point."""
    prm = prm or SeedTraceParams()
    groups = list(groups or [])
    S = [np.asarray(p, float).reshape(3) for p in seeds]
    out = SeedTraceResult()
    # Center Correction of every point first (also the ones a line will
    # go through: it is put on them)
    raw = [P.copy() for P in S]
    lines_in = [np.asarray(L, float).reshape(-1, 3) for L in lines or []
                if len(np.asarray(L, float).reshape(-1, 3)) >= 2]

    def _d_lines(Q):
        return min((float(np.linalg.norm(L - Q, axis=1).min())
                    for L in lines_in), default=None)

    if prm.centre:
        C_ = []
        for P in S:
            Q = centre_seed(vol, dims, P, prm.centre_move_mm,
                            prm.centre_passes, prm.bg_hu,
                            prm.min_contrast_hu)
            # a point set near a line (user 2026-12-30): never pulled
            # toward it — by a junction the centre found is often the
            # parent's own (the point would then lie on it)
            d_p = _d_lines(P)
            if d_p is not None and d_p < prm.meet_mm:
                d_q = _d_lines(Q)
                if d_q is not None and d_q < d_p:
                    Q = P.copy()
            C_.append(Q)
        S = C_
    out.centred = [P.copy() for P in S]
    # the order the points were set in (user 2026-12-13)
    out.order = list(range(len(S)))
    ser_recs = _series_lines(vol, dims, S, series, prm, out.log)
    t0 = time.monotonic()
    ost, blk = ax.landmarks_for(vol)            # (log, user 2026-12-14)
    if ost or blk:
        out.log.append({"landmarks": {
            "ostia": {g: [round(float(x), 2) for x in O]
                      for g, O in ost.items()},
            "grafts": [[round(float(x), 2) for x in B] for B in blk]}})
    space = _Space(epi, prm, ao_root)
    existing = [np.asarray(L, float).reshape(-1, 3) for L in lines or []
                if len(np.asarray(L, float).reshape(-1, 3)) >= 2]
    grown: list = []                     # lines of this run (ctrl arrays)
    used: set = set()                    # points on a line already
    ser_first: dict = {}                 # first point index → its series
    for rec in ser_recs:                 # a series' line: there already
        grown.append(rec["ctrl"].copy())
        rec["k"] = len(grown) - 1
        used.update(rec["idx"])
        ser_first[rec["idx"][0]] = rec

    def stopped():
        if cancel is not None and cancel():
            out.stop = "cancel"
            return True
        if time.monotonic() - t0 > prm.max_seconds:
            out.stop = "time"
            return True
        return False

    def near_line(P, pool, which=False):
        best, k = None, -1
        for j, L in enumerate(pool):
            d = float(np.linalg.norm(L - P, axis=1).min())
            if best is None or d < best:
                best, k = d, j
        return (best, k) if which else best

    # a point a line of this run stopped on → that line's index in *grown*
    # (user 2026-12-15: the line stops at the point's section, the point
    # grows its own line on from there, the two joined at it)
    met_by: dict = {}

    def grow(i, P, s, other_half, skip=None):
        """Edit points from *P* along *s* (P itself not included).
        *skip*: the index in *grown* of a line left out of the stops (the
        one that ended on *P* — *other_half* holds it then)."""
        added: list = []
        through: list = []
        fails = 0
        stop = ""
        t_dir = time.monotonic()
        base = [P - prm.ctrl_mm * s, P]
        guided_q = None
        dark = {"n": 0, "ref": None}
        info: dict = {}
        while True:
            if stopped():
                stop = out.stop
                break
            left = prm.max_pts - len(added)
            if left <= 0:
                stop = "points"
                break
            pool = [(L, False, False) for k_, L in
                    enumerate(existing + grown)
                    if skip is None or k_ != len(existing) + skip]
            if len(other_half) >= 2:
                pool.append((np.asarray(other_half, float), True, False))
            cur = np.asarray(base + added, float)
            stops = ax.LineStops(pool, base=None, reach_mm=prm.meet_mm)
            # (a point ON the line's own other half — e.g. one set on a
            # series' stretch — is not 'met': it is on the line already)
            pend = [j for j in range(len(S)) if j != i and j not in used
                    and not _on_poly(S[j], other_half,
                                     max(ON_LINE_MM, prm.meet_mm))]
            # (a line's own other half: within its stop reach = on it)
            met: dict = {}

            def on_step(line_id, depth, path, course, _st=stops, _p=pend):
                if line_id != 0:
                    return True
                if progress is not None:          # (the GUI stays alive)
                    try:
                        progress(i, len(S), None)
                    except Exception:                    # noqa: BLE001
                        pass
                pa = np.asarray(path, float).reshape(-1, 3)
                q = pa[-1]
                q0 = pa[-2] if len(pa) >= 2 else q
                for j in _p:
                    # the step's segment, not only its end: a step longer
                    # than the reach passed a point unseen (then skipped
                    # as on the line — user 2026-12-15: it stops there)
                    if _seg_dist(S[j], q0, q) <= prm.seed_reach_mm:
                        met["seed"] = j
                        return False
                h = _st.hit(q)
                if h is not None:
                    met["line"] = h[1]
                    return False
                sp = space.hit(q)
                if sp:
                    met["space"] = sp
                    return False
                if cancel is not None and cancel():
                    return False
                return (time.monotonic() - t_dir) <= prm.dir_seconds

            if guided_q is not None:
                cur_run = np.vstack([cur, np.asarray(guided_q, float)[None]])
            else:
                cur_run = cur
            lg: list = []
            # (the lines already there are not 'traced' for the tracer —
            # it would turn away from them; LineStops ends the line ON them)
            known = []
            if len(other_half) >= 2:
                known.append(np.asarray(other_half, float))
            try:
                res = ax.extend_vessel(
                    vol, dims, cur_run,
                    prm=ax.manual_params(ctrl_mm=prm.ctrl_mm,
                                         min_contrast_hu=prm.min_contrast_hu,
                                         bg_hu=prm.bg_hu,
                                         max_pts=int(left),
                                         trunk_only=True,
                                         group=str((groups[i] if i < len(
                                             groups) else "") or ""),
                                         ao_root=(None if ao_root is None
                                                  else tuple(map(
                                                      float, ao_root)))),
                    on_step=on_step, guided=guided_q is not None, log=lg,
                    known=known)
            except Exception as exc:                     # noqa: BLE001
                out.log.append({"seed": i, "error": type(exc).__name__})
                stop = "error"
                break
            new = []
            if res.trunk is not None and len(res.trunk.ctrl) > 1:
                new = [np.asarray(q, float) for q in res.trunk.ctrl[1:]]
            if guided_q is not None and (new or met):
                new = [np.asarray(guided_q, float)] + new
            # a vein met: the lumen falling well below the line's own
            new, dk = _cut_dark(vol, dims, added, new, prm, dark)
            if not dk and res is not None and res.stop == "ostium" \
                    and new:
                # its own ostium (user 2026-12-14): the end ON it
                ev = [e for e in lg if e.get("event") == "ostium"]
                g_ = str((groups[i] if i < len(groups) else "") or "")
                o_ = ev[-1].get("ostium") if ev else None
                from multi_dicomviewer.core.coronary_landmark_files \
                    import ostium_owned
                if o_ and ostium_owned(o_[0], g_):
                    O = np.asarray(o_[1:4], float)
                    if float(np.linalg.norm(new[-1] - O)) < 1.5:
                        new[-1] = O
                    else:
                        new.append(O)
            if met.get("line") is not None:
                new = list(ax.end_on_line(new, met["line"]))
            if met.get("seed") is not None:
                j = met["seed"]
                # a step that went past the point: back to it first
                C_ = [np.asarray(c, float) for c in new]
                while C_:
                    pv = (C_[-2] if len(C_) >= 2
                          else (added[-1] if added else P))
                    if float((C_[-1] - S[j]) @ (C_[-1] - pv)) > 0.0 and \
                            float(np.linalg.norm(C_[-1] - S[j])) \
                            <= prm.seed_reach_mm + 6.0:
                        C_.pop()
                    else:
                        break
                new = list(ax.end_on_line(C_, S[j], near_mm=1.5))
            added.extend(new[:max(0, prm.max_pts - len(added))])
            if progress is not None:
                try:
                    progress(i, len(S), _arc(np.asarray([P] + added)))
                except Exception:                        # noqa: BLE001
                    pass
            if dk:
                stop = "darker"
                c = dark.get("cut") or {}
                info = {"event": "darker", **c}  # (log, 2026-12-14)
                break
            if met.get("line") is not None:
                stop = "existing"
                break
            if met.get("space"):
                stop = met["space"]
                break
            if met.get("seed") is not None:
                # another point: the line stops ON it, the point grows its
                # own line on from there (user 2026-12-15)
                through.append(int(met["seed"]))
                stop = "point"
                break
            st = res.stop if res is not None else "error"
            info = _stop_info(lg)                # (log, user 2026-12-12)
            if st == "cancel" and (time.monotonic() - t_dir) \
                    > prm.dir_seconds:
                st = "time"
            if st in ("cancel", "aorta", "widening", "edge", "points",
                      "length", "revisit", "time", "error", "ostium",
                      "graft"):
                stop = st
                break
            if new:
                fails = 0
                guided_q = None
                continue
            fails += 1
            if fails >= prm.fails:
                stop = st or "lumen"
                break
            q = (ax.stop_detail(lg) or {}).get("q")
            if q is None:
                stop = st or "lumen"
                break
            guided_q = q                 # once more from the stop section
        infos.append(info)
        return added, through, stop

    for i in out.order:
        if stopped():
            break
        rec = ser_first.get(i)
        if rec is not None:
            # a series: on from both ends, outward (user 2026-12-16)
            infos: list = []
            C0 = np.asarray(rec["ctrl"], float)
            k = rec["k"]
            i0, i1 = rec["idx"][0], rec["idx"][-1]
            s1 = _unit(C0[-1] - C0[-2])
            s0 = _unit(C0[0] - C0[1])
            a, thr_a, st_a = ((grow(i1, C0[-1], s1, C0[::-1].copy(), skip=k))
                              if s1 is not None else ([], [], "short"))
            other = np.vstack([C0] + ([np.asarray(a, float)] if a else []))
            b, thr_b, st_b = ((grow(i0, C0[0], s0, other, skip=k))
                              if s0 is not None else ([], [], "short"))
            inf_a, inf_b = (infos + [{}, {}])[:2]
            ctrl = np.asarray(list(reversed(b)) + list(C0) + list(a), float)
            if ao_root is not None:
                A = np.asarray(ao_root, float)
                if np.linalg.norm(ctrl[-1] - A) < np.linalg.norm(ctrl[0] - A):
                    ctrl = ctrl[::-1].copy()
                    st_a, st_b = st_b, st_a
                    inf_a, inf_b = inf_b, inf_a
            grown[k] = ctrl
            for j in thr_a + thr_b:
                met_by.setdefault(j, k)
            out.lines.append(SeedLine(ctrl=ctrl, seeds=list(rec["idx"]),
                                      stops=(st_b, st_a),
                                      gaps=[np.asarray(g, float).copy()
                                            for g in rec["gaps"]]))
            out.log.append({"series": rec["n"], "seeds": list(rec["idx"]),
                            "pts": int(len(ctrl)),
                            "mm": round(_arc(ctrl), 1),
                            "stops": [st_b, st_a], "met": thr_a + thr_b,
                            "gaps": len(rec["gaps"]),
                            "detail": [inf_b, inf_a]})
            continue
        if i in used:
            continue
        P = S[i]
        mk = met_by.get(i)
        pool_i = [L for k_, L in enumerate(existing + grown)
                  if mk is None or k_ != len(existing) + mk]
        d0, k0 = near_line(P, pool_i, which=True)
        if d0 is not None and d0 <= ON_LINE_MM:
            out.skipped.append((i, "on-line"))
            used.add(i)
            # which line, how near (log, user 2026-12-15): a line already
            # there (its index in *lines*) or one of this run
            out.log.append({"seed": i, "skipped": "on-line",
                            "dist_mm": round(float(d0), 2),
                            "line": (int(k0) if k0 < len(existing)
                                     else "run"),
                            "limit_mm": ON_LINE_MM})
            continue
        s = seed_direction(vol, dims, P, prm.bg_hu, prm.min_contrast_hu)
        tail = None
        if mk is not None:
            # the line that stopped on it: its end at P; on AWAY from it
            Lm = np.asarray(grown[mk], float)
            tail = (Lm[::-1] if np.linalg.norm(Lm[-1] - P)
                    <= np.linalg.norm(Lm[0] - P) else Lm).copy()
            d_in = tail[0] - tail[min(1, len(tail) - 1)]
            nd = float(np.linalg.norm(d_in))
            d_in = d_in / nd if nd > 1e-6 else None
            if s is None and d_in is not None:
                s = d_in
            if s is not None and d_in is not None and float(s @ d_in) < 0:
                s = -s
        if s is None:
            out.skipped.append((i, "no-lumen"))
            used.add(i)
            try:
                hu = float(ax._Vol(vol, dims).sample(
                    np.asarray(P, float)[None])[0])
            except Exception:                            # noqa: BLE001
                hu = None
            out.log.append({"seed": i, "skipped": "no-lumen",
                            "hu": None if hu is None else round(hu, 1)})
            continue
        used.add(i)
        infos: list = []
        if tail is not None:
            # one way only: the other is the line that stopped on it
            a, thr_a, st_a = grow(i, P, s, tail, skip=mk)
            b, thr_b, st_b = [], [], "joined"
            infos.append({})
        else:
            a, thr_a, st_a = grow(i, P, s, [])
            half = [P] + a
            b, thr_b, st_b = grow(i, P, -s, half)
        inf_a, inf_b = (infos + [{}, {}])[:2]
        ctrl = np.asarray(list(reversed(b)) + [P] + a, float)
        if (tail is None and d0 is not None and d0 < prm.meet_mm
                and st_a == "existing" and st_b == "existing"
                and _arc(ctrl) < 2.0 * prm.ctrl_mm + 1.0):
            # set near a line and stopped on it BOTH ways, a stub: the
            # point lay in that line's own lumen (user 2026-12-30)
            out.skipped.append((i, "in-line"))
            out.log.append({"seed": i, "skipped": "in-line",
                            "dist_mm": round(float(d0), 2),
                            "line": (int(k0) if k0 < len(existing)
                                     else "run"),
                            "mm": round(_arc(ctrl), 1)})
            continue
        if ao_root is not None and len(ctrl) >= 2:
            A = np.asarray(ao_root, float)
            if np.linalg.norm(ctrl[-1] - A) < np.linalg.norm(ctrl[0] - A):
                ctrl = ctrl[::-1].copy()
                st_a, st_b = st_b, st_a
                inf_a, inf_b = inf_b, inf_a
        if len(ctrl) < 2:
            out.skipped.append((i, "short"))
            # why (log, user 2026-12-14): each way's stop
            out.log.append({"seed": i, "skipped": "short",
                            "stops": [st_b, st_a],
                            "detail": [inf_b, inf_a]})
            continue
        grown.append(ctrl)
        for j in thr_a + thr_b:                  # it stopped ON these
            met_by.setdefault(j, len(grown) - 1)
        out.lines.append(SeedLine(ctrl=ctrl, seeds=[i],
                                  stops=(st_b, st_a)))
        rec = {"seed": i, "pts": int(len(ctrl)),
               "mm": round(_arc(ctrl), 1), "stops": [st_b, st_a],
               "met": thr_a + thr_b,
               "detail": [inf_b, inf_a]}
        if mk is not None:
            rec["from_line"] = "run"              # on from a line's end
        out.log.append(rec)
    return out


def _on_poly(P, L, lim) -> bool:
    """*P* within *lim* mm of the polyline *L* (segments)."""
    L = np.asarray(L, float).reshape(-1, 3) if L is not None and len(L) \
        else np.zeros((0, 3))
    if len(L) < 2:
        return False
    return min(_seg_dist(P, L[k], L[k + 1])
               for k in range(len(L) - 1)) <= lim


def _unit(v):
    v = np.asarray(v, float).reshape(3)
    n = float(np.linalg.norm(v))
    return None if n < 1e-9 else v / n


def _series_lines(vol, dims, S, series, prm, log) -> list:
    """Each series' line (core.coronary_drawline.series_line) from the
    (centred) points *S*: [{"n", "idx", "ctrl", "gaps"}]. A series of
    fewer than 2 valid points is left out (its points are single points
    then); a point in two series counts in the first."""
    from multi_dicomviewer.core import coronary_drawline as dl
    out, seen = [], set()
    if series is not None and not isinstance(series, (list, tuple)):
        # never dropped silently (user 2026-12-16, D9: a dict came here)
        log.append({"series": None, "error": "not a list",
                    "type": type(series).__name__})
        return out
    for n, sr in enumerate(series or []):
        try:
            idx = [int(j) for j in (sr.get("idx") or [])]
        except (TypeError, ValueError, AttributeError):
            log.append({"series": n, "error": "bad idx"})
            continue
        idx = [j for j in idx if 0 <= j < len(S) and j not in seen]
        if len(idx) < 2:
            log.append({"series": n, "error": "< 2 points"})
            continue
        pl = sr.get("plane")
        if not isinstance(pl, dl.Plane):
            try:
                o, nv, th = pl
                pl = dl.Plane.make(o, nv, th)
            except Exception:                            # noqa: BLE001
                log.append({"series": n, "error": "bad plane"})
                continue
        pls = _series_pt_planes(sr, idx)
        try:
            sl = dl.series_line(vol, dims, [S[j] for j in idx], pl,
                                prm.ctrl_mm, planes=pls)
        except Exception as exc:                         # noqa: BLE001
            log.append({"series": n, "error": type(exc).__name__})
            continue
        if len(sl.ctrl) < 2:
            continue
        seen.update(idx)
        out.append({"n": n, "idx": idx, "ctrl": np.asarray(sl.ctrl, float),
                    "gaps": list(sl.gaps)})
    return out


def _series_pt_planes(sr, idx):
    """A series' "planes" (each point's own image) for the points *idx*
    kept of its "idx" — None when not given."""
    try:
        raw = list(sr.get("planes") or [])
        full = [int(j) for j in (sr.get("idx") or [])]
    except (TypeError, ValueError, AttributeError):
        return None
    if not raw or len(raw) != len(full):
        return None
    by = {}
    for j, q in zip(full, raw):
        by.setdefault(j, q)
    return [by.get(j) for j in idx]


def _seg_dist(P, a, b) -> float:
    """Distance from *P* to the segment *a*–*b* (mm)."""
    P, a, b = (np.asarray(x, float) for x in (P, a, b))
    ab = b - a
    L2 = float(ab @ ab)
    t_ = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((P - a) @ ab) / L2))
    return float(np.linalg.norm(P - (a + t_ * ab)))


def _cut_dark(vol, dims, added, new, prm, state):
    """*new* points cut before a run of dark_steps points whose HU falls
    below the line's recent lumen by dark_rel_frac of the contrast (a vein
    met at a contact) — not when one of the dark_recover points after
    the run is lumen again (a short dim stretch: the line goes on), and
    never at a point of bg_hu + min_contrast_hu (150 HU) or more: that
    is lumen, always (user 2026-12-14); nor at a lumen in fat (≥ 50 HU,
    all fat round it from 1 mm on: cpr_autoextend.fat_islands).
    (kept points, True when cut)."""
    if not new:
        return new, False
    V = ax._Vol(vol, dims)
    hu_new = V.sample(np.asarray(new, float))
    ref = state.get("ref")
    if ref is None:
        ref = float(np.median(hu_new[: max(1, min(4, len(hu_new)))]))
    keep = []
    run = []
    rec = max(0, int(getattr(prm, "dark_recover", 0)))
    # 150 HU and more is lumen, always (user 2026-12-14)
    floor = prm.bg_hu + prm.min_contrast_hu
    seq = [np.asarray(x, float) for x in (list(added[-1:]) + list(new))]
    off = len(seq) - len(new)

    def in_fat(j):
        a = seq[max(0, j + off - 1)]
        b = seq[min(len(seq) - 1, j + off + 1)]
        dd = b - a
        if float(np.linalg.norm(dd)) < 1e-6:
            return False
        return ax.island_at(V, seq[j + off], dd) is not None

    for j, (q, h) in enumerate(zip(new, hu_new)):
        lim = min(ref - prm.dark_rel_frac * max(1.0, ref - prm.bg_hu),
                  floor)
        # a lumen in fat is lumen, always (user 2026-12-14)
        if h < lim and not in_fat(j):
            run.append(q)
            ahead = hu_new[j + 1:j + 1 + rec]
            if len(run) >= prm.dark_steps and not bool(
                    np.any(ahead >= lim)):
                state["ref"] = ref
                state["cut"] = {"ref": round(float(ref), 1),
                                "lim": round(float(lim), 1),
                                "hu": [round(float(x), 1) for x in
                                       V.sample(np.asarray(run, float))],
                                "kept": len(added) + len(keep)}
                return keep, True
            continue
        keep.extend(run)
        run = []
        keep.append(q)
        ref = 0.85 * ref + 0.15 * float(h)
    keep.extend(run)
    state["ref"] = ref
    return keep, False


def centre_click(vol, dims, P, n=None, depth_mm: float = 0.5,
                 move_mm: float = 2.0, passes: int = 2):
    """Center Correction of a hand-set point (user 2026-12-15: Draw Line
    clicks and the LMend as Draw Point's): with the pane normal *n* the
    point is first taken as Draw Point's click (pick_lumen: the middle
    of the longest stretch over the 250 / 150 HU tier along the line of
    sight, ±*depth_mm*), then moved onto its lumen centre (centre_seed).
    A point with nothing to correct (no lumen) stays. Returns (3,) mm."""
    Q = np.asarray(P, float).reshape(3).copy()
    if n is not None:
        try:
            R = pick_lumen(vol, dims, Q, n, radius_mm=0.5,
                           depth_mm=max(0.5, float(depth_mm)))
        except Exception:                                # noqa: BLE001
            R = None
        if R is not None:
            Q = np.asarray(R, float).reshape(3)
    try:
        Q = np.asarray(centre_seed(vol, dims, Q, move_mm, passes),
                       float).reshape(3)
    except Exception:                                    # noqa: BLE001
        pass
    return Q if np.all(np.isfinite(Q)) else np.asarray(P, float).reshape(3)


@dataclass
class LmTraceResult:
    ctrl: np.ndarray | None        # aortic end → LMend (proximal → distal)
    stop: str = ""                 # why it ended (aorta expected)
    log: list = field(default_factory=list)


def trace_lm(vol, dims, lm_end, ao_root, prm: SeedTraceParams | None = None,
             cancel=None, progress=None, max_pts: int = 15) -> LmTraceResult:
    """The LM (user 2026-12-15): from the LMend (the LM bifurcation) the
    Auto-Track goes toward the AoRoute点 — its first course is the line to
    it, started 2 mm along it (inside the LM: behind the LMend lie the
    carina and the LAD / LCX) — and stops at the aorta (a 20 mm lumen,
    ExtendParams.aorta_*), as every trunk does. Returned proximal →
    distal (the aortic end first, the LMend last); ctrl None when nothing
    could be traced."""
    prm = prm or SeedTraceParams()
    P = np.asarray(lm_end, float).reshape(3)
    A = np.asarray(ao_root, float).reshape(3)
    s = A - P
    L = float(np.linalg.norm(s))
    if L < 3.0:
        return LmTraceResult(None, "short", [])
    s = s / L
    base = np.array([P, P + 2.0 * s], float)
    lg: list = []
    try:
        res = ax.extend_vessel(
            vol, dims, base,
            prm=ax.manual_params(ctrl_mm=prm.ctrl_mm,
                                 min_contrast_hu=prm.min_contrast_hu,
                                 bg_hu=prm.bg_hu, max_pts=int(max_pts),
                                 trunk_only=True, group="LM",
                                 ao_root=tuple(map(float, A))),
            cancel=cancel, progress=progress, guided=True, log=lg)
    except Exception as exc:                             # noqa: BLE001
        return LmTraceResult(None, "error", [{"error": repr(exc)}])
    pts = [P]
    if res.trunk is not None:
        for q in np.asarray(res.trunk.ctrl, float).reshape(-1, 3):
            if float(np.linalg.norm(q - pts[-1])) > 0.5:
                pts.append(q)
    if len(pts) < 2 or _arc(np.asarray(pts)) < 2.0:
        return LmTraceResult(None, res.stop or "lumen", lg)
    keep = [0]                    # the LMend (centred when it was set)
    if res.stop == "aorta":
        # the aorta stop comes as soon as the aorta is within its check
        # ball (~10 mm ahead) — the LM is short: walked on to the ostium
        Q = _walk_to_ostium(vol, dims, np.asarray(pts, float), prm, lg)
        if Q is not None and float(np.linalg.norm(Q - pts[-1])) > 0.5:
            pts.append(Q)
            # the ostium on the aortic wall (centred on the walk): its
            # section holds the aorta too — not moved again
            keep.append(len(pts) - 1)
    out = np.asarray(pts, float)
    if prm.centre:
        out = recentre_line(vol, dims, out, keep=keep, log=lg)
    n0 = len(out)
    out = end_on_lmend(out[::-1], P, A)
    if len(out) < n0:
        lg.append({"event": "past the LMend dropped",
                   "points": int(n0 - len(out))})
    if len(out) < 2:
        return LmTraceResult(None, res.stop or "lumen", lg)
    return LmTraceResult(out, res.stop, lg)


def end_on_lmend(pts, lm_end, ao=None, margin: float = 1.0):
    """An LM line (aortic end first) ended ON the LMend (user 2026-12-18:
    the auto LM's distal end ran on past the LMend): its last point IS the
    LMend, and every other point must lie at least *margin* mm before it
    — on the aorta's side, first along the direction to *ao* (the
    AoRoute点), then along the line's own course into the LMend (from the
    point ≥ 5 mm back) — a point level with or past the LMend (a hook
    into the LAD / LCX, a centring that slid over the carina) is dropped.
    Returns (N, 3)."""
    Q = np.asarray(pts, float).reshape(-1, 3)
    P = np.asarray(lm_end, float).reshape(3)
    if len(Q) == 0:
        return P[None].copy()
    Q = Q.copy()
    Q[-1] = P

    def keep_before(Q, d):
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return Q
        d = d / n
        ok = [i for i in range(len(Q) - 1)
              if float((Q[i] - P) @ d) >= margin]
        return np.vstack([Q[ok], P[None]]) if ok else P[None].copy()

    if ao is not None:
        Q = keep_before(Q, np.asarray(ao, float).reshape(3) - P)
    back = [i for i in range(len(Q) - 1)
            if float(np.linalg.norm(Q[i] - P)) >= 5.0]
    if back:
        Q = keep_before(Q, Q[back[-1]] - P)
    elif len(Q) > 1:
        Q = keep_before(Q, Q[0] - P)
    return Q


def recentre_line(vol, dims, pts, keep=(), passes: int = 2, log=None):
    """中心点補正 of a traced line (user 2026-12-16: the auto LM's points
    were off the lumen centre): every point but those in *keep* (indices;
    e.g. the LMend, centred already when it was set, which the LAD / LCX
    lines stop on) goes to the centre of its lumen in the section across
    the line's course — the 中心点補正 button's search
    (lumen_centre.centre_in_search, the 250 / 150 HU tiers: not onto a
    calcification; a lumen wider than a coronary — the aorta at the
    ostium — moves nothing); the course is read again and it is done
    once more (*passes*). Returns (N, 3)."""
    from multi_dicomviewer.core.lumen_centre import (CAP_TIERS,
                                                     centre_in_search)
    Q = np.asarray(pts, float).reshape(-1, 3).copy()
    if len(Q) < 2:
        return Q
    fixed = {int(k) % len(Q) for k in keep}
    idx = [i for i in range(len(Q)) if i not in fixed]
    moved = 0.0
    for _ in range(max(1, int(passes))):
        if not idx:
            break
        T = np.gradient(Q, axis=0)
        try:
            sub = centre_in_search(vol, tuple(float(d) for d in dims),
                                   Q[idx], T[idx], cap_tiers=CAP_TIERS)
        except Exception:                                # noqa: BLE001
            break
        sub = np.asarray(sub, float)
        ok = np.all(np.isfinite(sub), axis=1)
        step = 0.0
        for k, i in enumerate(idx):
            if ok[k]:
                d = float(np.linalg.norm(sub[k] - Q[i]))
                step = max(step, d)
                Q[i] = sub[k]
        moved = max(moved, step)
        if step < 0.05:
            break
    if log is not None:
        log.append({"event": "recentre", "points": len(idx),
                    "moved_max_mm": round(moved, 2)})
    return Q


def _walk_to_ostium(vol, dims, pts, prm, log, step_mm: float = 0.5,
                    max_mm: float = 25.0):
    """From the line's last point on along its course, re-centred each
    0.5 mm, while the lumen stays coronary-sized (the largest sphere in
    the lumen within 6 mm: ≤ max(2.8 mm, 1.5 × the LM's)); the last such
    point = the ostium on the aortic wall, or None."""
    from multi_dicomviewer.core.lumen_centre import centre_points
    V = ax._Vol(vol, dims)
    P = np.asarray(pts, float).reshape(-1, 3)
    d = P[-1] - P[max(0, len(P) - 3)]
    if float(np.linalg.norm(d)) < 1e-6:
        return None
    d = d / float(np.linalg.norm(d))
    hu = V.sample(P)
    lum = float(np.median(hu)) if len(hu) else 0.0
    if lum - prm.bg_hu < prm.min_contrast_hu:
        return None
    thr = prm.bg_hu + 0.5 * (lum - prm.bg_hu)
    r0 = ax.lumen_inscribed_radius(V, P[-1], thr, R=6.0, h=0.5)
    lim = max(2.8, 1.5 * float(r0))
    Q = P[-1].copy()
    last = None
    n = int(max_mm / step_mm)
    for _ in range(n):
        Qn = Q + step_mm * d
        if not V.inside(Qn):
            break
        try:
            Qc = centre_points(vol, dims, Qn[None], d[None], move_max=0.4,
                               big_mm=3.0)[0]
            Qc = np.asarray(Qc, float)
            if np.all(np.isfinite(Qc)):
                Qn = Qc
        except Exception:                                # noqa: BLE001
            pass
        if float(V.sample(Qn[None])[0]) < thr:
            break                                # out of the lumen
        r = ax.lumen_inscribed_radius(V, Qn, thr, R=6.0, h=0.5)
        if r > lim:
            break                                # the aorta: before it
        dn = Qn - Q
        if float(np.linalg.norm(dn)) > 1e-6:
            d = 0.7 * d + 0.3 * dn / float(np.linalg.norm(dn))
            d = d / float(np.linalg.norm(d))
        Q = Qn
        last = Q.copy()
    log.append({"event": "ostium walk",
                "end": None if last is None else [round(float(x), 2)
                                                  for x in last],
                "limit_r": round(lim, 2)})
    return last


# ---- Make Line (user 2026-12-17) -------------------------------------------
# 「Draw Point: no line could be made」 (no lumen: no 250 / 150 HU) →
# 「Make Line」: the CPR line set from the points as they are, each point on
# the brightest sample near it.
FORCE_R_MM = 0.5


def force_point(vol, dims, P, normal=None, depth_mm: float = 0.0,
                radius_mm: float = FORCE_R_MM,
                step_mm: float = 0.25) -> np.ndarray:
    """*P* moved to the brightest sample within *radius_mm* of it — with
    the slab's *normal* (the line of sight), along it ±*depth_mm* too (a
    *radius_mm* cylinder through the slab). Nothing inside the volume →
    *P* as it is. Returns (3,) mm."""
    P = np.asarray(P, float).reshape(3)
    off = _ball(float(radius_mm), float(step_mm))
    n = None if normal is None else np.asarray(normal, float).reshape(3)
    if n is not None and float(np.linalg.norm(n)) > 1e-9 \
            and float(depth_mm) > 0:
        n = n / float(np.linalg.norm(n))
        disc = np.unique(np.round(off - (off @ n)[:, None] * n[None], 6),
                         axis=0)
        D = np.arange(-float(depth_mm), float(depth_mm) + 1e-6,
                      float(step_mm))
        off = (D[:, None, None] * n[None, None] + disc[None]).reshape(-1, 3)
    pts = P[None] + off
    hu = np.asarray(ax._Vol(vol, dims).sample(pts), float)
    i = int(np.argmax(hu))
    if not np.isfinite(hu[i]) or hu[i] <= -999.0:
        return P.copy()
    return pts[i].copy()


def forced_sets(n: int, groups=None, series=None,
                per_point: bool = False) -> list:
    """Which points make which Make Line line: [(indices in their order,
    slab normal or None, half the slab mm)]. Each Draw Line series of
    ≥ 2 points one line; with no series, each group's (LAD / LCX / RCA /
    none) points in the set order one line (≥ 2 points). [] = none (a
    single point cannot make a line). *per_point*: a 4th item, each
    point's (normal, half) from the series' "planes" (else None)."""
    from multi_dicomviewer.core import coronary_drawline as dl
    groups = list(groups or [])
    out = []
    for sr in series or []:
        try:
            idx = [int(j) for j in (sr.get("idx") or [])]
        except (TypeError, ValueError, AttributeError):
            continue
        idx = [j for j in idx if 0 <= j < n]
        if len(idx) < 2:
            continue
        nv, half = None, 0.0
        pl = sr.get("plane")
        try:
            if not isinstance(pl, dl.Plane):
                o, nrm, th = pl
                pl = dl.Plane.make(o, nrm, th)
            nv, half = np.asarray(pl.normal, float).copy(), float(pl.half)
        except Exception:                                # noqa: BLE001
            nv, half = None, 0.0
        if not per_point:
            out.append((idx, nv, half))
            continue
        pp = None
        pls = _series_pt_planes(sr, idx)
        if pls is not None:
            pp = []
            for q in pls:
                try:
                    if not isinstance(q, dl.Plane):
                        o, nrm, th = q
                        q = dl.Plane.make(o, nrm, th)
                    pp.append((np.asarray(q.normal, float).copy(),
                               float(q.half)))
                except Exception:                        # noqa: BLE001
                    pp.append((nv, half))
        out.append((idx, nv, half, pp))
    if out:
        return out
    by: dict = {}
    for i in range(int(n)):
        g = groups[i] if i < len(groups) else ""
        by.setdefault(g or "", []).append(i)
    return [((idx, None, 0.0, None) if per_point else (idx, None, 0.0))
            for idx in by.values() if len(idx) >= 2]


def forced_lines(vol, dims, seeds, groups=None, series=None,
                 ao_root=None) -> list:
    """Make Line: [SeedLine] from forced_sets — each point on force_point
    (a series' along its slab's normal too), the line through them as
    they are (stops "forced"); the end nearer *ao_root* first."""
    S = [np.asarray(p, float).reshape(3) for p in seeds]
    out = []
    for idx, nv, half, pp in forced_sets(len(S), groups, series,
                                         per_point=True):
        # each point along its own image's line of sight (12-20)
        C = [force_point(vol, dims, S[j], *(pp[i] if pp else (nv, half)))
             for i, j in enumerate(idx)]
        keep = [C[0]]
        for Q in C[1:]:                          # (two on one sample)
            if float(np.linalg.norm(Q - keep[-1])) > 1e-3:
                keep.append(Q)
        if len(keep) < 2:
            continue
        ctrl = np.asarray(keep, float)
        if ao_root is not None:
            A = np.asarray(ao_root, float).reshape(3)
            if np.linalg.norm(ctrl[-1] - A) < np.linalg.norm(ctrl[0] - A):
                ctrl = ctrl[::-1].copy()
        out.append(SeedLine(ctrl=ctrl, seeds=list(idx),
                            stops=("forced", "forced")))
    return out
