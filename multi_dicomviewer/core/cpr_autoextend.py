"""CPR Auto-Track — extend a coronary centreline DISTALLY from its last edit
point through the contrast lumen, following every branch it meets.

Predict → search → correct (user 2026-11-18, rebuilt):

1. Predict: the course = the 3-D vector of the line's most distal 3 mm;
   the predicted point Q = the current centre + 3 mm along it.
2. Search: the cross-section ⟂ the course at Q, radius 5 mm. Lumen regions
   (above the half-max threshold) are measured: inscribed-circle radius,
   centre (two vessels merged in one region near a carina are split by
   their inscribed-circle peaks), mean HU. Its centre is the centre of
   the whole bright round shape, taken with a wider HU window (from
   bg + 30 % of the contrast, calcium left out — user 2026-11-25).
   A region counts only if
   - the straight segment from the current centre to it stays in the lumen
     (a vessel 2 mm away across fat — a vein, a neighbour — is not taken),
   - it is not on something already traced,
   - its size and HU are plausible for this vessel.
   A large region touching the search edge near Q = a chamber / the aorta
   → stop.
   Nothing above the threshold → the section is searched again from a
   lower one, and a FAINT region that is clearly round (nearly a circle,
   brighter than just around it) is still taken (user 2026-11-25).
3. Choose (A案): one region → it; several → the clearly WIDER (×1.25),
   else the clearly STRAIGHTER; else the line stops there and every region
   becomes its own branch. The others become side branches.
4. Correct: the course is re-measured from the found centre and the centre
   taken again in the section ⟂ that course (an oblique cut in a bend is
   off-centre). Then the next course = the last 3 mm of the traced line.
5. Every step is the section 3 mm ahead (edit points 3 mm apart).
   Nothing there → connected lumen sideways (a hairpin); still nothing →
   a SHORT narrowing is bridged with the section 6 mm ahead (the 3 mm
   point put on the straight line) only when the region there lies on
   the course, is the same size, and the gap is not fat (its weakest
   sample ≥ bg + 25 % of the contrast). Else the line ends.

At the trunk's start (and on every step for side branches leaving at
55–120°) rays from the centre look for lumen that leaves sideways — a line
ending at a carina sees LCX as well as LAD.

Each step is logged (``ExtendResult.log``: positions mm, radius, HU,
candidates, choice, events — no patient data) for tuning on real data.

Volumes are ``vol[z, y, x]`` with ``dims = (sx, sy, sz)`` mm, world = voxel ·
spacing (origin 0) — the convention of ``viewers/cpr_mixin.py``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

#: 自動側枝抽出 — side branches the Auto-Track finds on its way are added
#: as their own lines. Off (user 2026-11-30: 「なし」): the trunk is traced
#: as before, the branches it passes are not registered.
AUTO_SIDE_BRANCHES = False

#: 点数の上限 (user 2026-12-03, 6.1.0): one Auto-Track run adds at most
#: this many edit points in one direction — a trace lost in a chamber /
#: the atrial appendage stops there (自動延長 (1 line) / the short-axis
#: Auto-Track warn; 一括自動延長 goes on with the next line).
AUTOTRACK_MAX_PTS = 50
from scipy import ndimage


@dataclass
class ExtendParams:
    step_mm: float = 3.0           # predicted point ahead (the user's 3 mm)
    bridge_steps: int = 2          # a short narrowing is bridged: the
    #                                section 2 steps (6 mm) ahead, the point
    #                                3 mm ahead put on the straight line
    conn_frac: float = 0.4         # "connected": the segment's 0.75 mm
    #                                running mean ≥ bg + f·(lumen − bg)
    dir_mm: float = 3.0            # course = the line's last dir_mm vector
    search_mm: float = 5.0         # search radius in the section (7 mm
    #                                tried 2026-12-12: neighbours came in —
    #                                a small OM lost, centres off)
    grid_mm: float = 0.25
    max_ang_deg: float = 75.0      # a region further off the course: ignored
    start_ray_deg: float = 120.0   # trunk start: sideways lumen up to this
    side_ray_min_deg: float = 55.0  # side branches by rays: this …
    side_ray_max_deg: float = 120.0  # … to this off the course
    ray_mm: float = 3.0
    uturn_deg: float = 80.0        # course change per step above → stop
    hairpin_deg: float = 100.0     # nothing ahead → connected lumen up to
    #                                this far off the course (a hairpin)
    wide_ratio: float = 1.25       # "clearly wider" (radius ratio)
    straight_gap_deg: float = 20.0  # "clearly straighter" (angle gap)
    straight_max_deg: float = 30.0  # … and itself within this of the course
    min_radius_mm: float = 0.5     # thinner → stop (0.6 → 0.5, 2026-12-12)
    branch_min_radius_mm: float = 0.75
    # wider → a chamber / the aorta → stop (3.5 → 5 mm, user 2026-12-14:
    # a 7 mm coronary exists; the radius measured in a wider section,
    # wide_search_mm, round the point taken). The 1.7× "sudden
    # widening" stop is gone (user 2026-12-14: a thick proximal RCA
    # stopped on it when its start radius was not measured)
    max_radius_mm: float = 5.0
    wide_search_mm: float = 8.0
    # a region of the section counted as a CHAMBER: touching the disc edge
    # with an inscribed radius ≥ chamber_radius_mm, or larger than
    # chamber_area_mm2 (2.5 mm / π·4² → 5 mm / π·5², user 2026-12-12: a
    # thick RCA stopped as a chamber at once)
    chamber_radius_mm: float = 5.0
    chamber_area_mm2: float = float(np.pi * 25.0)
    bg_hu: float = 50.0            # background HU (fixed; ≤ this = not lumen)
    ask_at_fork: bool = True       # trunk: ≥ 2 lumens in the section → stop
    #                                and let the user choose (no auto choice)
    half_frac: float = 0.5         # lumen threshold = bg + f·(lumen − bg)
    # The CENTRE of a found lumen is taken with a WIDER HU window (user
    # 2026-11-25: "the centre of the bright round shape, with a wider CT
    # range"): every voxel above bg + center_frac·(lumen − bg) of the lumen
    # around the inscribed circle (its partial-volume rim too, so the round
    # shape is whole and the centre is not pulled to the brightest side),
    # weights saturating at the lumen HU; calcium (above lumen +
    # center_hi_frac·(lumen − bg)) is left out.
    center_frac: float = 0.3
    center_hi_frac: float = 0.8
    # How the centre is taken (user 2026-11-29): "inscribed" = the outline
    # at the half-maximum of THIS section (its own peak ↔ background),
    # calcium left out, centre = the centre of the largest circle inside
    # it (core.lumen_centre); "wide" = the 2026-11-25 weighted centre in
    # the wider window above.
    centre_method: str = "inscribed"
    # A FAINT but ROUND lumen (user 2026-11-25): when nothing passes the
    # normal threshold, the section is searched again from bg + round_frac
    # of the contrast, and a region counts as the vessel if it is nearly a
    # circle (area ≤ round_max_ratio × its inscribed circle), clearly
    # brighter than the ring just around it (≥ round_min_local_hu), near the
    # course (≤ round_max_ang), of a plausible size and connected.
    round_rescue: bool = True
    # 側枝抽出 (distal → proximal, user 2026-11-25): only the line itself
    # (no side branches), and at "no clear trunk" the WIDER lumen is taken
    # instead of stopping (going proximally the wider one is the parent).
    trunk_only: bool = False
    fork_take_wider: bool = False
    # 分岐も側枝と同じ (user 2026-11-29): at a fork (≥ 2 lumens, or no
    # clear trunk) the line never stops — it goes on along the lumen most
    # along the course (the old choice 「1」) and every other lumen is
    # traced as a branch, exactly like a side branch (over-extraction is
    # accepted; the user deletes what is not wanted)
    fork_follow_straight: bool = False
    # a guided start that CONTINUES the same vessel (after a fork / a jump,
    # 全自動抽出): its first mm still see side branches (user 2026-11-29:
    # LCX proximal branches missed)
    seed_while_starting: bool = False
    # PEAK rescue (user 2026-11-26): when nothing is found with the
    # thresholds of the lumen so far (a vessel suddenly fainter / thinner,
    # or merged with the myocardium beside it at a low threshold), the HU
    # PEAKS are searched — first in the section step_mm ahead, then (a
    # hairpin) on the sphere of ray_mm round the point up to hairpin_deg
    # off the course. A peak counts when ≥ bg + peak_min_contrast and
    # peak_min_prom above its surroundings (the darker quarter of the ring
    # just outside — the myocardium on one side does not lift it), joined
    # to the point (its own half-way HU) and not on a traced line; its
    # extent / roundness come from ITS half-max (16 rays: a ray into the
    # myocardium that never drops is only a minus, not a veto). The best
    # by score = HU + closeness to the course (angle) + roundness is taken;
    # the lumen reference is left as it is (it is looked for again at every
    # step it is needed).
    peak_rescue: bool = True
    peak_min_contrast: float = 100.0  # peak ≥ bg + this (a 100 HU blob: no)
    peak_min_prom: float = 40.0      # … and ≥ this above its surroundings
    peak_smooth_mm: float = 0.25     # (light: a thin vessel's peak survives)
    peak_conn_frac: float = 0.4
    peak_w_hu: float = 0.5
    peak_w_ang: float = 0.25
    peak_w_round: float = 0.25
    peak_min_closed: float = 0.55    # rays that drop to half-max (fraction)
    peak_min_radius_mm: float = 0.5   # (as min_radius_mm, 2026-12-12)
    peak_max_radius_mm: float = 2.5
    round_frac: float = 0.25
    round_max_ratio: float = 1.6
    round_min_local_hu: float = 50.0
    round_max_ang: float = 45.0
    hu_frac: float = 0.6           # region mean HU ≥ bg + f·(lumen − bg)
    bridge_frac: float = 0.25      # bridged gap's weakest ≥ bg + f·contrast
    # lumen − background must exceed this: 100 → a lumen ≥ 150 HU, the
    # same for 自動延長 and Draw Point (user 2026-12-12; was 120 / 170 HU)
    min_contrast_hu: float = 100.0
    traced_mm: float = 1.5         # a region this close to a traced line
    max_len_mm: float = 160.0      # per line
    max_total_mm: float = 600.0    # all lines together
    min_branch_mm: float = 10.0
    max_depth: int = 3
    ctrl_mm: float = 3.0           # output edit-point spacing
    # CALCIUM-aware centre (user 2026-11-29): a centre next to / on a
    # calcification is taken again — the calcium's centre first, then the
    # circle of calc_circle_mm (diameter) round it is binarised (lumen =
    # half-max of the local lumen … below the calcium, the calcium and its
    # blooming rim left out) and the most circle-like region's AREA centre
    # is the lumen centre.
    calc_recentre: bool = True
    calc_circle_mm: float = 8.0    # diameter of the circle round the calcium
    calc_hi_frac: float = 0.5      # calcium ≥ lumen + this · contrast …
    calc_min_above_hu: float = 150.0  # … and ≥ lumen + this
    calc_min_area_mm2: float = 0.3
    calc_rim_mm: float = 0.5       # blooming rim left out round the calcium
    calc_near_mm: float = 0.25     # only a centre ON (this near) the calcium
    # 大動脈で止める (user 2026-12-02): tracing TOWARD the Ao 基部点 (world
    # mm; None = not checked), a step whose lumen holds a circle of radius
    # aorta_radius_mm (diameter 20 mm) round its centre = the aorta → stop
    ao_root: tuple | None = None
    aorta_radius_mm: float = 10.0
    aorta_check_mm: float = 24.0   # ball radius round the centre (check)
    aorta_near_mm: float = 60.0    # checked only this near the Ao 基部点
    # the wide lumen joined to the Ao 基部点 (this share of the straight
    # way above the threshold) — else it is a chamber, not the aorta
    aorta_join_frac: float = 0.9
    # 点数の上限 (user 2026-12-03): the trunk stops once it is long enough
    # for this many edit points (ctrl_mm apart; 0 = no limit) → "points"
    max_pts: int = 0
    # A LUMEN IN FAT (user 2026-12-14: a faint vessel in the epicardial
    # fat, 50–100 HU, was not traced; 非抽出より過抽出がまし — a vein
    # may be taken): a patch of ≥ island_lo_hu whose surroundings are
    # all fat (< island_fat_hu) from island_ring_mm on — round /
    # compact, not a sheet (the pericardium) — is lumen; tried when
    # nothing else is found, ≤ island_max_deg off the course
    fat_island: bool = True
    island_lo_hu: float = 50.0
    island_fat_hu: float = 0.0
    island_ring_mm: float = 1.0
    island_min_r_mm: float = 0.3
    island_max_r_mm: float = 2.0
    island_max_deg: float = 60.0
    # LANDMARKS (user 2026-12-14; set with the LMend / Graft buttons
    # (LADos / LCXos until 12-15), registered per CT volume —
    # set_landmarks): an ostium a step comes within ostium_mm of ends
    # the line ("ostium") — ON it when it is the line's own *group*'s
    # (the LMend: LAD / LCX / LM; coronary_landmark_files.ostium_owned;
    # or the group is not known),
    # just before it when another group's; not one within
    # ostium_skip_mm behind where the trace starts; a Graft
    # point: the trace never goes within block_mm of it (the graft side
    # of an anastomosis is not entered; the native vessel goes on)
    ostium_mm: float = 2.5
    ostium_skip_mm: float = 5.0
    block_mm: float = 2.0
    group: str = ""                # the line's LAD / LCX / RCA (or "")


def manual_params(**kw) -> ExtendParams:
    """The Auto-Track the user runs on a line (CPR Auto / a registered
    line): forks are never asked about any more — the straightest lumen
    goes on, the others are traced as branches like side branches (user
    2026-11-29)."""
    kw.setdefault("ask_at_fork", False)
    kw.setdefault("fork_follow_straight", True)
    return ExtendParams(**kw)


@dataclass
class Segment:
    """One traced, unbranched line (world mm, proximal → distal)."""
    path: np.ndarray                 # traced centres (first = start point)
    ctrl: np.ndarray                 # edit points (≈ ctrl_mm apart)
    parent: int                      # -1 = the input line; else a Segment
    depth: int
    stop: str = ""                   # why it ended


@dataclass
class ExtendResult:
    trunk: Segment | None            # the input line's continuation (or None)
    branches: list = field(default_factory=list)   # [Segment]
    stop: str = ""                   # why the trunk ended
    log: list = field(default_factory=list)        # per-step diagnostics
    # the trunk stopped at a fork (ask_at_fork): the candidate lumens there
    # [{c, r, ang, hu}] (world mm) — the user picks which one to follow
    fork: list = field(default_factory=list)
    # side branches seen along the trunk [{P, w, r, Q}] (also with
    # trunk_only, which does not trace them) — 全自動抽出 queues them
    seeds: list = field(default_factory=list)


class _Vol:
    def __init__(self, vol, dims):
        # sampled in place (no float copy of a whole CT: several 100 MB)
        self.v = np.asarray(vol)
        self.sx, self.sy, self.sz = (float(d) for d in dims)
        nz, ny, nx = self.v.shape
        self.hi = np.array([(nx - 1) * self.sx, (ny - 1) * self.sy,
                            (nz - 1) * self.sz])

    def inside(self, P, margin=1.0) -> bool:
        P = np.asarray(P, float)
        return bool(np.all(P >= margin) and np.all(P <= self.hi - margin))

    def sample(self, P):
        """Trilinear HU at world points P (..., 3); outside → -1000."""
        P = np.asarray(P, float)
        sh = P.shape[:-1]
        Q = P.reshape(-1, 3)
        coords = np.vstack([Q[:, 2] / self.sz, Q[:, 1] / self.sy,
                            Q[:, 0] / self.sx])
        out = ndimage.map_coordinates(self.v, coords, order=1, mode="constant",
                                      cval=-1000.0, output=np.float32)
        return out.reshape(sh)


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _frame(d):
    d = _unit(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(d, a))
    return u, np.cross(d, u)


def _angle(a, b) -> float:
    c = float(np.clip(np.dot(_unit(a), _unit(b)), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _sphere_dirs(n=900):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi),
                 np.cos(phi)]


_DIRS = _sphere_dirs()


def _r3(a):
    return [round(float(x), 2) for x in np.asarray(a, float).ravel()]


# ---- landmarks per CT volume (user 2026-12-14) -------------------------
_LANDMARKS: dict = {}


def set_landmarks(vol, ostia=None, blocks=()) -> None:
    """The ostia ({"LM": xyz} = the LMend, world mm) and the Graft
    block points
    of the CT *vol* (the viewer's volume array): every Auto-Track on it
    (Draw Point, 自動延長, the tree's Auto) stops at an ostium and never
    enters a graft (see ExtendParams)."""
    import weakref
    try:
        ref = weakref.ref(vol)
    except TypeError:
        return
    O = {str(k): np.asarray(p, float).reshape(3).copy()
         for k, p in (ostia or {}).items()}
    B = [np.asarray(p, float).reshape(3).copy() for p in blocks or ()]
    for k in [k for k, (r, _o, _b) in _LANDMARKS.items() if r() is None]:
        _LANDMARKS.pop(k, None)                  # volumes gone
    _LANDMARKS[id(vol)] = (ref, O, B)


def landmarks_for(vol):
    """(ostia {group: xyz}, blocks [xyz]) registered for *vol*."""
    e = _LANDMARKS.get(id(vol))
    if e is None or e[0]() is not vol:
        return {}, []
    return dict(e[1]), list(e[2])


def _seg_dist(a, b, Q) -> float:
    """Distance from segment a→b to the nearest point of *Q* (N,3)."""
    Q = np.asarray(Q, float).reshape(-1, 3)
    if not len(Q):
        return float("inf")
    a = np.asarray(a, float)
    ab = np.asarray(b, float) - a
    t_ = np.clip(((Q - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(a + t_[:, None] * ab - Q, axis=1).min())


def fat_islands(V, Q, d, R=5.0, h=0.25, lo=50.0, fat=0.0, ring=1.0,
                r_min=0.3, r_max=2.0):
    """Lumens in fat (user 2026-12-14) in the section through *Q* across
    *d*: a non-fat patch (≥ *fat* HU, connected) holding ≥ *lo* HU, closed
    all round by fat within *ring* mm of a lumen *r_max* mm wide at most —
    i.e. compact (no part farther than r_max + ring from its middle, not
    reaching the section's edge: the myocardium / a chamber / a sheet such
    as the pericardium is not one), its middle within *R* of Q. A faint
    vessel (50–100 HU) in the epicardial fat; a vein may be one too
    (非抽出より過抽出がまし). Returns [{c, r, hu}] (c = the HU-weighted
    middle, r = the radius of its ≥ half-way part), nearest Q first."""
    d = _unit(d)
    u, v = _frame(d)
    W = float(R) + 2.0 * (float(ring) + float(r_max)) + 1.0
    g = np.arange(-W, W + 1e-6, h)
    A, B = np.meshgrid(g, g, indexing="ij")
    pts = (np.asarray(Q, float)[None, None] + A[..., None] * u
           + B[..., None] * v)
    img = V.sample(pts.reshape(-1, 3)).reshape(A.shape)
    nf_l, nn = ndimage.label(img >= fat)
    if nn == 0:
        return []
    ks = np.unique(nf_l[img >= lo])
    ks = ks[ks > 0]
    border = set(np.unique(np.r_[nf_l[0, :], nf_l[-1, :], nf_l[:, 0],
                                 nf_l[:, -1]]).tolist())
    out = []
    for k in ks:
        if int(k) in border:
            continue
        m = nf_l == k
        wgt = np.clip(img[m] - fat, 0.0, None)
        if float(wgt.sum()) <= 0:
            continue
        ca = float((A[m] * wgt).sum() / wgt.sum())
        cb = float((B[m] * wgt).sum() / wgt.sum())
        if np.hypot(ca, cb) > R:
            continue
        if float(np.hypot(A[m] - ca, B[m] - cb).max()) > r_max + ring:
            continue                     # not closed by fat near it
        half = m & (img >= 0.5 * (lo + fat))
        r = float(np.sqrt(float(half.sum()) * h * h / np.pi))
        if r < r_min or r > r_max:
            continue
        c = np.asarray(Q, float) + ca * u + cb * v
        out.append({"c": c, "r": r, "hu": float(img[m].max())})
    out.sort(key=lambda x: float(np.linalg.norm(x["c"] - Q)))
    return out


def island_at(V, P, d, prm=None, near_mm=0.75):
    """The lumen in fat (fat_islands) at *P* in the section across
    *d* (its centre within *near_mm*), else None."""
    prm = prm or ExtendParams()
    isl = fat_islands(V, P, d, R=near_mm, lo=prm.island_lo_hu,
                      fat=prm.island_fat_hu, ring=prm.island_ring_mm,
                      r_min=prm.island_min_r_mm,
                      r_max=prm.island_max_r_mm)
    return isl[0] if isl else None


def _regions(V, Q, d, thr, R=5.0, h=0.25, lo=None, cap=None, hi=None,
             bg=None, centre="wide", big_r=2.5, big_area=None):
    """Lumen regions of the section ⟂ *d* at *Q* (disc radius *R*):
    [{c (world), r (inscribed radius), hu, big, area}]. A region holding
    two vessels (merged near a carina) gives one entry per vessel.

    *lo* / *cap* / *hi* (HU): the centre is taken with the wider window
    (see ExtendParams.center_frac) — the voxels above *lo* connected to the
    vessel within its circle, weighted min(HU − lo, cap − lo), none above
    *hi*. Without them: the HU-weighted centre above *thr* (as before).
    *centre* "inscribed" (with *bg*): the centre of the largest circle in
    the section's own half-maximum outline (core.lumen_centre)."""
    u, v = _frame(d)
    g = np.arange(-R, R + 1e-6, h)
    A, B = np.meshgrid(g, g, indexing="ij")
    img = V.sample(Q + A[..., None] * u + B[..., None] * v)
    rr = np.hypot(A, B)
    m = (img > thr) & (rr <= R)
    lab, n = ndimage.label(m)
    out = []
    if n == 0:
        return out
    edge = rr > R - 1.5 * h
    min_area = np.pi * 0.45 ** 2
    for i in range(1, n + 1):
        comp = lab == i
        area = float(comp.sum()) * h * h
        if area < min_area:
            continue
        edt = ndimage.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1] * h
        emax = float(edt.max())
        touch = bool((comp & edge).any())
        big = ((touch and emax >= big_r)
               or area > (np.pi * 16.0 if big_area is None else big_area))
        # inscribed-circle peaks (≥ 55 % of the deepest), non-max suppressed
        k = max(3, int(round(1.0 / h)) * 2 + 1)
        mx = ndimage.maximum_filter(edt, size=k)
        pk = np.argwhere(comp & (edt >= mx - 1e-9)
                         & (edt >= max(0.45, 0.55 * emax)))
        pk = sorted(pk.tolist(), key=lambda ij: -edt[ij[0], ij[1]])
        keep = []
        for ij in pk:
            e = edt[ij[0], ij[1]]
            ok = True
            for kj in keep:
                ek = edt[kj[0], kj[1]]
                dd = np.hypot((ij[0] - kj[0]) * h, (ij[1] - kj[1]) * h)
                if dd < max(1.2, 1.6 * max(e, ek)):
                    ok = False
                    break
                # two vessels only with a waist between them (a vessel cut
                # lengthwise in a bend is one long region with no waist)
                tt = np.linspace(0.0, 1.0, 24)
                ii = np.rint(ij[0] + tt * (kj[0] - ij[0])).astype(int)
                jj = np.rint(ij[1] + tt * (kj[1] - ij[1])).astype(int)
                if float(edt[ii, jj].min()) >= 0.75 * min(e, ek):
                    ok = False
                    break
            if ok:
                keep.append(ij)
        if big:
            keep = keep[:1]
        for ij in keep:
            e = float(edt[ij[0], ij[1]])
            a0, b0 = A[ij[0], ij[1]], B[ij[0], ij[1]]
            ins = None
            if centre == "inscribed" and bg is not None:
                from multi_dicomviewer.core.lumen_centre import (
                    calcium_mask, inscribed_centre)
                calc = calcium_mask(img, cap if cap is not None else thr,
                                    bg, h, hi)
                ins = inscribed_centre(img, A, B, (a0, b0), bg,
                                       lim=max(0.5, e), peak_r=max(0.5, e),
                                       calc=calc)
            if ins is not None:
                ca, cb = ins[0], ins[1]
            elif lo is not None and lo < thr:
                ca, cb = _wide_centre(img, A, B, rr, R, ij, e, lo,
                                      cap if cap is not None else thr, hi)
            else:
                disc = comp & (np.hypot(A - a0, B - b0) <= e + 0.5)
                w = np.clip(img - thr, 0, None) * disc
                s = float(w.sum())
                ca, cb = ((float((w * A).sum() / s),
                           float((w * B).sum() / s)) if s > 0 else (a0, b0))
            core = comp & (np.hypot(A - ca, B - cb) <= max(0.5, 0.6 * e))
            hu = float(img[core].mean()) if core.any() else float(
                img[ij[0], ij[1]])
            out.append({"c": Q + ca * u + cb * v, "r": e + 0.5 * h, "hu": hu,
                        "big": big, "area": area})
    return out


def lumen_inscribed_radius(V, C, thr, R=24.0, h=1.0,
                           near_mm=1.5, where: bool = False):
    """Radius (mm) of the largest SPHERE inside the lumen region (above
    *thr*) at centre *C*, within the ball of radius *R* round it (3-D: a
    section ⟂ the course cuts the aorta tangentially at the ostium). The
    region is the one at (within *near_mm* of) *C*; none → 0. *where*:
    (radius, the sphere's centre in mm or None)."""
    g = np.arange(-R, R + 1e-6, h)
    A, B, Cz = np.meshgrid(g, g, g, indexing="ij")
    img = V.sample(np.asarray(C, float)
                   + np.stack([A, B, Cz], axis=-1))
    rr = np.sqrt(A * A + B * B + Cz * Cz)
    lab, n = ndimage.label((img > thr) & (rr <= R))
    none = (0.0, None) if where else 0.0
    if n == 0:
        return none
    near = lab[(rr <= near_mm) & (lab > 0)]
    if near.size == 0:
        return none
    comp = lab == int(np.bincount(near).argmax())
    edt = ndimage.distance_transform_edt(
        np.pad(comp, 1))[1:-1, 1:-1, 1:-1] * h
    if not where:
        return float(edt.max())
    k = np.unravel_index(int(np.argmax(edt)), edt.shape)
    ctr = np.asarray(C, float) + np.array([A[k], B[k], Cz[k]], float)
    return float(edt[k]), ctr


def _wide_centre(img, A, B, rr, R, ij, e, lo, cap, hi):
    """Centre of the round bright shape around the inscribed-circle peak
    *ij* (radius *e*) with the wider window *lo* … *hi*: the voxels above
    *lo* connected to the peak, within a circle of e + 1 mm that is moved
    onto the centre found (twice), weighted min(HU − lo, cap − lo)."""
    a0, b0 = float(A[ij[0], ij[1]]), float(B[ij[0], ij[1]])
    m = (img > lo) & (rr <= R)
    if hi is not None:
        # calcium and its blooming rim (~1 mm) are not lumen
        calc = img >= hi
        if calc.any():
            h = float(abs(A[1, 0] - A[0, 0])) or 0.25
            m &= ~ndimage.binary_dilation(
                calc, iterations=max(1, int(round(1.0 / h))))
    lab, _n = ndimage.label(m)
    # the part of the window that fills most of the inscribed circle (the
    # peak itself may sit in a calcium rim that was taken out)
    inn = lab[(np.hypot(A - a0, B - b0) <= e) & (lab > 0)]
    if inn.size == 0:
        return a0, b0
    comp = lab == int(np.bincount(inn).argmax())
    wv = np.clip(img - lo, 0.0, max(1.0, cap - lo))
    ca, cb = a0, b0
    for _ in range(3):
        disc = comp & (np.hypot(A - ca, B - cb) <= e + 1.0)
        w = wv * disc
        s = float(w.sum())
        if s <= 0:
            break
        na, nb = float((w * A).sum() / s), float((w * B).sum() / s)
        # never wander off the vessel: stay within its inscribed circle
        if np.hypot(na - a0, nb - b0) > max(0.5, e):
            break
        ca, cb = na, nb
    return ca, cb


def calc_centre(V, C, d, lumen, bg, prm, r=1.5, h=0.25):
    """The lumen centre next to a calcification (ExtendParams.calc_*), or
    None when the centre *C* is not on / right next to calcium (≤
    calc_near_mm, in the section ⟂ *d*) or there is no round lumen beside
    it. Returns (centre world, info)."""
    C = np.asarray(C, float)
    u, v = _frame(d)
    half = 0.5 * prm.calc_circle_mm
    near_r = float(r) + 1.5
    R = near_r + 2.0 * half
    g = np.arange(-R, R + 1e-6, h)
    A, B = np.meshgrid(g, g, indexing="ij")
    img = V.sample(C + A[..., None] * u + B[..., None] * v)
    rr = np.hypot(A, B)
    thr0 = bg + 0.5 * (float(lumen) - bg)
    near = rr <= near_r
    vals = img[near & (img > thr0)]
    if vals.size < 4:
        return None
    # the lumen HU: the local median, never above the line's reference (a
    # big calcification is no minority of the bright voxels round it)
    lum = min(float(np.median(vals)), float(lumen))
    hi = max(lum + prm.calc_hi_frac * (lum - bg), lum + prm.calc_min_above_hu)
    calc = img >= hi
    if not (calc & near).any():
        return None
    if float(rr[calc].min()) > prm.calc_near_mm:
        return None          # a plaque beside a well-centred lumen: kept
    lab, n = ndimage.label(calc)
    ids = np.unique(lab[calc & near])
    ids = ids[ids > 0]
    best, bd = None, 1e9
    for i in ids:
        m = lab == i
        if float(m.sum()) * h * h < prm.calc_min_area_mm2:
            continue
        dd = float(rr[m].min())
        if dd < bd:
            best, bd = m, dd
    if best is None:
        return None
    ca, cb = float(A[best].mean()), float(B[best].mean())   # calcium centre
    circ = np.hypot(A - ca, B - cb) <= half
    rim = ndimage.binary_dilation(
        calc, iterations=max(1, int(round(prm.calc_rim_mm / h))))
    thr = bg + 0.5 * (lum - bg)
    m = circ & (img >= thr) & ~rim
    lab2, n2 = ndimage.label(m)
    pick, score = None, -1e9
    for i in range(1, n2 + 1):
        comp = lab2 == i
        area = float(comp.sum()) * h * h
        if area < np.pi * 0.4 ** 2:
            continue
        e = float(ndimage.distance_transform_edt(
            np.pad(comp, 1))[1:-1, 1:-1].max()) * h + 0.5 * h
        ratio = area / (np.pi * e * e)              # 1 = a circle
        if ratio > 3.0 or e < 0.4:
            continue                    # a thin ring = blooming, not lumen
        a_, b_ = float(A[comp].mean()), float(B[comp].mean())
        sc = e / max(1.0, ratio / 1.3) - 0.15 * float(np.hypot(a_, b_))
        if sc > score:
            pick, score = (a_, b_, e, ratio, area), sc
    if pick is None:
        return None
    a_, b_, e, ratio, area = pick
    if np.hypot(a_, b_) > half:
        return None
    return (C + a_ * u + b_ * v,
            {"calc": _r3(C + ca * u + cb * v), "hi": round(hi, 1),
             "r": round(e, 2), "round": round(ratio, 2), "lum": round(lum, 1),
             "moved": round(float(np.hypot(a_, b_)), 2)})


def _ring_hu(V, c, d, rad, n=24):
    """Median HU on the circle of radius *rad* round *c* in the section
    ⟂ *d* (what is just outside a lumen of that size)."""
    u, v = _frame(d)
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = (np.asarray(c, float)[None] + rad * (np.cos(a)[:, None] * u
                                              + np.sin(a)[:, None] * v))
    return float(np.median(V.sample(pts)))


def _peak_lumen(V, c0, n, bg, R=3.0, h=0.25, find_mm=1.0, n_rays=16,
                smooth_mm=0.25):
    """The lumen round an HU peak near *c0* in the section ⟂ *n* (PEAK
    rescue): the peak (0.5 mm smoothed) within *find_mm* of *c0*, its
    half-max level (half-way between *bg* and the peak), the radius where
    each of *n_rays* rays drops below it (None = never within *R*: the
    myocardium / a chamber that way), the centre (weighted, above the
    half-max inside the mean radius). None when there is no peak."""
    u, v = _frame(n)
    g = np.arange(-R, R + 1e-6, h)
    A, B = np.meshgrid(g, g, indexing="ij")
    c0 = np.asarray(c0, float)
    img = ndimage.gaussian_filter(
        V.sample(c0 + A[..., None] * u + B[..., None] * v), smooth_mm / h)
    near = np.hypot(A, B) <= find_mm
    k = int(np.argmax(np.where(near, img, -1e9)))
    i0, j0 = np.unravel_index(k, img.shape)
    peak = float(img[i0, j0])
    if peak <= bg:
        return None
    a0, b0 = float(A[i0, j0]), float(B[i0, j0])
    half = bg + 0.5 * (peak - bg)
    ts = np.arange(h, R + 1e-6, h / 2.0)
    radii = []
    for ang in np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False):
        ca, sa = np.cos(ang), np.sin(ang)
        ia = (a0 + ts * ca + R) / h
        jb = (b0 + ts * sa + R) / h
        prof = ndimage.map_coordinates(img, [ia, jb], order=1,
                                       mode="nearest")
        below = np.nonzero(prof < half)[0]
        if len(below) == 0:
            radii.append(None)
            continue
        q = int(below[0])
        if q == 0:
            radii.append(float(ts[0]))
            continue
        p1, p2 = float(prof[q - 1]), float(prof[q])
        f = (p1 - half) / (p1 - p2) if p1 != p2 else 0.0
        radii.append(float(ts[q - 1] + f * (ts[q] - ts[q - 1])))
    closed = [x for x in radii if x is not None]
    frac = len(closed) / float(n_rays)
    if not closed:
        return {"c": c0 + a0 * u + b0 * v, "peak": peak, "r": R,
                "closed": 0.0, "round": 0.0, "prom": 0.0}
    rm = float(np.mean(closed))
    # how far it stands out: the darker quarter of the ring 1 mm outside
    ra = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    ring = ndimage.map_coordinates(
        img, [(a0 + (rm + 1.0) * np.cos(ra) + R) / h,
              (b0 + (rm + 1.0) * np.sin(ra) + R) / h], order=1,
        mode="nearest")
    prom = peak - float(np.percentile(ring, 25))
    cv = float(np.std(closed) / rm) if rm > 1e-6 else 1.0
    # the centre from opposite ray pairs that BOTH close (a side running
    # into the myocardium does not pull it over)
    angs = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    sa_, sb_, m_ = 0.0, 0.0, 0
    for i in range(n_rays // 2):
        r1, r2 = radii[i], radii[i + n_rays // 2]
        if r1 is None or r2 is None:
            continue
        off = 0.5 * (r1 - r2)
        sa_ += off * np.cos(angs[i])
        sb_ += off * np.sin(angs[i])
        m_ += 1
    if m_:
        # each pair moves the centre along its own axis: 2/m for the mean
        ca_ = a0 + 2.0 * sa_ / m_
        cb_ = b0 + 2.0 * sb_ / m_
    else:
        ca_, cb_ = a0, b0
    return {"c": c0 + ca_ * u + cb_ * v, "peak": peak, "r": rm,
            "closed": frac, "round": float(frac * max(0.0, 1.0 - cv)),
            "prom": prom}


def _smooth_min(val, k=3):
    """Weakest value of a 1-D profile after a k-sample running mean (one
    noisy voxel does not break a lumen; a fat gap ≥ 0.75 mm still does)."""
    val = np.asarray(val, float)
    if val.shape[-1] < k:
        return val.min(axis=-1)
    ker = np.ones(k) / k
    if val.ndim == 1:
        return float(np.convolve(val, ker, mode="valid").min())
    return np.array([np.convolve(v, ker, mode="valid").min() for v in val])


def _seg_min(V, P, C, n=None):
    """Weakest (0.75 mm running-mean) HU along the straight segment
    P → C (ends excluded)."""
    L = float(np.linalg.norm(np.asarray(C) - np.asarray(P)))
    n = n or max(6, int(L / 0.25))
    t = np.linspace(0.0, 1.0, n + 2)[1:-1]
    pts = np.asarray(P)[None] + t[:, None] * (np.asarray(C) - np.asarray(P))
    return _smooth_min(V.sample(pts))


class _Tracer:
    def __init__(self, V: _Vol, prm: ExtendParams, lumen, bg, cancel=None,
                 progress=None, log=None, on_step=None):
        self.V = V
        self.p = prm
        self.lumen0 = float(lumen)
        self.bg = float(bg)
        self.done = np.zeros((0, 3))   # dense traced points
        self.total = 0.0
        self.cancel = cancel
        self.progress = progress       # fn(stage, line_mm, total_mm, k, n)
        self.stage = ("trunk", 0, 0)
        self.log = log if log is not None else []
        self.last_rej = []
        self.last_n_regions = 0
        self.fork = []
        self.guided = False            # trunk starts on a user-chosen lumen
        self.ostia = []                # [(group, xyz)] (extend_vessel)
        self.blocks = []
        self.n_blocked = 0             # cands left out at this step
        # fn(line_id, depth, path (N,3), course) after every accepted point;
        # returning False stops here (the trace so far is kept)
        self.on_step = on_step

    # ---- helpers ---------------------------------------------------------
    def add_done(self, pts):
        P = np.asarray(pts, float).reshape(-1, 3)
        if len(P) == 0:
            return
        dense = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            k = max(2, int(np.linalg.norm(b - a) / 0.5) + 1)
            dense.extend(np.linspace(a, b, k)[1:])
        self.done = np.vstack([self.done, np.asarray(dense)])

    def near_done(self, C, tol) -> bool:
        if len(self.done) == 0:
            return False
        return bool((np.linalg.norm(self.done - C, axis=1) < tol).any())

    def _course(self, path):
        """The 3-D vector of the traced line's most distal dir_mm."""
        P = np.asarray(path, float)
        end = P[-1]
        acc = 0.0
        for k in range(len(P) - 2, -1, -1):
            acc += float(np.linalg.norm(P[k + 1] - P[k]))
            if acc >= self.p.dir_mm - 1e-6:
                return _unit(end - P[k])
        return _unit(end - P[0])

    def _cands(self, P, d, s, thr, lumen, r, own):
        """Plausible lumen regions at s mm ahead (see the module doc).
        Returns (cands, chamber, n_traced)."""
        prm = self.p
        Q = P + s * d
        self.last_Q = Q                # the section searched (log / view)
        regs = _regions(self.V, Q, d, thr, prm.search_mm, prm.grid_mm,
                        big_r=prm.chamber_radius_mm,
                        big_area=prm.chamber_area_mm2, **self._cw(lumen))
        out, chamber, n_tr = [], False, 0
        hu_min = self.bg + prm.hu_frac * (lumen - self.bg)
        conn = self._conn(lumen)
        rej = []                       # why each region was not taken (log)
        self.last_rej = rej
        self.last_n_regions = len(regs)
        for g in regs:
            c = g["c"]
            w = _unit(c - P)
            ang = _angle(w, d)
            info = {"c": _r3(c), "r": round(g["r"], 2),
                    "hu": round(g["hu"], 1), "ang": round(ang, 1),
                    "off_mm": round(float(np.linalg.norm(c - Q)), 2)}
            if ang > prm.max_ang_deg:
                rej.append({**info, "why": "angle"})
                continue
            smin = _seg_min(self.V, P, c)
            if smin <= conn:
                rej.append({**info, "why": "not_connected",
                            "seg_min": round(smin, 1), "need": round(conn, 1)})
                continue                         # not connected (fat gap)
            if prm.calc_recentre and self._through_calcium(P, c, lumen):
                rej.append({**info, "why": "through_calcium"})
                continue                         # the far side of a plaque
            if g["big"] or g["r"] >= prm.chamber_radius_mm - 0.25:
                near = bool(np.linalg.norm(c - Q) < max(2.5, 2.0 * r))
                if near:
                    chamber = True
                rej.append({**info, "why": "chamber" if near else "big",
                            "area": round(g["area"], 1)})
                continue
            if self._traced(c, own):
                n_tr += 1
                rej.append({**info, "why": "traced"})
                continue
            if g["hu"] < hu_min:
                rej.append({**info, "why": "low_hu", "need": round(hu_min, 1)})
                continue
            out.append({"c": c, "w": w, "r": g["r"], "hu": g["hu"],
                        "ang": ang, "s": s, "how": "disc"})
        return out, chamber, n_tr

    def _at_aorta(self, P, C, thr):
        """Tracing toward the Ao 基部点 and *C*'s lumen holds a circle of
        radius aorta_radius_mm (the aorta, user 2026-12-02): its radius,
        else None."""
        prm = self.p
        if prm.ao_root is None or C is None:
            return None
        A = np.asarray(prm.ao_root, float).reshape(3)
        C = np.asarray(C, float)
        dC = float(np.linalg.norm(C - A))
        if dC >= np.linalg.norm(np.asarray(P) - A):
            return None                  # not heading for the aorta
        if dC > prm.aorta_near_mm:
            return None                  # far from the aortic root
        rad, ctr = lumen_inscribed_radius(self.V, C, thr,
                                          R=max(prm.aorta_check_mm,
                                                prm.aorta_radius_mm + 2.0),
                                          where=True)
        if rad < prm.aorta_radius_mm:
            return None
        # (user 2026-12-15) the wide lumen must BE the aorta: lumen all the
        # way from its widest spot to the Ao 基部点 — the left atrium / a
        # ventricle beside the LCX / RCA (within aorta_near_mm of the root,
        # touching the vessel) is walled off from it
        if ctr is not None and not self._joined_to_root(ctr, A, thr):
            self.n_not_aorta = getattr(self, "n_not_aorta", 0) + 1
            return None
        return rad

    def _joined_to_root(self, Q, A, thr) -> bool:
        """The straight way *Q* → the Ao 基部点 *A* stays in the lumen
        (≥ aorta_join_frac of its samples above *thr*: a valve leaflet /
        noise may cut it for a moment, a chamber wall does not)."""
        Q = np.asarray(Q, float)
        L = float(np.linalg.norm(A - Q))
        if L < 1e-6:
            return True
        n = max(4, int(L / 0.5))
        t_ = np.linspace(0.0, 1.0, n + 1)
        val = self.V.sample(Q[None] + t_[:, None] * (A - Q)[None])
        return float(np.mean(val > thr)) >= self.p.aorta_join_frac

    def _through_calcium(self, P, c, lumen) -> bool:
        """The straight way P → c crosses a calcification (its blooming
        halo beyond looks like lumen and is "connected" through it)."""
        L = float(np.linalg.norm(np.asarray(c) - np.asarray(P)))
        n = max(6, int(L / 0.25))
        t = np.linspace(0.0, 1.0, n + 2)[1:-1]
        pts = np.asarray(P)[None] + t[:, None] * (np.asarray(c)
                                                  - np.asarray(P))
        val = self.V.sample(pts)
        con = float(lumen) - self.bg
        hi = max(float(lumen) + self.p.calc_hi_frac * con,
                 float(lumen) + self.p.calc_min_above_hu)
        return bool(val.max() >= hi)

    def _unblocked(self, P, cands):
        """*cands* without those whose step P → c passes within block_mm
        of a Graft point (user 2026-12-14: the graft is not entered)."""
        if not self.blocks or not cands:
            return cands
        B = np.asarray(self.blocks, float)
        keep = [c for c in cands
                if _seg_dist(P, c["c"], B) > self.p.block_mm]
        self.n_blocked += len(cands) - len(keep)
        return keep

    def _island_cands(self, P, d, own):
        """Lumens in fat (fat_islands) in the section step_mm ahead,
        ≤ island_max_deg off the course, not on a traced line."""
        prm = self.p
        Q = P + prm.step_mm * d
        out = []
        for c in fat_islands(self.V, Q, d, R=prm.search_mm,
                             lo=prm.island_lo_hu, fat=prm.island_fat_hu,
                             ring=prm.island_ring_mm,
                             r_min=prm.island_min_r_mm,
                             r_max=prm.island_max_r_mm):
            w = _unit(c["c"] - P)
            ang = _angle(w, d)
            if ang > prm.island_max_deg or self._traced(c["c"], own):
                continue
            out.append({**c, "w": w, "ang": ang, "s": 1.0,
                        "how": "island"})
        out.sort(key=lambda c: c["ang"])
        return out

    def _traced(self, c, own) -> bool:
        """*c* lies on an already traced line (not this line's own last
        few mm, which the step starts from)."""
        if len(self.done) == 0:
            return False
        dd = np.linalg.norm(self.done - c, axis=1)
        hit = dd < self.p.traced_mm
        if not hit.any():
            return False
        if own is not None and len(own):
            # points of this line's recent path don't count
            o = np.asarray(own, float)
            near_own = np.linalg.norm(
                self.done[hit][:, None, :] - o[None, :, :], axis=2).min(
                axis=1) < 0.3
            return bool((~near_own).any())
        return True

    def _ray_cands(self, P, d, thr, lumen, lo, hi, own):
        """Lumen leaving sideways: rays (lo..hi° off the course) whose
        weakest sample stays in the lumen for ray_mm, then centred."""
        prm = self.p
        cs = _DIRS @ _unit(d)
        W = _DIRS[(cs <= np.cos(np.radians(lo)))
                  & (cs >= np.cos(np.radians(hi)))]
        if len(W) == 0:
            return []
        ts = np.linspace(0.4, prm.ray_mm, 10)
        val = self.V.sample(P + ts[None, :, None] * W[:, None, :])
        score = _smooth_min(val)
        okm = score > self._conn(lumen)
        if not okm.any():
            return []
        order = np.argsort(-score)
        picked = []
        for i in order:
            if not okm[i]:
                break
            if all(_angle(W[i], W[j]) >= 25.0 for j in picked):
                picked.append(i)
        hu_min = self.bg + prm.hu_frac * (lumen - self.bg)
        out = []
        for i in picked:
            Qr = P + prm.ray_mm * W[i]
            regs = _regions(self.V, Qr, W[i], thr, 2.5, prm.grid_mm,
                            **self._cw(lumen))
            if not regs:
                continue
            g = min(regs, key=lambda x: np.linalg.norm(x["c"] - Qr))
            if np.linalg.norm(g["c"] - Qr) > 1.5 or g["big"]:
                continue
            c = g["c"]
            if _seg_min(self.V, P, c) <= self._conn(lumen) \
                    or self._traced(c, own) \
                    or g["hu"] < hu_min:
                continue
            w = _unit(c - P)
            out.append({"c": c, "w": w, "r": g["r"], "hu": g["hu"],
                        "ang": _angle(w, d), "s": prm.ray_mm, "how": "ray"})
        return out

    def _choose(self, cands):
        """(main, others, ambiguous) per A案."""
        prm = self.p
        if not cands:
            return None, [], False
        if len(cands) == 1:
            return cands[0], [], False
        g = sorted(cands, key=lambda c: -c["r"])
        if g[0]["r"] >= prm.wide_ratio * g[1]["r"]:
            return g[0], g[1:], False
        a = sorted(cands, key=lambda c: c["ang"])
        if (a[0]["ang"] <= prm.straight_max_deg
                and a[1]["ang"] - a[0]["ang"] >= prm.straight_gap_deg):
            return a[0], a[1:], False
        return None, cands, True

    def _round_cands(self, P, d, lumen, r, own):
        """A faint lumen that is clearly ROUND (see ExtendParams.round_*):
        the section step_mm ahead searched from the lower threshold."""
        prm = self.p
        Q = P + prm.step_mm * d
        lo = self.bg + prm.round_frac * (lumen - self.bg)
        regs = _regions(self.V, Q, d, lo, prm.search_mm, prm.grid_mm,
                        big_r=prm.chamber_radius_mm,
                        big_area=prm.chamber_area_mm2)
        loose = self.bg + 0.5 * prm.round_frac * (lumen - self.bg)
        out = []
        for g in sorted(regs, key=lambda x: np.linalg.norm(x["c"] - Q)):
            if g["big"]:
                continue
            c = g["c"]
            w = _unit(c - P)
            ang = _angle(w, d)
            rr = float(g["r"])
            if ang > prm.round_max_ang:
                continue
            if not (prm.min_radius_mm <= rr <= max(1.5 * r, 1.2)):
                continue
            if g["area"] > prm.round_max_ratio * np.pi * rr * rr:
                continue                         # not round (a band, a blob)
            if self._traced(c, own):
                continue
            if g["hu"] - _ring_hu(self.V, c, d, rr + 1.0) \
                    < prm.round_min_local_hu:
                continue                         # not brighter than around
            if _seg_min(self.V, P, c) <= loose:
                continue                         # a fat gap on the way
            out.append({"c": c, "w": w, "r": rr, "hu": g["hu"], "ang": ang,
                        "s": prm.step_mm, "how": "round"})
        return out

    def _peak_cands(self, P, d, lumen, own):
        """PEAK rescue (see ExtendParams.peak_*): [the best candidate] or
        []. Stage 1 = the section step_mm ahead (its disc reaches ~60° off
        the course), stage 2 (nothing there — a hairpin) = the sphere of
        ray_mm round *P* up to hairpin_deg."""
        prm = self.p
        gate = self.bg + prm.peak_min_contrast
        found = []

        def judge(pk, how):
            if pk is None or pk["peak"] < gate                     or pk.get("prom", 0.0) < prm.peak_min_prom:
                return
            c = pk["c"]
            if not (prm.peak_min_radius_mm <= pk["r"]
                    <= prm.peak_max_radius_mm):
                return
            if pk["closed"] < prm.peak_min_closed:
                return                       # a chamber / a band, not round
            w = _unit(c - P)
            ang = _angle(w, d)
            if ang > prm.hairpin_deg:
                return                       # no going back
            if _seg_min(self.V, P, c) <= self.bg + prm.peak_conn_frac * (
                    pk["peak"] - self.bg):
                return                       # not joined to the point
            if self._traced(c, own):
                return                       # an already traced line
            ref = max(lumen - self.bg, prm.peak_min_contrast)
            sc = (prm.peak_w_hu * min(1.2, (pk["peak"] - self.bg) / ref)
                  + prm.peak_w_ang * (1.0 - ang / prm.hairpin_deg)
                  + prm.peak_w_round * pk["round"])
            found.append({"c": c, "w": w, "r": pk["r"], "hu": pk["peak"],
                          "ang": ang, "s": float(np.linalg.norm(c - P)),
                          "how": "peak", "stage": how,
                          "round": round(pk["round"], 2),
                          "score": round(float(sc), 3)})

        # stage 1: the peaks of the section step_mm ahead
        Q = P + prm.step_mm * d
        u, v = _frame(d)
        R, h = prm.search_mm, prm.grid_mm
        g = np.arange(-R, R + 1e-6, h)
        A, B = np.meshgrid(g, g, indexing="ij")
        img = ndimage.gaussian_filter(
            self.V.sample(Q + A[..., None] * u + B[..., None] * v),
            prm.peak_smooth_mm / h)
        k = max(3, int(round(1.0 / h)) * 2 + 1)
        mx = ndimage.maximum_filter(img, size=k)
        pk_ij = np.argwhere((img >= mx - 1e-6) & (img >= gate)
                            & (np.hypot(A, B) <= R))
        pk_ij = sorted(pk_ij.tolist(), key=lambda ij: -img[ij[0], ij[1]])[:8]
        for i, j in pk_ij:
            judge(_peak_lumen(self.V, Q + A[i, j] * u + B[i, j] * v, d,
                              self.bg, find_mm=0.75,
                              smooth_mm=prm.peak_smooth_mm), "section")
        if not found:
            # stage 2 (a hairpin): peaks on the sphere of ray_mm round P
            cs = _DIRS @ _unit(d)
            W = _DIRS[cs >= np.cos(np.radians(prm.hairpin_deg))]
            if len(W):
                off = np.array([[0, 0, 0], [0.4, 0, 0], [-0.4, 0, 0],
                                [0, 0.4, 0], [0, -0.4, 0], [0, 0, 0.4],
                                [0, 0, -0.4]], float)
                X = P[None, None] + prm.ray_mm * W[:, None] + off[None]
                val = self.V.sample(X).mean(axis=1)
                cw = W @ W.T
                nb = cw >= np.cos(np.radians(14.0))
                is_pk = np.array([val[i] >= val[nb[i]].max() - 1e-6
                                  for i in range(len(W))])
                idx = [i for i in np.argsort(-val)
                       if is_pk[i] and val[i] >= gate][:6]
                for i in idx:
                    judge(_peak_lumen(self.V, P + prm.ray_mm * W[i], W[i],
                                      self.bg, find_mm=1.0,
                                      smooth_mm=prm.peak_smooth_mm),
                          "sphere")
        if not found:
            return []
        return [max(found, key=lambda c: c["score"])]

    def _conn(self, lumen) -> float:
        return self.bg + self.p.conn_frac * (lumen - self.bg)

    def _cw(self, lumen) -> dict:
        """The wider centring window for _regions (ExtendParams.center_*)."""
        return _centre_window(self.bg, lumen, self.p)

    def _wide_r(self, P, C, thr) -> float:
        """The lumen radius at *C* in a wider section (wide_search_mm,
        ⟂ P → C): the inscribed circle of the region there nearest C —
        a chamber / the aorta wider than max_radius_mm shows."""
        d = _unit(C - P)
        regs = _regions(self.V, C, d, thr, self.p.wide_search_mm, 0.5,
                        big_r=1e9, big_area=1e9)
        if not regs:
            return 0.0
        g = min(regs, key=lambda x: np.linalg.norm(x["c"] - C))
        if np.linalg.norm(g["c"] - C) > max(1.5, g["r"]):
            return 0.0
        return float(g["r"])

    def _refine(self, P, c, thr, lumen):
        """Re-take the centre in the section ⟂ the corrected course."""
        w = _unit(c - P)
        s = float(np.linalg.norm(c - P))
        regs = _regions(self.V, P + s * w, w, thr, 2.5, self.p.grid_mm,
                        **self._cw(lumen))
        if not regs:
            return None
        g = min(regs, key=lambda x: np.linalg.norm(x["c"] - c))
        if np.linalg.norm(g["c"] - c) > 1.5 or g["big"]:
            return None
        if _seg_min(self.V, P, g["c"]) <= self._conn(lumen):
            return None
        return g

    @staticmethod
    def _seed_known(seeds, P, w, Q=None) -> bool:
        """The same side branch already found (from this or a nearby step):
        a close start in a similar direction, or its point on the first
        3 mm of a known branch."""
        for sd in seeds:
            if np.linalg.norm(sd["P"] - P) < 4.0 and _angle(sd["w"], w) < 35.0:
                return True
            if Q is not None:
                A = np.asarray(sd["P"], float)
                B = np.asarray(sd["Q"], float) + 3.0 * _unit(sd["w"])
                ab = B - A
                t = float(np.clip((Q - A) @ ab / max(ab @ ab, 1e-9), 0, 1))
                if np.linalg.norm(Q - (A + t * ab)) < max(2.0,
                                                          1.5 * sd["r"]):
                    return True
        return False

    def _bridge(self, P, d, thr, lumen, r, own):
        prm = self.p
        far = prm.bridge_steps * prm.step_mm
        Q = P + far * d
        regs = _regions(self.V, Q, d, thr, 2.5, prm.grid_mm,
                        **self._cw(lumen))
        floor = self.bg + prm.bridge_frac * (lumen - self.bg)
        hu_min = self.bg + prm.hu_frac * (lumen - self.bg)
        for g in sorted(regs, key=lambda x: np.linalg.norm(x["c"] - Q)):
            c = g["c"]
            if np.linalg.norm(c - Q) > 1.5 or g["big"]:
                continue
            if not (0.6 * r <= g["r"] <= 1.5 * max(r, 0.8)):
                continue
            if g["hu"] < hu_min or self._traced(c, own):
                continue
            if _seg_min(self.V, P, c) < floor:
                continue                         # fat in between: not ours
            w = _unit(c - P)
            # the in-between points on the straight line, step_mm apart
            via = [P + (k * prm.step_mm) * w
                   for k in range(1, prm.bridge_steps)]
            return {"c": c, "w": w, "r": g["r"], "hu": g["hu"],
                    "ang": _angle(w, d), "s": far, "how": "bridge",
                    "via": via}
        return None

    # ---- one line ----------------------------------------------------------
    def trace(self, P0, d0, r0, depth, line_id, prefix=None):
        """Trace one line from centre *P0* with course *d0*. *prefix* = the
        points before P0 (for the course). Returns (path, stop, seeds)."""
        prm = self.p
        P = np.asarray(P0, float)
        hist = [np.asarray(q, float) for q in (prefix or [])] + [P.copy()]
        d = _unit(d0)
        r = float(r0)
        lumen = self.lumen0
        path = [P.copy()]
        seeds = []
        length = 0.0
        stop = "length"
        step = 0
        prev_how = ""                   # the last step's pick (island?)
        while True:
            step += 1
            if self.progress is not None:
                st, k_, n_ = self.stage
                self.progress(st, length, self.total, k_, n_)
            if self.cancel is not None and self.cancel():
                stop = "cancel"
                break
            if length >= prm.max_len_mm or self.total >= prm.max_total_mm:
                stop = "length"
                break
            if (prm.max_pts > 0 and depth == 0
                    and length >= prm.max_pts * prm.ctrl_mm):
                stop = "points"                  # 点数の上限
                break
            if lumen - self.bg < prm.min_contrast_hu:
                stop = "contrast"
                break
            thr = self.bg + prm.half_frac * (lumen - self.bg)
            own = path[-3:]
            rec = {"line": line_id, "step": step, "P": _r3(P), "d": _r3(d),
                   "r": round(r, 2), "lumen": round(lumen, 1),
                   "thr": round(thr, 1)}
            # a branch start, or the lumen the user just chose: follow it
            # (nearest the course) for the first mm — the other lumen of
            # the fork is right beside and is not a new choice
            starting = (depth > 0 or self.guided) and length < 4.0
            cands, chamber, n_tr = [], False, 0
            # always the section step_mm (3 mm) ahead
            cands, chamber, n_tr = self._cands(P, d, prm.step_mm, thr, lumen,
                                               r, own)
            self.n_blocked = 0
            cands = self._unblocked(P, cands)
            rec["regions"] = self.last_n_regions
            # the section searched: its centre + disc radius (the live view
            # draws it on the short axis, user 2026-11-30)
            rec["Q"] = _r3(self.last_Q)
            rec["R"] = float(prm.search_mm)
            if self.last_rej:
                rec["rejected"] = list(self.last_rej)
            if depth == 0 and length < 1e-6 and not chamber \
                    and not self.guided:
                # the trunk's start: lumen leaving sideways (carina)
                for c in self._unblocked(P, self._ray_cands(
                        P, d, thr, lumen, 0.0, prm.start_ray_deg, own)):
                    if all(_angle(c["w"], o["w"]) >= 25.0 for o in cands):
                        cands.append(c)
            rec["cands"] = [{"c": _r3(c["c"]), "r": round(c["r"], 2),
                             "hu": round(c["hu"], 1),
                             "ang": round(c["ang"], 1), "s": c["s"],
                             "how": c["how"]} for c in cands]
            if chamber and not cands and prm.peak_rescue:
                # merged with the myocardium / a chamber at this threshold:
                # a round HU peak there is still the vessel
                cands = self._unblocked(P, self._peak_cands(P, d, lumen, own))
                if cands:
                    chamber = False
                    rec["event"] = "HU peak (beside a wide region)"
            if chamber and not cands:
                stop = "widening"
                rec["event"] = "chamber ahead"
                ao_r = self._at_aorta(P, self.last_Q, thr)
                if ao_r is not None:
                    stop = "aorta"
                    rec["event"] = "aorta"
                    rec["aorta_r"] = round(ao_r, 1)
                    rec["limit"] = prm.aorta_radius_mm
                self.log.append(rec)
                break
            if not cands and not chamber and prm.peak_rescue:
                # fainter / thinner than the lumen so far, or merged with
                # the myocardium: the best HU peak (HU + course + round) —
                # before the rays, whose "bright all the way" test lets the
                # myocardium pass once the reference has come down; the
                # peak search's sphere stage covers a hairpin too
                cands = self._unblocked(P, self._peak_cands(P, d, lumen, own))
                if cands:
                    rec["event"] = "HU peak"
            if not cands and not chamber:
                # a hairpin: the lumen goes on sideways (connected rays)
                cands = self._unblocked(P, self._ray_cands(
                    P, d, thr, lumen, 0.0, prm.hairpin_deg, own))
                if cands:
                    rec["event"] = "sharp bend (rays)"
                    rec["cands"] = [{"c": _r3(c["c"]), "r": round(c["r"], 2),
                                     "ang": round(c["ang"], 1),
                                     "how": c["how"]} for c in cands]
            if cands and cands[0].get("how") == "peak":
                rec["cands"] = [{"c": _r3(c["c"]), "r": round(c["r"], 2),
                                 "hu": round(c["hu"], 1),
                                 "ang": round(c["ang"], 1), "how": "peak",
                                 "stage": c["stage"], "round": c["round"],
                                 "score": c["score"]} for c in cands]
            if not cands and not chamber and prm.round_rescue:
                # faint but round: still the vessel
                cands = self._unblocked(P, self._round_cands(P, d, lumen, r,
                                                             own))
                if cands:
                    rec["event"] = "faint round lumen"
                    rec["cands"] = [{"c": _r3(c["c"]), "r": round(c["r"], 2),
                                     "hu": round(c["hu"], 1),
                                     "ang": round(c["ang"], 1),
                                     "how": c["how"]} for c in cands]
            if not cands and not chamber and prm.fat_island:
                # a lumen in fat (user 2026-12-14): 50 HU and more, all
                # fat round it from 1 mm on
                cands = self._unblocked(P, self._island_cands(P, d, own))
                if cands:
                    rec["event"] = "lumen in fat"
                    rec["cands"] = [{"c": _r3(c["c"]),
                                     "r": round(c["r"], 2),
                                     "hu": round(c["hu"], 1),
                                     "ang": round(c["ang"], 1),
                                     "how": "island"} for c in cands]
            if not cands:
                br = self._bridge(P, d, thr, lumen, r, own)
                if br is not None and not self._unblocked(P, [br]):
                    br = None
                if br is None and self.n_blocked:
                    # only the graft ahead (user 2026-12-14)
                    stop = "graft"
                    rec["event"] = "graft (blocked)"
                    self.log.append(rec)
                    break
                if br is None:
                    stop = "revisit" if n_tr else "lumen"
                    rec["event"] = "nothing found"
                    # the section ahead in the aorta (its wide region was
                    # left out as "big"): stopped by the aorta
                    ao_r = self._at_aorta(P, self.last_Q, thr)
                    if ao_r is not None:
                        stop = "aorta"
                        rec["event"] = "aorta"
                        rec["aorta_r"] = round(ao_r, 1)
                        rec["limit"] = prm.aorta_radius_mm
                    self.log.append(rec)
                    break
                cands = [br]
                rec["event"] = "bridged a narrowing"
            if starting or rec.get("event") == "sharp bend (rays)" \
                    or cands[0].get("how") in ("peak", "island"):
                # a branch still beside its parent / a hairpin: the region nearest the
                # predicted point, no new branches yet
                main = min(cands, key=lambda c: c["ang"])
                others, amb = [], False
                if starting and prm.seed_while_starting and depth == 0:
                    others = [c for c in cands if c is not main]
            else:
                main, others, amb = self._choose(cands)
                big_enough = [c for c in cands
                              if c["r"] >= prm.branch_min_radius_mm]
                if prm.fork_follow_straight and (amb or len(big_enough)
                                                 >= 2):
                    g_ = sorted(cands, key=lambda c: c["ang"])
                    main, others, amb = g_[0], g_[1:], False
                    rec["event"] = "fork: followed the straightest"
                elif (depth == 0 and prm.ask_at_fork
                        and len(big_enough) >= 2):
                    # a fork: stop here, the user chooses the lumen to follow
                    self.fork = [{"c": _r3(c["c"]), "r": round(c["r"], 2),
                                  "ang": round(c["ang"], 1),
                                  "hu": round(c["hu"], 1)}
                                 for c in sorted(big_enough,
                                                 key=lambda c: c["ang"])]
                    stop = "fork"
                    rec["event"] = "fork: user chooses"
                    self.log.append(rec)
                    break
            if amb and prm.fork_take_wider:
                g_ = sorted(cands, key=lambda c: -c["r"])
                main, others, amb = g_[0], g_[1:], False
                rec["event"] = "fork: took the wider"
            if amb:
                for c in others:
                    if c["r"] >= prm.branch_min_radius_mm:
                        seeds.append({"P": P.copy(), "w": c["w"],
                                      "r": c["r"], "Q": c["c"]})
                stop = "bifurcation"
                rec["event"] = "fork: no clear trunk"
                self.log.append(rec)
                break
            for c in others:
                if c["r"] >= prm.branch_min_radius_mm \
                        and not self._seed_known(seeds, P, c["w"], c["c"]):
                    seeds.append({"P": P.copy(), "w": c["w"], "r": c["r"],
                                  "Q": c["c"]})
            g = (self._refine(P, main["c"], thr, lumen)
                 if main["how"] not in ("bridge", "peak", "island")
                 else None)
            C = g["c"] if g is not None else main["c"]
            rn = g["r"] if g is not None else main["r"]
            hu = g["hu"] if g is not None else main["hu"]
            if prm.calc_recentre and main["how"] != "island":
                cc = calc_centre(self.V, C, _unit(C - P), lumen, self.bg,
                                 prm, r=max(r, rn))
                if cc is not None and cc[1]["moved"] > 0.25:
                    C = cc[0]
                    hu = min(hu, cc[1]["lum"])   # the reference: no calcium
                    rec["calcium"] = cc[1]
            rec["pick"] = {"c": _r3(C), "r": round(rn, 2), "hu": round(hu, 1),
                           "how": main["how"]}
            if not self.V.inside(C):
                stop = "edge"
                rec["event"] = "volume edge"
                self.log.append(rec)
                break
            if self.ostia:
                # an ostium reached (user 2026-12-14): the line ends ON it
                dO = [_seg_dist(P, C, O[None]) for _g, O in self.ostia]
                k_ = int(np.argmin(dO))
                if dO[k_] <= prm.ostium_mm:
                    g_, O = self.ostia[k_]
                    O = np.asarray(O, float)
                    stop = "ostium"
                    rec["event"] = "ostium"
                    rec["ostium"] = [g_] + [float(x) for x in O]
                    self.log.append(rec)
                    from multi_dicomviewer.core.coronary_landmark_files \
                        import ostium_owned
                    if prm.group and not ostium_owned(g_, prm.group):
                        break                    # another's: before it
                    seg = float(np.linalg.norm(O - P))
                    length += seg
                    self.total += seg
                    P = O
                    path.append(P.copy())
                    break
            ao_r = self._at_aorta(P, C, thr)
            if ao_r is not None:
                # the aorta reached (a 20 mm lumen round the centre): stop
                # before it, the line ends at the ostium side
                stop = "aorta"
                rec["event"] = "aorta"
                rec["aorta_r"] = round(ao_r, 1)
                rec["limit"] = prm.aorta_radius_mm
                self.log.append(rec)
                break
            # (out of a lumen in fat — its faint patch is thin — into the
            # bright vessel: no radius-jump stop for that step)
            rw = self._wide_r(P, C, thr)
            if max(rn, rw) > prm.max_radius_mm:
                stop = "widening"
                rec["event"] = "widens"
                rec["rn"] = round(float(max(rn, rw)), 2)
                rec["why"] = "max radius"
                rec["limit"] = prm.max_radius_mm
                self.log.append(rec)
                break
            if rn < (prm.peak_min_radius_mm if main["how"] == "peak"
                     else prm.island_min_r_mm
                     if main["how"] == "island"
                     else prm.min_radius_mm):
                stop = "thin"
                rec["event"] = "too thin"
                rec["rn"] = round(float(rn), 2)
                rec["limit"] = prm.min_radius_mm
                self.log.append(rec)
                break
            dn = _unit(C - P)
            lim = (prm.start_ray_deg if (depth == 0 and length < 1e-6
                                         and not self.guided)
                   else prm.hairpin_deg + 5.0
                   if main["how"] in ("ray", "peak", "island")
                   else prm.uturn_deg)
            if _angle(dn, d) > lim:
                stop = "turn"
                rec["event"] = "U-turn"
                self.log.append(rec)
                break
            # side branches leaving sideways at this step
            if not starting or (prm.seed_while_starting and depth == 0):
                for c in self._unblocked(P, self._ray_cands(
                        P, d, thr, lumen, prm.side_ray_min_deg,
                        prm.side_ray_max_deg, own)):
                    if (c["r"] >= prm.branch_min_radius_mm
                            and _angle(c["w"], dn) >= 35.0
                            and not self._seed_known(seeds, P, c["w"],
                                                     c["c"])):
                        seeds.append({"P": P.copy(), "w": c["w"],
                                      "r": c["r"], "Q": c["c"]})
                        rec.setdefault("side", []).append(_r3(c["c"]))
            self.log.append(rec)
            for Vp in main.get("via") or []:
                Vp = np.asarray(Vp, float)
                seg = float(np.linalg.norm(Vp - P))
                length += seg
                self.total += seg
                P = Vp
                path.append(P.copy())
                hist.append(P.copy())
            seg = float(np.linalg.norm(C - P))
            length += seg
            self.total += seg
            P = C
            path.append(P.copy())
            hist.append(P.copy())
            d = self._course(hist)
            r = (rn if prev_how == "island" and main["how"] != "island"
                 else 0.7 * r + 0.3 * rn)
            prev_how = main["how"]
            # a PEAK pick leaves the reference as it is: brought down to the
            # faint peak, the threshold would reach the myocardium beside it
            # (merged regions → drifting centres / false forks); the peak
            # search simply runs again at the next step
            if main["how"] not in ("peak", "island"):
                lumen = 0.85 * lumen + 0.15 * max(hu, thr)
            if self.on_step is not None and self.on_step(
                    line_id, depth, np.asarray(path), d) is False:
                stop = "cancel"
                break
        self.add_done(path)
        return np.asarray(path), stop, seeds


def _thin(path, step):
    """Edit points ≈ *step* mm apart along *path* (ends kept)."""
    P = np.asarray(path, float)
    if len(P) < 2:
        return P
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = float(s[-1])
    if L <= step:
        return P[[0, -1]]
    n = max(2, int(round(L / step)) + 1)
    t = np.linspace(0.0, L, n)
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1]),
                 np.interp(t, s, P[:, 2])]


def _duplicate(path, others, tol=1.5, frac=0.6) -> bool:
    """Most of *path* (past its first 3 mm) runs within *tol* mm of one of
    *others* → a duplicate trace of that vessel."""
    P = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s_ = np.r_[0.0, np.cumsum(seg)]
    P = P[s_ >= 3.0]
    if len(P) < 2:
        return False
    for O in others:
        O = np.asarray(O, float)
        if len(O) < 2:
            continue
        # densify the other line so its 3 mm gaps don't hide an overlap
        dense = [O[0]]
        for a, b in zip(O[:-1], O[1:]):
            k = max(2, int(np.linalg.norm(b - a) / 0.5) + 1)
            dense.extend(np.linspace(a, b, k)[1:])
        Dn = np.asarray(dense)
        d = np.linalg.norm(P[:, None, :] - Dn[None, :, :], axis=2).min(axis=1)
        if float((d < tol).mean()) >= frac:
            return True
    return False


def _centre_window(bg, lumen, prm) -> dict:
    c = float(lumen) - float(bg)
    if c <= 0:
        return {}
    return {"lo": float(bg) + prm.center_frac * c, "cap": float(lumen),
            "hi": float(lumen) + prm.center_hi_frac * c, "bg": float(bg),
            "centre": getattr(prm, "centre_method", "wide")}


def _arc_point(C, back_mm):
    """The point *back_mm* before the end along polyline *C*."""
    C = np.asarray(C, float)
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = max(0.0, float(s[-1]) - back_mm)
    return np.array([np.interp(t, s, C[:, i]) for i in range(3)])


def _lumen_stats(V, C, dir_mm=3.0, bg_hu=50.0):
    """Reference lumen HU, background HU, radius and course from the given
    line's distal part (its own vessel, so the tracker starts calibrated)."""
    seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = float(s[-1])
    ts = np.linspace(max(0.0, L - 6.0), L, 8)
    pts = np.c_[np.interp(ts, s, C[:, 0]), np.interp(ts, s, C[:, 1]),
                np.interp(ts, s, C[:, 2])]
    d = _unit(C[-1] - _arc_point(C, dir_mm))
    if np.linalg.norm(d) < 0.5:
        d = _unit(C[-1] - C[-2])
    u, v = _frame(d)
    # the brightest sample within ~1 mm of each line point (a straight
    # hand-drawn segment on a curved / thin vessel leaves the lumen)
    offs = [np.zeros(3)]
    for rad in (0.5, 1.0):
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            offs.append(rad * (np.cos(a) * u + np.sin(a) * v))
    offs = np.asarray(offs)
    near = V.sample((pts[:, None, :] + offs[None, :, :]).reshape(-1, 3))
    lumen = float(np.median(near.reshape(len(pts), len(offs)).max(axis=1)))
    # background = a FIXED tissue value (user 2026-11-18: ≤ 50 HU is
    # background; no measured / variable background — a measured one took
    # lung on its ring, -758 HU → threshold -198 HU → fat counted as lumen)
    bg = float(bg_hu)
    thr = bg + 0.5 * (lumen - bg)
    rs = []
    for P in pts[-4:]:
        regs = _regions(V, P, d, thr, 6.0, 0.25, big_r=5.0)
        if regs:
            g = min(regs, key=lambda x: np.linalg.norm(x["c"] - P))
            if np.linalg.norm(g["c"] - P) < 1.5 and not g["big"]:
                rs.append(g["r"])
    r = float(np.median(rs)) if rs else 1.2
    return lumen, bg, r, d, thr


def extend_vessel(vol, dims, ctrl, prm: ExtendParams | None = None,
                  cancel=None, progress=None, on_step=None,
                  guided: bool = False, log=None,
                  known=None) -> ExtendResult:
    """Trace on from the LAST point of *ctrl* (world mm, ≥ 2 points,
    proximal → distal). The trunk's continuation (A案) and every branch met
    on the way (each its own unbranched Segment). *known* = other lines
    (world mm polylines) that count as traced (nothing runs into them)."""
    prm = prm or ExtendParams()
    V = _Vol(vol, dims)
    C = np.asarray(ctrl, float).reshape(-1, 3)
    log = log if log is not None else []        # (the caller may watch it)
    if len(C) < 2:
        return ExtendResult(None, [], "short", log)
    lumen, bg, r, d, thr = _lumen_stats(V, C, prm.dir_mm, prm.bg_hu)
    log.append({"start": _r3(C[-1]), "course": _r3(d), "lumen": round(lumen, 1),
                "bg": round(bg, 1), "r0": round(r, 2),
                "params": asdict(prm)})
    if lumen - bg < prm.min_contrast_hu and prm.fat_island \
            and island_at(V, C[-1], d, prm) is not None:
        # a lumen in fat (user 2026-12-14): traced as a 150 HU one —
        # its next steps are found as lumens in fat again
        lumen = bg + prm.min_contrast_hu
        log[-1]["in_fat"] = True
    if lumen - bg < prm.min_contrast_hu:
        return ExtendResult(None, [], "contrast", log)
    T = _Tracer(V, prm, lumen, bg, cancel, progress, log, on_step)
    ost, blk = landmarks_for(vol)
    # an ostium BEHIND the start (≤ ostium_skip_mm, against the course:
    # a line going on from it) is not a stop; one ahead always is
    T.ostia = [(g, O) for g, O in ost.items()
               if float(np.linalg.norm(O - C[-1])) > prm.ostium_skip_mm
               or float(np.dot(O - C[-1], d)) > 0.0]
    T.blocks = blk
    if ost or blk:
        log[-1]["landmarks"] = {"ostia": {g: _r3(O)
                                          for g, O in ost.items()},
                                "blocks": [_r3(B) for B in blk]}
    # guided = the last point was just set by the user (a fork choice /
    # 「Auto-Track 開始」): its first mm follow that lumen only
    T.guided = bool(guided)
    # the given line counts as traced (nothing runs back into it), except
    # its last 3 mm the trace starts from
    keep = C[np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0),
                                                 axis=1))]
             <= max(0.0, float(np.linalg.norm(np.diff(C, axis=0),
                                              axis=1).sum()) - 3.0)]
    if len(keep):
        T.add_done(np.vstack([keep, _arc_point(C, 3.0)[None]]))
    for K in known or []:
        K = np.asarray(K, float).reshape(-1, 3)
        if len(K):
            T.add_done(K)
    # start from the lumen centre near the last point (a click slightly
    # off-centre would break the "connected" test of the first step)
    P0 = C[-1].copy()
    regs = _regions(V, P0, d, thr, 2.5, prm.grid_mm,
                    **_centre_window(bg, lumen, prm))
    if regs:
        g = min(regs, key=lambda x: np.linalg.norm(x["c"] - P0))
        if np.linalg.norm(g["c"] - P0) < 1.5 and not g["big"]:
            P0 = g["c"]
    if prm.calc_recentre:
        cc = calc_centre(V, P0, d, lumen, bg, prm, r=r)
        if cc is not None and cc[1]["moved"] > 0.25:
            P0 = cc[0]
            log.append({"start_calcium": cc[1]})
    path, stop, seeds = T.trace(P0, d, r, 0, 0, prefix=[_arc_point(C, 3.0)])
    path = np.vstack([C[-1][None], path[1:]]) if len(path) > 1 else path
    trunk = None
    if len(path) >= 2 and np.linalg.norm(path[-1] - path[0]) >= 1.5:
        trunk = Segment(path, _thin(path, prm.ctrl_mm), -1, 0, stop)
    branches = []
    queue = [] if prm.trunk_only else [(s, -1, 1) for s in seeds]
    done_n = 0
    while queue:
        sd, parent, depth = queue.pop(0)
        done_n += 1
        T.stage = ("branch", done_n, done_n + len(queue))
        if progress is not None:
            progress("branch", 0.0, T.total, done_n, done_n + len(queue))
        if depth > prm.max_depth or T.total >= prm.max_total_mm:
            continue
        if (cancel is not None and cancel()) or stop == "cancel":
            break
        Q = np.asarray(sd["Q"], float)
        Pf = np.asarray(sd["P"], float)
        if not V.inside(Q):
            continue
        log.append({"branch": done_n, "fork": _r3(Pf), "start": _r3(Q)})
        bp, bstop, bseeds = T.trace(Q, _unit(Q - Pf),
                                    max(sd["r"], prm.branch_min_radius_mm),
                                    depth, done_n, prefix=[Pf])
        bp = np.vstack([Pf[None], bp])
        L = float(np.linalg.norm(np.diff(bp, axis=0), axis=1).sum())
        if L < prm.min_branch_mm:
            log.append({"branch": done_n, "dropped": "short",
                        "mm": round(L, 1)})
            continue
        if _duplicate(bp, [b_.path for b_ in branches]
                      + ([trunk.path] if trunk is not None else [])):
            log.append({"branch": done_n, "dropped": "duplicate"})
            continue
        branches.append(Segment(bp, _thin(bp, prm.ctrl_mm), parent, depth,
                                bstop))
        me = len(branches) - 1
        queue.extend((s, me, depth + 1) for s in bseeds)
    log.append({"result": {"trunk_mm": round(float(np.linalg.norm(
        np.diff(path, axis=0), axis=1).sum()) if trunk is not None else 0.0,
        1), "stop": stop, "branches": len(branches)}})
    return ExtendResult(trunk, branches, stop, log, list(T.fork),
                        [dict(s_) for s_ in seeds])


class LineStops:
    """Existing CPR lines a single-line Auto-Track stops at (user
    2026-11-26): when the lumen centre found 3 mm ahead comes within
    *reach_mm* of one, the trace ends there and its end point is put ON
    that line (so the tree connects it, ≤ 5 mm). *lines*: (points (N,3),
    ignore_start, ignore_end) — the zone within *end_mm* of an ignored end
    (a branch's origin sitting on the vessel being traced) does not stop
    it. A line *base* itself lies on (its own saved copy) is left out."""

    def __init__(self, lines, base=None, reach_mm: float = 3.0,
                 end_mm: float = 5.0, own_tol: float = 1.0):
        self.reach = float(reach_mm)
        B = (np.asarray(base, float).reshape(-1, 3)
             if base is not None and len(base) else np.zeros((0, 3)))
        keep = []
        for P, ign0, ign1 in lines or []:
            P = np.asarray(P, float).reshape(-1, 3)
            if len(P) < 2:
                continue
            if len(B):
                dB = np.array([float(np.linalg.norm(P - q, axis=1).min())
                               for q in B])
                if dB[-1] <= own_tol and (dB <= own_tol).mean() >= 0.5:
                    continue                     # the traced line's own copy
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0),
                                                    axis=1))]
            k = np.ones(len(P), bool)
            if ign0:
                k &= s >= end_mm
            if ign1:
                k &= s <= s[-1] - end_mm
            if k.any():
                keep.append(P[k])
        self.P = np.vstack(keep) if keep else np.zeros((0, 3))

    def __bool__(self) -> bool:
        return len(self.P) > 0

    def hit(self, p):
        """(distance, nearest point) when *p* is within reach, else None."""
        if not len(self.P):
            return None
        d = np.linalg.norm(self.P - np.asarray(p, float), axis=1)
        k = int(np.argmin(d))
        return (float(d[k]), self.P[k].copy()) if d[k] <= self.reach else None


def end_on_line(ctrl, Q, near_mm: float = 1.0):
    """*ctrl* (the added edit points) ending ON the existing line at *Q*:
    trailing points within *near_mm* of it are dropped, then *Q* is the
    last point."""
    C = [np.asarray(c, float) for c in (ctrl if ctrl is not None else [])]
    Q = np.asarray(Q, float)
    while C and float(np.linalg.norm(C[-1] - Q)) < near_mm:
        C.pop()
    return np.asarray(C + [Q], float)


@dataclass
class ToTreeResult:
    ctrl: np.ndarray                 # the whole line, proximal → distal
    added_mm: float                  # how much was traced on
    reached: bool                    # got to another line (a junction)
    target: int                      # index into *targets* (-1: none)
    junction: int                    # nearest sample on that target
    dist_mm: float                   # final end → that target
    stop: str
    log: list = field(default_factory=list)


def _proximal_first(seed, stack):
    """*seed* with its end nearer *stack* (the tree) first."""
    S = np.asarray(seed, float).reshape(-1, 3)
    if len(stack) == 0 or len(S) < 2:
        return S
    d0 = float(np.linalg.norm(stack - S[0], axis=1).min())
    d1 = float(np.linalg.norm(stack - S[-1], axis=1).min())
    return S if d0 <= d1 else S[::-1].copy()


def trace_to_tree(vol, dims, seed, targets, prm: ExtendParams | None = None,
                  cancel=None, progress=None, reach_mm: float = 3.0,
                  near_mm: float = 4.5,
                  inside_mm: float = 1.6, orient=None,
                  log=None, from_end: bool = False) -> ToTreeResult:
    """側枝抽出 (user 2026-11-25): a short line set at a branch's distal
    end (*seed*, 2–3 points, either order) is traced PROXIMALLY until it
    meets one of *targets* (the other lines of the tree, (N,3) each) — it
    stops when its centre comes within *reach_mm* of one (a branch point,
    ~1–2 mm short of it). The end of *seed* nearer the tree (*orient*,
    default *targets*) is its proximal end. Going proximally the vessel gets wider and brighter, and
    at a confluence the wider lumen (the parent) is followed. A stop for
    another reason still counts as reached when the end is within
    *near_mm* (the last step met the parent's wide lumen)."""
    base = prm or ExtendParams()
    prm = ExtendParams(**{**asdict(base), "ask_at_fork": False,
                          "trunk_only": True, "fork_take_wider": True})
    tg = [np.asarray(x, float).reshape(-1, 3) for x in targets]
    owner = (np.concatenate([np.full(len(x), i) for i, x in enumerate(tg)])
             if tg else np.zeros(0, int))
    stack = np.vstack(tg) if tg else np.zeros((0, 3))
    # which end is proximal: the one nearer the tree proper (*orient*: the
    # connected lines; other loose distal lines would mislead)
    ori = ([np.asarray(x, float).reshape(-1, 3) for x in orient]
           if orient is not None else tg)
    S = _proximal_first(seed, np.vstack(ori) if ori else stack)
    if from_end:
        # Draw(延長) (user 2026-11-29): always from the line's END (its last
        # point), whichever way it was drawn; the result runs from the
        # extension's tip back to the start
        S = np.asarray(seed, float).reshape(-1, 3)[::-1]

    def nearest(p):
        if len(stack) == 0:
            return np.inf, -1, -1
        dd = np.linalg.norm(stack - p, axis=1)
        k = int(np.argmin(dd))
        i = int(owner[k])
        j = int(np.argmin(np.linalg.norm(tg[i] - stack[k], axis=1)))
        return float(dd[k]), i, j

    hit = {}

    def on_step(_line, depth, path, _d):
        if depth != 0:
            return True
        dist, i, j = nearest(path[-1])
        if dist <= reach_mm:
            hit.update(dist=dist, i=i, j=j)
            return False
        return True

    dist0, i0, j0 = nearest(S[0])
    if dist0 <= reach_mm or len(S) < 2:          # already at the tree
        return ToTreeResult(S, 0.0, dist0 <= reach_mm, i0, j0, dist0,
                            "reached" if dist0 <= reach_mm else "short", [])
    res = extend_vessel(vol, dims, S[::-1], prm, cancel=cancel,
                        progress=progress, on_step=on_step, log=log)
    ctrl = S
    added = 0.0
    if res.trunk is not None:
        tc = np.asarray(res.trunk.ctrl, float)
        ctrl = np.vstack([tc[::-1][:-1], S])
        added = float(np.linalg.norm(np.diff(res.trunk.path, axis=0),
                                     axis=1).sum())
    # the last step may land IN the parent (its centre): the line ends at
    # the branch, not inside the other vessel
    while len(ctrl) > len(S) and nearest(ctrl[0])[0] < inside_mm:
        ctrl = ctrl[1:]
    if hit:
        stop = "reached"
        dist, i, j = nearest(ctrl[0])
        reached = True
    else:
        stop = res.stop
        dist, i, j = nearest(ctrl[0])
        reached = stop != "cancel" and dist <= near_mm
        if reached:
            stop = "reached"
    res.log.append({"to_tree": {"reached": reached, "dist": round(dist, 2),
                                "added_mm": round(added, 1), "stop": stop}})
    return ToTreeResult(ctrl, added, reached, i if reached else -1,
                        j if reached else -1, dist, stop, res.log)


def save_log(log, folder=None, keep: int = 30) -> str:
    """Write an Auto-Track diagnostic log (positions mm / radius / HU /
    candidates / events — no patient data) as JSON under
    ~/.multi-dicomviewer/autotrack_logs (the newest *keep* are kept).
    Returns the path, or "" when it could not be written."""
    import datetime
    import json
    import os
    try:
        if folder is None:
            from multi_dicomviewer.core.settings import SETTINGS_DIR
            folder = os.path.join(str(SETTINGS_DIR), "autotrack_logs")
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = os.path.join(folder, f"autotrack_{stamp}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": "MDV-AutoTrackLog", "version": 1,
                       "log": log}, f, ensure_ascii=False, indent=1,
                      default=float)
        old = sorted(n for n in os.listdir(folder)
                     if n.startswith("autotrack_") and n.endswith(".json"))
        for n in old[:-keep]:
            try:
                os.remove(os.path.join(folder, n))
            except OSError:
                pass
        return path
    except Exception:                                    # noqa: BLE001
        return ""


def stop_detail(log) -> dict:
    """What the trunk's LAST step saw (for the result dialog): the step
    number, mm traced, how many lumen regions the 3 mm section had and why
    each was not taken (with the values), and the event."""
    steps = [e for e in log if e.get("line") == 0 and "step" in e]
    head = next((e for e in log if "lumen" in e and "bg" in e
                 and "start" in e), {})
    if not steps:
        return {}
    e = steps[-1]
    why = {}
    for r_ in e.get("rejected", []):
        why.setdefault(r_["why"], []).append(r_)
    mm = 0.0
    pts = [np.asarray(x["P"], float) for x in steps]
    if len(pts) > 1:
        mm = float(np.linalg.norm(np.diff(np.asarray(pts), axis=0),
                                  axis=1).sum())
    # the section the last step looked at (step_mm ahead of its point)
    step_mm = float((head.get("params") or {}).get("step_mm", 3.0))
    q = None
    if e.get("P") is not None and e.get("d") is not None:
        q = [round(float(a + step_mm * b), 3)
             for a, b in zip(e["P"], e["d"])]
    return {"step": int(e["step"]), "mm": round(mm, 1), "q": q,
            "regions": int(e.get("regions", 0)), "event": e.get("event", ""),
            "why": why, "lumen0": head.get("lumen"), "bg": head.get("bg"),
            "lumen": e.get("lumen"), "thr": e.get("thr"), "r": e.get("r"),
            "pick": e.get("pick"), "limit": e.get("limit")}
