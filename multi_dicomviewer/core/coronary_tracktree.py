"""全自動抽出 v3 — the whole coronary tree by the CPR Auto-Track itself
(user 2026-11-29).

v2 (core.coronary_autotree) made centrelines of a thresholded lumen mask in
one go (a shortest-path skeleton): fast, but on the first real cases it took
far too little (LAD / LCX missed, the RCA cut short) — while the Auto-Track
on its own followed the same vessels well, with a few restarts and one
fork choice by the user. v3 does exactly what the user did, automatically:

1. From each hand-set ostium (LM, or LAD + LCX, and RCA) the direction into
   the vessel is found (away from the aorta, along the lumen that stays
   connected and tube-sized), and the Auto-Track (core.cpr_autoextend,
   ask_at_fork) follows the line.
2. Where it stops:
   - at a FORK: the lumen most along the course (the user's choice 「1」)
     is followed on, the other lumens become branches (queued);
   - on the LM, the first fork (≤ lm_max_mm) ends the LM; its lumens are
     the LCA trunks — the one ending nearer the apex is the LAD, the
     longest other one the LCX (a third = a branch, e.g. a ramus);
   - elsewhere (a faint / thin / narrowed stretch): the Auto-Track is
     simply started again from the end (it re-measures the lumen from the
     line's last mm — what 「中心点変更せず AutoTrack 継続」 did), then the
     end is re-centred (calcium-aware, see cpr_autoextend.calc_centre — the
     user's 「中心点取り直し」), then a lumen of the same size on the
     course 4.5–12 mm ahead is looked for across a narrowing whose gap is
     not fat (a stenosis / an occlusion stretch). Nothing → the line ends.
   - a chamber / the aorta ahead, the volume edge, a traced line: the end.
3. Side branches the Auto-Track sees along the way (rays at 55–120°) and
   the other lumens of each fork are traced the same way, trunks first,
   then their branches (depth ≤ max_depth), each hung on its parent.
4. Search space (with the LV Epi). LCA: a point deeper than inside_mm
   inside the Epi (myocardium / the cavity), more than lca_out_mm outside
   it, on the base cap (LA floor / annulus) or more than below_apex_mm
   below the apex ends the line there. RCA: the LV Epi says nothing about
   RCA #1-3 (the right AV groove) — the RCA has its OWN space instead
   (core.rca_space: the corridor round the right + the LV Epi shell + the
   ostium ball; user 2026-11-29); leaving it (or going below the apex) ends
   the line. No lines below the diaphragm / in the chest wall.
5. Budget: max_seconds, max_lines, max_total_mm.

No patient data in the log (saved as autotree_log.json by the viewer).
Volumes are ``vol[z, y, x]``, ``dims = (sx, sy, sz)`` mm, world = voxel ·
spacing (origin 0) — the convention of ``viewers/cpr_mixin.py``.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from multi_dicomviewer.core import cpr_autoextend as ax
from multi_dicomviewer.core.coronary_autotree import (OSTIUM_ROLES,
                                                      AutoTreeResult,
                                                      AutoVessel)


@dataclass
class TrackTreeParams:
    lm_max_mm: float = 25.0         # the LM ends at its first fork within this
    trunk_min_mm: float = 25.0      # an LCA trunk is at least this long
    max_lines: int = 60
    max_total_mm: float = 3000.0
    max_seconds: float = 240.0
    max_depth: int = 4              # LM 0 → trunks 1 → branches 2 → 3 → 4
    max_line_mm: float = 260.0
    min_branch_mm: float = 10.0
    retries: int = 2                # restarts in a row that add nothing
    max_jumps: int = 4              # narrowings bridged per line
    jump_mm: tuple = (4.5, 6.0, 7.5, 9.0, 10.5, 12.0)
    jump_floor_frac: float = 0.05   # the gap's weakest ≥ bg + f · contrast
    ctrl_step_mm: float = 3.0
    # search space (LV Epi; None → only the apex rule, if known)
    inside_mm: float = 5.0
    lca_out_mm: float = 20.0
    rca_out_mm: float = 45.0        # (only without an RCA space)
    ostium_free_mm: float = 45.0    # no Epi-distance rule this near the ostium
    below_apex_mm: float = 15.0
    sd_step_mm: float = 1.0         # the Epi distance map's grid
    branch_free_mm: float = 5.0     # a branch may leave its parent here
    # above the base plane (the MV cap the Epi is cut at) only the AV-groove
    # ring: a point > cap_tol_mm above it and > ring_in_mm inside the ring
    # radius is on the LA floor / the annulus
    cap_tol_mm: float = 1.0
    ring_in_mm: float = 6.0
    # a vein met at a contact: the line's lumen (peak HU) stays below
    # bg + dark_frac · (its reference − bg) for dark_steps points → it ends
    # before them; a branch whose first 10 mm are darker than its parent by
    # branch_dark_frac · contrast is dropped (a vein)
    dark_frac: float = 0.45
    dark_steps: int = 3
    # … or below the line's own recent lumen (median of its last 10 points)
    # by dark_rel_frac · contrast (a vein a little darker, crossing over)
    dark_rel_frac: float = 0.18
    # a branch darker than its parent by more than branch_dark_frac x the
    # contrast is a vein; a THIN branch (radius < thin_branch_r_mm) reads
    # darker by partial volume, so it may be darker by up to
    # thin_dark_frac (user 2026-11-29: small LCX branches were dropped)
    branch_dark_frac: float = 0.25
    thin_dark_frac: float = 0.4
    thin_branch_r_mm: float = 1.0
    seed_min_r_mm: float = 0.6      # side branches this thin are traced too
    # one line per vessel (user 2026-11-29: short lines tangled in one
    # lumen): a line coming this near another line (outside the zone of its
    # own start) ends ON it — as the single Auto-Track stops at an
    # existing CPR line
    # (a wide lumen: a parallel line 2 mm off the centre is still inside;
    # a branch is 4 mm off its parent 8 mm out even at 30 deg)
    meet_mm: float = 2.5
    meet_free_mm: float = 8.0       # round the line's own start: no meeting
    dark_own_steps: int = 4         # a branch's own steps before 'darker'
    fold_chord_frac: float = 0.3    # end-to-start chord / length below → drop
    # a plate (an atrial wall rim / trabeculae, Hessian at 1 mm: one strong
    # negative eigenvalue, |l2| < plate_ratio · |l3|) on more than
    # plate_frac of a branch (sampled every 2 mm) → dropped
    plate_sigma_mm: float = 1.0
    plate_ratio: float = 0.25
    plate_frac: float = 0.4


class _Cancelled(Exception):
    pass


def _arc(P):
    P = np.asarray(P, float)
    if len(P) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def _thin(P, step):
    P = np.asarray(P, float)
    if len(P) < 3:
        return P.copy()
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    marks = np.arange(0.0, d[-1], step)
    keep = sorted(set(int(np.argmin(np.abs(d - m))) for m in marks)
                  | {len(P) - 1})
    return P[keep].copy()


class _EpiMap:
    """Signed distance to the LV Epi (mm, + outside) on a coarse grid."""

    def __init__(self, epi, origin, dims, step=1.0, pad_mm=60.0, apex=None,
                 axis=None):
        epi = np.asarray(epi, bool)
        sx, sy, sz = (float(d) for d in dims)
        f = [max(1, int(round(step / s))) for s in (sz, sy, sx)]
        m = epi[::f[0], ::f[1], ::f[2]]
        self.sp = np.array([sz * f[0], sy * f[1], sx * f[2]])      # zyx
        o0 = np.asarray(origin, float)
        # the base plane height and the AV-ring radius (along the LV axis)
        self.hb = self.r_ring = None
        if apex is not None and axis is not None and m.any():
            k = np.argwhere(m) * self.sp                          # zyx mm
            pw = k[:, ::-1] + o0
            hh = (pw - apex) @ axis
            self.hb = float(hh.max())
            rad = np.linalg.norm((pw - apex) - hh[:, None] * axis[None],
                                 axis=1)
            top = rad[hh >= self.hb - 8.0]
            self.r_ring = float(np.percentile(top, 95)) if len(top) else None
        pad = [int(np.ceil(pad_mm / s)) for s in self.sp]
        m = np.pad(m, [(p, p) for p in pad])
        out = ndimage.distance_transform_edt(~m, sampling=self.sp)
        inn = ndimage.distance_transform_edt(m, sampling=self.sp)
        self.sd = (out - inn).astype(np.float32)
        o = np.asarray(origin, float)                             # xyz
        self.o = np.array([o[2], o[1], o[0]]) - np.array(pad) * self.sp

    def __call__(self, p):
        p = np.asarray(p, float).reshape(-1, 3)
        k = (p[:, ::-1] - self.o) / self.sp
        return ndimage.map_coordinates(self.sd, k.T, order=1, mode="constant",
                                       cval=99.0)


_HG = np.arange(-3.0, 3.01, 0.5)
_HZ, _HY, _HX = np.meshgrid(_HG, _HG, _HG, indexing="ij")
_HOFF = np.stack([_HX, _HY, _HZ], -1)                       # xyz offsets


def _plate_frac(V, P, prm):
    """The share of the points every 2 mm along *P* that sit on a bright
    PLATE rather than a tube (Hessian of the 1 mm smoothed CT)."""
    from multi_dicomviewer.core.cpr_autotrack import _eig3_sym
    P = np.asarray(P, float)
    if len(P) < 2:
        return 0.0
    sa = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    qs = [P[int(np.argmin(np.abs(sa - t)))]
          for t in np.arange(2.0, sa[-1], 2.0)]
    if not qs:
        return 0.0
    c = len(_HG) // 2
    Hs = []
    for q in qs:
        G = ndimage.gaussian_filter(V.sample(q[None, None, None] + _HOFF),
                                    prm.plate_sigma_mm / 0.5)
        H = np.zeros((3, 3))
        H[0, 0] = G[c + 1, c, c] - 2 * G[c, c, c] + G[c - 1, c, c]
        H[1, 1] = G[c, c + 1, c] - 2 * G[c, c, c] + G[c, c - 1, c]
        H[2, 2] = G[c, c, c + 1] - 2 * G[c, c, c] + G[c, c, c - 1]
        H[0, 1] = H[1, 0] = 0.25 * (G[c + 1, c + 1, c] - G[c + 1, c - 1, c]
                                    - G[c - 1, c + 1, c] + G[c - 1, c - 1, c])
        H[0, 2] = H[2, 0] = 0.25 * (G[c + 1, c, c + 1] - G[c + 1, c, c - 1]
                                    - G[c - 1, c, c + 1] + G[c - 1, c, c - 1])
        H[1, 2] = H[2, 1] = 0.25 * (G[c, c + 1, c + 1] - G[c, c + 1, c - 1]
                                    - G[c, c - 1, c + 1] + G[c, c - 1, c - 1])
        Hs.append(H)
    lam = _eig3_sym(np.asarray(Hs, np.float32))
    lam = np.take_along_axis(lam, np.argsort(np.abs(lam), axis=1), axis=1)
    pl = (lam[:, 2] < 0) & (np.abs(lam[:, 1])
                             < prm.plate_ratio * np.abs(lam[:, 2]))
    return float(pl.mean())


def _predictor(C, d, back_mm=12.0):
    """fn(s) → (point, tangent) s mm past the end of polyline *C*: the
    curve of its last *back_mm* carried on (a quadratic in arc length — a
    vessel bending round the heart), the straight course *d* when short."""
    C = np.asarray(C, float)
    sa = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    L = float(sa[-1])
    m = sa >= L - back_mm
    if m.sum() < 4 or L < 6.0:
        return lambda s: (C[-1] + s * d, d)
    t = sa[m] - L
    cf = [np.polyfit(t, C[m, k], 2) for k in range(3)]

    def f(s):
        # the bend fitted, kept modest (no spiral from a noisy fit)
        q = np.array([np.polyval(c, s) for c in cf])
        tg = ax._unit(np.array([np.polyval(np.polyder(c), s) for c in cf]))
        e = np.array([np.polyval(c, 0.0) for c in cf])
        q = C[-1] + (q - e)
        if np.linalg.norm(tg) < 0.5 or ax._angle(tg, d) > 45.0:
            return C[-1] + s * d, d
        return q, tg

    return f


_PK_OFF = np.array([[0, 0, 0]] + [[x, y, z] for x in (-1, 0, 1)
                                  for y in (-1, 0, 1) for z in (-1, 0, 1)
                                  if (x, y, z) != (0, 0, 0)], float)
_PK_OFF[1:] *= 0.7 / np.linalg.norm(_PK_OFF[1:], axis=1)[:, None]


def _peak_hu(V, pts):
    """The brightest HU within 0.7 mm of each point (a centre a little off
    the lumen peak still reads the lumen)."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    val = V.sample((pts[:, None, :] + _PK_OFF[None]).reshape(-1, 3))
    return val.reshape(len(pts), len(_PK_OFF)).max(axis=1)


def _start_dir(V, P, bg=50.0):
    """(direction into the vessel, its centre ~3 mm in, radius, lumen HU)
    from an ostium *P* on the aorta wall, or None."""
    P = np.asarray(P, float)
    hu0 = float(V.sample(P[None])[0])
    # the aorta = the big bright mass round the ostium
    g = np.arange(-20.0, 20.01, 1.5)
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    off = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    off = off[np.linalg.norm(off, axis=1) <= 20.0]
    val = V.sample(P[None] + off)
    ref = max(hu0, float(np.percentile(val, 90)))
    thr = bg + 0.5 * (ref - bg)
    br = off[val > thr]
    away = ax._unit(-br.mean(0)) if len(br) else np.zeros(3)
    best = None
    for w in ax._DIRS:
        if np.linalg.norm(away) > 0.5 and float(w @ away) < np.cos(
                np.radians(80.0)):
            continue
        ts = np.linspace(0.5, 6.0, 12)
        s = ax._smooth_min(V.sample(P[None] + ts[:, None] * w[None]))
        if s <= thr:
            continue
        Q = P + 3.0 * w
        regs = ax._regions(V, Q, w, thr, 3.0, 0.25)
        if not regs:
            continue
        r_ = min(regs, key=lambda x: np.linalg.norm(x["c"] - Q))
        if r_["big"] or np.linalg.norm(r_["c"] - Q) > 1.5 \
                or not (0.6 <= r_["r"] <= 3.5):
            continue
        sc = s + (100.0 * float(w @ away) if np.linalg.norm(away) > 0.5
                  else 0.0)
        if best is None or sc > best[0]:
            best = (sc, w, r_["c"], r_["r"])
    if best is None:
        return None
    return best[1], best[2], best[3], ref


def build_lca_space(epi, epi_origin_mm, dims, lca_ost=(), apex=None,
                    axis_dir=None, prm: TrackTreeParams | None = None,
                    h: float = 1.0):
    """LCA想定空間 (user 2026-11-29): exactly where the LAD / LCX lines may
    run in 全自動抽出 — not deeper than inside_mm in the Epi, not more
    than lca_out_mm outside it (no limit within ostium_free_mm of an LCA
    ostium), not on the base cap, not below the apex — as an RcaSpace-type
    mask for the dotted outline. None without an Epi."""
    from multi_dicomviewer.core.rca_space import RcaSpace
    prm = prm or TrackTreeParams()
    if epi is None or not np.asarray(epi).any():
        return None
    epi = np.asarray(epi, bool)
    sx, sy, sz = (float(d) for d in dims)
    eo = np.asarray(epi_origin_mm if epi_origin_mm is not None
                    else (0, 0, 0), float)
    ez, ey, ex = np.nonzero(epi)
    epts = np.stack([ex * sx, ey * sy, ez * sz], 1) + eo
    O = [np.asarray(p, float).reshape(3) for p in (lca_ost or [])
         if p is not None]
    m_ = prm.lca_out_mm + 3.0
    lo = epts.min(0) - m_
    hi = epts.max(0) + m_
    for p in O:
        lo = np.minimum(lo, p - prm.ostium_free_mm - 2.0)
        hi = np.maximum(hi, p + prm.ostium_free_mm + 2.0)
    na = np.maximum(((hi - lo) / h).astype(int) + 1, 2)          # xyz
    shp = (int(na[2]), int(na[1]), int(na[0]))                    # zyx
    spz = np.array([sz, sy, sx])
    E = ndimage.affine_transform(
        epi.astype(np.uint8), h / spz, offset=(lo[::-1] - eo[::-1]) / spz,
        output_shape=shp, order=0, mode="constant", cval=0) > 0
    sd = (ndimage.distance_transform_edt(~E) * h
          - ndimage.distance_transform_edt(E) * h).astype(np.float32)
    del E
    zz, yy, xx = np.ogrid[:shp[0], :shp[1], :shp[2]]
    wx = (lo[0] + xx * h).astype(np.float32)
    wy = (lo[1] + yy * h).astype(np.float32)
    wz = (lo[2] + zz * h).astype(np.float32)
    ok = sd >= -prm.inside_mm
    near = np.zeros(shp, bool)
    for p in O:
        near |= ((wx - p[0]) ** 2 + (wy - p[1]) ** 2 + (wz - p[2]) ** 2
                 <= prm.ostium_free_mm ** 2)
    ok &= (sd <= prm.lca_out_mm) | near
    info = {"out_mm": prm.lca_out_mm, "inside_mm": prm.inside_mm,
            "ostium_free_mm": prm.ostium_free_mm, "ostia": len(O)}
    ap = None if apex is None else np.asarray(apex, float)
    a = None
    if axis_dir is not None and np.linalg.norm(axis_dir) > 0:
        a = np.asarray(axis_dir, float) / np.linalg.norm(axis_dir)
    if ap is not None and a is not None:
        hq = ((wx - ap[0]) * a[0] + (wy - ap[1]) * a[1]
              + (wz - ap[2]) * a[2])
        ok &= hq >= -prm.below_apex_mm
        em = _EpiMap(epi, eo, dims, prm.sd_step_mm, pad_mm=2.0, apex=ap,
                     axis=a)
        if em.hb is not None and em.r_ring is not None:
            rx = (wx - ap[0]) - hq * a[0]
            ry = (wy - ap[1]) - hq * a[1]
            rz = (wz - ap[2]) - hq * a[2]
            rad = np.sqrt(rx * rx + ry * ry + rz * rz)
            ok &= ~((hq > em.hb + prm.cap_tol_mm)
                    & (rad < em.r_ring - prm.ring_in_mm))
            info["base_mm"] = round(em.hb, 1)
    info["space_ml"] = round(float(ok.sum()) * h ** 3 / 1000.0, 1)
    return RcaSpace(ok, lo, h, info)


def _dense(lines, step=0.5):
    """All points of *lines* with gaps filled every *step* mm."""
    out = []
    for P in lines or []:
        P = np.asarray(P, float).reshape(-1, 3)
        if len(P) == 1:
            out.append(P)
        for a, b in zip(P[:-1], P[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
            t = np.linspace(0.0, 1.0, n + 1)[:-1, None]
            out.append(a + t * (b - a))
        if len(P) > 1:
            out.append(P[-1:])
    return np.vstack(out) if out else np.zeros((0, 3))


def track_coronary_tree(vol, dims, ostia, epi=None, epi_origin_mm=None,
                        apex=None, axis_dir=None,
                        prm: TrackTreeParams | None = None,
                        progress=None, cancel=None) -> AutoTreeResult:
    """The coronary tree of *vol* from the hand-set *ostia*
    (``[(role, xyz mm), …]``, role in OSTIUM_ROLES) by the Auto-Track.
    *epi* (bool zyx at the CT spacing, voxel 0 at *epi_origin_mm*),
    *apex* (mm) and *axis_dir* (apex → base) limit the search when given.
    *progress*(info) gets a str stage or a dict {line, mm, done, queued,
    total_mm, s}; *cancel*() → stop."""
    prm = prm or TrackTreeParams()
    out = AutoTreeResult()
    log = out.log
    t0 = time.time()
    try:
        _run(vol, dims, ostia, epi, epi_origin_mm, apex, axis_dir, prm,
             progress, cancel, out, log, t0)
    except _Cancelled:
        out.vessels = []
        out.stop = "cancel"
    log["seconds"] = round(time.time() - t0, 1)
    return out


def _run(vol, dims, ostia, epi, epi_origin_mm, apex, axis_dir, prm,
         progress, cancel, out, log, t0):
    V = ax._Vol(vol, dims)
    ost = [(str(r), np.asarray(p, float).reshape(3)) for r, p in ostia
           if r in OSTIUM_ROLES and p is not None]
    if not ost:
        out.stop = "no-seed"
        return

    def say(info):
        if progress is not None:
            progress(info)

    def cancelled():
        return cancel is not None and bool(cancel())

    def check():
        if cancelled():
            raise _Cancelled()

    say("prepare")
    emap = None
    if epi is not None and np.asarray(epi).any():
        pass
    ap = None if apex is None else np.asarray(apex, float)
    a = None
    if axis_dir is not None and np.linalg.norm(axis_dir) > 0:
        a = np.asarray(axis_dir, float) / np.linalg.norm(axis_dir)
    if epi is not None and np.asarray(epi).any():
        emap = _EpiMap(epi, epi_origin_mm if epi_origin_mm is not None
                       else (0, 0, 0), dims, prm.sd_step_mm, apex=ap, axis=a)
        log["base_mm"] = None if emap.hb is None else round(emap.hb, 1)
        log["ring_radius_mm"] = (None if emap.r_ring is None
                                 else round(emap.r_ring, 1))
    rspace = None
    rca_p = [p for r, p in ost if r == "RCA"]
    if rca_p and epi is not None and np.asarray(epi).any():
        say("rca-space")
        from multi_dicomviewer.core.rca_space import build_rca_space
        try:
            rspace = build_rca_space(
                vol, dims, rca_p[0], [p for r, p in ost if r != "RCA"],
                epi=epi, epi_origin_mm=epi_origin_mm, apex=ap, axis_dir=a)
        except Exception as exc:                         # noqa: BLE001
            log["rca_space_error"] = f"{type(exc).__name__}: {exc}"
            rspace = None
        if rspace is not None:
            log["rca_space"] = dict(rspace.info)
    out.rca_space = rspace
    lspace = None
    lca_p = [p for r, p in ost if r != "RCA"]
    if lca_p and epi is not None and np.asarray(epi).any():
        try:
            lspace = build_lca_space(epi, epi_origin_mm, dims, lca_p,
                                     apex=ap, axis_dir=a, prm=prm)
        except Exception as exc:                         # noqa: BLE001
            log["lca_space_error"] = f"{type(exc).__name__}: {exc}"
        if lspace is not None:
            log["lca_space"] = dict(lspace.info)
    out.lca_space = lspace
    check()
    ep = ax.ExtendParams(ask_at_fork=True, trunk_only=True,
                         max_len_mm=160.0, max_total_mm=160.0,
                         branch_min_radius_mm=prm.seed_min_r_mm)
    from dataclasses import replace as _replace
    ep_cont = _replace(ep, seed_while_starting=True)
    dropped = []        # why a branch was not kept (autotree_log.json)
    lines = []          # {pts, parent, role, sys, stop, depth, ...}
    queue = []          # (depth, order, item)
    order = [0]
    stats = {"restarts": 0, "recentred": 0, "jumps": 0, "forks": 0,
             "space": 0, "dropped_short": 0, "dropped_dup": 0,
             "skipped_known": 0}
    budget = {"stop": ""}
    total = [0.0]
    last_say = [0.0]

    def push(depth, item):
        order[0] += 1
        heapq.heappush(queue, (depth, order[0], item))

    def known_lines(excl_near=None, free=None):
        free = prm.branch_free_mm if free is None else free
        K = [ln["pts"] for ln in lines]
        if excl_near is None:
            return K
        out_ = []
        for P in K:
            m = np.linalg.norm(P - excl_near, axis=1) > free
            # split a line where it is cut out (no false bridges)
            if m.all():
                out_.append(P)
                continue
            run = []
            for q, ok in zip(P, m):
                if ok:
                    run.append(q)
                elif len(run) >= 2:
                    out_.append(np.asarray(run))
                    run = []
                else:
                    run = []
            if len(run) >= 2:
                out_.append(np.asarray(run))
        return out_

    def meet_on(K, p0, q):
        """The point of known lines *K* within meet_mm of the step p0 → q
        (the whole segment), or None."""
        if K is None or not len(K):
            return None
        p0 = np.asarray(p0, float)
        q = np.asarray(q, float)
        ab = q - p0
        tt = np.clip(((K - p0) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        dk = np.linalg.norm(K - (p0 + tt[:, None] * ab), axis=1)
        k = int(np.argmin(dk))
        return K[k].copy() if dk[k] <= prm.meet_mm else None

    # ---- the search-space guard (on every Auto-Track step) ---------------
    def make_guard(sysname, ost_pt, ref_hu, branch=False):
        # a THIN branch (start radius < thin_branch_r_mm) is judged darker
        # against ITS OWN first mm, not against its parent: it reads darker
        # than a big parent by partial volume (user 2026-11-29: LCX proximal
        # branches stopped at once as "darker"); a wide darker one (a vein)
        # still against the parent; the absolute floor always applies
        st = {"hit": None, "low": 0,
              "hist": [] if branch else [float(ref_hu)]}
        lim = prm.rca_out_mm if sysname == "RCA" else prm.lca_out_mm
        floor = ep.bg_hu + prm.dark_frac * (ref_hu - ep.bg_hu)

        def bad(q):
            if sysname == "RCA" and rspace is not None:
                if ap is not None and a is not None \
                        and float((q - ap) @ a) < -prm.below_apex_mm:
                    return "below_apex"
                if not bool(rspace.inside(q)[0]):
                    return "outside_rca_space"
                return None
            if ap is not None and a is not None:
                hq = float((q - ap) @ a)
                if hq < -prm.below_apex_mm:
                    return "below_apex"
                if emap is not None and emap.hb is not None \
                        and emap.r_ring is not None \
                        and hq > emap.hb + prm.cap_tol_mm \
                        and np.linalg.norm((q - ap) - hq * a) \
                        < emap.r_ring - prm.ring_in_mm:
                    return "on_cap"
            if emap is not None:
                sd = float(emap(q)[0])
                if sd < -prm.inside_mm:
                    return "inside_epi"
                if sd > lim and (ost_pt is None or np.linalg.norm(
                        q - ost_pt) > prm.ostium_free_mm):
                    return "outside_epi"
            return None

        def on_step(_line, _depth, path, _d):
            if cancelled():
                return False
            q = np.asarray(path[-1], float)
            why = bad(q)
            if why is not None:
                st["hit"] = why
                return False
            # the whole step from the last point, not only its end: a line
            # passing a line's end BETWEEN two 3 mm steps meets it
            hitp = meet_on(st.get("K"), path[-2] if len(path) >= 2 else q,
                           q)
            if hitp is not None:
                st["hit"] = "met_line"
                st["meet"] = hitp
                return False
            hu = float(_peak_hu(V, q[None])[0])
            own = not branch or len(st["hist"]) >= prm.dark_own_steps
            rec = float(np.median(st["hist"][-10:])) if own else hu
            if hu < floor or (own and hu < rec - prm.dark_rel_frac * (
                    ref_hu - ep.bg_hu)):
                st["low"] += 1
                if st["low"] >= prm.dark_steps:
                    st["hit"] = "darker"
                    return False
            else:
                st["low"] = 0
                st["hist"].append(hu)
            return True

        return st, on_step, bad

    def prog(stage, line_mm, tot_mm, k=0, n=0):
        now = time.time()
        if now - last_say[0] >= 0.25:
            last_say[0] = now
            say({"line": cur["label"], "mm": cur["base"] + line_mm,
                 "done": len(lines), "queued": len(queue),
                 "total_mm": total[0], "s": now - t0})

    cur = {"label": "", "base": 0.0}

    def jump(pts, known, bad_fn=None, min_hu=None):
        """A lumen of the same size on the course across a narrowing."""
        C = np.asarray(pts, float)
        if len(C) < 2 or _arc(C) < 3.0:
            return None
        lumen, bg, r, d, thr = ax._lumen_stats(V, C, ep.dir_mm, ep.bg_hu)
        con = lumen - bg
        if con < ep.min_contrast_hu:
            return None
        P = C[-1]
        floor = bg + prm.jump_floor_frac * con
        hu_min = bg + 0.5 * con
        if min_hu is not None:
            hu_min = max(hu_min, float(min_hu))
        K = np.vstack(known) if known else np.zeros((0, 3))
        pred = _predictor(C, d)
        # a narrow disc first (a chamber beside merges in a wide one), then
        # a wider one (the course bent off by what made the line stop)
        for s, R in [(s_, 3.0) for s_ in prm.jump_mm] +                 [(s_, 4.5) for s_ in prm.jump_mm]:
            Q, dq = pred(s)
            if not V.inside(Q):
                continue
            regs = ax._regions(V, Q, dq, thr, R, 0.25,
                               **ax._centre_window(bg, lumen, ep))
            for g in sorted(regs, key=lambda x: np.linalg.norm(x["c"] - Q)):
                c = g["c"]
                if g["big"] or np.linalg.norm(c - Q) > max(1.5, 0.45 * s):
                    continue
                if not (0.6 <= g["r"] <= 1.6 * max(r, 0.8)):
                    continue
                if g["hu"] < hu_min:
                    continue
                if ax._angle(ax._unit(c - P), ax._unit(Q - P)) > 35.0:
                    continue
                if len(K) and float(np.linalg.norm(K - c, axis=1).min()) \
                        < 1.5:
                    continue
                if ax._seg_min(V, P, c) < floor:
                    continue                              # fat: not ours
                if bad_fn is not None and bad_fn(c) is not None:
                    continue
                w = ax._unit(c - P)
                L = float(np.linalg.norm(c - P))
                n = int(L // ep.step_mm)
                via = [P + k * ep.step_mm * w for k in range(1, n + 1)
                       if k * ep.step_mm < L - 1.0]
                return via + [c]
        return None

    def follow(start, guided, sysname, ost_pt, is_lm, label, excl=None,
               ref_hu=400.0, thin=False):
        """One line from *start* (≥ 2 points). Returns (pts, stop, forks
        [(P, [cand])], seeds, info)."""
        pts = [np.asarray(p, float) for p in start]
        seeds, forks = [], []
        fails = jumps = restarts = 0
        stop = ""
        info = {"restarts": 0, "recentred": 0, "jumps": 0, "forks": 0}
        st, on_step, bad = make_guard(sysname, ost_pt, ref_hu, branch=thin)
        cur["label"] = label
        first = True
        while True:
            check()
            if time.time() - t0 > prm.max_seconds:
                stop = budget["stop"] = "time"
                break
            if _arc(pts) >= prm.max_line_mm:
                stop = "length"
                break
            cur["base"] = _arc(pts)
            st["hit"] = None
            known = known_lines(excl)
            st["K"] = _dense(known if excl is None else
                             known_lines(excl, prm.meet_free_mm))
            st["meet"] = None
            try:
                res = ax.extend_vessel(vol, dims, np.asarray(pts),
                                       ep if first else ep_cont,
                                       cancel=cancelled, progress=prog,
                                       on_step=on_step, guided=guided,
                                       known=known)
            except Exception as exc:                     # noqa: BLE001
                stop = f"error: {type(exc).__name__}"
                break
            guided = first = False
            add = (list(res.trunk.path[1:]) if res.trunk is not None
                   else [])
            if st["hit"] == "met_line" and st.get("meet") is not None:
                # end ON the line met (a junction), not beside it
                Qm = st["meet"]
                while add and float(np.linalg.norm(
                        np.asarray(add[-1]) - Qm)) <= prm.meet_mm + 1.0:
                    add.pop()
                add.append(Qm)
            elif st["hit"] is not None and st["hit"] != "darker":
                while add and bad(np.asarray(add[-1])) is not None:
                    add.pop()
            added = _arc([pts[-1]] + add) if add else 0.0
            pts.extend(np.asarray(q, float) for q in add)
            if st["hit"] == "darker":
                # the dark run (over this and earlier calls) is not ours
                k_ = min(st["low"], len(pts) - 2)
                if k_ > 0:
                    added -= _arc(pts[len(pts) - k_ - 1:])
                    del pts[len(pts) - k_:]
            total[0] += added
            for s_ in res.seeds:
                seeds.append(s_)
            if cancelled():
                raise _Cancelled()
            if st["hit"] == "darker":
                # a vein met at a contact / a faint stretch: never started
                # again on it (that would re-measure the lumen there) — only
                # a lumen like ours further on the course
                stats["darker"] = stats.get("darker", 0) + 1
                st["low"] = 0
                j = None
                if jumps < prm.max_jumps:
                    rec = float(np.median(st["hist"][-10:]))
                    j = jump(pts, known, bad, min_hu=rec - prm.dark_rel_frac
                             * (ref_hu - ep.bg_hu))
                if j is not None:
                    total[0] += _arc([pts[-1]] + j)
                    pts.extend(j)
                    jumps += 1
                    info["jumps"] += 1
                    stats["jumps"] += 1
                    guided, fails = True, 0
                    continue
                stop = "darker"
                break
            if st["hit"] == "met_line":
                stop = "met-line"
                stats["met_line"] = stats.get("met_line", 0) + 1
                break
            if st["hit"] is not None:
                stop = "space:" + st["hit"]
                stats["space"] += 1
                break
            stop = res.stop
            if stop == "fork" and res.fork:
                P = pts[-1].copy()
                cands = sorted(res.fork, key=lambda c: c["ang"])
                info["forks"] += 1
                stats["forks"] += 1
                if is_lm and _arc(pts) <= prm.lm_max_mm:
                    forks.append((P, cands))
                    stop = "lm-fork"
                    break
                forks.append((P, cands[1:]))
                c0 = np.asarray(cands[0]["c"], float)
                if bad(c0) is not None:
                    stop = "space:fork"
                    break
                # a fork right at another line: end ON it (a junction)
                hitp = meet_on(st.get("K"), pts[-1], c0)
                if hitp is not None:
                    pts.append(hitp)
                    stop = "met-line"
                    stats["met_line"] = stats.get("met_line", 0) + 1
                    break
                pts.append(c0)
                guided, fails = True, 0
                continue
            if stop in ("widening", "edge", "contrast", "short", "revisit",
                        "cancel", "aorta"):
                break
            if added >= 3.0:
                fails = 0
                restarts += 1
                info["restarts"] += 1
                stats["restarts"] += 1
                continue                      # start again from the end
            fails += 1
            if fails == 1 and len(pts) >= 2:
                d = ax._unit(pts[-1] - ax._arc_point(np.asarray(pts), 3.0))
                lum, bg_, r_, _d, _t = ax._lumen_stats(V, np.asarray(pts),
                                                       ep.dir_mm, ep.bg_hu)
                cc = ax.calc_centre(V, pts[-1], d, lum, bg_, ep, r=r_)
                if cc is not None and cc[1]["moved"] > 0.3 \
                        and bad(cc[0]) is None:
                    pts[-1] = cc[0]
                    info["recentred"] += 1
                    stats["recentred"] += 1
                    continue
            if jumps < prm.max_jumps:
                j = jump(pts, known, bad)
                if j is not None and all(bad(q) is None for q in j):
                    # a jump over another line: end ON it
                    hitp, prev = None, pts[-1]
                    for q_ in j:
                        hitp = meet_on(st.get("K"), prev, q_)
                        if hitp is not None:
                            break
                        prev = q_
                    if hitp is not None:
                        pts.append(hitp)
                        stop = "met-line"
                        stats["met_line"] = stats.get("met_line", 0) + 1
                        break
                    total[0] += _arc([pts[-1]] + j)
                    pts.extend(j)
                    jumps += 1
                    info["jumps"] += 1
                    stats["jumps"] += 1
                    guided, fails = True, 0
                    continue
            if fails > prm.retries:
                break
            break
        return np.asarray(pts), stop, forks, seeds, info

    def add_line(pts, parent, role, sysname, stop, depth, info):
        lines.append({"pts": np.asarray(pts, float), "parent": parent,
                      "role": role, "sys": sysname, "stop": stop,
                      "depth": depth, "info": info})
        return len(lines) - 1

    def queue_children(idx, forks, seeds, depth):
        for P, cands in forks:
            for c in cands:
                push(depth + 1, {"start": [P, np.asarray(c["c"], float)],
                                 "parent": idx, "role": "branch",
                                 "sys": lines[idx]["sys"], "depth": depth + 1,
                                 "guided": True,
                                 "r0": float(c.get("r", 99.0))})
        for s_ in seeds:
            Pq = np.asarray(s_["P"], float)
            Qq = np.asarray(s_["Q"], float)
            push(depth + 1, {"start": [Pq, Qq], "parent": idx,
                             "role": "branch", "sys": lines[idx]["sys"],
                             "depth": depth + 1, "guided": True,
                             "probe": Qq + 2.0 * ax._unit(s_["w"]),
                             "r0": float(s_.get("r", 99.0))})

    def note_drop(why, it, pts=None, **kw):
        if len(dropped) >= 300:
            return
        d_ = {"why": why, "parent": it["parent"],
              "at": [round(float(x), 1) for x in it["start"][0]]}
        if pts is not None:
            d_["mm"] = round(_arc(pts), 1)
        d_.update(kw)
        dropped.append(d_)

    # ---- the ostia ---------------------------------------------------------
    roots = []
    for role, P in ost:
        check()
        sysname = "RCA" if role == "RCA" else "LCA"
        sd_ = _start_dir(V, P, ep.bg_hu)
        if sd_ is None:
            log.setdefault("no_start", []).append(role)
            continue
        w, c3, _r, ref_ = sd_
        roots.append((role, sysname, P, c3, ref_))
    if not roots:
        out.stop = "no-seed"
        return
    for role, sysname, P, c3, ref_ in roots:
        push(0, {"start": [P, c3], "parent": None, "role": role,
                 "sys": sysname, "depth": 0, "guided": True, "ost": P,
                 "ref": float(np.median(_peak_hu(V, np.linspace(P, c3, 4))))})
    ost_of = {"LCA": None, "RCA": None}
    for role, sysname, P, _c, _r in roots:
        if ost_of[sysname] is None:
            ost_of[sysname] = P
    # ---- the queue: trunks first, then their branches --------------------
    lm_trunks = {}
    while queue:
        check()
        if time.time() - t0 > prm.max_seconds:
            budget["stop"] = "time"
            break
        if len(lines) >= prm.max_lines or total[0] >= prm.max_total_mm:
            budget["stop"] = "budget"
            break
        depth, _o, it = heapq.heappop(queue)
        if depth > prm.max_depth:
            continue
        parent = it["parent"]
        excl = None
        if parent is not None:
            excl = np.asarray(it["start"][0], float)
            probe = it.get("probe")
            if probe is not None:
                K = known_lines(excl)
                if K and float(np.linalg.norm(np.vstack(K) - probe,
                                              axis=1).min()) < 1.5:
                    stats["skipped_known"] += 1
                    note_drop("known", it)
                    continue                      # already traced
        label = it["role"] if it["role"] != "branch" else \
            f"#{len(lines) + 1:02d}"
        if parent is None:
            ref = it.get("ref", 400.0)
        else:
            # the parent's own lumen round the branch (15 mm, its brighter
            # quarter): a vein crossing right at the junction (it reads
            # darker there) must not lower the parent's reference
            Pp = lines[parent]["pts"]
            near = Pp[np.linalg.norm(Pp - it["start"][0], axis=1) <= 15.0]
            ref = float(np.percentile(_peak_hu(V, near if len(near) else
                                               it["start"][:1]), 75))
        pts, stop, forks, seeds, info = follow(
            it["start"], it["guided"], it["sys"],
            it.get("ost") if it.get("ost") is not None
            else ost_of.get(it["sys"]), it["role"] == "LM", label, excl,
            ref_hu=ref, thin=float(it.get("r0", 99.0)) < prm.thin_branch_r_mm)
        L = _arc(pts)
        if it.get("r0") is not None:
            info["r0"] = round(float(it["r0"]), 2)
        if parent is not None:
            if L < prm.min_branch_mm:
                stats["dropped_short"] += 1
                note_drop("short", it, pts, stop=stop)
                continue
            sa = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0),
                                                     axis=1))]
            head = pts[(sa >= 2.0) & (sa <= 12.0)]
            lim_hu = ref - prm.branch_dark_frac * (ref - ep.bg_hu)
            if len(head):
                hu_ = float(np.median(_peak_hu(V, head)))
                info["hu"] = round(hu_, 1)
                if hu_ < lim_hu:
                    try:
                        r_h = float(ax._lumen_stats(V, head, ep.dir_mm,
                                                    ep.bg_hu)[2])
                    except Exception:                    # noqa: BLE001
                        r_h = 99.0
                    info["r"] = round(r_h, 2)
                    if r_h < prm.thin_branch_r_mm:
                        lim_hu = ref - prm.thin_dark_frac * (ref - ep.bg_hu)
                if hu_ < lim_hu:
                    stats["dropped_dark"] = stats.get("dropped_dark", 0) + 1
                    note_drop("dark", it, pts, hu=round(hu_, 1),
                              limit=round(lim_hu, 1))
                    continue
            # a line folding back to where it left (wandering over a sheet /
            # round a chamber wall), not a vessel
            ch = float(np.linalg.norm(pts[-1] - pts[0]))
            if L >= 20.0 and ch < prm.fold_chord_frac * L:
                stats["dropped_fold"] = stats.get("dropped_fold", 0) + 1
                note_drop("fold", it, pts, chord=round(ch, 1))
                continue
            pf = _plate_frac(V, pts, prm)
            if pf > prm.plate_frac:
                stats["dropped_plate"] = stats.get("dropped_plate", 0) + 1
                note_drop("plate", it, pts, plate=round(pf, 2))
                continue
            info["plate"] = round(pf, 2)
            others = [ln["pts"] for ln in lines]
            if ax._duplicate(pts, others, tol=prm.meet_mm, frac=0.4):
                stats["dropped_dup"] += 1
                note_drop("dup", it, pts)
                continue
        elif L < 3.0:
            continue
        elif lines and float(np.mean(
                np.min(np.linalg.norm(
                    np.asarray(pts, float)[:, None, :]
                    - _dense([ln["pts"] for ln in lines])[None, :, :],
                    axis=2), axis=1) < prm.meet_mm)) >= 0.6:
            # a start set on a line traced already (the LM run on into
            # it): that line is the vessel — no second one in its lumen
            stats["dropped_dup"] += 1
            note_drop("dup", it, pts)
            continue
        idx = add_line(pts, parent, it["role"], it["sys"], stop, depth, info)
        if it.get("lcatrunk"):
            lm_trunks.setdefault(parent, []).append(idx)
        if stop == "lm-fork":
            # the LM ends at its first fork: its lumens are the LCA trunks
            P, cands = forks[0]
            for c in cands:
                push(depth + 1, {"start": [P, np.asarray(c["c"], float)],
                                 "parent": idx, "role": "branch",
                                 "sys": "LCA", "depth": depth + 1,
                                 "guided": True, "lcatrunk": True})
            queue_children(idx, [], seeds, depth)
            continue
        queue_children(idx, forks, seeds, depth)
    if not lines:
        out.stop = "empty"
        return
    # ---- LM without a fork stop: split at its first big branch -----------
    for i, ln in enumerate(list(lines)):
        if ln["role"] != "LM" or lm_trunks.get(i):
            continue
        P = ln["pts"]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        cand = []
        for c, cl in enumerate(lines):
            if cl["parent"] != i:
                continue
            j = int(np.argmin(np.linalg.norm(P - cl["pts"][0], axis=1)))
            if s[j] > prm.lm_max_mm or _arc(cl["pts"]) < prm.trunk_min_mm:
                continue
            cand.append((j, c))
        if not cand:
            continue
        j = max(1, min(j_ for j_, _c in cand))
        trunks = [c for _j, c in cand]
        if s[-1] - s[j] >= prm.trunk_min_mm:
            # the LM's own continuation past the fork is a trunk too
            rest = add_line(P[j:], i, "branch", "LCA", ln["stop"],
                            ln["depth"] + 1, {"split": True})
            for k, cl in enumerate(lines):
                if cl["parent"] == i and k not in trunks and k != rest:
                    jj = int(np.argmin(np.linalg.norm(P - cl["pts"][0],
                                                      axis=1)))
                    if jj > j:
                        cl["parent"] = rest
            trunks.append(rest)
        ln["pts"] = P[:j + 1]
        ln["stop"] = "lm-split"
        for c in trunks:                      # they start ON the LM's end
            Q = lines[c]["pts"]
            if np.linalg.norm(Q[0] - P[j]) > 1e-6:
                lines[c]["pts"] = np.vstack([P[j][None], Q])
        lm_trunks[i] = trunks
    # ---- LAD / LCX ---------------------------------------------------------
    for i, tr in lm_trunks.items():
        tr = [k for k in tr if k < len(lines)]
        if not tr:
            continue
        if ap is not None:
            lad = min(tr, key=lambda k: float(np.linalg.norm(
                lines[k]["pts"][-1] - ap)) - 0.01 * _arc(lines[k]["pts"]))
        else:
            lad = max(tr, key=lambda k: _arc(lines[k]["pts"]))
        lines[lad]["role"] = "LAD"
        rest_ = [k for k in tr if k != lad]
        if rest_:
            lcx = max(rest_, key=lambda k: _arc(lines[k]["pts"]))
            lines[lcx]["role"] = "LCX"
    # ---- out (parents first) ---------------------------------------------
    seen, order_ = set(), []

    def visit(k):
        if k in seen:
            return
        p = lines[k]["parent"]
        if p is not None:
            visit(p)
        seen.add(k)
        order_.append(k)

    for k in range(len(lines)):
        visit(k)
    keymap = {k: n for n, k in enumerate(order_)}
    vessels = []
    for k in order_:
        ln = lines[k]
        pts = ln["pts"]
        if len(pts) < 2:
            continue
        vessels.append(AutoVessel(
            key=keymap[k],
            role=ln["role"] if ln["role"] in OSTIUM_ROLES else "branch",
            parent=keymap.get(ln["parent"]) if ln["parent"] is not None
            else None,
            points=pts, ctrl=_thin(pts, prm.ctrl_step_mm), connected=True,
            system=ln["sys"], length_mm=_arc(pts)))
    out.vessels = vessels
    out.stop = "ok"
    log.update({
        "method": "auto-track tree (v3)",
        "lines": [{"role": ln["role"], "parent": ln["parent"],
                   "depth": ln["depth"], "stop": ln["stop"],
                   "length_mm": round(_arc(ln["pts"]), 1), **ln["info"]}
                  for ln in lines],
        "stats": stats, "dropped": dropped, "budget": budget["stop"],
        "total_mm": round(total[0], 1), "epi": emap is not None,
        "params": asdict(prm)})
