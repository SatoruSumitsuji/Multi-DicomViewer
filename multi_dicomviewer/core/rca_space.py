"""RCA 想定空間 — where the RCA may run (user 2026-11-29).

The LV Epi says nothing about RCA #1-3: they run in the right AV groove,
outside the LV, often > 45 mm from its Epi. As in 全冠動脈描出 v2 the RCA
gets its own space (the LCA never uses it):

- the corridor: from the RCA ostium's side round the RIGHT (away from the
  LCA ostia, rca_sector_deg; rca_sector_back_deg the other way), outside
  the LV Epi, from rca_below_base_mm below to rca_above_base_mm above the
  LV base plane, near the heart surface — ≤ rca_core_mm from a chamber /
  the aorta (a thick bright body: lumen radius > big_radius_mm) or ≤
  rca_epi_mm from the LV Epi;
- the LV Epi shell (−shell_in … +shell_out mm) where the RCA's PD / PL run
  on the LV;
- a ball of ostium_ball_mm round the RCA ostium.

Built on a coarse grid (h_mm). ``RcaSpace.inside(points)`` for the tracker,
``RcaSpace.section(o, u, v, n)`` for the dotted outline on a plane.
Volumes ``vol[z, y, x]``, ``dims = (sx, sy, sz)`` mm, world = voxel ·
spacing (origin 0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class RcaSpaceParams:
    h_mm: float = 1.0
    margin_mm: float = 40.0
    # round the LV axis from the RCA ostium away from the LCA: the right AV
    # groove → the crux → the inferior wall (PD / PL); NOT the lateral wall
    # (the LCX's — an RCA there would take the LCX branches / the GCV;
    # user 2026-11-29)
    rca_sector_deg: float = 215.0
    rca_sector_back_deg: float = 60.0
    rca_below_base_mm: float = 80.0
    rca_above_base_mm: float = 40.0
    rca_core_mm: float = 35.0
    rca_epi_mm: float = 50.0
    # the right heart even when hardly enhanced: the heart's soft tissue +
    # blood (> tissue_hu) opened by tissue_core_mm, kept where it joins
    # the LV; the RCA runs in the fat within rca_heart_mm of it
    tissue_hu: float = -20.0
    tissue_core_mm: float = 5.0
    rca_heart_mm: float = 20.0
    rca_max_epi_mm: float = 75.0
    big_radius_mm: float = 3.5
    shell_in_mm: float = 3.0
    shell_out_mm: float = 15.0
    ostium_ball_mm: float = 15.0
    lumen_frac: float = 0.35


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


class RcaSpace:
    def __init__(self, mask, origin, h, info=None):
        self.mask = np.asarray(mask, bool)          # zyx
        self.origin = np.asarray(origin, float)      # world xyz of voxel 0
        self.h = float(h)
        self.info = dict(info or {})
        self._f = None

    def _k(self, p):
        p = np.asarray(p, float).reshape(-1, 3)
        return ((p - self.origin) / self.h)[:, ::-1]           # zyx

    def inside(self, p):
        k = np.rint(self._k(p)).astype(int)
        sh = np.array(self.mask.shape)
        ok = np.all((k >= 0) & (k < sh), axis=1)
        out = np.zeros(len(k), bool)
        kk = k[ok]
        out[ok] = self.mask[kk[:, 0], kk[:, 1], kk[:, 2]]
        return out

    def section(self, o, u, v, n=None, step=0.75):
        """The outline of the space on the plane through *o* spanned by the
        unit vectors *u*, *v*: polylines of (a, b) plane coordinates (mm
        along u, v from o)."""
        o, u, v = (np.asarray(x, float) for x in (o, u, v))
        if self._f is None:
            self._f = self.mask.astype(np.float32)
        sh = np.array(self.mask.shape)[::-1]                   # xyz counts
        c = [self.origin + np.array([i, j, k]) * sh * self.h
             for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        c = np.asarray(c) - o
        if n is not None:
            nn = _unit(n)
            dd = c @ nn
            if dd.min() > 0 or dd.max() < 0:
                return []                                      # plane misses
        A = c @ u
        B = c @ v
        a0, a1 = float(A.min()), float(A.max())
        b0, b1 = float(B.min()), float(B.max())
        na = int((a1 - a0) / step) + 2
        nb = int((b1 - b0) / step) + 2
        if na * nb > 1_500_000:
            step = float(np.sqrt((a1 - a0) * (b1 - b0) / 1_500_000.0))
            na = int((a1 - a0) / step) + 2
            nb = int((b1 - b0) / step) + 2
        ga = a0 + np.arange(na) * step
        gb = b0 + np.arange(nb) * step
        AA, BB = np.meshgrid(ga, gb, indexing="ij")
        W = o + AA[..., None] * u + BB[..., None] * v
        k = self._k(W.reshape(-1, 3))
        f = ndimage.map_coordinates(self._f, k.T, order=1, mode="constant",
                                    cval=0.0).reshape(na, nb)
        if not (f > 0.5).any():
            return []
        polys = contour_polylines(f, 0.5)
        return [np.c_[a0 + P[:, 0] * step, b0 + P[:, 1] * step]
                for P in polys if len(P) >= 2]


def contour_polylines(f, level):
    """Marching squares: the iso-lines of the 2-D array *f* at *level* as
    polylines of (i, j) fractional indices (chained, closed ones end where
    they start)."""
    f = np.asarray(f, float)
    ni, nj = f.shape
    if ni < 2 or nj < 2:
        return []
    b = f > level
    c = (b[:-1, :-1].astype(np.uint8) | (b[:-1, 1:] << 1)
         | (b[1:, 1:] << 2) | (b[1:, :-1] << 3))
    cells = np.argwhere((c > 0) & (c < 15))

    def pt(e):
        kind, i, j = e
        if kind == 0:                   # (i, j) – (i, j+1)
            fa, fb = f[i, j], f[i, j + 1]
            t = (level - fa) / (fb - fa) if fb != fa else 0.5
            return (float(i), j + float(t))
        fa, fb = f[i, j], f[i + 1, j]   # (i, j) – (i+1, j)
        t = (level - fa) / (fb - fa) if fb != fa else 0.5
        return (i + float(t), float(j))

    # corners: 1 = (i,j) 2 = (i,j+1) 4 = (i+1,j+1) 8 = (i+1,j)
    # edges: T = (0,i,j) R = (1,i,j+1) B = (0,i+1,j) L = (1,i,j)
    table = {1: [("L", "T")], 2: [("T", "R")], 3: [("L", "R")],
             4: [("R", "B")], 5: [("L", "T"), ("R", "B")], 6: [("T", "B")],
             7: [("L", "B")], 8: [("B", "L")], 9: [("B", "T")],
             10: [("T", "R"), ("B", "L")], 11: [("B", "R")],
             12: [("R", "L")], 13: [("R", "T")], 14: [("T", "L")]}
    segs = []
    for i, j in cells:
        E = {"T": (0, i, j), "R": (1, i, j + 1), "B": (0, i + 1, j),
             "L": (1, i, j)}
        for a, b_ in table[int(c[i, j])]:
            segs.append((E[a], E[b_]))
    # chain the segments by their shared edges
    by = {}
    for k, (a, b_) in enumerate(segs):
        by.setdefault(a, []).append(k)
        by.setdefault(b_, []).append(k)
    used = np.zeros(len(segs), bool)
    out = []
    for k0 in range(len(segs)):
        if used[k0]:
            continue
        used[k0] = True
        a, b_ = segs[k0]
        chain = [a, b_]
        for end in (1, 0):                       # grow at the tail, the head
            while True:
                e = chain[-1] if end else chain[0]
                nxt = None
                for k in by.get(e, []):
                    if not used[k]:
                        nxt = k
                        break
                if nxt is None:
                    break
                used[nxt] = True
                s0, s1 = segs[nxt]
                q = s1 if s0 == e else s0
                if end:
                    chain.append(q)
                else:
                    chain.insert(0, q)
        out.append(np.array([pt(e) for e in chain]))
    return out


def dashes(polys, dash=1.5, gap=1.0):
    """Polylines → short 2-point pieces (dash mm on, gap mm off) for a
    dotted outline where the renderer has no dashed pen."""
    out = []
    for P in polys:
        P = np.asarray(P, float)
        if len(P) < 2:
            continue
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        L = float(s[-1])
        t = 0.0
        while t < L:
            e = min(t + dash, L)
            a = np.array([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])
            b = np.array([np.interp(e, s, P[:, 0]), np.interp(e, s, P[:, 1])])
            out.append((a, b))
            t = e + gap
    return out


def build_rca_space(vol, dims, rca_ost, lca_ost=(), epi=None,
                    epi_origin_mm=None, apex=None, axis_dir=None,
                    prm: RcaSpaceParams | None = None):
    """The RCA space (RcaSpace) from the RCA ostium *rca_ost* (xyz mm), the
    LCA ostia *lca_ost* (for the side: may be empty → all round) and the LV
    Epi (bool zyx at the CT spacing, voxel 0 at *epi_origin_mm*). Without
    an Epi: None (no base plane / surface to measure from)."""
    prm = prm or RcaSpaceParams()
    if rca_ost is None or epi is None or not np.asarray(epi).any():
        return None
    vol = np.asarray(vol)
    sx, sy, sz = (float(d) for d in dims)
    sp = np.array([sx, sy, sz])
    h = float(prm.h_mm)
    R = np.asarray(rca_ost, float).reshape(3)
    Ls = [np.asarray(p, float).reshape(3) for p in (lca_ost or [])
          if p is not None]
    epi = np.asarray(epi, bool)
    eo = np.asarray(epi_origin_mm if epi_origin_mm is not None
                    else (0, 0, 0), float)
    ez, ey, ex = np.nonzero(epi[::2, ::2, ::2])
    epts = np.stack([ex * 2 * sx, ey * 2 * sy, ez * 2 * sz], 1) + eo
    O = np.vstack([R[None]] + [p[None] for p in Ls])
    lo = np.minimum(epts.min(0), O.min(0)) - prm.margin_mm
    hi = np.maximum(epts.max(0), O.max(0)) + prm.margin_mm
    nz, ny, nx = vol.shape
    lo = np.maximum(lo, 0.0)
    hi = np.minimum(hi, np.array([nx - 1, ny - 1, nz - 1]) * sp)
    na = np.maximum(((hi - lo) / h).astype(int) + 1, 2)        # xyz counts
    gx = lo[0] + np.arange(na[0]) * h
    gy = lo[1] + np.arange(na[1]) * h
    gz = lo[2] + np.arange(na[2]) * h
    shp = (int(na[2]), int(na[1]), int(na[0]))                   # zyx
    spz = sp[::-1]
    loz = lo[::-1]
    # the CT on the grid (cropped first, affine resample: light on memory)
    i0 = np.maximum(np.floor(loz / spz).astype(int) - 1, 0)
    i1 = np.minimum(np.ceil((loz + np.array(shp) * h) / spz).astype(int)
                    + 2, np.array(vol.shape))
    crop = vol[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
    V = ndimage.affine_transform(
        crop.astype(np.float32, copy=False), h / spz,
        offset=loz / spz - i0, output_shape=shp, order=1, mode="nearest")
    # the Epi on the grid
    eoz = eo[::-1]
    E = ndimage.affine_transform(
        epi.astype(np.uint8), h / spz, offset=(loz - eoz) / spz,
        output_shape=shp, order=0, mode="constant", cval=0) > 0
    sd = (ndimage.distance_transform_edt(~E) * h
          - ndimage.distance_transform_edt(E) * h).astype(np.float32)
    # lumen threshold: the ostium blood vs the myocardium
    kz, ky, kx = ((R[::-1] - lo[::-1]) / h).astype(int)
    sub = V[max(kz - 2, 0):kz + 3, max(ky - 2, 0):ky + 3,
            max(kx - 2, 0):kx + 3]
    I_ost = float(np.percentile(sub, 75)) if sub.size else 350.0
    band = V[(sd > -5.0) & (sd < -1.5)]
    bg = float(np.percentile(band, 30)) if band.size > 50 else 80.0
    if I_ost - bg < 80.0:
        I_ost = bg + 80.0
    thr = bg + prm.lumen_frac * (I_ost - bg)
    Lm = V >= thr
    Ed = ndimage.distance_transform_edt(Lm) * h
    core = Ed > prm.big_radius_mm
    dcore = (ndimage.distance_transform_edt(~core) * h if core.any()
             else np.full(V.shape, 1e4, np.float32))
    del Ed, core, Lm
    # the whole heart (soft tissue + blood, even a faint right heart)
    T = ndimage.gaussian_filter(V, 1.0 / h) > prm.tissue_hu
    Te = ndimage.distance_transform_edt(T) * h > prm.tissue_core_mm
    del T
    lab, nlab = ndimage.label(Te)
    dheart = np.full(V.shape, 1e4, np.float32)
    if nlab:
        hit = np.bincount(lab[sd < -3.0].ravel(), minlength=nlab + 1)
        hit[0] = 0
        if hit.max() > 0:
            blob = lab == int(np.argmax(hit))
            dheart = (ndimage.distance_transform_edt(~blob) * h
                      - prm.tissue_core_mm).astype(np.float32)
            del blob
    del lab, Te
    # the LV axis (apex → base), the base plane
    c = epts.mean(0)
    if axis_dir is not None and np.linalg.norm(axis_dir) > 0:
        a = _unit(axis_dir)
    else:
        _u, _s, vt = np.linalg.svd(epts[::7] - c, full_matrices=False)
        a = _unit(vt[0])
    if np.dot(O.mean(0) - c, a) < 0:
        a = -a
    ap = (np.asarray(apex, float) if apex is not None
          else epts[np.argmin((epts - c) @ a)])
    hb = float(((epts - ap) @ a).max())
    e1 = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
    e2 = np.cross(a, e1)
    wx = (gx - ap[0]).astype(np.float32)
    wy = (gy - ap[1]).astype(np.float32)
    wz = (gz - ap[2]).astype(np.float32)

    def sep(vv):
        return (wz[:, None, None] * np.float32(vv[2])
                + wy[None, :, None] * np.float32(vv[1])
                + wx[None, None, :] * np.float32(vv[0]))

    hh = sep(a)
    az = np.degrees(np.arctan2(sep(e2), sep(e1)))

    def azof(p):
        q = np.asarray(p, float) - ap
        return float(np.degrees(np.arctan2(q @ e2, q @ e1)))

    ph_r = azof(R)
    if Ls:
        ang = np.radians([azof(p) for p in Ls])
        ph_l = float(np.degrees(np.arctan2(np.sin(ang).mean(),
                                           np.cos(ang).mean())))
        sgn = 1.0 if (ph_l - ph_r) % 360.0 >= 180.0 else -1.0
        tt = (sgn * (az - ph_r)) % 360.0
        sect = (tt <= prm.rca_sector_deg) | (tt >= 360.0
                                             - prm.rca_sector_back_deg)
    else:
        sect = np.ones(V.shape, bool)
    corr = (sect & (sd > 0) & (sd <= prm.rca_max_epi_mm)
            & (hh >= hb - prm.rca_below_base_mm)
            & (hh <= hb + prm.rca_above_base_mm)
            & ((dcore <= prm.rca_core_mm) | (sd <= prm.rca_epi_mm)
               | (dheart <= prm.rca_heart_mm)))
    # the LV shell only on the RCA's side (the inferior wall: PD / PL)
    shell = sect & (sd >= -prm.shell_in_mm) & (sd <= prm.shell_out_mm)
    zz, yy, xx = np.ogrid[:V.shape[0], :V.shape[1], :V.shape[2]]
    ball = ((zz - kz) ** 2 + (yy - ky) ** 2 + (xx - kx) ** 2
            <= (prm.ostium_ball_mm / h) ** 2)
    mask = corr | shell | ball
    info = {"corridor_ml": round(float(corr.sum()) * h ** 3 / 1000.0, 1),
            "space_ml": round(float(mask.sum()) * h ** 3 / 1000.0, 1),
            "thr_hu": round(thr, 1), "base_mm": round(hb, 1),
            "lca_side": bool(Ls)}
    return RcaSpace(mask, lo, h, info)
