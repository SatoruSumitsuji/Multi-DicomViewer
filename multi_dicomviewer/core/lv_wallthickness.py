"""Myocardial WALL-THICKNESS field between the Endo and Epi surfaces.

Nearest-distance definition: the thickness at a myocardium voxel =
(distance to the Endo surface) + (distance to the Epi surface). For a
locally-parallel wall this equals the true wall thickness at *every* voxel of
the wall (both nearest points lie on the same perpendicular), so it makes a
smooth, correct on-section heat map. Both distances use an exact Euclidean
distance transform on the (anisotropic) voxel grid, so it stays fast (~1-2 s on
a heart-sized sub-box) rather than an O(N²) surface-to-surface search.
"""
from __future__ import annotations

import math

import numpy as np


def wall_thickness_field(endo_mask, epi_mask, spacing_zyx):
    """*endo_mask*, *epi_mask*: boolean (z, y, x) on the SAME grid, endo ⊆ epi.
    *spacing_zyx*: (sz, sy, sx) mm.

    Returns (thick[z,y,x] float32 mm, stats). *thick* is 0 outside the
    myocardium (= epi AND NOT endo); inside it holds the local wall thickness in
    mm. *stats* = {min, mean, max, myo_ml} over the myocardium.
    """
    from scipy.ndimage import distance_transform_edt

    endo = np.asarray(endo_mask, bool)
    epi = np.asarray(epi_mask, bool)
    myo = epi & ~endo
    thick = np.zeros(epi.shape, np.float32)
    if not myo.any():
        return thick, {"min": 0.0, "mean": 0.0, "max": 0.0, "myo_ml": 0.0}
    sp = tuple(float(s) for s in spacing_zyx)
    # d_epi: inside epi, distance to the epi surface. d_endo: outside endo,
    # distance to the endo surface. Their sum = local wall thickness.
    d_epi = distance_transform_edt(epi, sampling=sp)
    d_endo = distance_transform_edt(~endo, sampling=sp)
    t = (d_epi + d_endo).astype(np.float32)
    thick[myo] = t[myo]
    vals = thick[myo]
    voxel_ml = (sp[0] * sp[1] * sp[2]) / 1000.0
    stats = {
        "min": float(vals.min()),
        "mean": float(vals.mean()),
        "max": float(vals.max()),
        "myo_ml": float(int(myo.sum()) * voxel_ml),
    }
    return thick, stats


#: a θ gap (cells with no voxel) at most this wide is interpolated; a wider
#: one is left empty (user 2026-12-23: filling a wide gap copied the far
#: side's cavity radius → a false 0 mm wedge)
FILL_GAP_DEG = 45.0
#: a level's centre is its cavity (Endo) centroid when it has at least this
#: many Endo voxels, else its Epi section centroid
CENTRE_MIN_ENDO_VOX = 4
#: the per-level centres are smoothed along the axis over ±this (mm)
CENTRE_SMOOTH_MM = 2.0


def _fill_theta(grid, max_gap=None):
    """Fill 0 cells of a (level, θ) grid by CIRCULAR linear interpolation along θ
    (per level), so bins a coarse voxel circle missed take a sensible value.
    *max_gap*: only runs of at most this many empty cells are filled (None =
    all)."""
    out = grid.copy()
    n_lvl, n_theta = grid.shape
    xs = np.arange(n_theta)
    for i in range(n_lvl):
        row = out[i]
        nz = np.nonzero(row)[0]
        if not 0 < len(nz) < n_theta:
            continue
        filled = np.interp(xs, nz, row[nz], period=n_theta)
        if max_gap is None:
            out[i] = filled
            continue
        # the empty runs between consecutive non-empty cells (circular)
        nxt = np.r_[nz[1:], nz[0] + n_theta]
        for s, e in zip(nz, nxt):
            if 1 < e - s <= max_gap + 1:
                idx = np.arange(s + 1, e) % n_theta
                row[idx] = filled[idx]
        out[i] = row
    return out


def _level_centres(n_lvl, e_li, e_u, e_v, o_li, o_u, o_v, level_mm):
    """(n_lvl, 2) short-axis centres: the cavity (Endo) centroid of a level
    with Endo, else its Epi section centroid; smoothed along the levels; a
    level with neither takes its nearest neighbour's."""
    def _sums(li, u, v):
        c = np.bincount(li, minlength=n_lvl).astype(float)
        su = np.bincount(li, weights=u, minlength=n_lvl)
        sv = np.bincount(li, weights=v, minlength=n_lvl)
        return c, su, sv
    ce, sue, sve = _sums(e_li, e_u, e_v)
    co, suo, svo = _sums(o_li, o_u, o_v)
    cen = np.full((n_lvl, 2), np.nan)
    has_e = ce > 0
    cen[has_e, 0] = sue[has_e] / ce[has_e]
    cen[has_e, 1] = sve[has_e] / ce[has_e]
    has_o = co >= CENTRE_MIN_ENDO_VOX
    cen[has_o, 0] = suo[has_o] / co[has_o]
    cen[has_o, 1] = svo[has_o] / co[has_o]
    ok = ~np.isnan(cen[:, 0])
    if not ok.any():
        return np.zeros((n_lvl, 2))
    w = max(1, int(round(CENTRE_SMOOTH_MM / max(0.1, level_mm))))
    sm = cen.copy()
    good = np.nonzero(ok)[0]
    for i in good:
        sel = good[np.abs(good - i) <= w]
        sm[i] = cen[sel].mean(axis=0)
    for i in np.nonzero(~ok)[0]:
        sm[i] = sm[good[np.argmin(np.abs(good - i))]]
    return sm


def wall_thickness_radial_field(endo_mask, epi_mask, spacing_zyx, apex_xyz,
                                axis_dir, radial0, n_theta=120,
                                level_mm=1.0):
    """RADIAL (short-axis / echo-style) wall thickness: at each along-axis LEVEL
    and angle θ, thickness = (outermost Epi radius) − (outermost Endo radius)
    — the wall measured on a short-axis slice, the way echocardiography
    measures it. Each myocardium voxel of that (level, θ) column gets that
    thickness.

    The radii and θ are measured from the LEVEL'S CENTRE, not from the long
    axis (user 2026-12-23): the cavity (Endo) centroid of that short-axis
    level, or — where there is no cavity (the apical cap) — the Epi section
    centroid (Endo radius 0), smoothed along the axis. Measured from the axis
    (the MV-AoV tent axis runs apex → MV-AoV point, off the cavity near the
    apex), a small eccentric apical cavity read as a 0 mm wall on the side
    away from it. Only small θ gaps (≤ FILL_GAP_DEG) are interpolated.

    *endo_mask*, *epi_mask*: bool (z, y, x), same grid, endo ⊆ epi.
    *spacing_zyx*: (sz, sy, sx) mm. *apex_xyz*, *axis_dir*, *radial0*: the LV
    long axis (world mm; radial0 = θ=0, ⟂ axis). Returns (thick float32 mm,
    stats) with *thick* 0 outside the myocardium.
    """
    endo = np.asarray(endo_mask, bool)
    epi = np.asarray(epi_mask, bool)
    myo = epi & ~endo
    thick = np.zeros(epi.shape, np.float32)
    sz, sy, sx = (float(s) for s in spacing_zyx)
    apex = np.asarray(apex_xyz, float).ravel()
    ax = np.asarray(axis_dir, float).ravel()
    ax = ax / (np.linalg.norm(ax) or 1.0)
    r0 = np.asarray(radial0, float).ravel()
    r0 = r0 - ax * float(r0 @ ax)                 # make ⟂ axis
    r0 = r0 / (np.linalg.norm(r0) or 1.0)
    binm = np.cross(ax, r0)                        # θ=90° direction

    def _cyl(mask):
        """(z, y, x, level, u, v) for the True voxels of *mask* (u, v = the
        short-axis coordinates along radial0 / its normal)."""
        zz, yy, xx = np.nonzero(mask)
        P = np.column_stack([xx * sx, yy * sy, zz * sz]) - apex
        return zz, yy, xx, P @ ax, P @ r0, P @ binm

    ez, ey, ex, e_lvl, e_u, e_v = _cyl(epi)
    if len(e_lvl) == 0:
        return thick, {"min": 0.0, "mean": 0.0, "max": 0.0, "myo_ml": 0.0}
    lvl_lo = float(min(e_lvl.min(), 0.0))
    lvl_hi = float(e_lvl.max())
    n_lvl = max(1, int(math.ceil((lvl_hi - lvl_lo) / max(0.1, level_mm))))

    def _li(lvl):
        return np.clip(((lvl - lvl_lo) / max(1e-6, lvl_hi - lvl_lo)
                        * n_lvl).astype(int), 0, n_lvl - 1)

    e_li = _li(e_lvl)
    if endo.any():
        _z, _y, _x, o_lvl, o_u, o_v = _cyl(endo)
        o_li = _li(o_lvl)
    else:
        o_li = np.zeros(0, int)
        o_u = o_v = np.zeros(0)
    cen = _level_centres(n_lvl, e_li, e_u, e_v, o_li, o_u, o_v, level_mm)

    def _polar(li, u, v):
        du, dv = u - cen[li, 0], v - cen[li, 1]
        th = np.arctan2(dv, du)                       # −π..π
        ti = np.clip((((th + math.pi) / (2 * math.pi)) * n_theta).astype(int),
                     0, n_theta - 1)
        return li * n_theta + ti, np.hypot(du, dv)

    r_epi = np.zeros(n_lvl * n_theta, np.float64)
    k, rad = _polar(e_li, e_u, e_v)
    np.maximum.at(r_epi, k, rad)
    r_endo = np.zeros(n_lvl * n_theta, np.float64)
    if len(o_li):
        k, rad = _polar(o_li, o_u, o_v)
        np.maximum.at(r_endo, k, rad)
    # Fill the SMALL angular gaps the voxel grid leaves (a small-radius circle
    # can't populate every fine θ bin) so such an empty endo bin doesn't read
    # as full-wall; a wide gap is not bridged.
    gap = max(1, int(round(FILL_GAP_DEG / 360.0 * n_theta)))
    r_epi = _fill_theta(r_epi.reshape(n_lvl, n_theta), gap)
    r_endo = _fill_theta(r_endo.reshape(n_lvl, n_theta), gap)
    t_grid = np.maximum(0.0, r_epi - r_endo).ravel()   # radial thickness / cell

    mz, my, mx = np.nonzero(myo)
    if len(mz):
        Pm = np.column_stack([mx * sx, my * sy, mz * sz]) - apex
        k, _r = _polar(_li(Pm @ ax), Pm @ r0, Pm @ binm)
        thick[mz, my, mx] = t_grid[k].astype(np.float32)

    vals = thick[myo]
    if vals.size == 0 or float(vals.max()) <= 0.0:
        return thick, {"min": 0.0, "mean": 0.0, "max": 0.0, "myo_ml": 0.0}
    voxel_ml = (sz * sy * sx) / 1000.0
    pos = vals[vals > 0]
    return thick, {
        "min": float(pos.min()),
        "mean": float(pos.mean()),
        "max": float(pos.max()),
        "myo_ml": float(int(myo.sum()) * voxel_ml),
    }
