"""The lumen centre in one cross-section (user 2026-11-29):

1. the outline at the HALF-MAXIMUM of THIS section — halfway between the
   vessel's own peak HU here and the background (not the HU of the line
   further up: a vessel fading distally keeps its true size);
2. calcium (and its 0.5 mm blooming rim) is not lumen;
3. the centre is the centre of the LARGEST CIRCLE that fits inside that
   outline (the point farthest from the wall) — a bright neighbour joined
   to the lumen (myocardium, a vein) or a crescent lumen beside a plaque no
   longer pulls the centre off it, as an intensity centroid does.

Shared by the Auto-Track (core.cpr_autoextend._regions) and the Auto
trace / Draw(範囲内) (core.cpr_autotrack._center_path)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

#: calcium = above lumen + this · (lumen − bg) and lumen + CALC_MIN_ABOVE
CALC_FRAC = 0.8
CALC_MIN_ABOVE = 150.0
#: the blooming rim round calcium left out too (mm)
CALC_RIM_MM = 0.5


def calcium_mask(img, lumen, bg, h, hi=None):
    """Calcium (≥ *hi*, default from *lumen* / *bg*) and its rim."""
    if hi is None:
        hi = max(float(lumen) + CALC_FRAC * (float(lumen) - float(bg)),
                 float(lumen) + CALC_MIN_ABOVE)
    calc = img >= hi
    if calc.any():
        calc = ndimage.binary_dilation(
            calc, iterations=max(1, int(round(CALC_RIM_MM / h))))
    return calc


def inscribed_centre(img, A, B, seed, bg, lim, peak_r=None, calc=None,
                     open_edge=True, min_contrast=0.0, move_max=None):
    """The lumen centre near *seed* (a, b in the section's mm frame A / B).

    The half-maximum is taken between the local peak (round the brightest
    non-calcium voxel within *peak_r* of *seed*) and *bg*; the connected
    lumen there (calcium *calc* left out) gives the outline, and the
    centre is the centre of the largest circle inside it, searched within
    *lim* mm of *seed* (so it never moves onto a merged chamber).
    *open_edge*: the section's border is not a wall (a lumen cut by it is
    not made smaller). *move_max*: the lumen is the one of that brightest
    voxel, its centre searched anywhere in it (never over a waist), and
    the move from *seed* is then cut to *move_max* mm. Returns (a, b,
    radius, peak, thr) or None."""
    h = float(abs(A[1, 0] - A[0, 0])) or 0.25
    sa, sb = float(seed[0]), float(seed[1])
    ds = np.hypot(A - sa, B - sb)
    pr = max(0.5, float(peak_r)) if peak_r is not None else max(0.8, lim)
    ok = ds <= pr
    if calc is not None:
        ok &= ~calc
    if int(ok.sum()) < 3:
        return None
    # a robust peak: round the brightest voxel near the seed (the upper few
    # voxels within 0.5 mm of it, not one noisy maximum)
    k0 = np.unravel_index(int(np.argmax(np.where(ok, img, -np.inf))),
                          img.shape)
    around = ok & (np.hypot(A - A[k0], B - B[k0]) <= 0.5)
    peak = float(np.percentile(img[around], 90))
    if peak - float(bg) <= min_contrast:
        return None
    thr = 0.5 * (peak + float(bg))
    m = img > thr
    if calc is not None:
        m &= ~calc
    lab, n = ndimage.label(m)
    if n == 0:
        return None
    if move_max is not None:
        # the lumen of the brightest non-calcium voxel near the seed
        if lab[k0] == 0:
            return None
        comp = lab == lab[k0]
    else:
        ids = lab[(ds <= max(lim, h)) & (lab > 0)]
        if ids.size == 0:
            return None
        comp = lab == int(np.bincount(ids).argmax())
    edt = ndimage.distance_transform_edt(
        np.pad(comp, 1, constant_values=bool(open_edge)))[1:-1, 1:-1] * h
    # the largest circle of THIS lumen: climb from the seed towards larger
    # circles only — never over the waist between two joined lumens (a
    # bigger vein beside it has larger circles, but beyond a waist)
    i0 = np.unravel_index(int(np.argmin(np.where(comp, ds, np.inf))),
                          ds.shape)
    if not comp[i0] or (move_max is None and ds[i0] > max(lim, h) + h):
        return None
    ny_, nx_ = edt.shape
    reach = max(lim, h) if move_max is None else np.inf
    cur = i0
    for _ in range(int(4.0 * (max(lim, h) if move_max is None
                              else float(np.max(ds))) / h) + 4):
        i, j = cur
        best, be = cur, edt[i, j]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = i + di, j + dj
                if (0 <= ii < ny_ and 0 <= jj < nx_ and comp[ii, jj]
                        and edt[ii, jj] > be + 1e-9
                        and ds[ii, jj] <= reach):
                    best, be = (ii, jj), edt[ii, jj]
        if best == cur:
            # a small bump of a noisy outline: look again inside this
            # circle (a waist to another lumen is farther than that)
            rad = 0.7 * float(edt[cur])
            loc = (comp & (np.hypot(A - A[cur], B - B[cur]) <= rad)
                   & (ds <= reach))
            if not loc.any():
                break
            k = np.unravel_index(int(np.argmax(np.where(loc, edt, -1.0))),
                                 edt.shape)
            if edt[k] <= edt[cur] + 1e-9:
                break
            best = k
        cur = best
    emax = float(edt[cur])
    # an oval section (a vessel cut obliquely in a bend) has a RIDGE of
    # equally large circles: the middle of the whole ridge it is on (the
    # ridge never crosses a waist — the circles are smaller there); sub-voxel
    rl, _n = ndimage.label(comp & (edt >= emax - h),
                           structure=np.ones((3, 3), bool))
    top = rl == rl[cur]
    w = edt[top]
    ca = float((A[top] * w).sum() / w.sum())
    cb = float((B[top] * w).sum() / w.sum())
    if move_max is not None:
        mv = float(np.hypot(ca - sa, cb - sb))
        if mv > move_max:
            ca = sa + (ca - sa) * move_max / mv
            cb = sb + (cb - sb) * move_max / mv
    return ca, cb, emax, peak, thr
