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

#: Center Correction of hand-set points (user 2026-12-14): HU over the
#: first tier that is reached counts as that tier — over 250 HU all as
#: 250, else (nothing over 250) over 150 HU all as 150 — so calcium
#: (~900 HU) weighs no more than the lumen: it no longer sets the
#: lumen's threshold nor is it picked as the brightest point; the
#: lumen centre is the middle of what is over the tier.
CAP_TIERS = (250.0, 150.0)


def tier_cap(values, tiers=CAP_TIERS):
    """The first tier of *tiers* that any of *values* exceeds, else
    None (nothing over the last tier)."""
    v = np.asarray(values, float)
    if not v.size:
        return None
    mx = float(np.nanmax(v))
    for t_ in tiers:
        if mx > float(t_):
            return float(t_)
    return None


def depth_run_centre(prof, S, tiers=CAP_TIERS):
    """Along a line of sight (*prof*: HU at the depths *S*, mm): the
    lumen's depth by the tiers (user 2026-12-14). The samples over the
    first tier reached are all equal (250, else 150); of their
    connected stretches the LONGEST is taken (user 2026-12-15; was: the
    one holding the brightest sample — a calcification apart from the
    lumen on the same line was taken then) — another vessel / a chamber
    on the same line is never mixed in — and its middle (the mean depth
    of its samples) is the lumen centre. Equal lengths → the one holding
    the brightest sample. A calcification beside the lumen is one
    stretch with it: the centre moves by half its width only.
    Returns (depth mm, tier) or None (nothing over the last tier)."""
    prof = np.asarray(prof, float).reshape(-1)
    S = np.asarray(S, float).reshape(-1)
    cap = tier_cap(prof, tiers)
    if cap is None or len(prof) != len(S):
        return None
    lab, n = ndimage.label(prof > cap)
    if n <= 0:
        return None
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    kb = int(lab[int(np.argmax(prof))])
    best = int(size.max())
    k = kb if kb > 0 and int(size[kb]) == best else int(np.argmax(size))
    if k <= 0:
        return None
    return float(S[lab == k].mean()), cap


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


def _cand_circles(lab, disc, A, B, h, P0, u, v, most=8):
    """The lumen candidates of one section (the 中心点補正 live view, as
    Auto-Track's): every labelled bright region inside *disc* → (centre
    3-D, r) of its largest inscribed circle; the biggest *most* of them."""
    out = []
    ks = np.unique(lab[disc])
    for k in ks[ks > 0]:
        m = (lab == k) & disc
        if int(m.sum()) < 3:
            continue
        d = ndimage.distance_transform_edt(m)
        j = np.unravel_index(int(np.argmax(d)), d.shape)
        r = float(d[j]) * h
        out.append((P0 + float(A[j]) * u + float(B[j]) * v, r))
    out.sort(key=lambda c: -c[1])
    return out[:most]


def centre_points(vol, dims, P, T, R=3.5, h=0.1, find_mm=1.5, move_max=2.5,
                  min_contrast=45.0, radius_cap=False, big_mm=3.0,
                  radii=None, climb=None, on_point=None, cap_tiers=None):
    """Every point of *P* (N, 3 world mm; tangents *T*) moved to the centre
    of ITS lumen in the section across *T* (user 2026-11-29: the lumen is
    outlined, the point goes to its centre — also a start / end / middle
    point clicked on the lumen's edge). The lumen is the one of the
    brightest voxel within *find_mm*; a point moves at most *move_max* mm
    (one value, or one per point; it also narrows the search);
    a point with no lumen round it (a faint stretch) stays. *radius_cap*:
    never farther than the lumen's radius + 0.5 mm (a point on the edge of
    its lumen reaches the centre; a bigger lumen joined at a junction does
    not pull it across). A lumen wider than *big_mm* in radius (a chamber,
    the aorta at an ostium) moves nothing. *big_mm* may be one value per
    point. *radii*: a list that gets each point's lumen radius (nan = none).
    *climb* (bool per point): that point only climbs within the lumen it
    is in (never over a waist) instead of going to the brightest lumen
    near it — for the points of a line that is on its lumen already.
    *on_point(i, rec)*: called after each point with what it looked at —
    {"P" (the point), "R" (the search radius mm), "lumen" ((centre, r) of
    the lumen's largest inscribed circle, or None), "cands" ([(centre, r)]
    of every bright region in the section disc — the lumen candidates),
    "out" (the point after)} — the 中心点補正 live view (user 2026-11-30).
    *cap_tiers* (e.g. CAP_TIERS, user 2026-12-14): the section's HU over
    the first tier reached count as that tier for the lumen's peak /
    threshold / outline (calcium no brighter than the lumen: a point
    clicked ON a calcification still finds the lumen beside it); the
    calcium itself is still left out of the circle.
    Returns (N, 3)."""
    from scipy.ndimage import map_coordinates
    P = np.asarray(P, float).reshape(-1, 3)
    T = np.asarray(T, float).reshape(-1, 3)
    if len(P) == 0:
        return P.copy()
    sx, sy, sz = (float(v) for v in dims)
    g = np.arange(-R, R + 1e-9, h)
    A, B = np.meshgrid(g, g, indexing="ij")
    disc = A * A + B * B <= R * R
    out = P.copy()
    volf = vol if vol.dtype == np.float32 else None
    big = np.broadcast_to(np.asarray(big_mm, float), (len(P),))
    mvs = np.broadcast_to(np.asarray(move_max, float), (len(P),))
    clb = np.broadcast_to(np.asarray(False if climb is None else climb,
                                     bool), (len(P),))
    pend = []                            # (i, rec) not reported yet

    def _flush():
        if on_point is not None and pend:
            i_, rec_ = pend.pop()
            rec_["out"] = out[i_].copy()
            on_point(i_, rec_)
        pend.clear()
    for i in range(len(P)):
        _flush()
        if radii is not None:
            radii.append(float("nan"))
        t = T[i] / (float(np.linalg.norm(T[i])) or 1.0)
        ref = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else \
            np.array([1.0, 0.0, 0.0])
        u = np.cross(t, ref)
        u /= float(np.linalg.norm(u)) or 1.0
        v = np.cross(t, u)
        Q = P[i] + A[..., None] * u + B[..., None] * v
        im = map_coordinates(volf if volf is not None else vol,
                             [Q[..., 2].ravel() / sz, Q[..., 1].ravel() / sy,
                              Q[..., 0].ravel() / sx],
                             order=1, mode="nearest").reshape(A.shape)
        bg = float(np.percentile(im[disc], 20))
        fm = min(find_mm, max(float(mvs[i]), 0.5))
        rec = {"P": P[i].copy(), "R": float(fm), "lumen": None}
        pend.append((i, rec))
        near = A * A + B * B <= fm * fm
        pk = float(im[near].max())
        if cap_tiers is not None:
            # the peak by the tier: calcium does not set the lumen's
            # threshold (only it would be above it) nor its HU (the
            # calcium test below then knows the calcium again); the
            # centre itself is found on the real image (it climbs)
            cap = tier_cap(im[near], cap_tiers)
            if cap is not None and cap > bg:
                pk = min(pk, cap)
        if pk - bg < min_contrast:
            continue
        lab, _n = ndimage.label(im > 0.5 * (pk + bg))
        if on_point is not None:
            rec["cands"] = _cand_circles(lab, disc, A, B, h, P[i], u, v)
        lum = float(np.median(im[lab == lab[np.unravel_index(
            int(np.argmax(np.where(near, im, -np.inf))), im.shape)]]))
        calc = calcium_mask(im, lum, bg, h)
        r = inscribed_centre(im, A, B, (0.0, 0.0), bg, lim=fm,
                             peak_r=fm, calc=calc,
                             min_contrast=min_contrast,
                             move_max=None if clb[i] else float(mvs[i]))
        if r is not None and radii is not None:
            radii[-1] = float(r[2])
        if r is not None:
            rec["lumen"] = (P[i] + float(r[0]) * u + float(r[1]) * v,
                            float(r[2]))
        if r is None or float(r[2]) > big[i]:
            continue                 # no lumen / a chamber or the aorta
        da, db = r[0], r[1]
        if radius_cap:
            lim_r = float(r[2]) + 0.5
            mv = float(np.hypot(da, db))
            if mv > lim_r:
                da, db = da * lim_r / mv, db * lim_r / mv
        out[i] = P[i] + da * u + db * v
    _flush()
    return out


def depth_peak(im_line, S, L, h=0.1, bg=None):
    """Index (i, j) of the brightest sample of a band image *im_line*
    (S along the depth line x L across it, *h* mm apart), smoothed
    (0.5 mm along, 0.3 mm across) so image noise does not pick the peak:
    the lumen's brightest point is its middle. With *bg* the peak is
    taken in the bright region (over half way from *bg* to the maximum)
    nearest to the point (S = 0) — a neighbouring vessel on the same line
    is never jumped to."""
    sm = ndimage.gaussian_filter(np.asarray(im_line, float),
                                 (0.5 / h, 0.3 / h), mode="nearest")
    if bg is not None:
        lab, n = ndimage.label(sm > 0.5 * (float(sm.max()) + float(bg)))
        if n > 1:
            S = np.asarray(S, float)
            best, bd = 0, None
            for k in range(1, n + 1):
                ii = np.nonzero(lab == k)[0]
                d = float(np.abs(S[ii]).min())
                if bd is None or d < bd:
                    best, bd = k, d
            sm = np.where(lab == best, sm, -np.inf)
    i, j = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return int(i), int(j), float(sm[i, j])


def _lumen_circle_at(sample, h, u, v, tgt, bg, pk, level, near_mm, r_max,
                     min_r, win_mm=6.0):
    """The lumen circle (centre 3-D, radius mm) containing *tgt* on its
    section (in-plane axes *u*, *v*), strict: the section is sampled
    around tgt (*win_mm* radius, *sample*(Q) → HU); the bright region
    (> bg + level (pk - bg)) holding tgt must stay inside that window (a
    chamber / the aorta / a long calcified stretch merged with it reaches
    the edge → None); its largest inscribed circle that contains tgt,
    centred within *near_mm* of it, radius in [min_r, r_max]; else None."""
    g = np.arange(-win_mm, win_mm + 1e-9, h)
    A, B = np.meshgrid(g, g, indexing="ij")
    rr = np.hypot(A, B)
    disc = rr <= win_mm
    Q = tgt + A[..., None] * u + B[..., None] * v
    im = sample(Q)
    mid = (len(g) // 2, len(g) // 2)
    thr = float(bg) + float(level) * (float(pk) - float(bg))
    lab, _n = ndimage.label((im > thr) & disc)
    k = int(lab[mid])
    if k <= 0:
        return None
    reg = lab == k
    if bool((reg & (rr >= win_mm - 1.5 * h)).any()):
        return None                          # wider than the window
    d = ndimage.distance_transform_edt(reg) * h        # mm
    if float(d.max()) > 2.0 * r_max:
        return None                          # far wider than a lumen
    ok = (d >= rr) & (rr <= near_mm) & (d <= r_max)
    if not ok.any():
        return None
    dd = np.where(ok, d, -1.0)
    j = np.unravel_index(int(np.argmax(dd)), dd.shape)
    if float(d[j]) < min_r:
        return None
    return tgt + float(A[j]) * u + float(B[j]) * v, float(d[j])


def centre_in_search(vol, dims, P, T, R=5.0, h=0.1, near_mm=1.5,
                     move_max=2.5, big_mm=3.0, min_contrast=100.0,
                     min_r=0.3, on_point=None, depth=None, lat_mm=0.8,
                     depth_origin=None, depth_half=None, circ_r_max=2.5,
                     circ_near_mm=1.5, circ_level=0.5, cap_tiers=None):
    """中心点補正 of the hand-placed points (user 2026-12-01: the logic seen
    as Auto-Track's): for every point of *P* (N, 3 world mm; tangents *T*)
    the section across its tangent is searched within Auto-Track's search
    circle (*R* mm radius); every bright region in it is a lumen candidate
    (its largest inscribed circle). The candidate taken is the one the
    point lies in — else the nearest one within *near_mm* of the point —
    and the point goes to the centre of its circle (at most *move_max* mm;
    a candidate wider than *big_mm* in radius — a chamber / the aorta —
    moves nothing; no candidate: the point stays). A candidate is a region
    at least *min_contrast* HU over the section's background with an
    inscribed radius of *min_r* mm or more (noise specks are not lumens).
    Only these points: none
    added.

    *depth* (user 2026-12-03, takes priority): the right pane's plane
    normal (3,). A point set on the right pane lies on the line across
    the short axis perpendicular to that pane's line / dotted lines (its
    viewing depth), so the point moves along THAT line (± *R* mm, a small
    sideways slack of ± *lat_mm*) to its highest-HU point (the lumen was seen on the
    right pane when the point was set, so no calcium / chamber check —
    user 2026-12-03); only a peak under *min_contrast* moves nothing. Where the pane's plane is (nearly)
    parallel to the section, the search above is used.

    Width and lumen circle (user 2026-12-04): with *depth_origin* (a point
    of the right pane's plane) and *depth_half* (half its slab thickness)
    the line is searched only between the slab faces (the dotted lines).
    The highest-HU point found there is a lumen candidate; the lumen
    circle containing it is then taken STRICTLY — the bright region
    (over *circ_level* of the way from the background to that peak) the
    point lies in, its largest inscribed circle that still contains the
    point, centred within *circ_near_mm* of it and of radius at most
    *circ_r_max* — and the point goes to that circle's centre (the lumen
    may run out of the slab width). No such circle (a chamber / calcium
    merged with it, too wide, too far): the highest-HU point itself.

    *cap_tiers* (e.g. CAP_TIERS, user 2026-12-14: Center Correction put
    a point set on the slab MIP onto a calcification): along the depth
    line the lumen is the middle of the stretch over the first tier
    reached (250, else 150 HU — all counted equal), the stretch holding
    the brightest sample (depth_run_centre), not the brightest sample;
    its circle's threshold is from that tier, not from the peak (a
    calcification no longer leaves only itself above it). In the
    search-circle mode the peak is capped the same way.
    *on_point(i, rec)* after each point: {"P", "R", "cands"
    [(centre, r)], "lumen" (centre, r) of the one taken or None, "out",
    "moved" (mm)}. Returns (N, 3)."""
    from scipy.ndimage import map_coordinates
    P = np.asarray(P, float).reshape(-1, 3)
    T = np.asarray(T, float).reshape(-1, 3)
    out = P.copy()
    if len(P) == 0:
        return out
    sx, sy, sz = (float(v) for v in dims)
    g = np.arange(-R, R + 1e-9, h)
    A, B = np.meshgrid(g, g, indexing="ij")
    disc = A * A + B * B <= R * R
    rr = np.hypot(A, B)
    near = rr <= near_mm
    mid = (len(g) // 2, len(g) // 2)
    volf = vol if vol.dtype == np.float32 else None
    for i in range(len(P)):
        t = T[i] / (float(np.linalg.norm(T[i])) or 1.0)
        ref = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else \
            np.array([1.0, 0.0, 0.0])
        u = np.cross(t, ref)
        u /= float(np.linalg.norm(u)) or 1.0
        v = np.cross(t, u)
        Q = P[i] + A[..., None] * u + B[..., None] * v
        im = map_coordinates(volf if volf is not None else vol,
                             [Q[..., 2].ravel() / sz, Q[..., 1].ravel() / sy,
                              Q[..., 0].ravel() / sx],
                             order=1, mode="nearest").reshape(A.shape)
        rec = {"P": P[i].copy(), "R": float(R), "cands": [], "lumen": None,
               "out": P[i].copy(), "moved": 0.0}
        bg = float(np.percentile(im[disc], 20))
        dvec = None
        if depth is not None:
            nb = np.asarray(depth, float).reshape(3)
            dd = nb - float(nb @ t) * t
            if float(np.linalg.norm(dd)) >= 0.3 * (
                    float(np.linalg.norm(nb)) or 1.0):
                dvec = dd / float(np.linalg.norm(dd))
        if dvec is not None:
            rec["mode"] = "depth"
            ev = np.cross(t, dvec)
            s0, s1 = -R, R
            if depth_origin is not None and depth_half is not None:
                # between the slab faces: |nb.(P + s d - pb)| <= half
                nbn = nb / (float(np.linalg.norm(nb)) or 1.0)
                k_ = float(nbn @ dvec)               # > 0 (the projection)
                e_ = float(nbn @ (P[i] - np.asarray(depth_origin, float)))
                hf = max(float(depth_half), h)
                s0, s1 = sorted(((-hf - e_) / k_, (hf - e_) / k_))
                s0, s1 = max(s0, -R), min(s1, R)
                if s1 - s0 < h:                      # the point off the slab
                    s0 = s1 = float(np.clip(0.0, s0, s1)) if s0 <= s1 \
                        else 0.0
            S = np.arange(s0, s1 + 1e-9, h) if s1 > s0 else np.array([s0])
            Lg = np.arange(-lat_mm, lat_mm + 1e-9, h)
            SS, LL = np.meshgrid(S, Lg, indexing="ij")
            Q2 = P[i] + SS[..., None] * dvec + LL[..., None] * ev
            band = map_coordinates(
                volf if volf is not None else vol,
                [Q2[..., 2].ravel() / sz, Q2[..., 1].ravel() / sy,
                 Q2[..., 0].ravel() / sx],
                order=1, mode="nearest").reshape(SS.shape)
            a_i, b_j, pk = depth_peak(band, S, Lg, h, bg)
            rec["line"] = (P[i] + S[0] * dvec, P[i] + S[-1] * dvec)
            s_tgt, l_tgt = S[a_i], Lg[b_j]
            if cap_tiers is not None:
                sm = ndimage.gaussian_filter(
                    np.asarray(band, float), (0.2 / h, 0.2 / h),
                    mode="nearest")
                jc = int(np.argmin(np.abs(Lg)))
                dr = depth_run_centre(sm[:, jc], S, cap_tiers)
                if dr is not None:
                    s_tgt, l_tgt = dr[0], 0.0
                    pk = min(pk, dr[1])      # the circle by the tier
                    rec["tier"] = dr[1]
            if pk - bg >= min_contrast:
                tgt = P[i] + s_tgt * dvec + l_tgt * ev
                rec["peak"] = tgt.copy()
                def _smp(Q):
                    return map_coordinates(
                        volf if volf is not None else vol,
                        [Q[..., 2].ravel() / sz, Q[..., 1].ravel() / sy,
                         Q[..., 0].ravel() / sx],
                        order=1, mode="nearest").reshape(Q.shape[:2])
                circ = _lumen_circle_at(_smp, h, u, v, tgt, bg, pk,
                                        circ_level, circ_near_mm,
                                        circ_r_max, min_r)
                if circ is not None:
                    cen, rad = circ
                    rec["cands"] = [(tgt.copy(), 0.3)]   # the peak (white)
                    rec["circle"] = True
                    dst = cen
                else:
                    rad = 0.4
                    dst = tgt
                out[i] = dst
                rec["out"] = dst.copy()
                rec["moved"] = float(np.linalg.norm(dst - P[i]))
                rec["lumen"] = (dst.copy(), rad)
            if on_point is not None:
                on_point(i, rec)
            continue
        pk = float(im[near].max())
        if cap_tiers is not None:
            cap = tier_cap(im[near], cap_tiers)
            if cap is not None:
                pk = min(pk, cap)
        if pk - bg >= min_contrast:
            lab, _n = ndimage.label((im > 0.5 * (pk + bg)) & disc)
            regs = []
            for k in np.unique(lab[disc]):
                if k <= 0:
                    continue
                m = lab == k
                if int(m.sum()) < 3:
                    continue
                d = ndimage.distance_transform_edt(m)
                j = np.unravel_index(int(np.argmax(d)), d.shape)
                if float(d[j]) * h < min_r:
                    continue                 # a speck of noise
                regs.append({"k": int(k), "a": float(A[j]), "b": float(B[j]),
                             "r": float(d[j]) * h,
                             "gap": float(rr[m].min())})
            take = None
            if lab[mid] > 0:
                take = next((c for c in regs if c["k"] == int(lab[mid])),
                            None)
            if take is None:
                close = [c for c in regs if c["gap"] <= near_mm]
                if close:
                    take = min(close, key=lambda c: c["gap"])
            regs.sort(key=lambda c: -c["r"])
            show = regs[:8]
            if take is not None and take not in show:
                show.append(take)
            rec["cands"] = [(P[i] + c["a"] * u + c["b"] * v, c["r"])
                            for c in show]
            if take is not None:
                rec["lumen"] = (P[i] + take["a"] * u + take["b"] * v,
                                take["r"])
                if take["r"] <= big_mm:
                    da, db = take["a"], take["b"]
                    mv = float(np.hypot(da, db))
                    if mv > move_max:
                        da, db = da * move_max / mv, db * move_max / mv
                    out[i] = P[i] + da * u + db * v
                    rec["out"] = out[i].copy()
                    rec["moved"] = float(min(mv, move_max))
        if on_point is not None:
            on_point(i, rec)
    return out
