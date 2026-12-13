"""VR 左室 surface — pure numpy / scipy / scikit-image, for the Mac (pygfx)
viewer (Windows builds the same surface with VTK: ct_viewer._vr_terr_surface).

Same recipe as Windows so the two look alike:
  bbox → stride to a ~0.8 mm grid → gaussian σ 1.6 mm, kept at least the
  σ 0.8 mm one (a thin wall stays closed — lv_field) → iso-surface at 0.5
  (marching cubes) → smoothing (Taubin λ/μ, the numpy stand-in for VTK's
  windowed-sinc) → smooth vertex normals; a colour per vertex = the nearest
  label's RGBA, softened over ~1 mm so a territory border is a smooth line;
  alpha = min(1, max(0.15, a × 2.5)) (the usual 0.4 → opaque).
"""
from __future__ import annotations

import numpy as np

GRID_MM = 0.8
SIGMA_MM = 1.6
SMOOTH_ITERS = 30
TAUBIN_LAMBDA = 0.5
TAUBIN_MU = -0.53
# a piece of the field smaller than this share of the largest is dropped
# (a speck the thinner blur keeps from a stray voxel)
SPECK_FRAC = 0.02


def lv_field(occ, sigma, full=None, steps=(1, 1, 1), pads=(0, 0, 0)):
    """The smoothed myocardium field the VR 左室 surface is taken from (iso
    0.5): *occ* = 0/1 occupancy [z, y, x] on the surface grid (zero-padded
    ≥ 3σ), *sigma* = σ in grid voxels (z, y, x) for the 1.6 mm blur. Shared
    by the Mac and the Windows surface.

    The σ 1.6 mm blur alone stays below 0.5 across a wall thinner than
    ~2.2 mm, so a thin apex opened a hole in the surface (user 2026-12-13,
    1.8 mm at the apex tip). The field is therefore at least the σ 0.8 mm
    blur: a thick wall's boundary (0.5 for both) is where it was, a thin
    wall stays closed. That thinner blur is taken on the FULL-resolution
    box *full* (unpadded; *occ* = it every *steps* voxels, padded by *pads*
    grid voxels) and then sampled: a wall about one CT voxel thick can fall
    between the grid's samples and left a pinhole. Pieces smaller than
    SPECK_FRAC of the largest are dropped."""
    from scipy.ndimage import gaussian_filter, label
    occ = np.asarray(occ, np.float32)
    sg = tuple(float(s) for s in sigma)
    f = gaussian_filter(occ, sigma=sg, mode="constant", cval=0.0)
    if full is None:
        thin = gaussian_filter(occ, sigma=tuple(s * 0.5 for s in sg),
                               mode="constant", cval=0.0)
    else:
        kz, ky, kx = (int(k) for k in steps)
        fp = np.pad(np.asarray(full, np.float32),
                    [(int(p) * k, int(p) * k)
                     for p, k in zip(pads, (kz, ky, kx))])
        thin = gaussian_filter(
            fp, sigma=(sg[0] * kz * 0.5, sg[1] * ky * 0.5, sg[2] * kx * 0.5),
            mode="constant", cval=0.0)[::kz, ::ky, ::kx]
        del fp
        if thin.shape != f.shape:                    # (never: same samples)
            thin = gaussian_filter(occ, sigma=tuple(s * 0.5 for s in sg),
                                   mode="constant", cval=0.0)
    np.maximum(f, thin, out=f)
    del thin
    lab, n = label(f > 0.5)       # face neighbours: a corner touch is apart
    if n > 1:
        cnt = np.bincount(lab.ravel())
        cnt[0] = 0
        small = cnt < SPECK_FRAC * cnt.max()
        small[0] = False
        if small.any():
            f[small[lab]] = 0.0
    return f


def _vertex_normals(V, F):
    """Area-weighted vertex normals (unit)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.maximum(ln, 1e-12)


def _taubin(V, F, iters=SMOOTH_ITERS, lam=TAUBIN_LAMBDA, mu=TAUBIN_MU):
    """Taubin λ|μ smoothing (no shrinkage) with the uniform Laplacian."""
    from scipy.sparse import coo_matrix
    n = len(V)
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0                                   # duplicate edges → 1
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    inv = 1.0 / deg
    X = V.astype(np.float64).copy()
    for _ in range(int(iters)):
        X = X + lam * ((A @ X) * inv[:, None] - X)
        X = X + mu * ((A @ X) * inv[:, None] - X)
    return X


def lv_surface(lab, colors, dims):
    """The VR 左室 surface of territory label map *lab* (int [z, y, x], 0 =
    not myocardium) in volume mm (*dims* = (sx, sy, sz)), in the unpadded
    voxel×spacing frame. *colors*: RGBA (0-1) per label 1..N. Returns
    (positions (V, 3) float32, normals (V, 3) float32, rgba (V, 4) float32
    0-1 sRGB, indices (F, 3) uint32) or None."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    try:
        from skimage.measure import marching_cubes
    except Exception:                                    # noqa: BLE001
        return None
    lab = np.asarray(lab)
    if not colors:
        return None
    # the label box from axis projections (no full-volume np.nonzero)
    hit = [np.flatnonzero(lab.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1))]
    if any(h.size == 0 for h in hit):
        return None
    sx, sy, sz = (float(d) for d in dims)
    mg = 4
    z0, y0, x0 = (max(0, int(h[0]) - mg) for h in hit)
    z1 = min(lab.shape[0], int(hit[0][-1]) + mg + 1)
    y1 = min(lab.shape[1], int(hit[1][-1]) + mg + 1)
    x1 = min(lab.shape[2], int(hit[2][-1]) + mg + 1)
    if np.count_nonzero(lab[z0:z1, y0:y1, x0:x1]) < 27:
        return None
    # rounded like the Windows surface (0.46 mm voxels → step 2, not 1)
    kx, ky, kz = (max(1, int(round(GRID_MM / d))) for d in (sx, sy, sz))
    sub = np.ascontiguousarray(lab[z0:z1:kz, y0:y1:ky, x0:x1:kx])
    ox, oy, oz = x0 * sx, y0 * sy, z0 * sz
    sx, sy, sz = sx * kx, sy * ky, sz * kz
    # zeros all round, at least 3 sigma (user 2026-12-11: a round hole in
    # the VR 左室 — the box kept only 4 voxels (~1 mm) beyond the
    # myocardium and the smoothing mirrored at its edge, so a wall reaching
    # the box end stayed open there)
    pz, py, px = (int(np.ceil(3.0 * SIGMA_MM / d)) + 1 for d in (sz, sy, sx))
    sub = np.pad(sub, ((pz, pz), (py, py), (px, px)))
    ox, oy, oz = ox - px * sx, oy - py * sy, oz - pz * sz
    f = lv_field(sub > 0, (SIGMA_MM / sz, SIGMA_MM / sy, SIGMA_MM / sx),
                 full=lab[z0:z1, y0:y1, x0:x1] > 0, steps=(kz, ky, kx),
                 pads=(pz, py, px))
    if f.max() <= 0.5:
        return None
    try:
        verts, faces, _n, _v = marching_cubes(f, 0.5, spacing=(sz, sy, sx))
    except Exception:                                    # noqa: BLE001
        return None
    V = np.column_stack([verts[:, 2] + ox, verts[:, 1] + oy,
                         verts[:, 0] + oz])
    F = faces.astype(np.int64)
    V = _taubin(V, F)
    N = _vertex_normals(V, F)
    # outward: marching cubes on "inside = high" gives normals pointing to
    # lower values; make them point away from the inside
    probe = V + N * min(sx, sy, sz)
    ix = np.clip(np.rint((probe[:, 0] - ox) / sx).astype(int), 0,
                 sub.shape[2] - 1)
    iy = np.clip(np.rint((probe[:, 1] - oy) / sy).astype(int), 0,
                 sub.shape[1] - 1)
    iz = np.clip(np.rint((probe[:, 2] - oz) / sz).astype(int), 0,
                 sub.shape[0] - 1)
    if float(np.mean(f[iz, iy, ix] > 0.5)) > 0.5:      # pointing inward
        N = -N
        F = F[:, [0, 2, 1]]
    # colour per vertex: the nearest labelled voxel's RGBA, softened ~1 mm
    ind = distance_transform_edt(sub == 0, return_distances=False,
                                 return_indices=True)
    near = sub[ind[0], ind[1], ind[2]]
    del ind
    # sampled trilinearly at the vertex (like the Windows surface)
    coords = np.vstack([np.clip((V[:, 2] - oz) / sz, 0, sub.shape[0] - 1),
                        np.clip((V[:, 1] - oy) / sy, 0, sub.shape[1] - 1),
                        np.clip((V[:, 0] - ox) / sx, 0, sub.shape[2] - 1)])
    tab = np.zeros((256, 4), np.float64)
    tab[:, :3] = 0.6
    tab[:, 3] = 1.0
    for i, c in enumerate(colors, 1):
        if i > 255:
            break
        a = float(c[3]) if len(c) > 3 else 0.4
        tab[i] = (float(c[0]), float(c[1]), float(c[2]),
                  min(1.0, max(0.15, a * 2.5)))
    near = np.clip(near.astype(np.int64), 0, 255)
    sg = (1.0 / sz, 1.0 / sy, 1.0 / sx)
    vc = np.empty((len(V), 4), np.float64)
    from scipy.ndimage import map_coordinates
    for ch in range(4):
        fld = gaussian_filter(tab[near, ch].astype(np.float32), sigma=sg)
        vc[:, ch] = map_coordinates(fld, coords, order=1, mode="nearest")
    return (np.ascontiguousarray(V, np.float32),
            np.ascontiguousarray(N, np.float32),
            np.ascontiguousarray(np.clip(vc, 0, 1), np.float32),
            np.ascontiguousarray(F, np.uint32))
