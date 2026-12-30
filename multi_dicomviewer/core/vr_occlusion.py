"""Which coronary points are BEHIND the heart on the VR (pure numpy/scipy).

A Target set or dragged on the VR must stay on the part of the tree the
user can SEE (user 2026-12-30: dragged on the Mac, the Target jumped to the
far-side CPR line, hidden behind the heart). The heart is the solid Epi
region; a point is hidden when the way from it to the camera runs through
the heart deeper than INSET_MM — after a LIFT_MM step toward the camera
first, like the drawn tubes (a centreline a few mm inside the epicardium
still counts as seen)."""
from __future__ import annotations

import numpy as np

#: the heart's skin left out of the occluder (mm): only deeper is "heart"
INSET_MM = 2.0
#: the first step toward the camera skipped (mm) — the tubes' lift
LIFT_MM = 7.0
#: the occluder grid (mm) and the march step along the ray (mm)
GRID_MM = 2.0
STEP_MM = 1.0


def heart_grid(mask, dims, inset_mm: float = INSET_MM,
               grid_mm: float = GRID_MM):
    """The occluder of bool *mask* [z, y, x] (voxel size *dims* = sx, sy, sz
    mm, world = index × spacing): a coarse bool grid of the voxels deeper
    than *inset_mm* inside it, as a dict, or None (nothing to occlude)."""
    if mask is None:
        return None
    m = np.asarray(mask, bool)
    if m.ndim != 3 or not m.any():
        return None
    try:
        from scipy.ndimage import distance_transform_edt
    except Exception:                                    # noqa: BLE001
        return None
    sx, sy, sz = (float(d) for d in dims)
    zz, yy, xx = np.where(m)
    z0, z1 = int(zz.min()), int(zz.max()) + 1
    y0, y1 = int(yy.min()), int(yy.max()) + 1
    x0, x1 = int(xx.min()), int(xx.max()) + 1
    st = [max(1, int(round(grid_mm / s))) for s in (sz, sy, sx)]
    sub = m[z0:z1:st[0], y0:y1:st[1], x0:x1:st[2]]
    sp = (sz * st[0], sy * st[1], sx * st[2])
    inside = distance_transform_edt(np.pad(sub, 1), sampling=sp)[
        1:-1, 1:-1, 1:-1] > float(inset_mm)
    if not inside.any():
        return None
    return {"inside": inside,
            "origin": np.array([x0 * sx, y0 * sy, z0 * sz], float),  # x, y, z
            "step": np.array([sp[2], sp[1], sp[0]], float)}           # x, y, z


def hidden(grid, pts, toward, lift_mm: float = LIFT_MM,
           step_mm: float = STEP_MM) -> np.ndarray:
    """bool[N]: True where world point *pts*[i] is hidden behind the heart
    *grid* (from heart_grid) seen from direction *toward* — one unit vector
    (a parallel view) or one per point (N, 3), pointing to the camera. No
    grid → nothing hidden."""
    P = np.asarray(pts, float).reshape(-1, 3)
    out = np.zeros(len(P), bool)
    if grid is None or not len(P):
        return out
    D = np.asarray(toward, float)
    D = np.broadcast_to(D.reshape(-1, 3), P.shape).astype(float)
    n = np.linalg.norm(D, axis=1, keepdims=True)
    D = D / np.where(n < 1e-12, 1.0, n)
    ins = grid["inside"]
    o, s = grid["origin"], grid["step"]
    shape = np.array([ins.shape[2], ins.shape[1], ins.shape[0]])   # x, y, z
    span = float(np.linalg.norm(shape * s))
    lo, hi = o - 0.5 * s, o + (shape - 0.5) * s
    for t in np.arange(float(lift_mm), float(lift_mm) + span + step_mm,
                       float(step_mm)):
        Q = P + D * t
        k = np.floor((Q - o) / s + 0.5).astype(int)
        ok = np.all((Q >= lo) & (Q < hi), axis=1) & ~out
        if not ok.any():
            continue
        i = np.where(ok)[0]
        kk = np.clip(k[i], 0, shape - 1)
        hit = ins[kk[:, 2], kk[:, 1], kk[:, 0]]
        out[i[hit]] = True
    return out


def viewer_heart_grid(v):
    """The occluder of viewer *v*: its loaded Epi region (the solid LV the
    Territory is made on), cached while that region stays the same object
    (the cache keeps it, so a new region can never pass for the old one).
    None without an Epi → nothing is hidden."""
    epi = getattr(v, "_lvv_epi_model_dict", None)
    reg = epi.get("region") if isinstance(epi, dict) else None
    vol = getattr(v, "_vol", None)
    if not isinstance(reg, dict) or vol is None:
        return None
    key = (tuple(vol.shape), tuple(float(d) for d in v._dims))
    c = v.__dict__.get("_vr_heart_grid_c")
    if (c is not None and c[0] is reg and c[1] is reg.get("packed")
            and c[2] == key):
        return c[3]
    try:
        g = heart_grid(v._vr_epi_full_mask(), v._dims)
    except Exception:                                    # noqa: BLE001
        g = None
    v._vr_heart_grid_c = (reg, reg.get("packed"), key, g)
    return g
