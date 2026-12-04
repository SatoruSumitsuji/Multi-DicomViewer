"""The lumen radius along a coronary centreline, for the VR tubes (stage 2 of
the VR look upgrade, user 2026-12-04: the tubes as thick as the vessel).

At one point every ~``step`` mm the cross-section across the line is cast
with ``RAYS`` rays; along each ray the lumen ends at the half-maximum
between the vessel's own peak HU there and the background of that section
(as the lumen outline of core.lumen_centre). The section radius is the
median over the rays — a side branch or a bright neighbour on a few rays
doesn't make it bigger. Sections with no contrast lumen (a faint distal
stretch, a line off the vessel) get the radius of their neighbours along
the line; then the radii are smoothed along the line and clamped, so the
tube tapers smoothly instead of beading."""
from __future__ import annotations

import warnings

import numpy as np

#: rays per cross-section
RAYS = 16
#: how far a ray goes (mm) and its sampling step (mm)
RAY_MM = 4.5
RAY_H = 0.1
#: the peak is looked for within this of the centreline (mm)
PEAK_MM = 1.0
#: a section with less contrast than this (HU) has no lumen
MIN_CONTRAST = 80.0
#: the tube radius kept within these (mm)
R_MIN = 0.5
R_MAX = 2.8
#: smoothing along the line (mm, the half-width of the moving window)
SMOOTH_MM = 2.0


def _frames(P):
    """Unit tangent and two normals at each point of *P* (N, 3)."""
    T = np.gradient(P, axis=0) if len(P) > 1 else np.array([[0.0, 0.0, 1.0]])
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    ref = np.where(np.abs(T[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]],
                   [[1.0, 0.0, 0.0]])
    U = np.cross(T, ref)
    U /= np.maximum(np.linalg.norm(U, axis=1), 1e-9)[:, None]
    V = np.cross(T, U)
    return T, U, V


def section_radii(vol, dims, P):
    """The half-maximum lumen radius (mm) at each point of *P* (N, 3 world
    mm; *dims* = voxel size x, y, z mm; *vol* indexed [z, y, x]); nan where
    no contrast lumen was found."""
    from scipy.ndimage import map_coordinates
    P = np.asarray(P, float).reshape(-1, 3)
    n = len(P)
    if n == 0:
        return np.zeros(0)
    sx, sy, sz = (float(d) for d in dims)
    _T, U, V = _frames(P)
    ang = np.linspace(0.0, 2 * np.pi, RAYS, endpoint=False)
    rr = np.arange(0.0, RAY_MM + 1e-9, RAY_H)
    dirs = (np.cos(ang)[None, :, None] * U[:, None, :]
            + np.sin(ang)[None, :, None] * V[:, None, :])     # (n, RAYS, 3)
    Q = P[:, None, None, :] + dirs[:, :, None, :] * rr[None, None, :, None]
    im = map_coordinates(
        vol, [Q[..., 2].ravel() / sz, Q[..., 1].ravel() / sy,
              Q[..., 0].ravel() / sx],
        order=1, mode="nearest").reshape(n, RAYS, len(rr))
    k_pk = int(round(PEAK_MM / RAY_H)) + 1
    pk = im[:, :, :k_pk].max(axis=(1, 2))                       # (n,)
    bg = np.percentile(im.reshape(n, -1), 20, axis=1)           # (n,)
    thr = 0.5 * (pk + bg)
    below = im < thr[:, None, None]
    below[:, :, 0] = False                       # the centre is never the wall
    hit = below.any(axis=2)
    first = np.argmax(below, axis=2)                            # (n, RAYS)
    # sub-sample: where the profile crosses the threshold
    i1 = np.clip(first, 1, len(rr) - 1)
    a = np.take_along_axis(im, (i1 - 1)[..., None], 2)[..., 0]
    b = np.take_along_axis(im, i1[..., None], 2)[..., 0]
    f = np.clip((a - thr[:, None]) / np.maximum(a - b, 1e-6), 0.0, 1.0)
    rad = (i1 - 1 + f) * RAY_H
    rad = np.where(hit, rad, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-nan rows
        out = np.nanmedian(np.where(hit.sum(1, keepdims=True) >= RAYS // 2,
                                    rad, np.nan), axis=1)
    out[(pk - bg) < MIN_CONTRAST] = np.nan
    return out


def tube_radii(vol, dims, P, step=1.0):
    """The tube radius (mm) at every point of *P* (the tube path): measured
    every ~*step* mm along it, gaps filled from the neighbours, smoothed
    along the line, clamped to [R_MIN, R_MAX]. None when no section of the
    line has a contrast lumen (the caller keeps its fixed radius)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) < 2 or vol is None:
        return None
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] <= 1e-6:
        return None
    m = max(2, int(np.ceil(s[-1] / step)) + 1)
    sm = np.linspace(0.0, s[-1], m)
    Pm = np.stack([np.interp(sm, s, P[:, k]) for k in range(3)], axis=1)
    r = section_radii(vol, dims, Pm)
    ok = np.isfinite(r)
    if not ok.any():
        return None
    r = np.interp(sm, sm[ok], r[ok])
    # a light median (spikes from a branch / a calcified spot) then a moving
    # average SMOOTH_MM each side
    if len(r) >= 3:
        pad = np.r_[r[0], r, r[-1]]
        r = np.median(np.c_[pad[:-2], pad[1:-1], pad[2:]], axis=1)
    w = max(1, int(round(SMOOTH_MM / max(step, 1e-6))))
    if len(r) > 1:
        ker = np.ones(2 * w + 1)
        pad = np.r_[np.full(w, r[0]), r, np.full(w, r[-1])]
        r = np.convolve(pad, ker / ker.sum(), mode="valid")
    r = np.clip(r, R_MIN, R_MAX)
    return np.interp(s, sm, r)
