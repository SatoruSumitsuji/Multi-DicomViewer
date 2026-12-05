"""VR coronary tube geometry — pure numpy, shared by the Windows (VTK) and
the Mac (pygfx) CT viewers.

* :func:`smooth_path` — the tube path of one vessel (Catmull-Rom fill-in +
  one light 1-2-1 pass), so a hand-clicked bend is round, not a kink. The
  stored centreline is never changed; only the drawn tube follows this.
* :func:`tube_mesh` — a closed, lit tube around a path with a per-point
  radius: ring vertices on parallel-transport frames (no twisting), smooth
  normals, and round end caps (hemispheres of the end radius), so the
  断端 are round, not flat discs. Returns positions / normals / triangle
  indices ready for a GPU mesh.
"""
from __future__ import annotations

import numpy as np

#: segments longer than this (mm) are filled in along the smoothed curve
STEP_MM = 0.8
#: ring resolution (Windows: _VR_CORO_SIDES)
SIDES = 16


def smooth_path(p3, step: float = STEP_MM):
    """Tube path of one vessel: segments longer than *step* filled in along a
    Catmull-Rom curve through the points (it passes through every point, so
    the ends / junctions stay put), then one light 1-2-1 pass over the
    interior points to take out the point-to-point jitter. Returns (N, 3)."""
    P = np.asarray(p3, dtype=float).reshape(-1, 3)
    if len(P) < 3:
        return P
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = [P[0]]
    for i in range(len(P) - 1):
        p0, p1, p2, p3_ = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        n = int(np.ceil(np.linalg.norm(p2 - p1) / step))
        for k in range(1, max(n, 1) + 1):
            s = k / max(n, 1)
            s2, s3 = s * s, s * s * s
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s
                              + (2 * p0 - 5 * p1 + 4 * p2 - p3_) * s2
                              + (-p0 + 3 * p1 - 3 * p2 + p3_) * s3))
    Q = np.asarray(out)
    if len(Q) >= 3:
        Q[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
    return Q


def _dedupe(P, R):
    """Drop consecutive duplicate points (a zero-length segment has no
    direction)."""
    if len(P) < 2:
        return P, R
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    keep = np.concatenate([[True], d > 1e-6])
    return P[keep], R[keep]


def _frames(P):
    """Unit tangents + parallel-transport normals / binormals along *P*."""
    T = np.empty_like(P)
    T[1:-1] = P[2:] - P[:-2]
    T[0] = P[1] - P[0]
    T[-1] = P[-1] - P[-2]
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(T[0] @ a)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    n = np.cross(T[0], a)
    n /= np.linalg.norm(n)
    N = np.empty_like(P)
    for i, t in enumerate(T):
        n = n - t * float(n @ t)
        ln = np.linalg.norm(n)
        if ln < 1e-9:                        # tangent flipped: any normal
            n = np.cross(t, a)
            ln = np.linalg.norm(n) or 1.0
        n = n / ln
        N[i] = n
    B = np.cross(T, N)
    return T, N, B


def tube_mesh(path, radii, sides: int = SIDES, caps: bool = True):
    """Closed tube around *path* (N, 3) with per-point *radii* (N,) (or one
    float). Returns (positions (V, 3) float32, normals (V, 3) float32,
    indices (F, 3) uint32), or None if the path is too short. Triangles
    wind counter-clockwise seen from outside (outward normals)."""
    P = np.asarray(path, float).reshape(-1, 3)
    R = np.broadcast_to(np.asarray(radii, float), (len(P),)).astype(float)
    P, R = _dedupe(P, R)
    if len(P) < 2:
        return None
    T, N, B = _frames(P)
    ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    # ring directions (n_pts, sides, 3)
    D = ca[None, :, None] * N[:, None, :] + sa[None, :, None] * B[:, None, :]
    pos = [(P[:, None, :] + R[:, None, None] * D).reshape(-1, 3)]
    nor = [D.reshape(-1, 3)]
    n = len(P)
    i = np.arange(n - 1)[:, None]
    j = np.arange(sides)[None, :]
    a0 = i * sides + j
    a1 = i * sides + (j + 1) % sides
    b0 = a0 + sides
    b1 = a1 + sides
    # outward: (a0, a1, b0) is CCW from outside when going +T with D = cos N
    # + sin B (B = T × N); checked by the sign test in the unit test.
    idx = [np.stack([a0, a1, b0], -1).reshape(-1, 3),
           np.stack([a1, b1, b0], -1).reshape(-1, 3)]
    base = n * sides
    if caps:
        rings = max(3, sides // 4)
        for end, sign in ((0, -1.0), (n - 1, 1.0)):
            c, r = P[end], R[end]
            t = T[end] * sign
            prev = end * sides                   # the tube's end ring
            for k in range(1, rings + 1):
                phi = 0.5 * np.pi * k / rings
                if k < rings:
                    d = (np.cos(phi) * D[end] + np.sin(phi) * t[None, :])
                    pos.append(c + r * d)
                    nor.append(d)
                    cur = base
                    base += sides
                    q0 = prev + np.arange(sides)
                    q1 = prev + (np.arange(sides) + 1) % sides
                    r0 = cur + np.arange(sides)
                    r1 = cur + (np.arange(sides) + 1) % sides
                    if sign > 0:
                        idx += [np.stack([q0, q1, r0], -1),
                                np.stack([q1, r1, r0], -1)]
                    else:
                        idx += [np.stack([q0, r0, q1], -1),
                                np.stack([q1, r0, r1], -1)]
                    prev = cur
                else:                            # the pole
                    pos.append((c + r * t)[None, :])
                    nor.append(t[None, :])
                    pole = base
                    base += 1
                    q0 = prev + np.arange(sides)
                    q1 = prev + (np.arange(sides) + 1) % sides
                    pp = np.full(sides, pole)
                    if sign > 0:
                        idx.append(np.stack([q0, q1, pp], -1))
                    else:
                        idx.append(np.stack([q0, pp, q1], -1))
    positions = np.ascontiguousarray(np.vstack(pos), np.float32)
    normals = np.ascontiguousarray(np.vstack(nor), np.float32)
    indices = np.ascontiguousarray(np.vstack(idx), np.uint32)
    return positions, normals, indices
