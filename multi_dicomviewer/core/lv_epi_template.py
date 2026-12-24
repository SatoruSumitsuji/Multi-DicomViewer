"""Epi template — the first Epi line from the widest points (user 2026-12-23).

The user sets, on every long-axis plane of the Epi pass, the point of each wall
FARTHEST from the long axis (left and right; 6 planes → 12 points). This module
turns those points into a full MV-AoV-tent Epi border: each wall is the
TEMPLATE wall shape of its direction (the mean shape of the user's saved MV-AoV
EpiLv.json files, ``resources/lv/epi_template.json``) placed so that its widest
point is the clicked one. A wall not clicked yet is predicted — its widest
radius from a circle fitted to the clicked widest points in the short-axis
plane (≥ 3 of them), else from the template's radius ratios — so the whole
border can be shown after the first point.

Measured on the user's 27 MV-AoV cases (leave-one-out): with all 12 points,
97 % of the final Epi line lies within 4 mm of the generated one (HU-band
radial ±4 mm 89 %, ±5 mm 94 %).

Pure numpy; no Qt. Both viewers (Windows VTK / Mac pygfx) use it through
viewers.lv_epi_template_mixin.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .lv_axis import LVAxis

#: interior points of a generated wall must stay this far apical of the
#: MV-AoV point's level (mm) — as core.lv_epi_convert.TENT_GAP_MM
TENT_GAP_MM = 1.0
#: a clicked widest point: its along stays inside (U_MIN, U_MAX) · L
U_MIN, U_MAX = 0.15, 0.95
R_MIN_MM = 2.0

_TPL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                         "resources", "lv", "epi_template.json")
_cache: dict = {}


def load_template(path: str | None = None):
    """The template dict (``s`` grid + 12 ``meridians``), or None when the
    file is missing / unreadable. Cached."""
    p = path or _TPL_PATH
    if p in _cache:
        return _cache[p]
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        s = np.asarray(d["s"], float)
        mer = sorted(d["meridians"], key=lambda m: float(m["theta"]))
        tpl = {"s": s,
               "theta": np.array([float(m["theta"]) for m in mer]),
               "uk": np.array([float(m["uk"]) for m in mer]),
               "rel": np.array([float(m["rel"]) for m in mer]),
               "A": np.array([m["A"] for m in mer], float),
               "B": np.array([m["B"] for m in mer], float),
               "cases": int(d.get("cases", 0))}
        if len(mer) < 4 or tpl["A"].shape[1] != len(s):
            tpl = None
    except Exception:                                    # noqa: BLE001
        tpl = None
    _cache[p] = tpl
    return tpl


def template_at(tpl, theta_deg: float) -> dict:
    """The template wall of direction *theta_deg* (template frame), linearly
    interpolated between its meridians (periodic)."""
    th = tpl["theta"]
    n = len(th)
    x = float(theta_deg) % 360.0
    step = 360.0 / n
    i0 = int(math.floor(x / step)) % n
    i1 = (i0 + 1) % n
    f = (x - th[i0]) / step if th[i0] <= x else (x + 360.0 - th[i0]) / step
    f = min(max(f, 0.0), 1.0)
    return {k: (1.0 - f) * tpl[k][i0] + f * tpl[k][i1]
            for k in ("uk", "rel", "A", "B")}


def wall_profile(tpl, w: dict, uk: float, rk: float, u):
    """Radius (mm) of a template wall *w* (template_at) placed with its widest
    point at (*uk*, *rk*), at the normalised positions *u* (0 apex … 1
    MV-AoV point)."""
    s = tpl["s"]
    u = np.asarray(u, float)
    uk = min(max(float(uk), 1e-3), 1.0 - 1e-3)
    r = np.where(u <= uk, np.interp(u / uk, s, w["A"]),
                 np.interp((u - uk) / (1.0 - uk), s, w["B"]))
    return float(rk) * r


def _norm_deg(x) -> float:
    """*x* degrees in [0, 360), rounded (a stable dict key)."""
    v = round(float(x) % 360.0, 6)
    return 0.0 if v >= 360.0 else v


def _circle_fit(ths_deg, rs):
    t = np.radians(np.asarray(ths_deg, float))
    x, y = rs * np.cos(t), rs * np.sin(t)
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (cx, cy, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    return cx, cy, math.sqrt(max(c + cx * cx + cy * cy, 1e-6))


def _ray_circle(th_deg, cx, cy, R):
    d = np.array([math.cos(math.radians(th_deg)),
                  math.sin(math.radians(th_deg))])
    c = np.array([cx, cy])
    b = float(d @ c)
    return b + math.sqrt(max(b * b - (float(c @ c) - R * R), 0.0))


def predict_widest(tpl, thetas, clicks: dict) -> dict:
    """{theta: (uk, rk)} for every wall direction in *thetas* (template
    frame, degrees). *clicks*: {theta: (u, r_mm)} — the clicked widest points
    (u = along / L). A clicked wall keeps its point; another one gets the
    template's widest position (shifted by the clicked walls' mean offset)
    and a radius from a circle through the clicked points (≥ 3), else from
    the template's radius ratios. Empty dict when nothing is clicked."""
    if not clicks:
        return {}
    ck = {_norm_deg(k): (float(u), float(r)) for k, (u, r) in clicks.items()}
    du = float(np.mean([u - template_at(tpl, th)["uk"]
                        for th, (u, _r) in ck.items()]))
    circ = None
    if len(ck) >= 3:
        ths = np.array(list(ck))
        rs = np.array([r for _u, r in ck.values()])
        try:
            cx, cy, R = _circle_fit(ths, rs)
            # an unsound fit (points nearly on a line, axis outside) → ratios
            if math.hypot(cx, cy) < R and np.isfinite(R):
                circ = (cx, cy, R)
        except Exception:                                # noqa: BLE001
            circ = None
    scale = float(np.mean([r / max(template_at(tpl, th)["rel"], 1e-6)
                           for th, (_u, r) in ck.items()]))
    out = {}
    for th in thetas:
        th = _norm_deg(th)
        hit = next((v for k, v in ck.items()
                    if abs(((k - th + 180.0) % 360.0) - 180.0) < 1e-6), None)
        if hit is not None:
            out[th] = hit
            continue
        w = template_at(tpl, th)
        uk = min(max(float(w["uk"]) + du, U_MIN), U_MAX)
        rk = (_ray_circle(th, *circ) if circ is not None
              else scale * float(w["rel"]))
        out[th] = (uk, max(rk, R_MIN_MM))
    return out


def wall_points(tpl, theta: float, uk: float, rk: float, L: float):
    """(along_mm, radius_mm) of the editable points of one wall, apex side
    first: on the white dotted guide levels (core.lv_epi_transfer.GUIDE_FRACS
    · L, 7 per wall — as Copy Ref Epi Data); apex and the MV-AoV point
    excluded; every along < L - TENT_GAP_MM. (Measured on the user's cases:
    as close to the final line as 9-11 points spaced along the curve.)"""
    from .lv_epi_transfer import GUIDE_FRACS
    w = template_at(tpl, theta)
    u = np.asarray(GUIDE_FRACS, float)
    aa = np.minimum(u * L, L - TENT_GAP_MM)
    rr = wall_profile(tpl, w, uk, rk, aa / L)
    keep = rr > 0.3
    return aa[keep], rr[keep]


def theta_offset(axis_dir, radial0, ref_dir) -> float:
    """Degrees to ADD to a model θ (measured from *radial0*) to get the
    template θ (measured from *ref_dir* — the head direction across the
    axis). 0 when *ref_dir* is None or degenerate."""
    if ref_dir is None:
        return 0.0
    A = np.asarray(axis_dir, float)
    A = A / (np.linalg.norm(A) or 1.0)
    H = np.asarray(ref_dir, float)
    H = H - float(H @ A) * A
    if np.linalg.norm(H) < 1e-6:
        return 0.0
    H = H / np.linalg.norm(H)
    r0 = np.asarray(radial0, float)
    r0 = r0 - float(r0 @ A) * A
    r0 = r0 / (np.linalg.norm(r0) or 1.0)
    return math.degrees(math.atan2(float(np.cross(H, r0) @ A), float(H @ r0)))


#: a guide-level vertex this close (mm, along) to an edit point is left out
#: (the edit point stands for it)
EDIT_GAP_MM = 1.5


def _smooth_offsets(knots, a):
    """Radial offsets at alongs *a* from *knots* [(along, offset)] sorted by
    along: each stretch between two neighbouring knots blends with a
    smoothstep (zero slope at the knots — the template's own slope stays at
    every edit point), so an offset reaches only as far as the neighbours."""
    ka = np.array([k[0] for k in knots], float)
    kd = np.array([k[1] for k in knots], float)
    a = np.asarray(a, float)
    out = np.zeros_like(a)
    for j, x in enumerate(a):
        i = int(np.searchsorted(ka, x, side="right")) - 1
        if i < 0:
            out[j] = kd[0]
        elif i >= len(ka) - 1:
            out[j] = kd[-1]
        else:
            w = ka[i + 1] - ka[i]
            if w <= 1e-9:
                out[j] = kd[i + 1]
                continue
            u = (x - ka[i]) / w
            out[j] = kd[i] + (kd[i + 1] - kd[i]) * (u * u * (3.0 - 2.0 * u))
    return out


def plane_border(apex, axis_dir, radial0, point, phi, clicks: dict,
                 extras=(), ref_dir=None, tpl=None):
    """One plane's template Epi line with its EDIT points (user 2026-12-24):
    (N,3) world mm, MV-AoV point → wall (θ = *phi*, base → apex) → apex →
    wall (θ = phi + 180) → MV-AoV point, or None.

    *clicks*: {side: (along_mm, radius_mm)} — the two widest points (side +1
    = the θ = phi wall, -1 = the other); each wall is the template wall placed
    on its point, as build_planes. *extras*: [(side, along_mm, radius_mm)] —
    points added on the line: the wall bends to pass through each of them,
    smoothly and only between its neighbouring edit points (the widest point,
    the other added points, the apex and the MV-AoV point stay put). The edit
    points are vertices of the line (it passes through them); the rest of the
    vertices are the guide levels (wall_points)."""
    tpl = tpl or load_template()
    if tpl is None or set(clicks) != {1, -1}:
        return None
    apex = np.asarray(apex, float).reshape(3)
    point = np.asarray(point, float).reshape(3)
    ax = LVAxis.from_frame(apex, axis_dir, radial0)
    L = float((point - apex) @ ax.axis)
    if L <= 10.0:
        return None
    off = theta_offset(ax.axis, ax.radial0, ref_dir)
    e_s = np.asarray(ax.meridian_dir(float(phi)), float)
    a_hi = L - TENT_GAP_MM
    sides = []
    for s in (1, -1):
        th = _norm_deg(float(phi) + (0.0 if s > 0 else 180.0) + off)
        ca, cr = (float(v) for v in clicks[s])
        uk, rk = ca / L, cr
        w = template_at(tpl, th)
        ga, _gr = wall_points(tpl, th, uk, rk, L)
        anchors = [(min(max(ca, 0.5), a_hi), cr)]
        for es, ea, er in extras:
            if int(es) == s:
                anchors.append((min(max(float(ea), 0.5), a_hi),
                                max(float(er), 0.5)))
        anchors.sort(key=lambda q: q[0])
        aa_anc = np.array([q[0] for q in anchors])
        base_anc = wall_profile(tpl, w, uk, rk, aa_anc / L)
        knots = ([(0.0, 0.0)]
                 + [(q[0], q[1] - float(b)) for q, b in zip(anchors, base_anc)]
                 + [(L, 0.0)])
        ga = np.array([a for a in ga
                       if np.min(np.abs(aa_anc - a)) >= EDIT_GAP_MM], float)
        gr = (wall_profile(tpl, w, uk, rk, ga / L) + _smooth_offsets(knots, ga)
              if len(ga) else np.zeros(0))
        keep = gr > 0.3
        aa = np.concatenate([ga[keep], aa_anc])
        rr = np.concatenate([gr[keep], [q[1] for q in anchors]])
        o = np.argsort(aa, kind="stable")
        aa, rr = aa[o], rr[o]
        sides.append(apex + aa[:, None] * ax.axis + s * rr[:, None] * e_s)
    return np.vstack([point[None], sides[0][::-1], apex[None], sides[1],
                      point[None]])


def build_planes(apex, axis_dir, radial0, point, plane_angles, clicks: dict,
                 ref_dir=None, tpl=None) -> dict:
    """The generated Epi border of every plane: {phi: (N,3) world mm}, each
    MV-AoV point → wall (θ = phi, base → apex) → apex → wall (θ = phi+180,
    apex → base) → MV-AoV point (the tent, as core.lv_epi_convert.tent_model).

    *clicks*: {(plane_index, side): (along_mm, radius_mm)}, side +1 = the
    θ = phi wall, -1 = the θ = phi + 180 wall. Empty dict when nothing is
    clicked or the template / geometry is unusable."""
    tpl = tpl or load_template()
    if tpl is None or not clicks:
        return {}
    apex = np.asarray(apex, float).reshape(3)
    point = np.asarray(point, float).reshape(3)
    ax = LVAxis.from_frame(apex, axis_dir, radial0)
    L = float((point - apex) @ ax.axis)
    if L <= 10.0:
        return {}
    off = theta_offset(ax.axis, ax.radial0, ref_dir)
    angs = [float(p) for p in plane_angles]

    def tt(idx, side):                       # the wall's TEMPLATE θ
        th = angs[idx] + (0.0 if side > 0 else 180.0)
        return _norm_deg(th + off)

    ck = {}
    for (idx, side), (along, rad) in clicks.items():
        if 0 <= int(idx) < len(angs):
            ck[tt(int(idx), side)] = (float(along) / L, float(rad))
    if not ck:
        return {}
    walls = [(i, s) for i in range(len(angs)) for s in (1, -1)]
    pred = predict_widest(tpl, [tt(i, s) for i, s in walls], ck)
    out = {}
    for i, phi in enumerate(angs):
        e_s = np.asarray(ax.meridian_dir(phi), float)
        sides = []
        for s in (1, -1):
            uk, rk = pred[tt(i, s)]
            aa, rr = wall_points(tpl, tt(i, s), uk, rk, L)
            sides.append(apex + aa[:, None] * ax.axis
                         + s * rr[:, None] * e_s)
        out[phi % 360.0] = np.vstack([point[None], sides[0][::-1],
                                      apex[None], sides[1], point[None]])
    return out
