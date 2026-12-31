"""Epi AutoTrack guard (user 2026-12-31) — 「大外れをしない・大外れを止める」.

The Epi範囲極限 (the two points farthest from the long axis) is no longer
set; instead each AutoTrack run gets a PREDICTED Epi line of its plane and
only throws away candidates that leave it grossly — the usual tracking (the
edge followed, the points placed) is not changed:

* the predicted line = the Epi template wall of each side's direction
  (core.lv_epi_template, the mean shape of the user's MV-AoV cases), sized
  - on the first plane: by the population size (the template's widest
    radius ÷ L ÷ its direction ratio, the user's 27 cases: mean 0.349);
  - on a later plane: from the Epi lines already finished (their walls'
    widest points, as the Epi テンプレート predicts a wall not clicked);
  - while tracking: refitted to the points of the trace so far on that side
    that lie near the prior line (``FIT_GATE_MM``: a trace drifting off does
    not drag the line along), up to ``FIT_MAX_W`` of the weight once
    ``FIT_SPAN_MM`` of it is known, kept within the population range; a
    candidate near either the refitted or the prior line passes (the trace
    so far can mislead the size: a wall bulging more than the template's);
  - the trace's own points (the clicks, accepted AutoTrack points) are
    trusted: a side whose line misses one of them by more than half the
    tolerance is resized through it (a hand point is never refused or moved,
    whatever the line says);
* a candidate farther than ``TOL_MM`` (12 mm) from the line, or turning more
  than ``TURN_DEG`` (35°; basal of ``BASE_U`` + ``BASE_EXTRA_DEG``, none by
  the apex) from its direction, is not taken; when that is
  what stops the track ("guide": 予想形状から大きく外れるため停止) the trace
  goes on by hand as after any stop.

Measured on the user's 27 cases (in-sample: the template was built from
them): walking each saved Epi line (a correct trace) from one base end round
the apex to the other in AutoTrack steps, the guard would have stopped 2 of
the 332 runs (both directions of 166 planes); the correct traces lay within
3.0 mm of the line (p90), 6.3 mm (p99).

Plane coordinates (along, s): P = apex + along·axis + s·e_s; side +1 = s > 0
(the model θ = φ), −1 = s < 0 (θ = φ + 180°). Pure numpy.
"""
from __future__ import annotations

import math

import numpy as np

from . import lv_epi_template as tp

#: a candidate farther than this from the predicted line is not taken (mm)
TOL_MM = 12.0
#: … nor one turning more than this from its direction (degrees)
TURN_DEG = 35.0
#: no direction test this close to the apex (mm): the dome turns there
APEX_FREE_MM = 12.0
#: basal of this (u = along / L) the line bends toward the MV-AoV point and
#: the template's direction is less sure: TURN_DEG + BASE_EXTRA_DEG there
BASE_U = 0.70
BASE_EXTRA_DEG = 10.0
#: the population size: widest radius / (L · the direction's ratio)
POP_K = 0.349
POP_LO, POP_HI = 0.22, 0.50
#: the refit to the trace: full weight FIT_MAX_W once this much is known
FIT_SPAN_MM = 30.0
FIT_MAX_W = 0.8
#: … from the trace's points within this of the prior line only (radially,
#: mm): a trace drifting off does not drag the line along with it
FIT_GATE_MM = 6.0
#: the part of a wall (u = along / L) the refit / the trust use (the apex
#: and the base end are where the template is least sure)
FIT_U_LO, FIT_U_HI = 0.15, 0.85
#: the predicted line's samples (u from the apex to this)
CURVE_U_HI = 0.95
CURVE_N = 60


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def plane_walls(P, apex, axis_dir, e_s):
    """{side: (along (N), radius (N))} of a finished plane's border *P*
    ((N, 3) world), sorted by along, densified as the viewer draws it."""
    from .lv_measure import _cr_densify_3d
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) < 3:
        return {}
    D = _cr_densify_3d(P, per_seg=10)
    rel = D - np.asarray(apex, float).reshape(3)
    a = rel @ _unit(axis_dir)
    s = rel @ _unit(e_s)
    out = {}
    for side in (1, -1):
        m = (s * side) > 0.5
        if m.sum() < 3:
            continue
        o = np.argsort(a[m])
        out[side] = (a[m][o], np.abs(s[m][o]))
    return out


def widest_of(planes, apex, axis_dir, meridian, L, off_deg):
    """{template θ: (u, r_mm)} — the widest point of each wall of the
    finished planes *planes* ({φ: (N, 3)}); *meridian*(φ) → e_s; *off_deg*
    model θ → template θ (lv_epi_template.theta_offset)."""
    out = {}
    for k, P in (planes or {}).items():
        try:
            phi = float(k)
            W = plane_walls(P, apex, axis_dir, meridian(phi))
        except Exception:                                # noqa: BLE001
            continue
        for side, (aa, rr) in W.items():
            m = (aa > 0.05 * L) & (aa < CURVE_U_HI * L)
            if m.sum() < 3:
                continue
            i = int(np.argmax(np.where(m, rr, -1.0)))
            th = (phi + (0.0 if side > 0 else 180.0) + off_deg) % 360.0
            out[th] = (float(aa[i] / L), float(rr[i]))
    return out


class EpiGuide:
    """The predicted Epi line of one plane and the AutoTrack guard."""

    def __init__(self, tpl, L, theta_tpl: dict, prior: dict,
                 tol_mm: float = TOL_MM, turn_deg: float = TURN_DEG):
        self.tpl, self.L = tpl, float(L)
        self.tol, self.turn = float(tol_mm), float(turn_deg)
        self.w = {s: tp.template_at(tpl, theta_tpl[s]) for s in (1, -1)}
        self.uk = {s: float(prior[s][0]) for s in (1, -1)}
        self.rk0 = {s: float(prior[s][1]) for s in (1, -1)}
        self.rk = dict(self.rk0)
        self.lo = {s: POP_LO * float(self.w[s]["rel"]) * self.L
                   for s in (1, -1)}
        self.hi = {s: POP_HI * float(self.w[s]["rel"]) * self.L
                   for s in (1, -1)}
        self._build()

    # ---------------------------------------------------------------- line
    def radius(self, side, u, rk=None):
        rk = self.rk[side] if rk is None else rk
        return tp.wall_profile(self.tpl, self.w[side], self.uk[side], rk,
                               np.asarray(u, float))

    def _line(self, rk):
        u = np.linspace(0.0, CURVE_U_HI, CURVE_N)
        rp = self.radius(1, u, rk[1])
        rn = self.radius(-1, u, rk[-1])
        a = u * self.L
        return np.vstack([np.c_[a[::-1], -rn[::-1]], np.c_[a[1:], rp[1:]]])

    def _build(self):
        # the refitted line, and the prior one: the trace's part so far can
        # mislead the size (a wall bulging more than the template's near
        # the base) — a candidate near either is not a gross miss
        self.curve = self._line(self.rk)
        if not hasattr(self, "curve0"):
            self.curve0 = self._line(self.rk0)

    # ----------------------------------------------------------------- fit
    def fit(self, pts2d, trusted=()):
        """Refit each side's size to the trace so far *pts2d* ((N, 2) plane
        coordinates, in order) and pass within half the tolerance of every
        *trusted* point (the trace's own points)."""
        Q = np.asarray(pts2d, float).reshape(-1, 2)
        T = np.asarray(trusted, float).reshape(-1, 2)
        for side in (1, -1):
            rk = self.rk0[side]
            m = ((Q[:, 1] * side > 0.5) & (Q[:, 0] > FIT_U_LO * self.L)
                 & (Q[:, 0] < FIT_U_HI * self.L))
            if m.any():
                u_all = Q[:, 0] / self.L
                r0 = self.radius(side, np.clip(u_all, 0.0, 1.0),
                                 self.rk0[side])
                m &= np.abs(np.abs(Q[:, 1]) - r0) <= FIT_GATE_MM
            if m.sum() >= 2:
                u = Q[m, 0] / self.L
                pr = self.radius(side, u, 1.0)
                if float(pr @ pr) > 1e-9:
                    rfit = float(np.abs(Q[m, 1]) @ pr / float(pr @ pr))
                    span = float(Q[m, 0].max() - Q[m, 0].min())
                    w = FIT_MAX_W * min(span / FIT_SPAN_MM, 1.0)
                    rk = (1.0 - w) * rk + w * rfit
            rk = min(max(rk, self.lo[side]), self.hi[side])
            # the trace's own points are right: the last one missed → through
            mt = ((T[:, 1] * side > 0.5) & (T[:, 0] > FIT_U_LO * self.L)
                  & (T[:, 0] < FIT_U_HI * self.L)) if len(T) else []
            for q in (T[mt][::-1] if len(T) else ()):
                f = float(self.radius(side, q[0] / self.L, 1.0))
                if f > 0.2 and abs(abs(q[1]) - rk * f) > 0.5 * self.tol:
                    rk = abs(q[1]) / f
                    break
            self.rk[side] = rk
        self._build()

    # --------------------------------------------------------------- check
    def nearest(self, X):
        """(distance mm, unit tangent) of the nearest segment of the
        refitted / the prior line."""
        a = self._nearest(self.curve, X)
        b = self._nearest(self.curve0, X)
        return a if a[0] <= b[0] else b

    @staticmethod
    def _nearest(C, X):
        A, B = C[:-1], C[1:]
        AB = B - A
        ll = np.maximum((AB * AB).sum(1), 1e-12)
        f = np.clip(((np.asarray(X, float) - A) * AB).sum(1) / ll, 0.0, 1.0)
        Pn = A + f[:, None] * AB
        dd = np.linalg.norm(Pn - X, axis=1)
        i = int(np.argmin(dd))
        return float(dd[i]), _unit(AB[i])

    def check(self, X, d) -> str:
        """'' = the candidate at *X* (plane coordinates) reached in
        direction *d* is acceptable; 'far' / 'turn' = a gross miss."""
        X = np.asarray(X, float).reshape(2)
        dist, tg = self.nearest(X)
        if dist > self.tol:
            return "far"
        if float(np.linalg.norm(X)) > APEX_FREE_MM:
            lim = self.turn + (BASE_EXTRA_DEG if X[0] > BASE_U * self.L
                               else 0.0)
            c = abs(float(_unit(d) @ tg))
            if c < math.cos(math.radians(lim)):
                return "turn"
        return ""


def make_guide(tpl, L, phi, off_deg, done=None):
    """The EpiGuide of the plane at model angle *phi* (degrees): *off_deg*
    model θ → template θ; *done*: {template θ: (u, r_mm)} — the widest
    points of the walls already finished (widest_of) or None / {} (the
    population size). None without a template."""
    if tpl is None or not L or L <= 10.0:
        return None
    th = {1: (float(phi) + off_deg) % 360.0,
          -1: (float(phi) + 180.0 + off_deg) % 360.0}
    prior = {}
    pw = tp.predict_widest(tpl, [th[1], th[-1]], done) if done else {}
    for s in (1, -1):
        w = tp.template_at(tpl, th[s])
        hit = pw.get(tp._norm_deg(th[s]))
        if hit is None:
            prior[s] = (float(w["uk"]), POP_K * float(w["rel"]) * L)
        else:
            lo = POP_LO * float(w["rel"]) * L
            hi = POP_HI * float(w["rel"]) * L
            prior[s] = (float(hit[0]), min(max(float(hit[1]), lo), hi))
    return EpiGuide(tpl, L, th, prior)
