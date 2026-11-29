# -*- coding: utf-8 -*-
"""全冠動脈描出 v3 (core.coronary_tracktree, the Auto-Track tree) on the
synthetic heart (tools/autotree_phantom.py, no patient data), and the
calcium-aware lumen centre of the Auto-Track (cpr_autoextend.calc_centre,
user 2026-11-29).

    PYTHONPATH=. python tools/test_coronary_tracktree.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402
from multi_dicomviewer.core.coronary_tracktree import (  # noqa: E402
    TrackTreeParams, track_coronary_tree)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        fails.append(name)


def near(P, Q, tol):
    """Share of the points of P within tol mm of the polyline points Q."""
    P = np.asarray(P, float).reshape(-1, 3)
    Q = np.asarray(Q, float).reshape(-1, 3)
    dense = [Q[0]]
    for a, b in zip(Q[:-1], Q[1:]):
        k = max(2, int(np.linalg.norm(b - a) / 0.5) + 1)
        dense.extend(np.linspace(a, b, k)[1:])
    D = np.asarray(dense)
    d = np.linalg.norm(P[:, None, :] - D[None], axis=2).min(axis=1)
    return float((d <= tol).mean())


# ---- 1. calcium-aware centre ---------------------------------------------
S = 0.25
n = 120
z, y, x = np.meshgrid(np.arange(n) * S, np.arange(64) * S, np.arange(64) * S,
                      indexing="ij")
from scipy import ndimage  # noqa: E402

vol = np.full(z.shape, 40.0, np.float32)              # soft tissue
CX = CY = 8.0
tube = (x - CX) ** 2 + (y - CY) ** 2 <= 1.5 ** 2
vol[tube] = 420.0
# a big calcified plaque on the wall (+x side) along 10 mm of the vessel,
# blurred (blooming): the bright shape is mostly calcium there
calc = ((x - (CX + 2.0)) ** 2 + (y - CY) ** 2 <= 1.8 ** 2) & (z >= 10)     & (z <= 20)
vol[calc] = 1300.0
vol = ndimage.gaussian_filter(vol, 0.6 / S)
rng = np.random.default_rng(1)
vol += rng.normal(0, 10, vol.shape).astype(np.float32)
V = ax._Vol(vol, (S, S, S))
prm = ax.ExtendParams()
on_calc = np.array([CX + 2.0, CY, 15.0])
got = ax.calc_centre(V, on_calc, np.array([0, 0, 1.0]), 420.0, 50.0, prm,
                     r=1.5)
# the lumen left beside the plaque: the tube minus the calcium (−x side)
res_c = np.array([CX - 0.75, CY, 15.0])
check("a centre on the calcium → the lumen beside it (≤ 0.6 mm)",
      got is not None and np.linalg.norm(got[0] - res_c) <= 0.6,
      None if got is None else (np.round(got[0], 2), got[1]))
check("… the calcium centre is reported",
      got is not None and abs(got[1]["calc"][0] - (CX + 2.0)) < 0.6,
      None if got is None else got[1])
check("no calcium near → unchanged (None)",
      ax.calc_centre(V, np.array([CX, CY, 40.0]), np.array([0, 0, 1.0]),
                     420.0, 50.0, prm, r=1.5) is None)


def run(rec):
    p = ax.ExtendParams(calc_recentre=rec, ask_at_fork=False)
    ctrl = np.array([[CX, CY, 2.0], [CX, CY, 6.0]])
    res = ax.extend_vessel(vol, (S, S, S), ctrl, p)
    P = res.trunk.path if res.trunk is not None else ctrl
    m = (P[:, 2] >= 11.0) & (P[:, 2] <= 19.0)
    # mean shift toward the plaque (+x) along it
    return P, (float(np.mean(P[m, 0] - CX)) if m.any() else 9.0)


P1, sh1 = run(True)
P0, sh0 = run(False)
check("Auto-Track along the plaque stays in the lumen, not on the calcium",
      sh1 <= 0.0 and P1[-1, 2] > 22.0, (round(sh1, 2), np.round(P1[-1], 1)))
# since 2026-11-29 the centre itself (the largest circle in the section's
# half-maximum outline, calcium left out) keeps off the calcium even
# without the calcium re-centring (the old centring sat ~0.9 mm on it)
check("… and so does the centre alone (calcium re-centring off)",
      sh0 <= 0.3, sh0)
print(f"   (shift toward the plaque: before {sh0:+.2f} mm, now {sh1:+.2f} mm)")

# ---- 2. the whole tree on the synthetic heart ----------------------------
from tools.autotree_phantom import PHANTOM as PH  # noqa: E402

S2 = PH["S"]
t0 = time.time()
res = track_coronary_tree(PH["vol"], (S2, S2, S2),
                          [("LM", PH["LM0"]), ("RCA", PH["RC0"])],
                          epi=PH["epi"], epi_origin_mm=(0, 0, 0),
                          apex=PH["apex"], axis_dir=(0, 0, 1))
sec = time.time() - t0
Vs = res.vessels
roles = sorted(v.role for v in Vs if v.role != "branch")
check("LM / LAD / LCX / RCA found", roles == ["LAD", "LCX", "LM", "RCA"],
      (roles, res.log.get("lines")))
by = {v.role: v for v in Vs}
from tools.autotree_phantom import lad, lcx, rca, diag, gcv, vein  # noqa: E402

if "LAD" in by:
    check("LAD followed to the apex (≥ 90 % on the vessel, ≥ 75 mm)",
          near(by["LAD"].points, lad, 1.5) >= 0.9
          and by["LAD"].length_mm >= 75, (near(by["LAD"].points, lad, 1.5),
                                          by["LAD"].length_mm))
if "LCX" in by:
    check("LCX followed past the GCV crossing to its end",
          near(by["LCX"].points, lcx, 1.5) >= 0.9
          and np.linalg.norm(by["LCX"].points[-1] - lcx[-1]) < 6.0,
          (near(by["LCX"].points, lcx, 1.5), np.round(by["LCX"].points[-1])))
if "RCA" in by:
    check("RCA followed through the faint stretch down the PD",
          near(by["RCA"].points, rca, 1.5) >= 0.9
          and by["RCA"].points[-1][2] < 52.0,
          (near(by["RCA"].points, rca, 1.5), np.round(by["RCA"].points[-1])))
br = [v for v in Vs if v.role == "branch"]
dg = [v for v in br if near(v.points, diag, 1.5) > 0.7]
check("the diagonal is a branch of the LAD",
      len(dg) == 1 and "LAD" in by and dg[0].parent == by["LAD"].key,
      [(v.parent, round(v.length_mm)) for v in br])
allp = np.vstack([v.points for v in Vs])
check("the GCV is not taken (no line along it)",
      not [v for v in Vs if near(v.points, gcv, 1.2) > 0.5])
check("the darker vein is not taken",
      not [v for v in Vs if near(v.points, vein, 1.5) > 0.5])
shz, shy, shx = np.nonzero(PH["sheet"])
shc = np.c_[shx, shy, shz] * S2
check("the plate on the LAD is not a branch",
      not [v for v in br if near(v.points, shc[::7], 1.0) > 0.5])
k = np.rint(allp / S2).astype(int)[:, ::-1]
k = np.clip(k, 0, np.array(PH["vol"].shape) - 1)
check("nothing in the LA / the RV",
      not PH["la"][k[:, 0], k[:, 1], k[:, 2]].any()
      and not PH["rv"][k[:, 0], k[:, 1], k[:, 2]].any())
check("nothing on the base cap (LA floor tube)",
      not [v for v in Vs if near(v.points, PH["captube"], 1.2) > 0.5])
check("nothing below the apex", float(allp[:, 2].min()) > PH["ZA"] - 3.0,
      float(allp[:, 2].min()))
check("every branch hangs on a line of the tree, roots are ostium roles",
      all((v.parent is not None) == (v.role not in ("LM", "RCA"))
          for v in Vs))
check("the log: method, lines, stats, params (no patient data)",
      res.log.get("method", "").startswith("auto-track")
      and len(res.log.get("lines", [])) >= 4 and "stats" in res.log
      and "params" in res.log)
check(f"done in time ({sec:.1f} s)", sec < 60.0)
r2 = track_coronary_tree(PH["vol"], (S2, S2, S2), [("LM", PH["LM0"])],
                         epi=PH["epi"], epi_origin_mm=(0, 0, 0),
                         apex=PH["apex"], axis_dir=(0, 0, 1),
                         cancel=lambda: True)
check("cancel → stop 'cancel', nothing returned",
      r2.stop == "cancel" and not r2.vessels)
r3 = track_coronary_tree(PH["vol"], (S2, S2, S2),
                         [("LM", np.array([5.0, 5.0, 120.0]))])
check("an ostium in fat → no-seed", r3.stop == "no-seed", r3.stop)
check("params: budget 240 s (the user's 2-3 min)",
      TrackTreeParams().max_seconds == 240.0)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
