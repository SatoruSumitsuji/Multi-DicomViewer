# -*- coding: utf-8 -*-
"""Center Correction / Draw Point with calcium (user 2026-12-14): a point set
on the slab MIP went to the calcification, not the lumen centre. Now HU
over 250 all count as 250 (none over 250: over 150 as 150):

- depth_run_centre: the middle of the stretch over the tier holding the
  brightest sample — calcium beside the lumen moves it by half its width
  only; another vessel on the line is never mixed in; 150 when nothing
  is over 250
- Draw Point's click (pick_lumen): the depth is the lumen's middle, not
  the calcification on the line of sight (in front / behind)
- Center Correction along the slab's line (centre_in_search, depth mode)
  and in the section (centre_points / recentre_points): a point ON the
  calcification goes to the lumen centre
Synthetic CT, no patient data.

    python tools/test_centre_calcium_tiers.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core import lumen_centre as lc  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- depth_run_centre --------------------------------------------------------
S = np.arange(-2.5, 2.5001, 0.1)
prof = np.full(len(S), 40.0)
prof[(S >= -1.5) & (S <= 1.5)] = 420.0                # the lumen: centre 0
prof[(S > 1.5) & (S <= 2.2)] = 950.0                  # calcium behind it
c, tier = lc.depth_run_centre(prof, S)
check("depth: lumen + calcium beside it → near the lumen centre",
      abs(c) < 0.5 and tier == 250.0, (round(c, 2), tier))
check("… the brightest (calcium) would have been 1.5+ mm off",
      abs(float(S[int(np.argmax(prof))])) > 1.5)
p2 = np.full(len(S), 40.0)
p2[(S >= -2.3) & (S <= -1.3)] = 380.0                 # another vessel
p2[(S >= 0.0) & (S <= 2.0)] = 450.0                   # the vessel shown
c2, _t = lc.depth_run_centre(p2, S)
check("depth: another vessel on the line is not mixed in",
      0.8 < c2 < 1.2, round(c2, 2))
p3 = np.full(len(S), 40.0)
p3[(S >= -0.4) & (S <= 1.0)] = 210.0                  # faint: no > 250
c3, t3 = lc.depth_run_centre(p3, S)
check("depth: nothing over 250 → the 150 tier", t3 == 150.0
      and abs(c3 - 0.3) < 0.15, (round(c3, 2), t3))
check("depth: nothing over 150 → None",
      lc.depth_run_centre(np.full(len(S), 120.0), S) is None)

# ---- a synthetic vessel with a calcification on its wall --------------------
H = 0.25
N = (64, 64, 160)                                    # z, y, x
dims = (H, H, H)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in N), indexing="ij")
Y0, Z0 = 8.0, 8.0
lumen = (yy - Y0) ** 2 + (zz - Z0) ** 2 <= 1.6 ** 2
vol = np.where(lumen, 420.0, 40.0).astype(np.float32)
calc = ((yy - (Y0 + 2.0)) ** 2 + (zz - Z0) ** 2 <= 0.7 ** 2) & \
    (xx > 15.0) & (xx < 25.0)                         # behind it (+y)
vol[calc] = 1000.0
vol = ndimage.gaussian_filter(vol, 0.3 / H).astype(np.float32)
X0 = 20.0
n_y = np.array([0.0, 1.0, 0.0])                      # line of sight = y


def off(P):
    return float(np.hypot(P[1] - Y0, P[2] - Z0))


# the slab pane's plane y = Y0 + 0.8 (its line of sight crosses the lumen
# and the calcification), clicked over the vessel
P_click = np.array([X0, Y0 + 0.8, Z0])
Q = st.pick_lumen(vol, dims, P_click, n_y, radius_mm=0.5, depth_mm=2.5)
# (the calcification touches the lumen: one stretch with it, so the middle
# moves by about half its width — the brightest point was ~2 mm off)
check("Draw Point click: the lumen's middle, not the calcification",
      Q is not None and off(Q) < 0.9, None if Q is None else round(off(Q), 2))
# (in front of it instead: the calcification at -y)
vol2 = np.where(lumen, 420.0, 40.0).astype(np.float32)
calc2 = ((yy - (Y0 - 2.0)) ** 2 + (zz - Z0) ** 2 <= 0.7 ** 2) & \
    (xx > 15.0) & (xx < 25.0)
vol2[calc2] = 1000.0
vol2 = ndimage.gaussian_filter(vol2, 0.3 / H).astype(np.float32)
Q2 = st.pick_lumen(vol2, dims, np.array([X0, Y0 - 0.8, Z0]), n_y,
                   radius_mm=0.5, depth_mm=2.5)
check("… calcification in front of it: the lumen's middle too",
      Q2 is not None and off(Q2) < 0.9,
      None if Q2 is None else round(off(Q2), 2))

# a thin vessel (r 0.7 mm, ~300 HU) clicked 0.4 mm off its centre in the
# plane (user 2026-12-14 「HU 300 なのに Track しない」: the point was put
# at the click's own spot, the vessel's edge, 70–160 HU)
thin = (yy - Y0) ** 2 + (zz - (Z0 + 4.0)) ** 2 <= 0.7 ** 2
vt = ndimage.gaussian_filter(np.where(thin, 420.0, 40.0).astype(
    np.float32), 0.3 / H).astype(np.float32)
from multi_dicomviewer.core import cpr_autoextend as _ax  # noqa: E402
Vt = _ax._Vol(vt, dims)
Pc = np.array([X0, Y0 + 1.0, Z0 + 4.0 + 0.4])
Qt = st.pick_lumen(vt, dims, Pc, n_y, radius_mm=0.5, depth_mm=2.5)
hc = float(Vt.sample(np.array([[X0, Y0, Z0 + 4.0]]))[0])
check("Draw Point click off a thin vessel's centre: the point on its "
      "lumen (not the click's own spot on its edge)",
      Qt is not None and float(Vt.sample(Qt[None])[0]) > 0.8 * hc
      and float(np.hypot(Qt[1] - Y0, Qt[2] - Z0 - 4.0)) < 0.3,
      None if Qt is None else (round(float(Vt.sample(Qt[None])[0])),
                               round(hc), Qt.round(2).tolist()))

# ---- Center Correction along the slab's line (depth mode) -------------------
T = np.array([[1.0, 0.0, 0.0]])
P_on_calc = np.array([[X0, Y0 + 2.0, Z0]])            # ON the calcification
old = lc.centre_in_search(vol, dims, P_on_calc, T, depth=n_y,
                          depth_origin=np.array([X0, Y0 + 0.8, Z0]),
                          depth_half=2.5)[0]
new = lc.centre_in_search(vol, dims, P_on_calc, T, depth=n_y,
                          depth_origin=np.array([X0, Y0 + 0.8, Z0]),
                          depth_half=2.5, cap_tiers=lc.CAP_TIERS)[0]
check("Center Correction (slab line): without tiers it stays on calcium",
      off(old) > 1.2, round(off(old), 2))
check("Center Correction (slab line): with tiers → the lumen centre",
      off(new) < 0.6, round(off(new), 2))

# ---- Center Correction in the section (centre_points) -----------------------
old_s = lc.centre_points(vol, dims, P_on_calc, T, move_max=2.5,
                         radius_cap=True)[0]
new_s = lc.centre_points(vol, dims, P_on_calc, T, move_max=2.5,
                         radius_cap=True, cap_tiers=lc.CAP_TIERS)[0]
check("Center Correction (section): with tiers → the lumen centre",
      off(new_s) < 0.6, (round(off(old_s), 2), round(off(new_s), 2)))
check("… and no worse than without", off(new_s) <= off(old_s) + 1e-6,
      (round(off(old_s), 2), round(off(new_s), 2)))
# a lumen without calcium: the same centre as before (nothing changes)
P_plain = np.array([[40.0, Y0 + 0.9, Z0 + 0.4]])
a = lc.centre_points(vol, dims, P_plain, T, radius_cap=True)[0]
b = lc.centre_points(vol, dims, P_plain, T, radius_cap=True,
                     cap_tiers=lc.CAP_TIERS)[0]
check("no calcium: the same centre with or without tiers",
      float(np.linalg.norm(a - b)) < 0.15 and off(b) < 0.35,
      (round(off(a), 2), round(off(b), 2)))

# ---- the whole Draw Point run from a click over the calcification -----------
r = st.trace_from_seeds(vol, dims, [Q if Q is not None else P_click])
check("Draw Point run: the centred point on the lumen centre",
      len(r.centred) == 1 and off(r.centred[0]) < 0.5,
      r.centred and round(off(r.centred[0]), 2))

print("OK" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
