# -*- coding: utf-8 -*-
"""A lumen in fat (user 2026-12-14): a faint vessel (50–100 HU) running in
the epicardial fat was not taken as lumen (Draw Point / Auto-Track stopped:
under 150 HU). Now ≥ 50 HU with all fat (< 0 HU) round it from 1 mm on is
lumen, the course followed step by step (非抽出より過抽出がまし):

- fat_islands: the faint vessel's section found; the myocardium, a sheet
  (the pericardium) and a faint patch touching the myocardium are not
- Draw Point on the faint part: accepted and traced both ways
- Draw Point on the bright part: goes on through the faint part (no
  "contrast" / "darker" stop there)
Synthetic CT, no patient data.

    python tools/test_lumen_in_fat.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


H = 0.4
NX, NY, NZ = 300, 70, 70                        # x 0–120, y / z 0–28 mm
dims = (H, H, H)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in (NZ, NY, NX)),
                         indexing="ij")
vol = np.full(zz.shape, -100.0, np.float32)             # fat
vol[yy < 6.0] = 110.0                                   # the myocardium
Y0, Z0 = 11.0, 14.0                                     # the vessel: 5 mm off
tube = (yy - Y0) ** 2 + (zz - Z0) ** 2
bright = (tube <= 1.3 ** 2) & (xx > 4.0) & (xx <= 40.0)
faint = (tube <= 0.9 ** 2) & (xx > 40.0) & (xx < 104.0)
vol[bright] = 420.0
vol[faint] = 75.0
vol[(np.abs(yy - 20.0) <= 0.3)] = 60.0                  # a sheet (pericardium)
# a faint patch touching the myocardium (not in fat): x 60–100, z 22
vol[((yy - 6.6) ** 2 + (zz - 22.0) ** 2 <= 0.9 ** 2) & (xx > 60.0)
    & (xx < 100.0)] = 75.0
vol = ndimage.gaussian_filter(vol, 0.3 / H)
vol += np.random.default_rng(7).normal(0, 12, vol.shape).astype(np.float32)
V = ax._Vol(vol, dims)
dx = np.array([1.0, 0.0, 0.0])


def off(P):
    return float(np.hypot(P[1] - Y0, P[2] - Z0))


# ---- fat_islands -------------------------------------------------------------
isl = ax.fat_islands(V, np.array([70.0, Y0 + 1.0, Z0 + 0.5]), dx, R=5.0)
check("the faint vessel in fat (75 HU): found, at its centre",
      len(isl) >= 1 and off(isl[0]["c"]) < 0.4,
      [(np.round(c["c"], 2).tolist(), round(c["r"], 2)) for c in isl])
check("… only it (not the myocardium, the sheet, the patch on the "
      "myocardium)", len(isl) == 1, len(isl))
check("the sheet alone: not a lumen",
      ax.fat_islands(V, np.array([70.0, 20.0, 14.0]), dx, R=2.0) == [])
check("the faint patch touching the myocardium: not a lumen in fat",
      ax.fat_islands(V, np.array([80.0, 6.6, 22.0]), dx, R=1.0) == [])
check("plain fat: nothing",
      ax.fat_islands(V, np.array([70.0, 15.0, 6.0]), dx, R=2.0) == [])

# ---- Draw Point on the faint part --------------------------------------------
Pf = np.array([75.0, Y0, Z0])
check("Draw Point: the faint lumen in fat is accepted (has_lumen)",
      st.has_lumen(vol, dims, Pf))
check("… the patch on the myocardium is not",
      not st.has_lumen(vol, dims, np.array([80.0, 6.6, 22.0])))
cs = st.centre_seed(vol, dims, Pf + np.array([0.0, 0.5, 0.3]))
check("… its Center Correction: the patch's middle", off(cs) < 0.4,
      round(off(cs), 2))
r = st.trace_from_seeds(vol, dims, [Pf])
L = r.lines[0].ctrl if r.lines else np.zeros((0, 3))
check("… traced both ways: from the bright part to the faint end",
      len(L) and L[:, 0].min() < 12.0 and L[:, 0].max() > 98.0,
      (r.skipped, r.lines and r.lines[0].stops,
       len(L) and (round(float(L[:, 0].min()), 1),
                   round(float(L[:, 0].max()), 1))))
check("… on the vessel all the way (< 0.8 mm)",
      len(L) and max(off(q) for q in L) < 0.8,
      len(L) and round(max(off(q) for q in L), 2))

# ---- Draw Point on the bright part --------------------------------------------
r2 = st.trace_from_seeds(vol, dims, [np.array([20.0, Y0, Z0])])
L2 = r2.lines[0].ctrl if r2.lines else np.zeros((0, 3))
check("Draw Point on the bright part: goes on through the faint part "
      "(no contrast / darker stop)",
      len(L2) and L2[:, 0].max() > 98.0,
      (r2.lines and r2.lines[0].stops, r2.log and r2.log[0].get("detail"),
       len(L2) and round(float(L2[:, 0].max()), 1)))

print("OK" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
