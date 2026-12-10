"""Copy Ref Epi Data — another phase's Epi carried onto a new phase's axis
(core.lv_epi_transfer, user 2026-12-08).

Reference phase: a tent Epi on a half-ellipsoid with an ELLIPTIC cross-section
(25 × 20 mm), 8 planes, apex → MV-AoV point 38 mm up z. New phase: another
apex, the long axis tilted 12°, apex → MV-AoV point 33 mm, 6 planes, and its
θ = 0 direction turned 50° away. The carried Epi must:
- be a tent on the new axis: both ends at the new MV-AoV point, the walls
  apical of it, the new plane count;
- follow the reference surface by 按分 along the axis (L_new / L_ref) with the
  radii unchanged and the walls on their anatomical side (a copy by plane
  index would put the 25 mm wall where the 20 mm one belongs);
- have the editable wall points on the trace guide levels only (the white
  dotted lines at 1/16 … 15/16 of apex → MV-AoV point): 7 per wall, the
  same fractions as the CT viewers draw (user 2026-12-11);
- carry nothing else of the reference (no HU-done flag, Endo, volume,
  region, series identity);
- be refused for a dict with no Epi / a too-short axis; the volume-grid check
  reports a different size / spacing.

    python tools/test_lv_epi_transfer.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_dicomviewer.core import lv_epi_convert as cv  # noqa: E402
from multi_dicomviewer.core import lv_epi_transfer as tr  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel, tent_terminal_ok  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


C = np.array([60.0, 60.0, 70.0])
A_LONG, BX, BY = 45.0, 25.0, 20.0
Z = np.array([0.0, 0.0, 1.0])
apex_r = C - A_LONG * Z


def ref_radius(along, rdir):
    """Reference ellipsoid radius at *along* (from its apex, on z) in the
    unit in-plane direction *rdir*."""
    u = (along - A_LONG) / A_LONG
    f = np.sqrt(max(0.0, 1.0 - u * u))
    c, s = float(rdir[0]), float(rdir[1])
    return 1.0 / np.sqrt((c / (BX * f)) ** 2 + (s / (BY * f)) ** 2)


# Old-style trace on z (8 planes), then the tent form at the reference point.
old = LVModel(n_planes=8)
old.set_axis_from_frame(apex_r, Z, np.array([1.0, 0.0, 0.0]), which="epi")
old.set_apex_point("epi", apex_r)
oax = old.epi_axis
for phi in old.plane_angles():
    e_s = oax.meridian_dir(phi)
    pts = []
    for sgn in (1.0, -1.0):
        lvs = np.linspace(42.0, 2.0, 14) if sgn > 0 else np.linspace(2.0, 42.0, 14)
        for lv in lvs:
            pts.append(apex_r + lv * Z + sgn * ref_radius(lv, sgn * e_s) * e_s)
        if sgn > 0:
            pts.append(apex_r)
    old.set_long_axis_contour(phi, np.array(pts), which="epi")
point_r = apex_r + 38.0 * Z
ref_d, err = cv.convert(old.to_dict(), apex_r, Z, np.array([1.0, 0.0, 0.0]),
                        point_r, 8)
check("reference tent Epi built", ref_d is not None, err)
ref_d["epi_hu_done"] = True
ref_d["volume"] = {"epi_ml": 99.0}
ref_d["region"] = {"vol_shape": [140, 120, 120], "packed": "x"}
ref_d["series"] = {"patient": "X", "series_uid": "1.2.3", "series_number": "7"}
ref_d["saved_at"] = "2026-12-01"
ref_d["endo_planes"] = {"0": [[1.0, 2.0, 3.0]] * 4}
check("has_epi", tr.has_epi(ref_d) and not tr.has_epi({"kind": "mdv-lvef"}))

# New phase: apex moved, axis tilted 12° about x, L = 33 mm, θ=0 turned 50°.
tilt = np.radians(12.0)
dir_n = np.array([0.0, -np.sin(tilt), np.cos(tilt)])
apex_n = apex_r + np.array([3.0, -2.0, 4.0])
point_n = apex_n + 33.0 * dir_n
rot = tr.rotation_between(Z, dir_n)
r0 = rot @ np.array([np.cos(np.radians(50)), np.sin(np.radians(50)), 0.0])
check("rotation_between maps z onto the new axis",
      np.allclose(rot @ Z, dir_n, atol=1e-9)
      and np.allclose(rot.T @ rot, np.eye(3), atol=1e-9))
check("rotation_between: opposite directions",
      np.allclose(tr.rotation_between(Z, -Z) @ Z, -Z, atol=1e-9))

out, err = tr.transfer(ref_d, apex_n, dir_n, r0, point_n, 6)
check("transferred", out is not None, err)
check("tent + new plane count (8 → 6)", out["epi_tent"] is True
      and out["n_planes"] == 6 and len(out["epi_planes"]) == 6)
check("nothing else carried", "epi_hu_done" not in out and "volume" not in out
      and "region" not in out and "series" not in out
      and not out.get("endo_planes"))
check("copied_from: no patient identity",
      out["copied_from"]["series_number"] == "7"
      and "patient" not in str(out["copied_from"])
      and abs(out["copied_from"]["length_ratio"] - 33.0 / 38.0) < 1e-3)

m = LVModel.from_dict(out)
ax = m.epi_axis
check("new axis = new apex → new MV-AoV point",
      np.allclose(ax.apex, apex_n) and np.allclose(ax.axis, dir_n, atol=1e-9))
scale = 33.0 / 38.0
ok_ends = ok_tent = True
worst = 0.0
worst_index_copy = 0.0
for phi, P in m.epi_planes.items():
    P = np.asarray(P)
    ok_ends &= bool(np.allclose(P[0], point_n) and np.allclose(P[-1], point_n))
    inner = P[1:-1]
    ok_tent &= bool(tent_terminal_ok(ax, inner, point_n).all())
    for q in inner:
        d = q - apex_n
        a = float(d @ dir_n)
        rv = d - a * dir_n
        r = float(np.linalg.norm(rv))
        if a < 3.0 or r < 1e-6:
            continue
        back = rot.T @ (rv / r)                    # anatomical direction
        exp = ref_radius(a / scale, back)
        worst = max(worst, abs(r - exp))
        # what a copy by plane index would have expected (θ measured from r0)
        ang = np.arctan2(float(rv @ np.cross(dir_n, r0)), float(rv @ r0))
        idx = np.array([np.cos(ang), np.sin(ang), 0.0])
        worst_index_copy = max(worst_index_copy,
                               abs(r - ref_radius(a / scale, idx)))
check("both ends at the new MV-AoV point", ok_ends)
check("walls apical of the new point (tent rule)", ok_tent)
check("按分 along the axis, radii unchanged, anatomical side (< 1.5 mm)",
      worst < 1.5, f"worst {worst:.2f} mm")
check("…a copy by plane index would be off (> 2.5 mm)",
      worst_index_copy > 2.5, f"{worst_index_copy:.2f} mm")
levels = sorted(f * 33.0 for f in tr.GUIDE_FRACS)
ok_lv = True
for P in m.epi_planes.values():
    P = np.asarray(P)
    k = int(np.argmin(np.linalg.norm(P - apex_n, axis=1)))
    for wall in (P[1:k], P[k + 1:-1]):
        a = sorted(float((q - apex_n) @ dir_n) for q in wall)
        ok_lv &= len(a) == 7 and bool(np.allclose(a, levels, atol=1e-6))
check("7 points per wall, on the guide levels (1/16 … 15/16 of L)", ok_lv,
      str(len(next(iter(m.epi_planes.values())))) + " points per plane")
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(encoding="utf-8")
    check(f"{f}: the guide lines are drawn at GUIDE_FRACS",
          "for frac in " + str(tr.GUIDE_FRACS) + ":" in s)
m.build()
check("transferred model builds a closed tent surface",
      m.epi is not None and m.epi.tent is True)

# Longer new LV (按分 > 1) still reaches the new point.
point_l = apex_n + 44.0 * dir_n
out_l, err = tr.transfer(ref_d, apex_n, dir_n, r0, point_l, 8)
reach = 0.0
if out_l is not None:
    for P in out_l["epi_planes"].values():
        P = np.asarray(P)
        reach = max(reach, float(((P[1:-1] - apex_n) @ dir_n).max()))
check("longer LV: walls stretched up to the point", out_l is not None
      and reach > 40.0, f"{err} reach {reach:.1f} mm")

# Refusals
bad, why = tr.transfer(ref_d, apex_n, dir_n, r0, apex_n + 5.0 * dir_n, 6)
check("new point too close to the apex → refused", bad is None and why, why)
bad, why = tr.transfer(dict(ref_d, epi_planes={}), apex_n, dir_n, r0, point_n, 6)
check("no Epi → refused", bad is None and why, why)

# Volume-grid check
check("grid: region shape match → ''",
      tr.geometry_mismatch(ref_d, (140, 120, 120), (0.5, 0.5, 0.5)) == "")
check("grid: region shape differs",
      "size" in tr.geometry_mismatch(ref_d, (150, 120, 120), (0.5, 0.5, 0.5)))
g = {"vol_geom": {"shape": [140, 120, 120], "spacing": [0.4, 0.4, 0.5]}}
check("grid: vol_geom match → ''",
      tr.geometry_mismatch(g, (140, 120, 120), (0.4, 0.4, 0.5)) == "")
check("grid: vol_geom spacing differs",
      "spacing" in tr.geometry_mismatch(g, (140, 120, 120), (0.4, 0.4, 0.6)))
check("grid: no record → ''", tr.geometry_mismatch({}, (1, 2, 3), None) == "")

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
