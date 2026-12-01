# -*- coding: utf-8 -*-
"""RCA想定空間 + the Epi line on the MPR panes (user 2026-11-29):
- core.rca_space: the RCA's own space (the corridor round the right + the LV
  Epi shell + the ostium ball) — the RCA inside, the far left / chest wall
  outside; the dotted outline of a plane (marching squares, chained);
- 全自動抽出 v3 limits the RCA by that space (not by the LV Epi distance);
- the Auto-Track the user runs no longer stops at a fork: the straightest
  lumen goes on, the others are traced like side branches;
- the real VTK viewer: 心外膜 draws the Epi border on the MPR panes, the new
  RCA想定空間 button (right of 心外膜) draws the space dotted on the MPR
  panes and the CPR short axis; both viewers have the button.
Synthetic data (tools/autotree_phantom.py), no patient data.

    python tools/test_rca_space_guides.py
"""
import math
import os
import sys
import tempfile
import traceback

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = "windows"      # VTK needs a real GL window
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
sys.excepthook = lambda *a: traceback.print_exception(*a)
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME)
boxes = []
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: (boxes.append(a), QMessageBox.StandardButton.Ok)[1]))

from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402
from multi_dicomviewer.core.rca_space import (build_rca_space,  # noqa: E402
                                               contour_polylines, dashes)
from tools.autotree_phantom import (PHANTOM as PH, rca, lad, lcx,  # noqa: E402
                                    surf)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


S = PH["S"]
# ---- 1. the space ------------------------------------------------------------
sp = build_rca_space(PH["vol"], (S, S, S), PH["RC0"], [PH["LM0"]],
                     epi=PH["epi"], epi_origin_mm=(0, 0, 0), apex=PH["apex"],
                     axis_dir=(0, 0, 1))
check("built (corridor + shell + ostium ball)", sp is not None
      and sp.info["corridor_ml"] > 0, None if sp is None else sp.info)
check("the whole RCA (AV groove 14 mm off the LV Epi, down to the PD) is in",
      sp.inside(np.asarray(rca)).all(), sp.inside(np.asarray(rca)).mean())
far_r = surf(20, 84.0, off=60.0)            # 60 mm out on the right: no
far_l = surf(160, 70.0, off=30.0)           # left side, 30 mm out: no
low = np.array([PH["CX"] + 40, PH["CY"], PH["ZA"] - 30.0])
check("far outside / the LCA side / below the heart are out",
      not sp.inside(np.array([far_r, far_l, low])).any(),
      sp.inside(np.array([far_r, far_l, low])))
check("no Epi → no space (None)",
      build_rca_space(PH["vol"], (S, S, S), PH["RC0"], [], epi=None) is None)
pol = sp.section(np.array([50.0, 50, 84.0]), np.array([1.0, 0, 0]),
                 np.array([0.0, 1, 0]), np.array([0, 0, 1.0]))
check("a plane through it → its outline as chained polylines",
      len(pol) >= 1 and max(len(p) for p in pol) > 50, [len(p) for p in pol])
check("a plane missing it → nothing",
      sp.section(np.array([50.0, 50, 400.0]), np.array([1.0, 0, 0]),
                 np.array([0.0, 1, 0]), np.array([0, 0, 1.0])) == [])
yy, xx = np.mgrid[0:40, 0:40]
disc = (np.hypot(yy - 20, xx - 20) <= 10).astype(float)
cp = contour_polylines(disc, 0.5)
L = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in cp)
check("marching squares: one closed ring for a disc (≈ 2πr)",
      len(cp) == 1 and abs(L - 2 * math.pi * 10.5) < 4.0
      and np.allclose(cp[0][0], cp[0][-1]), (len(cp), L))
dd = dashes(cp, 1.5, 1.0)
check("dotted: dashes of 1.5 mm, gaps of 1 mm", 20 <= len(dd) <= 30
      and all(np.linalg.norm(b - a) <= 1.5 + 1e-6 for a, b in dd), len(dd))

# widened on the real case (user 2026-11-29: RCA 領域不足, LAD 近位部 / LCX
# ギリギリ): over-extraction first
from multi_dicomviewer.core.rca_space import RcaSpaceParams  # noqa: E402
from multi_dicomviewer.core.coronary_tracktree import TrackTreeParams  # noqa: E402
rp, tp = RcaSpaceParams(), TrackTreeParams()
check("RCA space widened again (chambers 35 / Epi 50 / the whole heart 20 mm,"
      " shell 15 mm, 40 mm above the base)",
      rp.rca_core_mm >= 35 and rp.rca_epi_mm >= 50 and rp.rca_heart_mm >= 20
      and rp.shell_out_mm >= 15 and rp.rca_above_base_mm >= 40
      and rp.lumen_frac <= 0.35, rp)
# no RCA space on the LV lateral wall (the LCX's): only the RCA's side
lat = surf(180, 60.0, off=5.0)               # lateral wall (LCX / OM)
inf_ = surf(-90, 60.0, off=5.0)              # inferior wall (PD)
check("the lateral wall (LCX side) is NOT in the RCA space, the inferior wall"
      " (PD) is", not sp.inside(lat)[0] and bool(sp.inside(inf_)[0]),
      (sp.inside(lat), sp.inside(inf_)))
check("LCA widened (20 mm off the Epi, free 45 mm from the ostium)",
      tp.lca_out_mm >= 20 and tp.ostium_free_mm >= 45, tp)

# ---- 2. the tree uses it for the RCA ----------------------------------------
from multi_dicomviewer.core.coronary_tracktree import (  # noqa: E402
    track_coronary_tree)

res = track_coronary_tree(PH["vol"], (S, S, S),
                          [("LM", PH["LM0"]), ("RCA", PH["RC0"])],
                          epi=PH["epi"], epi_origin_mm=(0, 0, 0),
                          apex=PH["apex"], axis_dir=(0, 0, 1))
check("全自動抽出: the RCA space is built and returned",
      getattr(res, "rca_space", None) is not None and "rca_space" in res.log)
R_ = [v for v in res.vessels if v.role == "RCA"]
check("… the RCA followed inside it (no Epi-distance stop)",
      R_ and R_[0].length_mm > 140 and res.rca_space.inside(
          R_[0].points).all(), [round(v.length_mm) for v in R_])
src = (ROOT / "multi_dicomviewer/core/coronary_tracktree.py").read_text(
    encoding="utf-8")
check("… the RCA guard is the space (outside_rca_space)",
      '"outside_rca_space"' in src and "rspace.inside(q)" in src)

# ---- 2b. the LCA space (= the LAD / LCX guard) ------------------------------
from multi_dicomviewer.core.coronary_tracktree import build_lca_space  # noqa: E402

ls_ = build_lca_space(PH["epi"], (0, 0, 0), (S, S, S), [PH["LM0"]],
                      apex=PH["apex"], axis_dir=(0, 0, 1))
check("LCA space built", ls_ is not None and ls_.info["space_ml"] > 0,
      None if ls_ is None else ls_.info)
pl_ = np.asarray(lad[1:] + lcx[1:])
check("… the LAD and LCX run inside it", ls_.inside(pl_).mean() > 0.97,
      ls_.inside(pl_).mean())
far = surf(105, 50.0, off=30.0)              # 30 mm off the Epi, far: no
deep = np.array([PH["CX"], PH["CY"], 50.0])  # the LV cavity: no
below = np.array([PH["CX"] + 30, PH["CY"], PH["ZA"] - 25.0])
check("… far off the Epi / the cavity / below the apex are out",
      not ls_.inside(np.array([far, deep, below])).any(),
      ls_.inside(np.array([far, deep, below])))
near_o = PH["LM0"] + np.array([-25.0, 0, 8.0])   # near the ostium: free
check("… round the LCA ostium the outer limit is lifted",
      bool(ls_.inside(near_o)[0]))
check("全自動抽出 returns the LCA space too",
      getattr(res, "lca_space", None) is not None and "lca_space" in res.log)
check("no Epi → no LCA space",
      build_lca_space(None, (0, 0, 0), (S, S, S), [PH["LM0"]]) is None)

# ---- 2c. a small branch from the proximal LCX (user 2026-11-29) ------------
# a thinner branch reads darker than its big parent (partial volume): it was
# stopped at once as "darker" (judged against the parent); now against its
# own first mm, and dropped as a vein only below 0.4 x the contrast
# (at 154 deg it was stopped as darker; at 160 deg its measured radius was
# under the old 0.75 mm seed limit — the tree now seeds from 0.6 mm)
_g = np.arange(-3, 4)
_G = np.stack(np.meshgrid(_g, _g, _g, indexing="ij"), -1).reshape(-1, 3)


def om_case(th0):
    v2 = PH["vol"].copy()
    om = np.asarray([surf(th0, 81.0)] + [surf(th0 + 4 + k * 0.6, z) for k, z
                                         in enumerate(np.arange(78, 40, -2.0))])
    dd = [om[0]]
    for a_, b_ in zip(om[:-1], om[1:]):
        n_ = max(int(np.linalg.norm(b_ - a_) / 0.25), 1)
        dd += [a_ + (b_ - a_) * k / n_ for k in range(1, n_ + 1)]
    rg = np.random.default_rng(5)
    for p_ in dd:
        kk = np.rint(p_ / S).astype(int)[::-1] + _G               # zyx
        kk = kk[np.linalg.norm(kk[:, ::-1] * S - p_, axis=1) <= 0.85]
        v2[kk[:, 0], kk[:, 1], kk[:, 2]] = 330.0 + rg.normal(0, 12, len(kk))
    r_ = track_coronary_tree(v2, (S, S, S),
                             [("LM", PH["LM0"]), ("RCA", PH["RC0"])],
                             epi=PH["epi"], epi_origin_mm=(0, 0, 0),
                             apex=PH["apex"], axis_dir=(0, 0, 1))

    def on_om(P_):
        d_ = np.array([np.linalg.norm(om - q, axis=1).min() for q in P_])
        return float((d_ < 1.5).mean())

    return r_, [v_ for v_ in r_.vessels if on_om(v_.points) > 0.5]


for th0 in (154.0, 160.0):
    res2, got = om_case(th0)
    check(f"the small OM from the proximal LCX ({th0:.0f} deg) is traced",
          len(got) == 1 and got[0].length_mm > 25 and got[0].role == "branch",
          [(v_.role, round(v_.length_mm)) for v_ in got])
check("… the log says why any branch was dropped",
      isinstance(res2.log.get("dropped"), list)
      and all("why" in d_ and "at" in d_ for d_ in res2.log["dropped"]))

# ---- 2d. one line per vessel (user 2026-11-29: short lines tangled) ------
# a line coming within meet_mm of another ends ON it (a junction), as the
# single Auto-Track stops at an existing CPR line; no two lines share a
# lumen past their start zones
from multi_dicomviewer.core.coronary_tracktree import _dense  # noqa: E402

res3 = track_coronary_tree(PH["vol"], (S, S, S),
                           [("LM", PH["LM0"]), ("RCA", PH["RC0"]),
                            ("LAD", lad[12]), ("LCX", lcx[8])],
                           epi=PH["epi"], epi_origin_mm=(0, 0, 0),
                           apex=PH["apex"], axis_dir=(0, 0, 1))
st3 = {(ln["role"], ln["stop"]) for ln in res3.log["lines"]}
met = [v_ for v_ in res3.vessels
       if any(ln["stop"] == "met-line" and ln["role"] == v_.role
              and abs(ln["length_mm"] - v_.length_mm) < 0.6
              for ln in res3.log["lines"])]
check("the LM's LAD meets the LAD line started further down: it ends ON it",
      len(met) >= 1 and min(float(np.linalg.norm(
          _dense([w.points for w in res3.vessels if w is not met[0]])
          - met[0].points[-1], axis=1).min()) for _ in [0]) < 0.3, st3)
shared = 0
for i_, v_ in enumerate(res3.vessels):
    P_ = v_.points
    sa_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_, axis=0), axis=1))]
    m_ = (sa_ > 8.0) & (sa_ < sa_[-1] - 3.0)
    oth = [w.points for j_, w in enumerate(res3.vessels) if j_ != i_]
    if m_.any() and oth:
        K_ = _dense(oth)
        shared += int(sum(float(np.linalg.norm(K_ - q, axis=1).min()) < 2.0
                          for q in P_[m_]))
check("… no stretch of two lines in one lumen", shared == 0, shared)

# ---- 3. forks: followed, not asked ----------------------------------------
mp = ax.manual_params()
check("the user's Auto-Track: no fork question, forks followed",
      mp.ask_at_fork is False and mp.fork_follow_straight is True)
n = 160
S2 = 0.25
z, y, x = np.meshgrid(np.arange(n) * S2, np.arange(120) * S2,
                      np.arange(120) * S2, indexing="ij")
fv = np.full(z.shape, 20.0, np.float32)
# a Y: a trunk along z, at z = 15 two equal branches ±25° in x
tr = (np.hypot(x - 15, y - 15) <= 1.4) & (z <= 15.5)
fv[tr] = 420.0
for sgn in (1, -1):
    t_ = np.clip(z - 15.0, 0, None)
    cx = 15 + sgn * t_ * math.tan(math.radians(25))
    fv[(np.hypot(x - cx, y - 15) <= 1.3) & (z >= 15)] = 420.0
fv += np.random.default_rng(2).normal(0, 10, fv.shape).astype(np.float32)
ctrl = np.array([[15.0, 15, 3.0], [15.0, 15, 7.0]])
r_old = ax.extend_vessel(fv, (S2, S2, S2), ctrl, ax.ExtendParams())
r_new = ax.extend_vessel(fv, (S2, S2, S2), ctrl, mp)
check("before: the line stopped at the fork and asked",
      r_old.stop == "fork" and len(r_old.fork) >= 2, (r_old.stop, r_old.fork))
z_new = r_new.trunk.path[-1][2] if r_new.trunk is not None else 0
check("now: it goes on past the fork + the other lumen is a branch",
      r_new.stop != "fork" and z_new > 30.0 and len(r_new.branches) >= 1,
      (r_new.stop, round(float(z_new), 1), len(r_new.branches)))
for f in ("multi_dicomviewer/viewers/cpr_mixin.py",
          "multi_dicomviewer/ui/coronary_tree_window.py"):
    check(f"{f}: runs the Auto-Track with manual_params()",
          "manual_params(" in (ROOT / f).read_text(encoding="utf-8"))

# ---- 4. the real VTK viewer --------------------------------------------------
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

m = MainWindow()
m.show()
s = LoadedSeries(modality=Modality.CT, volume=PH["vol"].astype(np.int16),
                 spacing_mm=(S, S), cine_fps=None, window=800.0, level=200.0,
                 slice_mm=S, patient_basis=None, series_uid="rs-uid")
v = ctv.CTViewer()
v.load_series(s, "r")
v._set_mode("3D")
v.setParent(m._panes[0])
v.show()
for _ in range(5):
    app.processEvents()
# an LV Epi surface for 心外膜 (the phantom's ellipsoid)
CX, CY, ZA, RE = PH["CX"], PH["CY"], PH["ZA"], PH["RE"]
ZB = 80.0
mdl = LVModel(n_planes=8)
mdl.set_axis(np.array([CX + 1.0, CY, ZB]), np.array([CX - 1.0, CY, ZB]),
             np.array([CX, CY, ZA]))
mdl.epi_tent = True


def r_of(zz):
    return RE * math.sqrt(max(0.0, 1.0 - ((zz - ZB) / (ZB - ZA)) ** 2))


for phi in mdl.plane_angles():
    ts = np.linspace(ZB - ZA, 0.0, 80)
    a_ = [mdl.axis.to_world(phi, r_of(ZA + t), t) for t in ts]
    b_ = [mdl.axis.to_world(phi + 180, r_of(ZA + t), t) for t in ts[::-1]]
    mdl.set_long_axis_contour(phi, np.asarray(a_ + b_), which="epi")
mdl.build()
v._lvv_epi_surf = mdl.epi
# the planes through the LV
v._pc["A"] = np.array([CX, CY, 60.0])
v._pc["B"] = np.array([CX, CY, 60.0])


def cells(k):
    return v.pane[k].guide_mapper.GetInput().GetNumberOfCells()


v._redraw_guides("A")
check("guides off → nothing on the MPR panes", cells("A") == 0
      and cells("B") == 0)
v._cpr_epi_show_btn.setEnabled(True)
v._cpr_epi_show_btn.click()
for _ in range(3):
    app.processEvents()
ca, cb = cells("A"), cells("B")
check("心外膜 on → the Epi border on BOTH MPR panes", ca >= 20 and cb >= 20,
      (ca, cb, boxes[-1:]))
v._cpr_epi_show_btn.click()
v._redraw_guides("A")
check("心外膜 off → gone", cells("A") == 0)
btns = [v._cpr_epi_show_btn, v._rca_space_btn]
# the CPR bar is two rows now (buttons / slider, user 2026-11-30): the
# row layout that holds the button
_top = v._cpr_epi_show_btn.parentWidget().layout()
row = next((_top.itemAt(i).layout() for i in range(_top.count())
            if _top.itemAt(i).layout() is not None
            and _top.itemAt(i).layout().indexOf(v._cpr_epi_show_btn) >= 0),
           _top)
check("RCA想定空間 sits right of 心外膜",
      row.indexOf(btns[1]) == row.indexOf(btns[0]) + 1,
      (row.indexOf(btns[0]), row.indexOf(btns[1])))
# the button builds the space from the last run's ostia + the Epi
m._autotree_epi = lambda viewer: (PH["epi"], (0.0, 0.0, 0.0), PH["apex"],
                                  np.array([0.0, 0, 1]))
v._autotree_ostia = [("LM", PH["LM0"]), ("RCA", PH["RC0"])]
v._pc["A"] = np.array([CX, CY, 84.0])
v._rca_space_btn.click()
for _ in range(3):
    app.processEvents()
check("RCA想定空間 on → built and shown (checked)",
      v._rca_space_btn.isChecked() and v._rca_space_obj() is not None,
      boxes[-1:])
check("… dotted outline on the MPR panes", cells("A") >= 30
      and cells("B") >= 30, (cells("A"), cells("B")))
v._rca_space_btn.click()
v._redraw_guides("A")
check("RCA想定空間 off → gone", cells("A") == 0
      and not v._rca_space_btn.isChecked())
# LCA想定空間: right of RCA想定空間, both at once
check("LCA想定空間 sits right of RCA想定空間",
      row.indexOf(v._lca_space_btn) == row.indexOf(v._rca_space_btn) + 1)
v._rca_space_btn.click()
n_r = cells("A")
v._lca_space_btn.click()
for _ in range(3):
    app.processEvents()
n_rl = cells("A")


def n_col(k, rgb):
    sc = v.pane[k].guide_mapper.GetInput().GetCellData().GetScalars()
    if sc is None:
        return 0
    return sum(1 for i in range(sc.GetNumberOfTuples())
               if tuple(int(c) for c in sc.GetTuple(i)[:3]) == tuple(rgb))


check("both on → the RCA (pink) AND the LCA (light blue) outlines",
      v._rca_space_btn.isChecked() and v._lca_space_btn.isChecked()
      and n_col("A", v._RCA_SPACE_RGB) > 0
      and n_col("A", v._LCA_SPACE_RGB) > 0 and n_rl > n_r,
      (n_r, n_rl, n_col("A", v._LCA_SPACE_RGB), boxes[-1:]))
v._rca_space_btn.click()
v._redraw_guides("A")
check("RCA off → the LCA space stays",
      n_col("A", v._RCA_SPACE_RGB) == 0 and n_col("A", v._LCA_SPACE_RGB) > 0)
v._lca_space_btn.click()
v._redraw_guides("A")
check("LCA off → gone", cells("A") == 0)
# no RCA ostium anywhere → a message, stays off
v._rca_space_set(None)
v._autotree_ostia = []
nb = len(boxes)
v._rca_space_btn.click()
check("no RCA ostium → message, stays off",
      len(boxes) == nb + 1 and not v._rca_space_btn.isChecked())


# the CPR short axis
class Pts:
    def __init__(self):
        self.points = np.array([[70.0, 72.0, 84.0]])
        self.tangents = np.array([[0.0, 0, 1.0]])


v._rca_space_set(sp)
v._rca_space_show = True
saved = v._cpr
v._cpr = {"idx": 0, "cl": Pts(), "u": [np.array([1.0, 0, 0])],
          "v": [np.array([0.0, 1, 0])]}
try:
    rs2 = v._cpr_rca_section_2d()
finally:
    v._cpr = saved
check("short axis: the RCA space outline of that section", len(rs2) >= 1,
      len(rs2))
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    t_ = (ROOT / "multi_dicomviewer/viewers" / f).read_text(encoding="utf-8")
    check(f"{f}: RCA想定空間 button + short axis + MPR drawing",
          'FitButton(t("RCA想定空間"))' in t_
          and "toggled.connect(self._rca_space_show_toggle)" in t_
          and "_cpr_rca_section_2d()" in t_
          and "_mpr_rca_section_out(key)" in t_
          and "_mpr_epi_section_out(key)" in t_)
    check(f"{f}: LCA想定空間 button + short axis + MPR drawing",
          'FitButton(t("LCA想定空間"))' in t_
          and "toggled.connect(self._lca_space_show_toggle)" in t_
          and "_cpr_lca_section_2d()" in t_
          and "_mpr_lca_section_out(key)" in t_)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
