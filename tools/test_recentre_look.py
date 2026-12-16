# -*- coding: utf-8 -*-
"""中心点補正 shows what it looks at (user 2026-11-30, as Auto-Track): each
line's short-axis opened in turn, paged to every point, with the search
range and the lumen's inscribed circle + centre; afterwards the short-axis
is closed, the temporary line gone, the session's loaded lines back, Draw
armed again when it was. A line with unsaved edits open: no live view.

core: lumen_centre.centre_points(on_point=) reports every point.
Real VTK CTViewer on a synthetic vessel; fake tree window; no dialogs.

    python tools/test_recentre_look.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
from multi_dicomviewer.core.cpr_recentre import recentre_split  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# two straight vessels (380 HU, r 1.5 mm) in -80 HU
sx, sy, sz = 0.4, 0.4, 0.5
nz, ny, nx = 120, 150, 150
z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
X, Y, Z = x * sx, y * sy, z * sz
vol = np.full((nz, ny, nx), -80.0, np.float32)
vol[(Y - 30) ** 2 + (Z - 30) ** 2 <= 1.5 ** 2] = 380          # along x
vol[(X - 30) ** 2 + (Z - 25) ** 2 <= 1.5 ** 2] = 380          # along y
vol += np.random.default_rng(0).normal(0, 20, vol.shape).astype(np.float32)
DIMS = (sx, sy, sz)

# core: every point reported
recs = []
line1 = np.array([[10.0, 30.8, 30.0], [20.0, 30.8, 30.0], [30.0, 30.8, 30.0],
                  [40.0, 30.8, 30.0]])
recentre_split(vol, DIMS, line1, ctrl_mm=5.0,
               on_point=lambda i, r: recs.append((i, r)))
check("core: every point reported once, in order (7 after the split)",
      [i for i, _r in recs] == list(range(7)), [i for i, _r in recs])
check("… with its search radius, its lumen circle (r ≈ 1.5 mm) and the "
      "point after",
      all(r["R"] > 0 and r["lumen"] is not None
          and 0.8 < r["lumen"][1] < 2.2 and r["out"] is not None
          for _i, r in recs), [(r["R"], r["lumen"]) for _i, r in recs][:2])
check("… the lumen centre on the vessel axis (y 30)",
      all(abs(float(r["lumen"][0][1]) - 30.0) < 0.6 for _i, r in recs))

ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(0.4, 0.4), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="look-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "look")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v._coro_draw_vr_arm = True                 # (Draw Line retired 12-16: the
v._coronary_draw()                         #  VR始点 trace still arms it)
v._coro_draw_vr_arm = False
app.processEvents()
pend0 = bool(v._coronary_mpr_pending)
loaded = {"id": 991, "type": "polyline", "pts": [(0, 0), (1, 1)],
          "pts3d": [[1, 1, 1], [2, 2, 2]], "_cpr_src": True}
v._measures["B"].append(loaded)            # a line loaded in the session
snap0 = v._view_snapshot()

line2 = np.array([[30.6, 10.0, 25.0], [30.6, 25.0, 25.0], [30.6, 40.0, 25.0]])
seen = []
_atl = v._cpr_at_look_2d


def _show_rec(vid, ctrl, rec):
    v._cpr_look_show(vid, ctrl, rec)
    seen.append((vid, v._cpr is not None, _atl()))


check("begin: live view on", v._cpr_look_begin())
for vid, ln in (("l1", line1), ("l2", line2)):
    recentre_split(vol, DIMS, ln, ctrl_mm=5.0,
                   on_point=lambda i, r, _v=vid, _l=ln: _show_rec(_v, _l, r))
check("each line's short-axis open while its points are shown",
      seen and all(op for _v, op, _a in seen)
      and [s[0] for s in seen].count("l1") >= 4
      and [s[0] for s in seen].count("l2") >= 3,
      [(s[0], s[1]) for s in seen])
looks = [a for _v, _o, a in seen]
check("every point: the search range and the lumen circle + centre drawn",
      all(a is not None and a["search"][1] > 0 and a["pick"] is not None
          and 0.8 < a["pick"][1] < 2.2 for a in looks),
      [a and (a["search"], a["pick"]) for a in looks][:3])
check("… the section paged to the point (search centre on the section "
      "centre)",
      all(np.hypot(*a["search"][0]) < 0.5 for a in looks),
      [a["search"][0] for a in looks][:3])
n_tmp = sum(1 for k in ("A", "B") for m in v._measures[k]
            if m.get("_cpr_look"))
check("one temporary line at a time", n_tmp == 1, n_tmp)

# a real (curved) line: the point / lumen found on the line's own spline
# lie a little off the shown section — still drawn, projected (user
# 2026-11-30: 探索領域 / 内腔候補領域 not shown); the lumen candidates too
P_off = np.array([20.0, 30.8, 31.4])        # 1.4 mm off the section plane
rec_off = {"P": P_off, "R": 1.5,
           "lumen": (np.array([20.0, 33.5, 31.4]), 1.4),     # 2.8 mm away
           "cands": [(np.array([20.0, 33.5, 31.4]), 1.4),     # = the lumen
                     (np.array([20.0, 29.0, 31.4]), 1.0),     # within reach
                     (np.array([20.0, 25.0, 34.0]), 1.2)]}    # farther
v._cpr_look_show("l1", line1, rec_off)
a_off = v._cpr_at_look_2d()
check("a point off the section (curve): the look still drawn",
      a_off is not None and a_off["pick"] is not None, a_off)
check("… the lumen candidates: one within reach, one rejected, the lumen "
      "taken not repeated",
      a_off is not None and len(a_off["cands"]) == 1
      and len(a_off["rej"]) == 1,
      a_off and (a_off["cands"], a_off["rej"]))
_i0 = v._cpr["idx"]
v._cpr["idx"] = _i0 + 20                    # the user paged elsewhere
check("… not drawn on another section", v._cpr_at_look_2d() is None)
v._cpr["idx"] = _i0

# core: the candidates reported (two vessels 3.2 mm apart in one section)
vol2 = np.full((60, 80, 80), -80.0, np.float32)
z2, y2, x2 = np.mgrid[0:60, 0:80, 0:80].astype(np.float32)
for yc in (15.0, 18.2):
    vol2[(y2 * sy - yc) ** 2 + (z2 * sz - 15.0) ** 2 <= 1.2 ** 2] = 380
crec = []
recentre_split(vol2, DIMS, np.array([[8.0, 15.0, 15.0], [16.0, 15.0, 15.0]]),
               ctrl_mm=5.0, on_point=lambda i, r: crec.append(r))
check("core: the lumen candidates reported (both vessels in the section)",
      crec and all(len(r.get("cands") or []) >= 2 for r in crec
                   if r["lumen"] is not None),
      [len(r.get("cands") or []) for r in crec])

v._cpr_look_end()
app.processEvents()
check("end: short-axis closed, the look gone",
      v._cpr is None and getattr(v, "_cpr_at_look", None) is None
      and v._cpr_at_look_2d() is None)
check("… no temporary line left", not any(
    m.get("_cpr_look") for k in ("A", "B") for m in v._measures[k]))
check("… the line loaded in the session is back",
      any(m is loaded for m in v._measures["B"]))
check("… Draw armed again as before", bool(v._coronary_mpr_pending) == pend0
      and pend0)

# a line with unsaved edits open in the short-axis: no live view, untouched
v._coronary_draw()                         # disarm
v._cpr_apply_saved([list(q) for q in line1], None, {}, keep_view=True)
m = v._cpr_src_measure()
m["_cpr_orig_ctrl"] = [list(q) for q in line1]
m["pts3d"][1] = [20.0, 31.5, 30.0]          # an edit not saved
check("unsaved edit open: no live view, its short-axis left as it was",
      v._cpr_look_begin() is False and v._cpr is not None)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
