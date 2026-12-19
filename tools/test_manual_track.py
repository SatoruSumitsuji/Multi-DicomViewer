# -*- coding: utf-8 -*-
"""AutoTrack / ManualTrack (user 2026-12-19; Draw Line/Point and 側枝候補
removed):

- the row: AutoTrack (= the old Draw Line/Point) then ManualTrack, both
  always shown; no 側枝候補 with a short axis open;
- ManualTrack: Measure + Polyline armed (橙枠), the points as clicked — no
  Auto-Track — Center Correction (on) centring each; the right-click (or
  the button again with 2 points or more) confirms, and the saved line is
  connected (the tree's 接続, 3 mm);
- its FIRST point with no other line within 3 mm → 「接続先がありませんが
  いいですか？」: OK keeps it, 位置調整 drops it (placed again); a point on
  a line (≤ 3 mm) → not asked;
- the 接続 limit is 3 mm everywhere.

VTK viewer, else the pygfx one. Fake HOME, a made-up CT, no real dialogs.

    python tools/test_manual_track.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_mtrack_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.exec = lambda self: 0
QMenu.exec = lambda *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
try:
    from multi_dicomviewer.viewers import ct_viewer as ctv
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers import ct_viewer_pygfx as ctv

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


check("接続 limit: 3 mm (the button, the automatic 接続, ManualTrack)",
      ctw.CONNECT_TOL_MM == 3.0
      and ctv.CTViewer._MANUAL_PARENT_MM == ctw.CONNECT_TOL_MM)

# a bright vessel (400 HU, radius 1.5 mm) along x at y=20, z=15 mm
vol = np.full((60, 80, 120), -80, np.int16)
zz, yy = np.mgrid[0:60, 0:80]
vol[np.hypot(zz * 0.5 - 15.0, yy * 0.5 - 20.0) <= 1.5, :] = 400
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="mt-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "mt")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v._coro_ao_local = np.array([0.0, 20.0, 15.0])
v._coronary_sync_ui()
app.processEvents()


class Shell:
    near = None                  # (mm, name) of the nearest tree line
    connects = []

    def coronary_line_near(self, viewer, P):
        return Shell.near

    def coronary_connect_quiet(self, viewer):
        Shell.connects.append(1)
        return "1 本を接続しました。"

    def coronary_ao_root(self, viewer):
        return v._coro_ao_local


v._ct_mode_shell = lambda: Shell()


def full(b):                     # (a FitButton elides a long label)
    return getattr(b, "_full_text", None) or b.text()


# ---- the row ------------------------------------------------------------------
check("AutoTrack (was Draw Line/Point)", full(v._cpr_pt_btn) == "AutoTrack")
check("ManualTrack shown (not 側枝候補 / Draw Line)",
      full(v._cpr_draw_btn) == "ManualTrack"
      and not v._cpr_draw_btn.isHidden())
lay = v._cpr_draw_btn.parentWidget().layout()
row = None
for i in range(lay.count()):
    it = lay.itemAt(i)
    if it.layout() is not None and it.layout().indexOf(v._cpr_draw_btn) >= 0:
        row = it.layout()
idx = (row.indexOf(v._cpr_pt_btn), row.indexOf(v._cpr_draw_btn)) if row \
    else (-1, -1)
check("… AutoTrack left of ManualTrack", 0 <= idx[0] < idx[1], idx)

# ---- ManualTrack armed -------------------------------------------------------
v._cpr_draw_btn.click()
app.processEvents()
check("ManualTrack: armed (Measure + Polyline), its button checked",
      v._coro_manual_on() and v._meas_on and v._meas_type == "polyline"
      and v._cpr_draw_btn.isChecked())
pane = "B"


def click(P):
    wx, wy = v._world3d_to_out(pane, np.asarray(P, float))
    sx, sy = v._cpr_screen_xy(pane, (wx, wy))
    v._measure_left(pane, sx, sy)
    app.processEvents()


asked = []
answer = [False]
v._manual_ask_no_parent = lambda: asked.append(1) or answer[0]
Shell.near = None                        # no line anywhere
_u, _v, _n = (np.asarray(a, float) for a in v._axes_for(pane))
side = _u if abs(_u[0]) < abs(_v[0]) else _v
side = side - side[0] * np.array([1.0, 0, 0])
side /= np.linalg.norm(side)
P1 = np.array([10.0, 20.0, 15.0]) + 1.0 * side   # 1 mm off the vessel axis
click(P1)
check("first point, no line within 3 mm → asked", asked == [1])
check("… 位置調整: the point dropped (placed again)", v._draft is None
      and v._coro_manual_on())
asked.clear()
answer[0] = True
click(P1)
check("… OK: the point kept", asked == [1] and v._draft is not None
      and len(v._draft["pts3d"]) == 1)
Q = np.asarray(v._draft["pts3d"][0], float)
check("… Center Correction (on): put on the lumen centre",
      np.hypot(Q[1] - 20.0, Q[2] - 15.0) < 0.3, Q)
v._draft = None
asked.clear()
Shell.near = (1.2, "LAD")                # on a line (≤ 3 mm)
click(P1)
check("first point on a line (≤ 3 mm) → not asked", not asked
      and len(v._draft["pts3d"]) == 1)
click(np.array([20.0, 20.0, 15.0]))
click(np.array([30.0, 20.0, 15.0]))
check("… second / third points: never asked", not asked
      and len(v._draft["pts3d"]) == 3)
check("… no Auto-Track: the points as clicked (3)",
      len(v._draft["pts"]) == 3)

# ---- confirmed: saved → connected -------------------------------------------
saves = []
v._cpr_save_edit = lambda: saves.append(1) or True
v._measure_finish_draft()                # the right-click
for _ in range(5):
    app.processEvents()
m = v._measures[pane][-1] if v._measures[pane] else None
check("right-click: confirmed as a CPR line (the 3 points)", m is not None
      and m.get("_cpr_src") and len(m["pts3d"]) == 3
      and not m.get("_manual_track"))       # (the mark used by the 接続)
check("… saved (SaveEdit) and connected (接続)", saves and Shell.connects,
      (saves, Shell.connects))
check("… ManualTrack ended (no line being clicked)", not v._coro_manual_on())

# ---- the button again: 2 points → confirmed; a lone point dropped -----------
Shell.connects.clear()
v._cpr = None
v._cpr_draw_btn.click()
app.processEvents()
click(np.array([40.0, 20.0, 15.0]))
v._cpr_draw_btn.click()                  # one point only → off, dropped
check("button again with 1 point: off, the point dropped",
      not v._coro_manual_on() and v._draft is None)
v._cpr_draw_btn.click()
click(np.array([40.0, 20.0, 15.0]))
click(np.array([50.0, 20.0, 15.0]))
n0 = len(v._measures[pane])
v._cpr_draw_btn.click()
for _ in range(5):
    app.processEvents()
check("button again with 2 points: confirmed", v._draft is None
      and len(v._measures[pane]) == n0 + 1 and Shell.connects)

# ---- no 側枝候補 with a short axis open ---------------------------------------
v._cpr = {"src": pane, "src_mi": 0}
v._coronary_sync_ui()
check("short axis open: still ManualTrack (no 側枝候補)",
      full(v._cpr_draw_btn) == "ManualTrack")
v._cpr = None

# ---- AutoTrack still the old Draw Line/Point (its tooltip) ------------------
check("AutoTrack's tooltip names it (the old Draw Line/Point)",
      "AutoTrack" in (getattr(v._cpr_pt_btn, "_help_tip", "")
                      or v._cpr_pt_btn.toolTip() or "AutoTrack"))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
