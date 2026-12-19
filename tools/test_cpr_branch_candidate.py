# -*- coding: utf-8 -*-
"""側枝候補 on the short axis (user 2026-11-30): while a CPR line's short
axis is observed, Draw (user 2026-11-30: one Draw) does NOT leave it — the side branch's origin
and its section a little further on are clicked ON the short axis, a
right-click confirms: the candidate is saved at once as a Draw(延長) line
(serial file, 側枝抽出 pending) and registered, the short axis (and the
line being edited, its file) left exactly as they were; repeat; the same
button again ends it. Real VTK CTViewer, made-up volume, real mouse
clicks on the short-axis pane; fake HOME; no dialog pops up.

    python tools/test_cpr_branch_candidate.py
"""
import json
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
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
import multi_dicomviewer.core.bg_precompute as BG  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


class _PC:                                       # no worker process here
    def __init__(self):
        self.jobs = []

    def submit(self, vol, dims, pts):
        self.jobs.append(pts)


_pc = _PC()
BG.get_precompute = lambda: _pc

sx = sy = sz = 0.5
n = 120
vol = np.full((n, n, n), 40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(sx, sy),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=sz,
                   patient_basis=None, series_uid="branch-cand-uid")
v = ctv.CTViewer()
v.resize(1400, 800)
v.load_series(ser, "bc")
v._set_mode("3D")
v.show()
app.processEvents()
v._coronary_mode = True
p3 = [[20.0, 22.0, 18.0], [30.0, 31.0, 30.0], [40.0, 36.0, 42.0]]
pts = [tuple(map(float, v._world3d_to_out("B", np.array(q)))) for q in p3]
v._measures["B"].append({"id": 5, "type": "polyline", "pts": pts,
                         "pts3d": [list(q) for q in p3], "color": "#ffff00",
                         "_cpr_src": True})
v._enter_cpr("B", len(v._measures["B"]) - 1)
for _ in range(5):
    app.processEvents()
check("short axis open", v._cpr is not None)
cpr0 = v._cpr
src0 = [list(q) for q in v._cpr_source_measure()["pts3d"]]

# the line being edited is a tree vessel with its own file (elsewhere)
edir = tempfile.mkdtemp()
epath = os.path.join(edir, "LAD.cpr.json")
with open(epath, "w", encoding="utf-8") as f:
    f.write('{"format": "MDV-CPR", "ctrl": []}')
eraw = open(epath, encoding="utf-8").read()
v._coro_edit_vid = "lad"
v._cpr_last_path = epath
ndir = tempfile.mkdtemp()
v._cpr_next_dirs = {v._cpr_series_uid(): ndir}
reg = []
v.coronary_register_cpr = lambda data, name, path: reg.append(
    (data, name, path)) or True

# ---- Draw on the open short axis → 側枝候補, the short axis stays --
# Draw is greyed while a line is open in the short axis (user
# 2026-12-03: 側枝候補 is no longer entered from Draw); the mode itself
# is still tested, started directly
check("Draw greyed with a short axis open", not v._cpr_draw_btn.isEnabled())
v._cpr_branch_start()
v._coronary_sync_ui()
app.processEvents()
check("Draw with a short axis open: 側枝候補 on, the short axis kept",
      v._cpr_branch_on() and v._cpr is cpr0
      and not v._coronary_mpr_pending)
check("… Draw shown armed (checked)", v._cpr_draw_btn.isChecked())

cv = v.pane["A"].canvas
c1 = QPoint(int(cv.width() * 0.5) + 30, int(cv.height() * 0.5) - 20)
QTest.mouseClick(cv, Qt.MouseButton.LeftButton, pos=c1)
app.processEvents()
b = v._cpr_branch
o, u, vv, nn = (np.asarray(a, float) for a in v._cpr_frame())
check("left-click on the short axis: a candidate point ON this section",
      len(b["pts3d"]) == 1
      and abs(float((b["pts3d"][0] - o) @ nn)) < 1e-6, b["pts3d"])
check("… the edit points of the line being edited untouched",
      v._cpr_source_measure()["pts3d"] == src0)
QTest.mouseClick(cv, Qt.MouseButton.RightButton, pos=c1)
app.processEvents()
check("right-click with ONE point: not saved, the point kept (one more)",
      not reg and len(b["pts3d"]) == 1 and not os.listdir(ndir))
i0 = v._cpr["idx"]
v._cpr_set_index(v._cpr_disp(i0) + 12)             # page on
app.processEvents()
check("paging the short axis keeps 側枝候補", v._cpr_branch_on()
      and v._cpr["idx"] != i0)
c2 = QPoint(int(cv.width() * 0.5) + 45, int(cv.height() * 0.5) - 35)
QTest.mouseClick(cv, Qt.MouseButton.LeftButton, pos=c2)
app.processEvents()
poly, near, far = v._cpr_branch_section_2d()
check("second point: shown ON this section, the first off it, a line",
      len(b["pts3d"]) == 2 and len(near) == 1 and len(far) == 1
      and len(poly) == 2, (near, far))
n_meas = {k: len(v._measures[k]) for k in ("A", "B")}
check("… nothing put among the measures (the redraw crashed on it)",
      not any(m.get("_cpr_branch_draft")
              for k in ("A", "B") for m in v._measures[k]))
# user 2026-11-30: paging with 2 points set crashed (KeyError 'id' in
# _redraw_geom) — page back and forth, redraw everything
try:
    for dd in (3, -3, 5):
        v._cpr_set_index(v._cpr_disp(v._cpr["idx"]) + dd)
        app.processEvents()
    v._refresh()
    for k in ("A", "B"):
        v._redraw_geom(k)
        v._redraw_meas(k)
    app.processEvents()
    crash = None
except Exception as exc:                         # noqa: BLE001
    crash = repr(exc)
check("… paging / redrawing with the points set does not crash", crash is None
      and len(v._cpr_branch["pts3d"]) == 2
      and {k: len(v._measures[k]) for k in ("A", "B")} == n_meas, crash)
cand = [list(map(float, q)) for q in b["pts3d"]]
QTest.mouseClick(cv, Qt.MouseButton.RightButton, pos=c2)
app.processEvents()
files = sorted(os.listdir(ndir))
check("right-click: saved at once as a serial file in the Next folder",
      files == ["01.cpr.json"], files)
d = json.load(open(os.path.join(ndir, "01.cpr.json"), encoding="utf-8"))
check("… a Draw(延長) line waiting for 側枝抽出, the clicked points",
      d.get("draw_mode") == "extend" and d.get("batch_pending")
      and np.allclose(d["ctrl"], cand) and d.get("series") is not None)
check("… registered in the Coronary Tree under its serial name",
      len(reg) == 1 and reg[0][1] == "01"
      and reg[0][2] == os.path.join(ndir, "01.cpr.json"))
check("… queued for the background trace", _pc.jobs and
      np.allclose(_pc.jobs[-1], cand))
check("… the short axis and the edited line left exactly as they were",
      v._cpr is cpr0 and v._cpr_source_measure()["pts3d"] == src0
      and v._coro_edit_vid == "lad" and v._cpr_last_path == epath
      and open(epath, encoding="utf-8").read() == eraw)
check("… 側枝候補 stays on (next branch), its points cleared, draft gone",
      v._cpr_branch_on() and v._cpr_branch["pts3d"] == []
      and not any(m.get("_cpr_branch_draft") for m in v._measures["B"]))
check("right-click with no point: the usual short-axis menu answers",
      v._cpr_branch_press(False, True, 0.0, 0.0) is False)
# a second candidate → the next serial
v._cpr_branch_press(True, False, 1.0, 1.0)
v._cpr_set_index(v._cpr_disp(v._cpr["idx"]) + 8)
v._cpr_branch_press(True, False, 2.0, 2.5)
v._cpr_branch_press(False, True, 0.0, 0.0)
check("repeat: the next candidate → 02.cpr.json",
      sorted(os.listdir(ndir)) == ["01.cpr.json", "02.cpr.json"]
      and len(reg) == 2)
n_before = len(v._cpr_branch["pts3d"])
QTest.mouseClick(cv, Qt.MouseButton.LeftButton,
                 Qt.KeyboardModifier.AltModifier, c1)
app.processEvents()
check("Alt+click is not taken (the view tools): no point added",
      v._cpr_branch_on() and len(v._cpr_branch["pts3d"]) == n_before)

# ---- (user 2026-11-30) Paging works while 側枝候補 is on ------------------
v._set_tool("PAGING")
app.processEvents()
nb0 = len(v._cpr_branch["pts3d"])
i_before = v._cpr["idx"]
cp = QPoint(int(cv.width() * 0.5) - 60, int(cv.height() * 0.5))
QTest.mousePress(cv, Qt.MouseButton.LeftButton, pos=cp)
for dy in range(6, 90, 6):
    QTest.mouseMove(cv, QPoint(cp.x(), cp.y() + dy))
    app.processEvents()
QTest.mouseRelease(cv, Qt.MouseButton.LeftButton,
                   pos=QPoint(cp.x(), cp.y() + 84))
app.processEvents()
check("側枝候補 on, Paging tool: a left-DRAG pages the short axis",
      v._cpr["idx"] != i_before, (i_before, v._cpr["idx"]))
check("… and sets no point", len(v._cpr_branch["pts3d"]) == nb0
      and v._cpr_branch_on())
QTest.mouseClick(cv, Qt.MouseButton.LeftButton, pos=cp)
app.processEvents()
check("… a plain click (no drag) still sets a point on the new section",
      len(v._cpr_branch["pts3d"]) == nb0 + 1)
o2, u2, v2, n2 = (np.asarray(a, float) for a in v._cpr_frame())
check("… ON that section",
      abs(float((v._cpr_branch["pts3d"][-1] - o2) @ n2)) < 1e-6)
# the wheel pages the short axis too (user 2026-11-30): DOWN = forward
d_w = v._cpr_disp(v._cpr["idx"])
v._wheel("A", -120)                               # wheel down
app.processEvents()
d_dn = v._cpr_disp(v._cpr["idx"])
v._wheel("A", 120)                                # wheel up
app.processEvents()
check("the wheel pages the short axis: down = forward, up = back",
      d_dn == d_w + 1 and v._cpr_disp(v._cpr["idx"]) == d_w
      and v._cpr_branch_on(), (d_w, d_dn, v._cpr_disp(v._cpr["idx"])))
# (user 2026-11-30) the section paged to = the centre of the right pane:
# Paging drag, wheel, seek bar — as the edit-point ◀ ▶ / |◀ ▶| buttons
def sec_pt():
    return np.asarray(v._cpr["cl"].points[v._cpr["idx"]], float)


def centred_b():
    cam = v.pane["B"].ren.GetActiveCamera()
    fx, fy, _fz = cam.GetFocalPoint()
    return (np.allclose(v._pc["B"], sec_pt(), atol=1e-6)
            and np.allclose(v._center, sec_pt(), atol=1e-6)
            and abs(fx) < 1e-6 and abs(fy) < 1e-6)


v.pane["B"].ren.GetActiveCamera().SetFocalPoint(7.0, -4.0, 0.0)
QTest.mousePress(cv, Qt.MouseButton.LeftButton, pos=cp)
for dy in range(6, 60, 6):
    QTest.mouseMove(cv, QPoint(cp.x(), cp.y() - dy))
    app.processEvents()
QTest.mouseRelease(cv, Qt.MouseButton.LeftButton,
                   pos=QPoint(cp.x(), cp.y() - 54))
app.processEvents()
check("側枝候補: Paging drag → the right pane centred on the new section",
      centred_b(), (v._pc["B"], sec_pt()))
v.pane["B"].ren.GetActiveCamera().SetFocalPoint(7.0, -4.0, 0.0)
v._wheel("A", -120)
app.processEvents()
check("… the wheel too", centred_b())
v.pane["B"].ren.GetActiveCamera().SetFocalPoint(7.0, -4.0, 0.0)
v._cpr_slider.setValue(max(0, v._cpr_slider.value() - 7))
app.processEvents()
check("… the seek bar too", centred_b())
v.pane["B"].ren.GetActiveCamera().SetFocalPoint(7.0, -4.0, 0.0)
v._cpr_bar_step_ctrl(+1)
app.processEvents()
k_ = v._cpr_at_ctrl()
p3_ = v._cpr_ctrl_pts3d()
check("… the edit-point ▶ button (as before): on the edit point",
      k_ is not None and np.allclose(v._pc["B"], p3_[k_], atol=1e-6))
v._cpr_bar_ctrl_end(False)
app.processEvents()
k_ = v._cpr_at_ctrl()
check("… |◀ (as before)",
      k_ is not None and np.allclose(v._pc["B"], p3_[k_], atol=1e-6)
      and v._cpr_branch_on())
v._cpr_branch["pts3d"].clear()

# ---- every other CPR line on the short axis (no second extraction) -----
o3, u3, v3, n3 = (np.asarray(a, float) for a in v._cpr_frame())
X = o3 + 4.0 * u3 - 3.0 * v3                     # crosses the section here
tree_line = np.array([X - 5.0 * n3 + 0.01 * j * n3 for j in range(1001)])
v.set_coronary_overlay([
    {"vid": "d1", "name": "D1", "points": tree_line, "color": "#ff8800",
     "selected": False},
    {"vid": "lad", "name": "LAD", "points": tree_line + 2.0 * u3,
     "color": "#00ff00", "selected": False}])
app.processEvents()
oth = v._cpr_other_section_2d()
cols = [rgb for rgb, _c, _s in oth]
d1 = [e for e in oth if e[0] == (255, 136, 0)]
check("a tree line crossing the section: shown where it crosses",
      len(d1) == 1 and len(d1[0][1]) == 1
      and abs(d1[0][1][0][0] - 4.0) < 0.05
      and abs(d1[0][1][0][1] + 3.0) < 0.05, oth)
check("… with its stretch near the section (stub), in its own colour",
      d1 and d1[0][2] and len(d1[0][2][0]) >= 2)
check("… the line being edited (LAD) is not shown again",
      (0, 255, 0) not in cols, cols)
far_line = tree_line + 60.0 * u3
v.set_coronary_overlay([{"vid": "d2", "name": "D2", "points": far_line,
                         "color": "#ff8800", "selected": False}])
check("… a line crossing far outside the view is left out",
      v._cpr_other_section_2d() == [])
# user 2026-11-30: only the lines CHECKED in the Coronary Tree tab (the
# overlay, which leaves the unchecked ones out) — a session CPR line not
# in the tree is not shown
Y = o3 - 2.0 * u3 + 1.0 * v3
sl = [list(Y - 6.0 * n3), list(Y + 6.0 * n3)]
v._measures["B"].append({"id": 99, "type": "polyline", "hidden": False,
                         "pts": [v._world3d_to_out("B", np.asarray(q))
                                 for q in sl],
                         "pts3d": sl, "color": "#ffff00",
                         "_cpr_saved": "x.cpr.json"})
v.set_coronary_overlay([
    {"vid": "d1", "name": "D1", "points": tree_line, "color": "#ff8800",
     "selected": False}])
oth = v._cpr_other_section_2d()
check("only the tree's checked lines: a session line is not shown",
      [e[0] for e in oth] == [(255, 136, 0)], oth)
try:
    v._draw_cpr_ctrl_markers()
    v.pane["A"].render()
    v._refresh()
    app.processEvents()
    err = None
except Exception as exc:                         # noqa: BLE001
    err = repr(exc)
check("… drawn on the short axis without error", err is None, err)
v._measures["B"].pop()
v.set_coronary_overlay(None)

# ---- ended; leaving the short axis drops it ----
# (user 2026-12-19: the button is ManualTrack — 側枝候補 is no longer
# reachable from the row; the mode, kept, is ended directly here)
v._cpr_branch_press(True, False, 1.0, 1.0)
v._cpr_branch_cancel()
v._coronary_sync_ui()
app.processEvents()
check("ended: 側枝候補 off, the unconfirmed point dropped",
      not v._cpr_branch_on() and v._cpr is cpr0
      and not v._cpr_draw_btn.isChecked()
      and len(os.listdir(ndir)) == 2)
v._cpr_branch_start()
v._coronary_sync_ui()
v._cpr_branch_press(True, False, 1.0, 1.0)
v._cpr_set_index(v._cpr_disp(v._cpr["idx"]) + 8)
v._cpr_branch_press(True, False, 2.0, 2.0)
v._exit_cpr(keep_view=True)
v._coronary_sync_ui()
check("the short axis left: 側枝候補 gone, its draft off the map pane",
      not v._cpr_branch_on() and getattr(v, "_cpr_branch", None) is None
      and not any(m.get("_cpr_branch_draft")
                  for k in ("A", "B") for m in v._measures[k]))

src = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(
    encoding="utf-8")
check("pygfx viewer: the same press hook and short-axis markers",
      "self._cpr_branch_press(self._drag_btn == 1," in src
      and "v._cpr_branch_section_2d()" in src)
check("hint text translated", t("側枝候補：{n} 点（短軸を送って次の点・"
                                "右クリックで確定）", n=2) != "")
v.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
