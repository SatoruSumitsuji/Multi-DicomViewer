# -*- coding: utf-8 -*-
"""側枝候補 on the short axis (user 2026-11-30): while a CPR line's short
axis is observed, Draw(延長) does NOT leave it — the side branch's origin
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

# ---- Draw(延長) on the open short axis → 側枝候補, the short axis stays --
v._cpr_draw_ext_btn.click()
app.processEvents()
check("Draw(延長) with a short axis open: 側枝候補 on, the short axis kept",
      v._cpr_branch_on() and v._cpr is cpr0
      and not v._coronary_mpr_pending)
check("… Draw(延長) shown armed (checked)", v._cpr_draw_ext_btn.isChecked()
      and not v._cpr_draw_btn.isChecked())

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
drafts = [m for m in v._measures["B"] if m.get("_cpr_branch_draft")]
check("… the candidate drawn on the right (map) pane too",
      len(drafts) == 1 and len(drafts[0]["pts"]) == 2)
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

# ---- the same button again ends it; leaving the short axis drops it ----
v._cpr_branch_press(True, False, 1.0, 1.0)
v._cpr_draw_ext_btn.click()
app.processEvents()
check("Draw(延長) again: 側枝候補 off, the unconfirmed point dropped",
      not v._cpr_branch_on() and v._cpr is cpr0
      and not v._cpr_draw_ext_btn.isChecked()
      and len(os.listdir(ndir)) == 2)
v._cpr_draw_ext_btn.click()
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
