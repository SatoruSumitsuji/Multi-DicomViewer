# -*- coding: utf-8 -*-
"""CPR detail rows (user 2026-11-30):
- with the CPR detail row open, row 2 (CoronaryTree: Load / CPR / Open VR /
  回転連動) is hidden, so the 読込ファイル row and the CPR buttons move up;
  shown again on Exit. The .corotree.json name right of CPR is never shown
  (the 読込ファイル row names it);
- the short-axis slider + its 「n / N (mm)」 label sit ALONE on the last
  row, as long as the pane (paging by the slider is the main way);
- dragging the slider is light: only the latest position is drawn
  (coalesced), the map pane coarse (LOD) while dragged, full on release.
Both viewers checked in source; the VTK viewer for real. Synthetic, no
patient data, fake HOME.

    python tools/test_cpr_slider_row.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    check(f"{f}: slider + label on their own row; drag hooks wired",
          "self._cpr_slide_row.addWidget(self._cpr_slider, 1)" in s
          and "self._cpr_slide_row.addWidget(self._cpr_lbl)" in s
          and "sliderPressed.connect(self._cpr_slide_press)" in s
          and "sliderReleased.connect(self._cpr_slide_release)" in s)
    check(f"{f}: row 2 hidden in the CPR detail; the corotree name never",
          "w.setVisible(show_coro and not cpr_edit)" in s
          and "self._coro_file_label.setVisible(False)" in s)

# ---- a real VTK viewer with a CPR ------------------------------------------
sx, sy, sz = 0.4, 0.4, 0.5
nz, ny, nx = 120, 140, 140
vol = np.full((nz, ny, nx), -80, np.int16)
vol[:, 68:72, 30:110] = 380                  # a straight "vessel" along x
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(sx, sy),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=sz,
                   patient_basis=None, series_uid="slider-uid")
v = ctv.CTViewer()
v.resize(1400, 800)
v.load_series(ser, "slider")
v._set_mode("3D")
v.show()
for _ in range(5):
    app.processEvents()

row2 = [v._coro_cap, v._coro_load_btn, v._coronary_mpr_btn]
v._coro_file_name = "case.corotree.json"
v._apply_file_context()
check("not in CPR: row 2 (CoronaryTree: Load / CPR) shown",
      all(not w.isHidden() for w in row2))
check("… the corotree name right of CPR not shown",
      v._coro_file_label.isHidden())

v._coronary_mode = True
p3 = [[14.0, 28, 30], [40.0, 28, 30]]
pts = [tuple(map(float, v._world3d_to_out("B", np.array(q)))) for q in p3]
v._measures["B"].append({"id": 5, "type": "polyline", "pts": pts,
                         "pts3d": [list(q) for q in p3], "color": "#ffff00"})
v._enter_cpr("B", len(v._measures["B"]) - 1)
v._coronary_sync_ui()
for _ in range(5):
    app.processEvents()
check("CPR detail open: row 2 hidden", all(w.isHidden() for w in row2),
      [w.isHidden() for w in row2])
check("… Open VR / 回転連動 hidden too",
      all(w.isHidden() for w in getattr(v, "_cpr_vr_group", [])))
sl, lbl, draw = v._cpr_slider, v._cpr_lbl, v._cpr_draw_btn
ys = sl.mapTo(v, sl.rect().topLeft()).y()
yd = draw.mapTo(v, draw.rect().topLeft()).y()
yl = lbl.mapTo(v, lbl.rect().topLeft()).y()
check("the slider on a row of its own BELOW the buttons",
      sl.isVisible() and ys > yd + draw.height() // 2, (ys, yd))
check("… its label on the same row, right of it",
      lbl.isVisible() and abs(yl - ys) < sl.height()
      and lbl.x() > sl.x(), (yl, ys))
check("… the slider takes most of the width",
      sl.width() > 0.7 * v._cpr_wrap.width(), (sl.width(),
                                               v._cpr_wrap.width()))

# ---- dragging: coalesced, coarse, then full --------------------------------
n = v._cpr["cl"].n
check("enough short-axis positions to drag", n > 8, n)
refreshes, lods, sent = [], [], []
orig = v._refresh


def spy(*a, **k):
    refreshes.append(1)
    lods.append(bool(getattr(v, "_lod_drag", False)))
    return orig(*a, **k)


v._refresh = spy
v.cpr_index_changed.connect(lambda d: sent.append(d))
sl.setSliderDown(True)                   # grabbed (emits sliderPressed)
check("grabbed: the map pane coarse (LOD)", v._lod_drag is True)
for d in range(1, 8):
    sl.setValue(d)
check("7 positions while dragging: none drawn yet (coalesced)",
      refreshes == [], len(refreshes))
check("… the index follows at once", v._cpr_disp(v._cpr["idx"]) == 7)
app.processEvents()
check("… one draw for the latest position, coarse", refreshes == [1]
      and lods == [True] and sent == [7], (refreshes, lods, sent))
refreshes.clear()
lods.clear()
sl.setValue(9)
sl.setSliderDown(False)                  # let go (emits sliderReleased)
app.processEvents()
check("released: the last position drawn at full quality",
      refreshes and lods[-1] is False and not v._lod_drag
      and v._cpr_disp(v._cpr["idx"]) == 9 and sent[-1] == 9,
      (refreshes, lods, sent))
refreshes.clear()
sl.setValue(3)                           # a click / key: drawn at once
check("not dragging (click / keys): drawn at once", refreshes == [1])
v._refresh = orig

# Exit → row 2 back
v._coronary_exit()
v._coronary_sync_ui()
check("Exit: row 2 shown again", all(not w.isHidden() for w in row2),
      [w.isHidden() for w in row2])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
