# -*- coding: utf-8 -*-
"""文字サイズ slider + the SyncCT × (user 2026-12-11).

- The top bar has 「文字サイズ」 right of Tag size: it sets every on-image
  text except the DICOM tags in every viewer; it and each CT pane's
  結果文字サイズ slider stay in step (one saved value, ui.text_scale).
- XA / IVUS (ImageCanvas): the result / compare / label / hint texts follow
  it, the DICOM tags don't (they stay on Tag size).
- CT result block: wrapped on the MEASURED width — 'Epi Vol: 601.8 mL'
  stays one line in a ~440 px pane (the character estimate broke it in
  SyncCT); a line that really is too wide breaks after its label
  ('Myocardium Vol:' / '377.9 mL', never a lone 'mL'); at a smaller 文字サイズ
  every LV line is one line; an over-long line still wraps inside 40%.
- SyncCT: the title bar's × asks 「SyncCTを終了して元のアプリ画面に戻ります
  が、よろしいですか？」 — Yes ends SyncCT and the app stays open, No keeps
  SyncCT; the window is never closed by it.

    python tools/test_text_size_slider.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtGui import QCloseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
ASK = {"answer": QMessageBox.StandardButton.Yes, "log": []}


def _q(*a, **k):
    ASK["log"].append(str(a[2] if len(a) > 2 else ""))
    return ASK["answer"]


QMessageBox.question = staticmethod(_q)
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_axis import LVAxis  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import text_scale  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.ui.tag_font import (TAG_FONT_PT_DEFAULT,  # noqa: E402
                                           wrap_lines_to_chars)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False


def unit(x):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x)


def mk(uid, apex, mv, w=1200):
    s = LoadedSeries(modality=Modality.CT,
                     volume=np.full((100, 90, 90), -100.0, np.float32),
                     spacing_mm=(0.6, 0.6), cine_fps=None, window=800.0,
                     level=200.0, slice_mm=0.8, patient_basis=None,
                     series_uid=uid)
    v = CTViewer()
    v.resize(w, 700)
    v.show()
    v.load_series(s, uid)
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    v._lv_apex = np.asarray(apex, float)
    v._lv_valves = {"mitral": (np.asarray(mv, float),), "aortic": None}
    ax0 = unit(v._lv_valves["mitral"][0] - v._lv_apex)
    e1 = unit(np.cross(ax0, [1.0, 0.0, 0.0]))
    ax = LVAxis.from_frame(v._lv_apex, ax0, e1)
    ax.length_mm = float(np.linalg.norm(v._lv_valves["mitral"][0]
                                        - v._lv_apex))
    v._lvv_epi_surf = SimpleNamespace(axis=ax)
    return v


# both CT viewers first (the pygfx test venv dies creating a second pygfx
# viewer once the main window is up)
v = mk("ts-a", [24, 22, 16], [40, 36, 60], w=920)
b = mk("ts-b", [28, 26, 18], [42, 40, 58])
w = MainWindow()
w.show()
app.processEvents()

# ---- the top bar ------------------------------------------------------------
row = w._tag_font_slider.parentWidget().layout()
order = [row.itemAt(i).widget() for i in range(row.count())]
i_tag = order.index(w._tag_font_slider)
check("文字サイズ label + slider right after Tag size",
      order[i_tag + 1] is w._textsz_lbl
      and order[i_tag + 2] is w._text_size_slider,
      w._textsz_lbl.text())
check("slider range = the CT 結果文字サイズ range, starts at the saved 100",
      (w._text_size_slider.minimum(), w._text_size_slider.maximum(),
       w._text_size_slider.value()) == (text_scale.PCT_MIN,
                                        text_scale.PCT_MAX, 100))

w._panes[0]._viewers = getattr(w._panes[0], "_viewers", {})
orig_all = w._panes[0].all_viewers
w._panes[0].all_viewers = lambda: list(orig_all()) + [v]

w._text_size_slider.setValue(130)
app.processEvents()
check("top slider → CT viewer takes it (結果文字サイズ slider follows)",
      v._result_font_pct_now() == 130
      and getattr(v, "_result_font_slider", None) is not None
      and v._result_font_slider.value() == 130)
check("… saved, text_scale = 130",
      text_scale.pct() == 130
      and int(settings.load_ui_state("ct_result_font_pct", 0)) == 130)
v._ct_mode_shell = lambda: w        # (as when the viewer sits in a pane)
v._result_font_slider.setValue(80)                  # the pane's own slider
app.processEvents()
check("CT pane slider → the top slider follows",
      w._text_size_slider.value() == 80 and text_scale.pct() == 80)
w._text_size_slider.setValue(100)
app.processEvents()

# ---- XA / IVUS canvas -------------------------------------------------------
src = (ROOT / "multi_dicomviewer/viewers/image_canvas.py").read_text("utf-8")
res = src[src.index("    def _paint_results"):]
cmp_ = src[src.index("    def _paint_compare"):src.index("    def _paint_results")]
ov = src[src.index("    def _paint_overlay"):src.index("    def _paint_compare")]
check("XA/IVUS: results + compare texts use 文字サイズ, not the tag size",
      "text_scale.size(" in res and "_overlay_font_pt" not in res
      and "_overlay_font_pt" not in cmp_ and "text_scale.size(" in cmp_)
check("XA/IVUS: the DICOM tags stay on the Tag size",
      "overlay_qfont(self._overlay_font_pt)" in ov and "text_scale" not in ov)
from multi_dicomviewer.viewers.image_canvas import ImageCanvas  # noqa: E402

cv = ImageCanvas()
cv.resize(400, 300)
fonts = []
from PyQt6.QtGui import QImage, QPainter  # noqa: E402


class _SpyPainter(QPainter):              # records the fonts the canvas sets
    def setFont(self, f):  # noqa: N802
        fonts.append(f.pointSize())
        super().setFont(f)


try:
    for pct in (60, 140):
        text_scale.set_pct(pct)
        fonts.clear()
        img = QImage(400, 300, QImage.Format.Format_ARGB32)
        pp = _SpyPainter(img)
        cv.measures = [{"id": 1, "type": "line", "pts": [(10, 10), (60, 40)]}]
        cv._compares = []
        try:
            cv._paint_results(pp)
        except Exception as exc:                         # noqa: BLE001
            fonts.append(("err", str(exc)))
        pp.end()
        check(f"XA/IVUS result text at {pct}% = {pct}% of the default size",
              text_scale.size(TAG_FONT_PT_DEFAULT) in fonts, str(fonts))
finally:
    text_scale.set_pct(100)

# ---- CT result block: measured wrap -------------------------------------------
if VTK:
    lines = ["Epi Vol: 601.8 mL", "Endo Vol: 271.2 mL",
             "Myocardium Vol: 377.9 mL", "Compact Vol: 330.7 mL"]
    key = "A"
    W = float(v.pane[key].ren.GetSize()[0])
    old = wrap_lines_to_chars(lines, v._wrap_budget(key, result=True))
    new = v._wrap_result_lines(key, lines)
    check(f"CT: a ~{W:.0f} px pane: 'Epi Vol: 601.8 mL' stays one line",
          new[0] == lines[0] and len(new) < len(old),
          f"old {old} → new {new}")
    check("CT: a too-wide line breaks after its label, the unit stays with "
          "its number", "mL" not in new and "377.9 mL" in new
          and "Myocardium Vol:" in new, str(new))
    w._text_size_slider.setValue(70)
    app.processEvents()
    small = v._wrap_result_lines(key, lines)
    check("CT: at 文字サイズ 70% every LV line is one line", small == lines,
          str(small))
    w._text_size_slider.setValue(100)
    app.processEvents()
    longl = ["Myocardium Vol: 377.9 mL " * 4]
    wr = v._wrap_result_lines(key, longl)
    meas = v._wrap_meas_actor

    def wpx(s):
        meas.SetInput(s)
        bb = [0.0] * 4
        meas.GetBoundingBox(v.pane[key].ren, bb)
        return bb[1] - bb[0]
    check("CT: an over-long line still wraps inside 40% of the pane",
          len(wr) > 1 and max(wpx(s) for s in wr) <= 0.40 * W + 1,
          f"{len(wr)} lines")
else:
    print("SKIP CT measured wrap (VTK viewer only)")

# ---- SyncCT: the × asks, never closes the app --------------------------------
class _WmClose(QCloseEvent):
    def spontaneous(self):                 # the title bar's ×
        return True


w._syncview_ct_viewers = lambda: [v, b]
w._sv_ask_start_mode = lambda pts: "mv"
w._toggle_syncview()
app.processEvents()
check("SyncCT on", w._syncview_link is not None)
ASK["log"].clear()
ASK["answer"] = QMessageBox.StandardButton.No
ev = _WmClose()
w.closeEvent(ev)
app.processEvents()
check("× in SyncCT → asked; No keeps SyncCT, the app stays",
      ASK["log"] and "SyncCT" in ASK["log"][-1]
      and not ev.isAccepted() and w._syncview_link is not None
      and w.isVisible(), str(ASK["log"]))
ASK["answer"] = QMessageBox.StandardButton.Yes
ev = _WmClose()
w.closeEvent(ev)
app.processEvents()
check("× in SyncCT, Yes → SyncCT ended, back to the normal screen, app open",
      not ev.isAccepted() and w._syncview_link is None and w.isVisible()
      and not w._syncview_bar.isVisible())

for x in (v, b):
    x.close()
w.hide()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
