# -*- coding: utf-8 -*-
"""ペイン別の表示 (user 2027-01-02): Shift+click on a pane's title bar (the
dark band at its top) chooses it — a cyan frame, a teal title bar; again =
unchosen. While panes are chosen the top bar's DICOM Info / Tag size /
Text size / Image opacity act on them only (the bar shows their values);
with none chosen, as before on every pane — a pane with its own value
keeps it. 「表示リセット」 (between Image opacity and Settings) puts every
pane back to the initial display. The Screen export still hides every
pane's tags.

    python tools/test_pane_disp.py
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
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QImage, QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget  # noqa: E402

app = QApplication.instance() or QApplication([])
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import image_opacity, text_scale  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402
from multi_dicomviewer.viewers.image_canvas import ImageCanvas  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
KIND = "VTK" if VTK else "pygfx"
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + f"[{KIND}] " + name,
          info if not ok else "")
    if not ok:
        fails.append(name)


class Stub(QWidget):
    """A viewer in pane 2: the XA canvas + the tag calls recorded."""
    handles_modality = "OT"

    def __init__(self):
        super().__init__()
        self.kw, self.hidden, self.pt = None, None, None
        self.cv = ImageCanvas(self)
        self.cv.resize(200, 200)
        self.cv.set_frame(np.full((100, 100), 250, np.uint8))

    def set_tag_keywords(self, kw):
        self.kw = list(kw)

    def set_overlay_hidden(self, h):
        self.hidden = bool(h)

    def set_overlay_font_pt(self, pt):
        self.pt = int(pt)

    def set_anonymized(self, _on):
        pass

    def current_header(self):
        return None

    def clear(self):
        pass


w = MainWindow()
w.resize(1500, 900)
w.show()
w._apply_layout("1x2")
app.processEvents()
P1, P2 = w._panes[0], w._panes[1]
# pane 1: a CT viewer; pane 2: the stub (as _viewer_for places a viewer)
s = LoadedSeries(modality=Modality.CT,
                 volume=np.full((50, 70, 70), 300, np.int16),
                 spacing_mm=(0.6, 0.6), cine_fps=None, window=800.0,
                 level=200.0, slice_mm=0.8, patient_basis=None,
                 series_uid="pd-ct")
ct = CTViewer()
P1._viewers[Modality.CT] = ct
P1._stack.addWidget(ct)
P1._stack.setCurrentWidget(ct)
ct.load_series(s, "pd-ct")
app.processEvents()
ct._set_mode("3D")
app.processEvents()
st = Stub()
P2._viewers[Modality.XA] = st
P2._stack.addWidget(st)
P2._stack.setCurrentWidget(st)
w._wire_viewer(st)
app.processEvents()


def ct_alpha():
    if VTK:
        return round(ct.pane["A"].actor.GetOpacity(), 3)
    return round(float(ct.pane["A"].material.opacity), 3)


def cv_red():
    img = QImage(st.cv.size(), QImage.Format.Format_RGB32)
    img.fill(0)
    st.cv.render(img)
    return img.pixelColor(100, 100).red()


def shift_click(pane, shift=True):
    tl = pane._title
    mods = (Qt.KeyboardModifier.ShiftModifier if shift
            else Qt.KeyboardModifier.NoModifier)
    for ty in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
        e = QMouseEvent(ty, QPointF(20, 8), tl.mapToGlobal(QPointF(20, 8)),
                        Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton
                        if ty == QEvent.Type.MouseButtonPress
                        else Qt.MouseButton.NoButton, mods)
        (tl.mousePressEvent if ty == QEvent.Type.MouseButtonPress
         else tl.mouseReleaseEvent)(e)
    app.processEvents()


# ---- the top bar: 表示リセット between Image opacity and Settings ------------
row = w._img_opacity_slider.parentWidget().layout()
order = [row.itemAt(i).widget() for i in range(row.count())]
i_op = order.index(w._img_opacity_slider)
check("「表示リセット」 right of Image opacity, left of Settings",
      order[i_op + 1] is w._disp_reset_btn
      and order[i_op + 2] is w._settings_btn
      and w._disp_reset_btn._full_text == t("表示リセット"))
check("start: every pane at the shared values, opaque",
      ct_alpha() == 1.0 and not P1._mdv_disp and not P2._mdv_disp)

# ---- a plain click on the title: not chosen; Shift+click: chosen -------------
shift_click(P2, shift=False)
check("a plain click on the title bar: not chosen", not P2._disp_sel)
shift_click(P2)
check("Shift+click on pane 2's title bar: chosen (cyan frame, teal bar)",
      P2._disp_sel and P2._border_color.name() == "#22d3ee"
      and "#0e5563" in P2._title_bar.styleSheet()
      and w._disp_sel() == [P2])

# ---- the four controls → pane 2 only --------------------------------------------
w._img_opacity_slider.setValue(30)
app.processEvents()
check("Image opacity 30 → pane 2 only (its canvas faded, the CT not, "
      "the shared value kept)",
      P2._mdv_disp.get("op") == 30 and image_opacity.pct() == 100
      and ct_alpha() == 1.0 and image_opacity.alpha(st.cv) == 0.3
      and abs(cv_red() - (10 + 240 * 0.3)) < 14,
      (P2._mdv_disp, ct_alpha(), cv_red()))
w._text_size_slider.setValue(130)
app.processEvents()
check("Text size 130 → pane 2 only",
      P2._mdv_disp.get("text") == 130 and text_scale.pct() == 100
      and text_scale.size(10, owner=st.cv) == 13
      and text_scale.size(10, owner=ct) == 10
      and ct._result_font_pct_now() == 100,
      (P2._mdv_disp, ct._result_font_pct_now()))
pt0 = w._tag_font_pt
w._tag_font_slider.setValue(pt0 + 4)
app.processEvents()
check("Tag size → pane 2's viewer only (the shared size kept)",
      st.pt == pt0 + 4 and w._tag_font_pt == pt0
      and w._disp_tag_pt_of(ct) == pt0, (st.pt, w._tag_font_pt))
w._tags_btn.setChecked(False)
app.processEvents()
check("DICOM Info off → pane 2 hidden, pane 1 (CT) still shown",
      st.kw == [] and st.hidden is True and not w._disp_info_hidden(ct)
      and not w._overlay_hidden, (st.kw, st.hidden))

# ---- unchosen: the bar shows the shared values; they leave pane 2's own ----
shift_click(P2)
check("Shift+click again: unchosen, the bar back to the shared values",
      not P2._disp_sel and w._img_opacity_slider.value() == 100
      and w._tags_btn.isChecked() and P2._border_color.name() != "#22d3ee",
      (w._img_opacity_slider.value(), w._tags_btn.isChecked()))
w._img_opacity_slider.setValue(60)
app.processEvents()
check("none chosen: Image opacity 60 → every pane but pane 2 (its own 30)",
      ct_alpha() == 0.6 and image_opacity.alpha(st.cv) == 0.3,
      (ct_alpha(), image_opacity.alpha(st.cv)))
# pane 1 (the CT) chosen
shift_click(P1)
check("the bar shows the chosen pane's values (pane 1: 60)",
      w._img_opacity_slider.value() == 60)
w._img_opacity_slider.setValue(20)
app.processEvents()
check("pane 1 chosen: 20 → its CT only", ct_alpha() == 0.2
      and image_opacity.pct() == 60 and image_opacity.alpha(st.cv) == 0.3,
      ct_alpha())
w._text_size_slider.setValue(80)
app.processEvents()
check("… Text size 80 → its CT (the result texts)",
      ct._result_font_pct_now() == 80 and text_scale.pct() == 100,
      ct._result_font_pct_now())

# ---- the Screen export hides every pane's tags (a pane's own shown too) ------
P1._mdv_disp["info"] = True
w._disp_force_hidden = True
check("Screen export: forced hidden beats a pane's own 「shown」",
      w._disp_info_hidden(ct))
w._disp_force_hidden = False
check("… and back after it", not w._disp_info_hidden(ct))

# ---- 表示リセット -----------------------------------------------------------------
w._disp_reset_btn.click()
app.processEvents()
check("表示リセット: own values and choices cleared",
      not P1._mdv_disp and not P2._mdv_disp and not w._disp_sel()
      and P1._border_color.name() != "#22d3ee")
check("… every pane opaque, text 100 %, the default tag size, tags shown",
      ct_alpha() == 1.0 and image_opacity.alpha(st.cv) == 1.0
      and text_scale.pct() == 100 and ct._result_font_pct_now() == 100
      and st.pt == w._tag_font_pt and st.hidden is False
      and w._tags_btn.isChecked()
      and w._img_opacity_slider.value() == 100
      and w._text_size_slider.value() == 100,
      (ct_alpha(), st.pt, w._tag_font_pt, st.hidden))
ct.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
