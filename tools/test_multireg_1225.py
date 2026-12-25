"""MultiReg (user 2026-12-25):

1-2. each MultiReg point's frame / angle text sits UNDER its [✕][MultiReg-N]
     buttons, from the panel's left edge; every image with frames in screen
     order (row 1 left → right, then row 2 …), each as F<frame>/<angle>°; one
     line per row of images when one line does not fit;
4.   the display angle right of each image's "F n / N";
5.   the CT long axis turns in 3-D (Rotate, as the CT viewer's — not Spin):
     the plane tilts about the point the CT short axis shows and is cut
     again from the CT, coarse while dragging, fine on release; Undo; only
     while that CT is still open;
6.   Export MP4: Frame Info left below / Angle Info right below each image;
+    Export MP4 writes only the part between the two ▼ on Long-Axis Sync
     (both ends = every frame, as before);
3/7. Title Case labels (Guide Line (Vessel Trace), MultiReg Points, …).

Synthetic data, fake HOME, no real dialogs.
"""
import gc
import os
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HOME = tempfile.mkdtemp(prefix="mdv_mr1225_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication, QLabel  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import coreg_window as cw  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import (  # noqa: E402
    CprGuideRotator, CPRMixin)
from multi_dicomviewer.viewers.image_canvas import ImageCanvas  # noqa: E402

i18n.set_language("en")
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- 3 / 7
for k, v in [("Long-axis sync", "Long-Axis Sync"),
             ("Guide line (vessel trace)", "Guide Line (Vessel Trace)"),
             ("MultiReg points", "MultiReg Points"),
             ("Add / edit / commit MultiReg point",
              "Add / Edit / Commit MultiReg Points"),
             ("Marker display", "Marker Display"), ("Points", "Points"),
             ("Guide line", "Guide Line"), ("Cut line", "Cut Line"),
             ("Direction arrow", "Direction Arrow"),
             ("表示しない", "Don't Show"), ("画像に重ねる", "On the Image"),
             ("画像の外", "Outside the Image"),
             ("Text in the video (none = images only)",
              "Text in the Video (None = Images Only)"),
             ("Source info above each image (series name)",
              "Source Info Above Each Image (Series Name)"),
             ("Frame info left below each image",
              "Frame Info Left Below Each Image"),
             ("Angle info right below each image",
              "Angle Info Right Below Each Image"),
             ("全て削除", "Delete All"),
             ("Select output folder…", "Select Output Folder…"),
             ("Export settings", "Export Settings"),
             ("元ファイルごと削除", "Delete with Files")]:
    check(f"Title Case: {k!r} → {v!r}", t(k) == v, t(k))
check("a sentence (tooltip) keeps its sentence case",
      t(cw._EXCL_TIP) == cw._EXCL_TIP)
check("MultiReg's Point checkbox → Points",
      ("point", "Points", True) in cw.CoregWindow._MARKER_LABELS)


# ------------------------------------------------------------ the window
def ivus(w, i, n, cell):
    p = cw._CoregPane(i, w)
    p.is_ivus, p.total, p.cur = True, n, 0
    p._stack = np.zeros((n, 32, 32), np.float32)
    p.window, p.level = 255.0, 128.0
    p.canvas.set_free_rotation_enabled(True)
    p.canvas.set_rotate_overlays(False)
    w.panes.append(p)
    w._wire_pane_undo(p)
    w._grid.addWidget(p.frame, *cell)
    return p


class FakeCT(CPRMixin):
    """Just enough of a CT viewer for CprGuideRotator: a volume (1 mm
    voxels) with a bright tube along x and an off-axis blob."""

    def __init__(self):
        v = np.full((40, 40, 40), -1000.0, np.float32)
        v[18:23, 18:23, 4:36] = 400.0
        v[8:12, 28:32, 20:24] = 900.0
        self._vol = v
        self._dims = (1.0, 1.0, 1.0)

    def _cpr_display_rgb(self, hu, key):
        return None


fv = FakeCT()
PTS = np.array([[float(x), 20.0, 20.0] for x in range(5, 36)])
rot = CprGuideRotator(fv, "B", (20.0, 20.0, 20.0), (1, 0, 0), (0, 0, 1),
                      (0, -1, 0), -20.0, 20.0, 80, 80, 0.5, 0.0, PTS)
r0 = rot.render()
check("rotator: a full cut W × H", r0["image"].shape == (80, 80))
check("rotator: a coarse cut every k-th px", rot.render(4)["image"].shape
      == (20, 20))
st0 = rot.state()


def px_of(st, P):
    f, u, v, _n = st
    d = np.asarray(P, float) - f
    return ((d @ u - rot.x0) / rot.pxmm, (rot.y1 - d @ v) / rot.pxmm)


piv = PTS[20]
before = px_of(rot.state(), piv)
rot.turn(30.0, 12.0, 20)
after = px_of(rot.state(), piv)
check("Rotate turns about the pivot (the CT short-axis point keeps its "
      "pixel)", np.allclose(before, after, atol=1e-6), (before, after))
f1, u1, v1, n1 = rot.state()
check("Rotate keeps an orthonormal frame",
      abs(u1 @ v1) < 1e-9 and abs(np.linalg.norm(n1) - 1) < 1e-9
      and abs(n1 @ u1) < 1e-9)
check("Rotate = a 3-D tilt: the normal changes (Spin would keep it)",
      abs(n1 @ np.array([0, -1, 0])) < 0.999)
check("Rotate: the cut changes", not np.allclose(rot.render()["image"],
                                                  r0["image"]))
rot.set_state(st0)
check("rotator state round-trip", np.allclose(rot.render()["image"],
                                              r0["image"]))

w = cw.CoregWindow([])
w.resize(1300, 900)
w.panes = []
w._grid_pos = [(0, 0), (0, 1), (1, 0), (1, 1)]
iv0 = ivus(w, 0, 40, (0, 0))
iv1 = ivus(w, 1, 50, (0, 1))
cts = ivus(w, 2, 31, (1, 0))           # CT short axis (an IVUS-like stack)
cts._link_id = 77
gp = cw._CoregPane(3, w)
w.panes.append(gp)
w._grid.addWidget(gp.frame, 1, 1)
gp.load_guide({"kind": "ct_guide", "image": r0["image"],
               "curve": r0["curve"], "window": 400.0, "level": 100.0,
               "spacing_mm": 0.5, "link_id": 77, "label": "CT long-axis",
               "rotator": rot})
gp._link_id = 77
w._wire_angio(gp)
w._wire_pane_undo(gp)
w._guides[3] = {"vertices": [], "curve": [tuple(q) for q in r0["curve"]],
                "frame": 0, "auto": True}
gp.canvas.set_coreg_guide([], r0["curve"])
gp.link_ct = 2
w._landmarks = [
    {"frames": {0: 5, 1: 8, 2: 3}, "fracs": {},
     "rots": {0: 10.0, 1: 200.0, 2: 33.0}, "name": ""},
    {"frames": {0: 30, 1: 40}, "fracs": {}, "rots": {0: 350.4}, "name": ""},
]
w._active_ivus = 0
iv0.master_radio.setChecked(True)
w._refresh_list()
w._refresh_global_seek()
w.show()
app.processEvents()

# ---------------------------------------------------------------- 1 / 2
row0 = w._lm_box.itemAt(0).widget()
info0 = row0.findChild(cw._InfoLabel)
one0, rows0 = info0.texts()
check("every image with frames, screen order, all as F<frame>/<angle>°",
      one0 == "F6/10°  F9/200°  F4/33°", one0)
check("one line per row of images", rows0 == "F6/10°  F9/200°\nF4/33°",
      rows0)
one1, _r = w._row_info = w._lm_box.itemAt(1).widget().findChild(
    cw._InfoLabel).texts()
check("no angle → F<frame>; no frame there → F–",
      one1 == "F31/350°  F41  F–", one1)
check("the text sits under the buttons (its own line in the row)",
      row0.layout().indexOf(info0) == 1
      and info0.geometry().top() >= row0.layout().itemAt(0).geometry()
      .bottom() - 1)
check("…from the panel's left edge", info0.geometry().left() <= 2,
      info0.geometry())
adv = info0.fontMetrics().horizontalAdvance(one0)
info0.resize(adv - 10, 40)              # (resizeEvent, before the layout)
check("too narrow → one line per row of images", info0.text() == rows0,
      info0.text())
info0.resize(adv + 20, 40)
check("wide enough → one line", info0.text() == one0, info0.text())
app.processEvents()

# ------------------------------------------------------------------- 4
iv0.show_frame(4)
iv0.canvas.set_free_rotation(123.4)
check("the angle right of F n / N", iv0.lbl.text() == "F 5 / 40"
      and iv0.ang_lbl.text() == "123°", (iv0.lbl.text(), iv0.ang_lbl.text()))
srow = iv0.lbl.parentWidget().layout()
check("…in the same row, right of the frame label",
      iv0.ang_lbl.geometry().left() >= iv0.lbl.geometry().right())
iv0.canvas.set_free_rotation(0.0)

# ------------------------------------------------------------------- 5
check("Rotate button on the CT long axis only",
      not gp.rot3d_btn.isHidden() and iv0.rot3d_btn.isHidden())
w._set_pane_rot3d(3, True)
check("Rotate on → that pane's drag tilts in 3-D",
      gp.canvas._drag_mode == "rot3d" and gp.rot3d_btn.isChecked()
      and iv0.canvas._drag_mode == "rotate")
cw.CoregWindow._ROT3D_COARSE_PX = 20
n_undo = len(w._undo_stack)
img_before = gp._stack[0].copy()
cts.show_frame(20)
gp.canvas.pressed.emit()
gp.canvas.rot3d_dragged.emit(40.0, 0.0)
app.processEvents()
check("dragging: a coarse cut", gp._stack[0].shape == (20, 20),
      gp._stack[0].shape)
check("…the guide follows it (curve in the coarse image's px)",
      len(w._guides[3]["curve"]) == len(PTS)
      and max(q[0] for q in w._guides[3]["curve"]) < 25)
gp.canvas.rot3d_finished.emit()
check("released: the fine cut", gp._stack[0].shape == (80, 80))
check("…a new view", not np.allclose(gp._stack[0], img_before))
check("…kept for the .multireg.json", np.allclose(
    gp._guide_spec["image"], gp._stack[0]))
i_lk = w._linked_index(gp)
mk = gp.canvas.coreg_marker_pt
check("the marker stays on the CT short-axis point (the pivot)",
      mk is not None and np.allclose(mk, px_of(st0, PTS[i_lk]), atol=1e-6),
      (mk, px_of(st0, PTS[i_lk])))
check("one Undo step", len(w._undo_stack) == n_undo + 1)
w._undo()
check("Undo → the plane as before", all(
    np.allclose(a, b) for a, b in zip(rot.state(), st0))
    and np.allclose(gp._stack[0], img_before))
w._redo()
check("Redo → tilted again", not np.allclose(gp._stack[0], img_before))
# a spun pane: the drag is read in the image's own axes
gp.canvas.set_free_rotation(90.0)
st_a = rot.state()
gp.canvas.rot3d_dragged.emit(0.0, 40.0)       # screen down = image +x
gp.canvas.rot3d_finished.emit()
st_b = rot.state()
rot.set_state(st_a)
rot.turn(40.0, 0.0, w._linked_index(gp))
check("spun 90°: a screen-vertical drag = an image-horizontal one",
      all(np.allclose(a, b, atol=1e-9) for a, b in zip(rot.state(), st_b)))
gp.canvas.set_free_rotation(0.0)
w._set_drag_mode("move")
check("Move on → Rotate off", not gp.rot3d_btn.isChecked()
      and gp.canvas._drag_mode == "move")
w._set_drag_mode("rotate")
w._set_pane_rot3d(3, True)
w._set_pane_zoom(3, True)
check("Zoom on this pane → Rotate off", not gp.rot3d_btn.isChecked()
      and gp.canvas._drag_mode == "zoom")
w._set_pane_zoom(3, False)
fv._vol = fv._vol.copy()                 # another volume in the viewer
w._status.setText("")
w._set_pane_rot3d(3, True)
check("the CT gone → Rotate unavailable (a note, the button hidden)",
      gp.rot3d_btn.isHidden() and gp.canvas._drag_mode != "rot3d"
      and w._status.text() != "")
check("rotator: viewer deleted → not alive", True)
fv2 = FakeCT()
r2 = CprGuideRotator(fv2, "B", (20, 20, 20), (1, 0, 0), (0, 0, 1),
                     (0, -1, 0), -20.0, 20.0, 80, 80, 0.5, 0.0, PTS)
del fv2
gc.collect()
check("…(weak reference: the viewer is not kept alive)",
      not r2.alive() and r2.render() is None)

# ------------------------------------------------- the ▼ part of the bar
sl = w._global_slider
check("Long-Axis Sync bar on, two ▼ at its ends by default",
      sl.isEnabled() and sl.marks() == (sl.minimum(), sl.maximum())
      and w._mp4_part() is None, (sl.marks(), sl.maximum()))


def mouse(kind, x, y, btn=Qt.MouseButton.LeftButton):
    held = (Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease
            else btn)
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), btn, held,
                       Qt.KeyboardModifier.NoModifier)


val0 = sl.value()
x_lo = sl.mark_x(sl.marks()[0])
sl.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, x_lo, 2))
sl.mouseMoveEvent(mouse(QEvent.Type.MouseMove, sl.mark_x(10), 2))
sl.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease,
                           sl.mark_x(10), 2))
x_hi = sl.mark_x(sl.marks()[1])
sl.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, x_hi, 2))
sl.mouseMoveEvent(mouse(QEvent.Type.MouseMove, sl.mark_x(24), 2))
sl.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease,
                           sl.mark_x(24), 2))
lo_s, hi_s = sl.marks()
check("the ▼ drag on the bar's top edge (the handle stays)",
      abs(lo_s - 10) <= 1 and abs(hi_s - 24) <= 1 and sl.value() == val0,
      (sl.marks(), sl.value(), val0))
part = w._mp4_part()
check("the part in the master's frame axis",
      part == (w._slider_to_g(lo_s), w._slider_to_g(hi_s)), part)
w._global_flip_btn.setChecked(True)
check("⇄ keeps the same part (the ▼ move with it)",
      w._mp4_part() == part and sl.marks() == tuple(sorted(
          (w._g_to_slider(part[0]), w._g_to_slider(part[1])))),
      (w._mp4_part(), sl.marks()))
w._global_flip_btn.setChecked(False)


# --- Export MP4 with the part: only those frames ---------------------------
class FakeDlg:
    class DialogCode:
        Accepted = 1

    def __init__(self, *a, **k):
        FakeDlg.kw = k

    def exec(self):
        return 1

    def result_settings(self):
        return SimpleNamespace(fps=10.0, bitrate_mbps=5.0, crf=20)

    def extra_chosen(self):
        return {"title": "none", "frame": "outside", "angle": "outside"}


class FakeProg:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: False


class FakeStream:
    def __init__(self):
        self.n = 0

    def add(self, f):
        self.n += 1

    def close(self):
        pass

    def abort(self):
        pass


from multi_dicomviewer.core import export as exporter  # noqa: E402
from multi_dicomviewer.ui import export_dialog  # noqa: E402

streams = []
calls = []
orig = (export_dialog.ExportDialog, exporter.open_mp4_stream,
        cw.QFileDialog.getSaveFileName, cw.QProgressDialog)
export_dialog.ExportDialog = FakeDlg
exporter.open_mp4_stream = lambda *a, **k: streams.append(FakeStream()) \
    or streams[-1]
cw.QFileDialog.getSaveFileName = staticmethod(
    lambda *a, **k: (os.path.join(HOME, "x.mp4"), ""))
cw.QProgressDialog = FakeProg
w._compose_coreg_frame = (lambda cell, cols, **kw: calls.append(kw)
                          or np.zeros((8, 8, 3), np.uint8))
try:
    iv0.show_frame(7)
    w._export_mp4()
    n_part = int(np.floor(part[1])) - int(np.ceil(part[0])) + 1
    check("Export MP4: only the frames between the ▼",
          streams and streams[-1].n == n_part, (streams[-1].n, n_part))
    check("…the master back on its frame", iv0.cur == 7)
    check("…frame info + angle info passed on",
          calls and calls[-1].get("frame_info") == "outside"
          and calls[-1].get("angle_info") == "outside")
    labels = [c[1] for c in FakeDlg.kw["extra_choices"]]
    check("the dialog: Frame Info left below, Angle Info right below",
          "Frame Info Left Below Each Image" in labels
          and "Angle Info Right Below Each Image" in labels, labels)
    check("…the choices Don't Show / On the Image / Outside the Image",
          [o[1] for o in FakeDlg.kw["extra_choices"][0][2]]
          == ["Don't Show", "On the Image", "Outside the Image"])
    check("…remembered", (settings.load_ui_state(
        cw.CoregWindow._MP4_TEXT_KEY, {}) or {}).get("angle") == "outside")
    sl.set_marks(sl.minimum(), sl.maximum())
    w._on_marks_changed()
    w._export_mp4()
    check("▼ at both ends → every master frame (as before)",
          streams[-1].n == iv0.total, streams[-1].n)
finally:
    (export_dialog.ExportDialog, exporter.open_mp4_stream,
     cw.QFileDialog.getSaveFileName, cw.QProgressDialog) = orig

w2 = cw.CoregWindow([])
check("a new MultiReg window: the ▼ at the ends",
      w2._mp4_glo is None and w2._mp4_ghi is None)
w2.close()

# --- the angle text right below each image in the MP4 -----------------------
W = cw.CoregWindow


class Pane:
    def __init__(self):
        self.canvas = ImageCanvas()
        self.canvas.resize(300, 300)
        self.canvas.set_frame(np.full((64, 64), 40, np.uint8))
        self.title, self.lbl = QLabel("IVUS"), QLabel("F 5 / 900")
        self.ang_lbl = QLabel("123°")


host = SimpleNamespace(panes=[Pane()], _grid_pos=[(0, 0)],
                       _qimage_to_rgb=W._qimage_to_rgb,
                       _draw_band_text=W._draw_band_text)
host.panes[0].canvas.show()
app.processEvents()
cell = 480
band = int(round(max(18, cell // 22) * W._MP4_TEXT_SCALE)) & ~1
a_out = W._compose_coreg_frame(host, cell, 1, angle_info="outside")
check("angle info outside: a band below, its text at the right",
      a_out.shape[0] == cell + band
      and a_out[-band:, cell * 3 // 4:].max() > 170
      and a_out[-band:, :cell // 2].max() < 100, a_out.shape)
both = W._compose_coreg_frame(host, cell, 1, frame_info="outside",
                              angle_info="outside")
check("frame left + angle right share one band",
      both.shape[0] == cell + band and both[-band:, :cell // 4].max() > 170
      and both[-band:, cell * 3 // 4:].max() > 170)
ov = W._compose_coreg_frame(host, cell, 1, angle_info="overlay")
check("angle info on the image: bottom right, no band",
      ov.shape[0] == cell and ov[-band:, cell * 3 // 4:].max() > 170
      and ov[-band:, :cell // 4].max() < 100)

w.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
