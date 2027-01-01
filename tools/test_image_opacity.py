# -*- coding: utf-8 -*-
"""画像の不透明度 slider (user 2026-12-11).

- The top bar has 「Image opacity」 right of Text size (0…100 %, starts at
  100, not saved).
- It fades the IMAGE of every viewer toward black, the lines / texts on it
  untouched: CT (VTK: the image actor of both panes; pygfx: the GPU slice
  material + the slab-MIP image), XA / IVUS (ImageCanvas), the IVUS long
  axis (LongAxisCanvas).
- A CT viewer made after the change starts at it.

    python tools/test_image_opacity.py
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
from PyQt6.QtGui import QImage  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import image_opacity  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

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


def mk_ct(uid):
    s = LoadedSeries(modality=Modality.CT,
                     volume=np.full((60, 80, 80), 300, np.int16),
                     spacing_mm=(0.6, 0.6), cine_fps=None, window=800.0,
                     level=200.0, slice_mm=0.8, patient_basis=None,
                     series_uid=uid)
    v = CTViewer()
    v.resize(900, 600)
    v.show()
    v.load_series(s, uid)
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    return v


def ct_alpha(v):
    if VTK:
        return [v.pane[k].actor.GetOpacity() for k in ("A", "B")]
    return [float(v.pane[k].material.opacity) for k in ("A", "B")]


v = mk_ct("op-a")
w = MainWindow()
w.show()
app.processEvents()

# ---- the top bar ------------------------------------------------------------
row = w._text_size_slider.parentWidget().layout()
order = [row.itemAt(i).widget() for i in range(row.count())]
i_tx = order.index(w._text_size_slider)
check("Image opacity label + slider right after Text size",
      order[i_tx + 1] is w._imgop_lbl
      and order[i_tx + 2] is w._img_opacity_slider, w._imgop_lbl.text())
check("range 0…100 %, starts at 100",
      (w._img_opacity_slider.minimum(), w._img_opacity_slider.maximum(),
       w._img_opacity_slider.value()) == (0, 100, 100))
check("CT at the start: the image fully opaque", ct_alpha(v) == [1.0, 1.0],
      ct_alpha(v))

orig_all = w._panes[0].all_viewers
w._panes[0].all_viewers = lambda: list(orig_all()) + [v]
w._img_opacity_slider.setValue(40)
app.processEvents()
check("slider 40 → the CT image of both panes at 0.4",
      np.allclose(ct_alpha(v), 0.4) and image_opacity.pct() == 40,
      ct_alpha(v))
check("not saved (each start at 100)",
      settings.load_ui_state("image_opacity_pct", None) is None)

if VTK:
    # the pixels: the image dims, the crosshair (an overlay) does not
    from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
    from vtkmodules.util.numpy_support import vtk_to_numpy

    def grab(k):
        p = v.pane[k]
        p.render()
        f = vtkWindowToImageFilter()
        f.SetInput(p.ren.GetRenderWindow())
        f.ReadFrontBufferOff()
        f.Update()
        im = f.GetOutput()
        nx, ny, _ = im.GetDimensions()
        a = vtk_to_numpy(im.GetPointData().GetScalars())
        return a.reshape(ny, nx, -1)[:, :, :3].astype(float)

    w._img_opacity_slider.setValue(100)
    app.processEvents()
    full = grab("B")
    w._img_opacity_slider.setValue(40)
    app.processEvents()
    dim = grab("B")
    grey = (np.abs(full[..., 0] - full[..., 1]) < 2) & \
        (np.abs(full[..., 1] - full[..., 2]) < 2) & (full[..., 0] > 60)
    ratio = float(np.median(dim[grey][:, 0] / full[grey][:, 0])) \
        if grey.any() else None
    check("VTK pixels: the grey image at ~40 % of its brightness",
          ratio is not None and 0.3 < ratio < 0.5, ratio)
    # the crosshair / ▲ (coloured overlays): their strongly coloured core
    # (the anti-aliased rim mixes with the image)
    spread = full.max(axis=2) - full.min(axis=2)
    col = spread > 150
    kept = (float(np.mean(np.abs(dim[col] - full[col]).max(axis=1) < 30))
            if col.any() else None)
    check("VTK pixels: the coloured crosshair kept at full strength",
          kept is not None and kept > 0.9, (kept, int(col.sum())))
else:
    w._img_opacity_slider.setValue(40)
    app.processEvents()
    src = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(
        "utf-8")
    i = src.index("mip = v._mip_img.get(key)")
    check("pygfx: the slab-MIP image painted at the opacity",
          "p.setOpacity(_io.alpha(v))" in src[i:i + 400])

# ---- a CT viewer made after the change starts at it ---------------------------
if VTK:                    # (the pygfx test venv: one pygfx viewer only)
    v2 = mk_ct("op-b")
    check("a CT opened later: at the slider's 0.4", np.allclose(
        ct_alpha(v2), 0.4), ct_alpha(v2))
    v2.close()

# ---- XA / IVUS canvas, IVUS long axis ----------------------------------------
from multi_dicomviewer.viewers.image_canvas import ImageCanvas  # noqa: E402
from multi_dicomviewer.viewers.long_axis_canvas import LongAxisCanvas  # noqa

cv = ImageCanvas()
cv.resize(200, 200)
cv.set_frame(np.full((100, 100), 250, np.uint8))


def centre(widget, fy=0.5):
    img = QImage(widget.size(), QImage.Format.Format_RGB32)
    img.fill(0)
    widget.render(img)
    c = img.pixelColor(widget.width() // 2, int(widget.height() * fy))
    return c.red()


for pct in (100, 40, 0):
    w._img_opacity_slider.setValue(pct)
    app.processEvents()
    r = centre(cv)
    exp = 10 + (250 - 10) * pct / 100.0         # over the #0a0a0a ground
    check(f"XA / IVUS image at {pct} %", abs(r - exp) < 12, (r, exp))

la = LongAxisCanvas()
la.resize(300, 120)
try:
    la.set_image(np.full((100, 60), 250, np.uint8))
    for pct in (100, 40):
        w._img_opacity_slider.setValue(pct)
        app.processEvents()
        r = centre(la, 0.3)             # (off the mid-row axis line)
        check(f"IVUS long axis at {pct} %",
              (r > 200) if pct == 100 else (60 < r < 140), r)
except Exception as exc:                                 # noqa: BLE001
    check("IVUS long axis", False, repr(exc))

w._img_opacity_slider.setValue(100)
app.processEvents()
check("back to 100: the CT image opaque again", ct_alpha(v) == [1.0, 1.0],
      ct_alpha(v))
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
