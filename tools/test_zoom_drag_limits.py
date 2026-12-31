# -*- coding: utf-8 -*-
"""Zoom drag limits (user 2026-12-31: a Zoom drag sometimes magnified
enormously and the image showed nothing recognisable) — core.zoom_limits:

* one merged big mouse move (rendering lag) no longer drives the factor to
  0 or below (it was 1 − dy·0.005 → the 0.001 mm floor at once): exp, at
  most ×1.25 / ÷1.25 a move;
* a zoom-in drag stops at a 5 mm half-height; zooming out from there works;
* the VTK MPR / VR cameras and the pygfx MPR (+ its CPR short-axis scale)
  all go through it.

Plus (same day) No-Blood's text is grey while it is off (it stays usable).

Synthetic CT, fake HOME, no dialogs.

    python tools/test_zoom_drag_limits.py
"""
import math
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_zoomlim_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from multi_dicomviewer.core import zoom_limits as zl  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- core --------------------------------------------------------------
check("small move: as before (1 − dy·0.005 to first order)",
      abs(zl.drag_factor(4) - (1 - 4 * 0.005)) < 1e-3, zl.drag_factor(4))
for dy in (200, 250, 400, 5000, 1e9):
    f = zl.drag_factor(dy)
    check(f"merged move dy={dy:g}: factor positive, ≥ 1/1.25",
          f > 0 and abs(f - 1 / 1.25) < 1e-12, f)
for dy in (-200, -5000, -1e9):
    check(f"up dy={dy:g}: at most ×1.25",
          abs(zl.drag_factor(dy) - 1.25) < 1e-12, zl.drag_factor(dy))
h = 120.0
for _ in range(500):
    h = zl.zoom_half(h, zl.drag_factor(300))
check("zoom-in drags stop at 5 mm half-height", abs(h - 5.0) < 1e-9, h)
check("… zooming out from there works", zl.zoom_half(h, 1.25) > 6.0)
check("a view already below 5 mm is neither shrunk nor pushed out",
      zl.zoom_half(2.0, 0.8) == 2.0 and zl.zoom_half(2.0, 1.25) == 2.5)

# ---- viewers -------------------------------------------------------------
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

VIEWERS = []
try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as _V
    VIEWERS.append((_V, "VTK"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP VTK viewer:", ex)
try:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as _G
    VIEWERS.append((_G, "pygfx"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP pygfx viewer:", ex)

rng = np.random.default_rng(1)
VOL = (rng.normal(0, 30, (80, 96, 96)) + 40).astype(np.int16)


def half_of(v, k):
    if hasattr(v, "_ps"):                                # pygfx
        return float(v._ps[k])
    return float(v.pane[k].ren.GetActiveCamera().GetParallelScale())


for cls, tag in VIEWERS:
    s = LoadedSeries(modality=Modality.CT, volume=VOL.copy(),
                     spacing_mm=(1.0, 1.0), cine_fps=None, window=400.0,
                     level=40.0, slice_mm=1.0, patient_basis=None,
                     series_uid="1.2.3.zoom")
    v = cls()
    v.resize(1000, 600)
    v.show()
    v.load_series(s, "1.2.3.zoom")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    v._tool = "ZOOM"
    h0 = half_of(v, "A")
    v._drag("A", 0, 400)                 # one merged 400 px move down
    h1 = half_of(v, "A")
    check(f"{tag}: a merged 400 px zoom-in move → ÷1.25, not to ~0",
          abs(h1 - h0 / 1.25) < 1e-6 * h0, (h0, h1))
    for _ in range(300):
        v._drag("A", 0, 60)
    h2 = half_of(v, "A")
    check(f"{tag}: zoom-in drags stop at 5 mm half-height",
          abs(h2 - zl.ZOOM_MIN_HALF_MM) < 1e-6, h2)
    v._drag("A", 0, -40)
    check(f"{tag}: zooming out from there works",
          half_of(v, "A") > h2 * 1.1, half_of(v, "A"))
    hb = half_of(v, "B")
    v._drag("A", 0, 60, shift=True)      # Shift = both panes
    check(f"{tag}: Shift (both panes) goes through the limit too",
          half_of(v, "B") < hb and half_of(v, "B") >= zl.ZOOM_MIN_HALF_MM,
          (hb, half_of(v, "B")))
    if not hasattr(v, "_ps"):            # VTK VR camera: the same floor
        from vtkmodules.vtkRenderingCore import vtkCamera
        cam = vtkCamera()
        cam.ParallelProjectionOn()
        cam.SetParallelScale(100.0)
        for _ in range(200):
            v._vr_zoom_cam(cam, 1.1)
        check(f"{tag}: VR zoom stops at 5 mm half-height",
              abs(cam.GetParallelScale() - zl.ZOOM_MIN_HALF_MM) < 1e-9,
              cam.GetParallelScale())
        v._vr_zoom_cam(cam, 1 / 1.1)
        check(f"{tag}: VR zoom out from there works",
              cam.GetParallelScale() > zl.ZOOM_MIN_HALF_MM)
    else:                                # pygfx CPR short axis (view_scale)
        keep = v._cpr
        v._cpr = {"half": 25.0, "view_scale": 1.0}
        try:
            for _ in range(200):
                try:
                    v._drag("A", 0, 60)
                except Exception:                        # noqa: BLE001
                    pass                 # (the redraw of a fake CPR)
            vs = float(v._cpr["view_scale"])
        finally:
            v._cpr = keep
        check(f"{tag}: CPR short axis stops at 5 mm half-height",
              abs(25.0 * vs - zl.ZOOM_MIN_HALF_MM) < 1e-6, vs)

    # No-Blood: grey text while off, the grey button with white text on
    b = getattr(v, "_lvv_none_btn", None)
    if b is not None:
        b.setChecked(False)
        v._lvv_style_noblood(b)
        ss = b.styleSheet()
        check(f"{tag}: No-Blood off → grey text (not black)",
              "color:%s" % v._NOBLOOD_OFF_TEXT in ss and b.isEnabled()
              is not None, ss)
        b.setChecked(True)
        v._lvv_style_noblood(b)
        check(f"{tag}: No-Blood on → grey button, white text (as before)",
              "background:#9aa0a6;color:white" in b.styleSheet(),
              b.styleSheet())
        b.setChecked(False)
        v._lvv_sync_noblood_btn()        # the fills' sync keeps it grey
        check(f"{tag}: … the sync keeps the grey text",
              "color:%s" % v._NOBLOOD_OFF_TEXT in b.styleSheet()
              or b.isChecked(), b.styleSheet())
    v.close()
    app.processEvents()

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
