# -*- coding: utf-8 -*-
"""_coro_show_point (一括自動延長 shows each line's distal end, user
2026-12-03): the 3-D point becomes the image / crosshair centre of both
panes — also in the Mac pygfx viewer (user 2026-12-11: it did nothing
there, the viewer has no _image / _center_camera), with no undo step.
Run on the VTK viewer, else the pygfx one.

    python tools/test_coro_show_point.py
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    KIND = "VTK"
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    KIND = "pygfx"
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + f"[{KIND}] " + name,
          info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((80, 100, 100), -50, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="show-pt")
v = CTViewer()
v.resize(1100, 700)
v.show()
v.load_series(ser, "sp")
app.processEvents()
v._set_mode("3D")
app.processEvents()
P = np.array([12.0, 30.5, 22.0])
n_undo = len(getattr(v, "_undo_cmds", []) or [])
idx = getattr(v, "_undo_idx", 0)
v._coro_show_point(P)
app.processEvents()
check("the crosshair centre moved to the point",
      np.allclose(v._center, P), v._center)
check("both panes' planes go through it",
      all(np.allclose(v._pc[k], P) for k in ("A", "B")),
      {k: v._pc[k] for k in ("A", "B")})
for k in ("A", "B"):
    x, y = v._world3d_to_out(k, P)
    check(f"pane {k}: the point at the plane origin", abs(x) < 1e-6
          and abs(y) < 1e-6, (x, y))
if isinstance(getattr(v, "_pan", None), dict):
    check("pygfx: the pan reset (the point at the image centre)",
          all(np.allclose(v._pan[k], 0.0) for k in ("A", "B")))
check("no undo step",
      len(getattr(v, "_undo_cmds", []) or []) == n_undo
      and getattr(v, "_undo_idx", 0) == idx)
v.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
