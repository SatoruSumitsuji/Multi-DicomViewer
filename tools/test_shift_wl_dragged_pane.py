# -*- coding: utf-8 -*-
"""Shift+WL takes the DRAGGED pane's W/L as the base (user 2026-12-09).

Before, Shift+WL always started from the LEFT pane's W/L. Now: a Shift+WL
drag on the left pane starts from the left pane's W/L, on the right pane from
the right pane's — both panes end with the same value; a plain WL drag still
moves only the dragged pane. Real CT viewers (VTK; pygfx where installed),
the MPR drag; the VR drag paths are checked in the source.

    python tools/test_shift_wl_dragged_pane.py
"""
import os
import re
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
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
except Exception:                                        # noqa: BLE001
    VtkViewer = None
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxViewer
except Exception:                                        # noqa: BLE001
    GfxViewer = None


def mk(cls):
    vol = np.full((60, 64, 64), 40.0, np.float32)
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(1.0, 1.0),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=1.0,
                     patient_basis=None, series_uid="wl")
    v = cls()
    v.resize(1000, 600)
    v.show()
    v.load_series(s, "wl")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    v._tool = "WL"
    return v


def start(v):
    v._wl["A"] = [400.0, 40.0]
    v._wl["B"] = [1500.0, 300.0]


def run(cls, tag):
    v = mk(cls)
    start(v)
    v._drag("B", 10, -5, shift=True)
    check(f"{tag}: Shift+WL on the RIGHT pane starts from the right pane",
          v._wl["A"] == [1520.0, 310.0] and v._wl["B"] == [1520.0, 310.0],
          str(v._wl))
    start(v)
    v._drag("A", 10, -5, shift=True)
    check(f"{tag}: Shift+WL on the LEFT pane starts from the left pane",
          v._wl["A"] == [420.0, 50.0] and v._wl["B"] == [420.0, 50.0],
          str(v._wl))
    start(v)
    v._drag("B", 10, -5, shift=False)
    check(f"{tag}: plain WL moves only the dragged pane",
          v._wl["A"] == [400.0, 40.0] and v._wl["B"] == [1520.0, 310.0],
          str(v._wl))
    v.close()
    app.processEvents()


ran = 0
for cls, tag in ((VtkViewer, "VTK"), (GfxViewer, "pygfx")):
    if cls is None:
        print(f"SKIP {tag} (not installed)")
        continue
    run(cls, tag)
    ran += 1
check("at least one viewer ran", ran >= 1)

for f, base in (("ct_viewer.py", ("key", "which")),
                ("ct_viewer_pygfx.py", ("key", "which"))):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(encoding="utf-8")
    check(f"{f}: no Shift+WL base on the left pane any more",
          not re.search(r'self\._wl\["A"\]\[[01]\]', s))
    check(f"{f}: VR + MPR Shift+WL take the dragged pane",
          all(f"self._wl[{b}][1] - dy" in s for b in base)
          or (f == "ct_viewer.py" and "float(self._wl[key][1]) - dy" in s
              and "self._wl[which][1] - dy" in s))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
