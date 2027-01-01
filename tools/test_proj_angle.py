# -*- coding: utf-8 -*-
"""Copy Proj.Angle / Paste Proj.Angle (user 2027-01-02): in the right-click
(export) menu of an angio and a CT pane.

- Copy: an angio (not a rotational run) / a CT 3-D pane (not during CPR);
  greyed on images without an angle (IVUS).
- Paste: a CT 3-D pane, with an angle copied; never on an angio.
- Paste turns the CT pane to look from that angle (its readout then shows
  it); the text goes to the system clipboard too.

Fake HOME; no real menu is opened (QMenu.exec is replaced).

    python tools/test_proj_angle.py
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
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import proj_angle as pa  # noqa: E402
from multi_dicomviewer.viewers.image_canvas import ImageCanvas  # noqa: E402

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


# ---- the menu: QMenu.exec replaced — records the items, picks one ------------
seen = {}
PICK = {"text": None}


def _exec(self, *a, **k):
    acts = [x for x in self.actions() if not x.isSeparator()]
    seen.update({x.text(): x.isEnabled() for x in acts})
    for x in acts:
        if PICK["text"] and x.text().startswith(PICK["text"]):
            return x if x.isEnabled() else None
    return None


QMenu.exec = _exec

# ---- text / rotational -------------------------------------------------------
check("fmt: LAO30 CRA20 / RAO12.5 CAU7",
      pa.fmt(30, 20) == "LAO30 CRA20" and pa.fmt(-12.5, -7) == "RAO12.5 CAU7",
      (pa.fmt(30, 20), pa.fmt(-12.5, -7)))
check("a rotational run (per-frame angle increments) is told apart",
      pa.is_rotational(SimpleNamespace(
          PositionerPrimaryAngleIncrement=[0.0, 1.5, 1.5]))
      and not pa.is_rotational(SimpleNamespace(PositionerPrimaryAngle=30.0))
      and not pa.is_rotational(SimpleNamespace(
          PositionerPrimaryAngleIncrement=[0.0, 0.0])))

# ---- an angio canvas: Copy on, Paste greyed ------------------------------------
pa.clear()
cv = ImageCanvas()
cv.resize(300, 300)
cv.set_frame(np.full((100, 100), 120, np.uint8))
cv.proj_angle = (-32.4, 21.0)
_orig_menu = cv._export_menu


def _cv_menu(x, y):
    seen.clear()
    _orig_menu(x, y)


cv._export_menu = _cv_menu
PICK["text"] = pa.COPY_LABEL
cv._export_menu(150, 150)
check("angio: 「Copy Proj.Angle」 on, 「Paste Proj.Angle」 greyed",
      seen.get(pa.COPY_LABEL) is True
      and seen.get(pa.PASTE_LABEL) is False, seen)
check("angio: Copy keeps its angle, the text on the clipboard",
      pa.current() == (-32.4, 21.0)
      and QApplication.clipboard().text() == "RAO32.4 CRA21",
      (pa.current(), QApplication.clipboard().text()))
PICK["text"] = None
cv._export_menu(150, 150)
pl = [k for k in seen if k.startswith(pa.PASTE_LABEL)]
check("angio after a copy: Paste still greyed (an angio cannot turn)",
      pl and seen[pl[0]] is False, seen)
# IVUS / a rotational run: no angle → both greyed
cv.proj_angle = None
cv._export_menu(150, 150)
check("no angle (IVUS / a rotational run): Copy greyed",
      seen.get(pa.COPY_LABEL) is False, seen)

from multi_dicomviewer.viewers.xa_viewer import XAViewer  # noqa: E402
rot = SimpleNamespace(_ds=SimpleNamespace(
    PositionerPrimaryAngle=-100.0, PositionerSecondaryAngle=0.0,
    PositionerPrimaryAngleIncrement=[0.0, 2.0, 2.0]))
fix = SimpleNamespace(_ds=SimpleNamespace(
    PositionerPrimaryAngle=30.0, PositionerSecondaryAngle=-20.0))
check("XA: a fixed view's angle is copied, a rotational run's is not",
      XAViewer._proj_angle(fix) == (30.0, -20.0)
      and XAViewer._proj_angle(rot) is None,
      (XAViewer._proj_angle(fix), XAViewer._proj_angle(rot)))

# ---- CT ----------------------------------------------------------------------------
ser = LoadedSeries(modality=Modality.CT,
                   volume=np.full((60, 80, 80), 300, np.int16),
                   spacing_mm=(0.6, 0.6), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.8, patient_basis=None,
                   series_uid="pa-ct")
v = CTViewer()
v.resize(1000, 600)
v.show()
v.load_series(ser, "pa-ct")
app.processEvents()
v._set_mode("3D")
app.processEvents()
if getattr(v, "_header", None) is None:   # (the export menu needs one)
    v._header = SimpleNamespace(PatientID="", Modality="CT")
_orig_export_pane = v._export_pane


def _export(which, x, y):
    seen.clear()
    _orig_export_pane(which, x, y)


v._export_pane = _export
pa.clear()
PICK["text"] = None
v._export_pane("B", 200, 200)
check("CT 3-D pane, nothing copied: Copy on, Paste greyed",
      seen.get(pa.COPY_LABEL) is True and seen.get(pa.PASTE_LABEL) is False,
      seen)
v._set_angio_angle("B", 30, 20)
app.processEvents()
PICK["text"] = pa.COPY_LABEL
v._export_pane("B", 200, 200)
check("CT: Copy takes the pane's readout angle (LAO30 CRA20)",
      pa.current() == (30.0, 20.0), pa.current())
pa.copy(-45.0, 25.0)                     # (as if copied from an angio)
PICK["text"] = pa.PASTE_LABEL
v._export_pane("A", 200, 200)
app.processEvents()
got = v._angio_angle_vals("A")
check("CT: Paste turns the pane to the copied angle (RAO45 CRA25)",
      got is not None and tuple(got) == (-45, 25), got)
check("… its readout shows it", v._angio_angle("A") == "RAO45 CRA25",
      v._angio_angle("A"))
PICK["text"] = None
v._export_pane("A", 200, 200)
pl = [k for k in seen if k.startswith(pa.PASTE_LABEL)]
check("the Paste item names the copied angle",
      pl == [f"{pa.PASTE_LABEL}  (RAO45 CRA25)"] and seen[pl[0]], pl)
# CPR on: both greyed
_cpr0 = v._cpr
v._cpr = object()                         # (no repaint while it is set)
st = pa.ct_menu_state(v, "B")
v._cpr = _cpr0
check("CPR on: Copy / Paste greyed", st == (False, False), st)
# not a 3-D view: greyed
check("not a 3-D view: greyed", pa.ct_menu_state(
    SimpleNamespace(_mode="2D"), "A") == (False, False))
v.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
