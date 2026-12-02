# -*- coding: utf-8 -*-
"""The short-axis right-click 「Auto-Track 開始」 on EITHER end edit point
(user 2026-12-02: after Auto-Track from the distal end, the proximal end
offered none — only the last edit point had it). Both ends can be tracked
before SaveNext / SaveEdit; from the first point the line is turned round
first (as the handle menu's Auto-Track there); a middle point offers none.
Real VTK CTViewer, extend_vessel faked; dialogs patched; fake HOME.

    python tools/test_autotrack_both_ends_sax.py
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
from multi_dicomviewer.core import cpr_autoextend as CAE  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import autotrack_progress as ATP  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


vol = np.full((80, 120, 120), -80, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="both-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "both")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v._coro_work_on = lambda: True
ATP.show_result = lambda *a, **k: -1
calls = []


def fake_extend(vol_, dims, p3, prm=None, cancel=None, progress=None,
                on_step=None, guided=False, log=None):
    """10 mm on along the line's last direction."""
    p3 = np.asarray(p3, float)
    calls.append(p3[-1].round(2).tolist())
    d = p3[-1] - p3[-2]
    d /= np.linalg.norm(d)
    path = np.array([p3[-1] + d * k for k in (0, 5, 10)], float)
    tr = CAE.Segment(path=path, ctrl=path, parent=-1, depth=0, stop="lumen")
    return CAE.ExtendResult(trunk=tr, stop="lumen", log=[])


CAE.extend_vessel = fake_extend
P0 = [[20.0, 20.0, 15.0], [25.0, 21.0, 15.0], [30.0, 20.0, 15.0]]
v._meas_seq += 1
v._measures["B"].append({
    "id": v._meas_seq, "type": "polyline", "color": "#ffff00",
    "pts": [tuple(map(float, v._world3d_to_out("B", np.array(q))))
            for q in P0], "pts3d": [list(q) for q in P0]})
v._enter_cpr("B", len(v._measures["B"]) - 1)
app.processEvents()


def line():
    return np.asarray(v._cpr_src_measure()["pts3d"], float)


def ext_past(L, P):
    """How far the line's end beyond *P* (the end nearer it) reaches."""
    P = np.asarray(P, float)
    e = L[0] if np.linalg.norm(L[0] - P) < np.linalg.norm(L[-1] - P) else L[-1]
    return float(np.linalg.norm(e - P))


# 1. distal end (last edit point): offered, tracks from there
v._cpr_jump_ctrl_end(True)
check("short-axis on the last edit point: 「Auto-Track 開始」 offered",
      v._cpr_autotrack_center_ok())
v._cpr_autotrack_resume()
app.processEvents()
L1 = line()
check("… Auto-Track from the distal end (+10 mm past it)",
      calls and np.allclose(calls[-1], P0[-1], atol=0.2)
      and abs(ext_past(L1, P0[-1]) - 10.0) < 0.3,
      (calls, L1.round(1).tolist()))

# 2. then the proximal end (the user's first point): offered too
first = int(np.argmin(np.linalg.norm(L1 - np.array(P0[0]), axis=1)))
check("(setup) the user's first point is an end of the line",
      first in (0, len(L1) - 1), first)
v._cpr_jump_ctrl_end(first == len(L1) - 1)
check("after it, short-axis on the FIRST point's end: offered too "
      "(was: none)", v._cpr_autotrack_center_ok(), v._cpr_at_ctrl())
calls.clear()
v._cpr_autotrack_resume()
app.processEvents()
L2 = line()
check("… Auto-Track from the proximal end (+10 mm before the first point)",
      calls and np.allclose(calls[-1], P0[0], atol=0.2)
      and abs(ext_past(L2, P0[0]) - 10.0) < 0.3
      and abs(ext_past(L2, P0[-1]) - 10.0) < 0.3,
      (calls, L2.round(1).tolist()))
check("… both extensions kept (one line, both ends tracked)",
      len(L2) == len(P0) + 4, len(L2))

# 3. a middle edit point: none
v._cpr_jump_ctrl_end(False)
v._cpr_jump_ctrl(+1)
app.processEvents()
k = v._cpr_at_ctrl()
check("a middle edit point: no 「Auto-Track 開始」",
      k not in (None, 0, len(line()) - 1) and not v._cpr_autotrack_center_ok(),
      k)

for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / f).read_text(encoding="utf-8")
    check(f"{f}: the short-axis menu uses it",
          "if self._cpr_autotrack_center_ok():" in s
          and "self._cpr_autotrack_resume()" in s)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
