# -*- coding: utf-8 -*-
"""Exit after Draw Point / Draw Line, Territory Manage / Save greyed
(user 2026-12-11).

- Draw Line turns Measure on to trace; Draw Point taking over and Exit
  left it on — the frame orange and 「Measuring (view control: Alt)」, so
  Exit seemed to do nothing. Now both turn it off (frame red again).
- Territory Manage: greyed like Territory Calc until an LV (FullLv) and a
  tree are both there (or a Territory is loaded); Territory Save greyed
  with no Territory — and a disabled button now READS greyed (the viewer
  style gave every button the same colours).
Run on the VTK viewer, else the pygfx one.

    python tools/test_coro_exit_measure.py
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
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
                   patient_basis=None, series_uid="exit-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "ex")
app.processEvents()
v._set_mode("3D")
app.processEvents()
STATE = {}
shell = SimpleNamespace(
    coronary_seed_trace=lambda vw, pts: {"lines": 1},
    ct_mode_state=lambda vw: dict(STATE))
v._ct_mode_shell = lambda: shell
v._ct_current_mode = lambda: "coronary"
v._coronary_mode = True
v._coro_ao_local = np.array([10.0, 10.0, 10.0])
v._coronary_sync_ui()


def orange():
    return "#ff8c00" in v._frames[v._active_pane].styleSheet()


# ---- Draw Line → Draw Point → run → Exit ------------------------------------
v._cpr_draw_btn.click()
app.processEvents()
check("Draw Line: Measure on (to trace), the frame orange",
      v._meas_on and orange())
v._cpr_pt_btn.click()
app.processEvents()
check("Draw Point takes over: Draw Line off, its Measure off too",
      not v._coronary_mpr_pending and not v._meas_on and v._seed_on())
v._seed_pts = [np.array([25.0, 20.0, 20.0])]
v._cpr_pt_btn.click()                            # → Yes → run
app.processEvents()
check("after the run: Draw Point off, Measure off, the frame red",
      getattr(v, "_seed_state", 1) is None and not v._meas_on
      and not orange())
v._coronary_mode = True
v._cpr_draw_btn.click()                          # Draw Line again …
app.processEvents()
v._cpr_exit_btn.click()                          # … and Exit
app.processEvents()
check("Draw Line → Exit: Measure off, the frame red (Exit works)",
      not v._meas_on and not orange() and not v._coronary_mpr_pending,
      (v._meas_on, orange()))

# ---- Territory Manage / Save -------------------------------------------------
if hasattr(v, "refresh_ct_mode_bar") and getattr(v, "_ct_terr_btn", None):
    def bar(**st):
        STATE.clear()
        STATE.update(st)
        v.refresh_ct_mode_bar()
        app.processEvents()
        return (v._ct_terr_btn.isEnabled(), v._ct_terr_mgr_btn.isEnabled(),
                v._ct_terr_save_btn.isEnabled())

    v._ct_lv_ready = lambda: False
    check("a tree, no LV: Calc / Manage / Save all greyed",
          bar(tree="x.corotree.json") == (False, False, False),
          bar(tree="x.corotree.json"))
    check("LV + tree, nothing computed: Calc / Manage usable, Save greyed",
          bar(tree="x.corotree.json", full="x.FullLv.json")
          == (True, True, False))
    check("a Territory there: Manage and Save usable",
          bar(tree="x.corotree.json", full="x.FullLv.json", terr=True)[1:]
          == (True, True))
    ss = v.styleSheet()
    check("a disabled button reads greyed (viewer style has :disabled)",
          "QPushButton:disabled" in ss)
else:
    print(f"[{KIND}] (no CT mode bar here — Territory buttons not checked)")
v.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
