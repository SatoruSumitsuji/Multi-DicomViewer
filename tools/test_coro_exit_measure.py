# -*- coding: utf-8 -*-
"""Exit = leave CoronaryTreeモード → Simple View, greyed mid-step;
Territory Manage / Save greyed (user 2026-12-11).

- Draw Line turns Measure on to trace; Draw Point taking over turns it off.
- Exit is greyed while Draw Line is armed / Draw Point is setting points;
  after the run it goes back to Simple View (Measure off, frame red).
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
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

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
    coronary_seed_trace=lambda vw, pts, groups=None: {"lines": 1},
    ct_mode_state=lambda vw: dict(STATE))
v._ct_mode_shell = lambda: shell
v._ct_mode_sel = "coronary"                       # CoronaryTreeモード
v._coronary_mode = True
v._coro_ao_local = np.array([10.0, 10.0, 10.0])
v._coro_lm_local = {"ostia": {"LAD": np.array([1.0, 1.0, 1.0]),
                                "LCX": np.array([2.0, 1.0, 1.0])},
                      "grafts": []}     # LADos / LCXos set (12-14)
v._coronary_sync_ui()


def orange():
    return "#ff8c00" in v._frames[v._active_pane].styleSheet()


# ---- (Draw Line retired) → Draw Line/Point → run → Exit ----------------------
v._coronary_draw()                               # the old Draw Line
app.processEvents()
check("the old Draw Line is not armed any more (user 2026-12-16; the "
      "button is ManualTrack since 12-19)",
      not v._coronary_mpr_pending and not v._meas_on
      and v._cpr_exit_btn.isEnabled())
v._cpr_pt_btn.click()
app.processEvents()
check("Draw Line/Point on: no Measure, the frame orange",
      not v._coronary_mpr_pending and not v._meas_on and v._seed_on()
      and orange())
check("… Exit greyed while Draw Point sets points",
      not v._cpr_exit_btn.isEnabled())
v._coro_exit_clicked()                           # (even if called: no-op)
check("… and a call does nothing then (still CoronaryTree, Draw Point on)",
      v._ct_current_mode() == "coronary" and v._seed_on())
v._seed_pts = [np.array([25.0, 20.0, 20.0])]
v._cpr_pt_btn.click()                            # → Yes → run
app.processEvents()
check("after the run: Draw Point off, Measure off, the frame red",
      getattr(v, "_seed_state", 1) is None and not v._meas_on
      and not orange())
check("… Exit usable again", v._cpr_exit_btn.isEnabled())
check("the button reads 「Exit Mode」 (≠ SaveExit)",
      getattr(v._cpr_exit_btn, "_full_text",
              v._cpr_exit_btn.text()) == "Exit Mode",
      v._cpr_exit_btn.text())
# a line open (short-axis / parked): asked; No → stays in CoronaryTree
asked = []
_q = QMessageBox.question
QMessageBox.question = staticmethod(
    lambda *a, **k: (asked.append(a[2] if len(a) > 2 else ""),
                     QMessageBox.StandardButton.No)[1])
v._cpr_can_save = lambda: True
v._cpr_exit_btn.click()
app.processEvents()
check("a line open: Exit Mode asks (not greyed); No → still CoronaryTree",
      len(asked) == 1 and v._ct_current_mode() == "coronary", asked)
QMessageBox.question = _q                        # Yes from here
del v._cpr_can_save
v._cpr_exit_btn.click()                          # Exit
app.processEvents()
check("Exit → CoronaryTreeモード left, Simple View (Measure off, red frame)",
      v._ct_current_mode() == "standard" and not v._coronary_mode
      and not v._meas_on and not orange(),
      (v._ct_current_mode(), v._coronary_mode, v._meas_on, orange()))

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
