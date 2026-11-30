# -*- coding: utf-8 -*-
"""Auto-Track tries going on from the stop section ONCE by itself before it
asks to re-set the centre (user 2026-11-30): after 「中心点を再設定」,
「中心を指定して続ける」 → Auto-Track 開始 with nothing moved often went on.

* the retry goes on → one report with the total length, one undo step back
  to the line before the run's retry point;
* the retry gets nowhere either → the stop-section point is taken back and
  the usual dialog (with 「中心を指定して続ける」) comes, once;
* a cancel / reaching a line is never retried.

Real VTK CTViewer, extend_vessel faked; dialogs patched.

    python tools/test_autotrack_retry.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM", "offscreen"))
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
vol[28:33, 38:43, :] = 380                       # a straight vessel along x
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.5, 0.5),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="retry-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "retry")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v._coro_work_on = lambda: True
P0 = [[10.0, 20.0, 15.0], [16.0, 20.0, 15.0]]

dialogs = []
ATP.show_result = lambda *a, **k: dialogs.append((a[1], k.get("extra"))) or -1
script = []                                      # per call: "stop" / "go"
calls = []


def fake_extend(vol_, dims, p3, prm=None, cancel=None, progress=None,
                on_step=None, guided=False, log=None):
    kind = script.pop(0)
    p3 = np.asarray(p3, float)
    calls.append((kind, p3[-1].tolist(), guided))
    end, d = p3[-1], np.array([1.0, 0.0, 0.0])
    lg = [{"lumen": 380, "bg": -80, "start": True,
           "params": {"step_mm": 3.0}},
          {"line": 0, "step": 1, "P": end.tolist(), "d": d.tolist(),
           "event": "", "regions": 0, "rejected": []}]
    if log is not None:
        log.extend(lg)
    if kind == "go":
        path = np.array([end + d * k for k in range(0, 21, 5)], float)
        tr = CAE.Segment(path=path, ctrl=path, parent=-1, depth=0,
                         stop="lumen")
        return CAE.ExtendResult(trunk=tr, stop="lumen", log=lg)
    return CAE.ExtendResult(trunk=None, stop=kind, log=lg)


CAE.extend_vessel = fake_extend


def fresh():
    v._draft = None
    if v._cpr is not None:
        v._exit_cpr()
    v._measures["B"] = [m for m in v._measures["B"] if m.get("id") != 88]
    pts = [tuple(map(float, v._world3d_to_out("B", np.array(q)))) for q in P0]
    v._measures["B"].append({"id": 88, "type": "polyline", "pts": pts,
                             "pts3d": [list(q) for q in P0],
                             "color": "#ffff00"})
    mi = len(v._measures["B"]) - 1
    v._enter_cpr("B", mi)
    app.processEvents()
    return mi


def mi_of():
    return next(i for i, q in enumerate(v._measures["B"]) if q.get("id") == 88)


def pts():
    return [list(map(float, q)) for q in v._measures["B"][mi_of()]["pts3d"]]


# 1) stops, the retry from the stop section goes on
mi = fresh()
script[:] = ["lumen", "go"]
calls.clear()
dialogs.clear()
out = v._cpr_autotrack("B", mi)
app.processEvents()
check("stop → retried once by itself from the stop section (3 mm on)",
      len(calls) == 2 and calls[1][2] is True
      and abs(calls[1][1][0] - (P0[-1][0] + 3.0)) < 1e-6, calls)
check("… it went on: ONE report, the total length",
      len(dialogs) == 1 and out is not None and out.get("retried")
      and out["trunk_mm"] > 15, (len(dialogs), out and out.get("trunk_mm")))
check("… the line runs on past the stop section",
      pts()[-1][0] > P0[-1][0] + 15, pts()[-1])
v._undo_last()
app.processEvents()
check("… ONE Ctrl+Z: back to the line before the run",
      np.allclose(pts(), P0), pts())

# 2) the retry gets nowhere either → the point back, asked once
mi = fresh()
script[:] = ["lumen", "lumen"]
calls.clear()
dialogs.clear()
out = v._cpr_autotrack("B", mi)
app.processEvents()
check("retry gets nowhere: tried twice, then asked ONCE",
      len(calls) == 2 and len(dialogs) == 1, (calls, len(dialogs)))
check("… the dialog offers 「中心を指定して続ける」",
      dialogs and dialogs[0][1] and any("中心" in x or "centre" in x.lower()
                                        or "center" in x.lower()
                                        for x in dialogs[0][1]), dialogs)
check("… the stop-section point is taken back (the line as before)",
      np.allclose(pts(), P0), pts())

# 3) cancel / reached a line: never retried
for kind in ("cancel", "existing"):
    mi = fresh()
    script[:] = [kind]
    calls.clear()
    dialogs.clear()
    v._cpr_autotrack("B", mi)
    app.processEvents()
    check(f"stop '{kind}': not retried", len(calls) == 1 and not script,
          calls)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
