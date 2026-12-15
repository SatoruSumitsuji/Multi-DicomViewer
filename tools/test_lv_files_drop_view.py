# -*- coding: utf-8 -*-
"""The LV files dropped one by one (MV-AoV / Apex / Epi / Bld .json, user
2026-12-15) open on LVモード's view as a dropped FullLv does: the drop path
MainWindow._poll_lv_apply only applied them (the CT's first orientation).
Now: right = the long axis Apex → MV-AoV point (θ = 0 = the head across the
axis), left = the short axis head up, its crossline vertical; a Bld among
them (Blood/Endo editing opened) goes back to the selector first.

Real CT viewer (VTK, else pygfx) on a synthetic volume (no patient data),
the real drop poller on a stand-in window; fake HOME, no real dialogs.

    python tools/test_lv_files_drop_view.py
"""
import math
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
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.exec = lambda self: 0
QMenu.exec = lambda self, *a, **k: None
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def unit(a):
    a = np.asarray(a, float)
    return a / np.linalg.norm(a)


# ---- a synthetic 'LV': an ellipsoid of contrast along a tilted axis --------
H = 0.8
NZ, NY, NX = 110, 120, 120
vol = np.full((NZ, NY, NX), -40.0, np.float32)
APEX = np.array([40.0, 60.0, 25.0])
MV = np.array([62.0, 50.0, 70.0])             # the MV-AoV point
A = unit(MV - APEX)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in (NZ, NY, NX)),
                         indexing="ij")
Q = np.stack([xx, yy, zz], -1) - APEX
al = Q @ A
rr = np.linalg.norm(Q - al[..., None] * A, axis=-1)
vol[(al > 0) & (al < np.linalg.norm(MV - APEX)) & (rr < 14.0)] = 350.0
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="lv-tl-uid")
v = CTViewer()
v.resize(1400, 800)
v.show()
v.load_series(ser, "lv")
for _ in range(5):
    app.processEvents()
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

# the dropped files: MV-AoV point + apex
v._lv_valves["mitral"] = (MV.copy(), A.copy(), 4.0)
v._lv_mvaov = {"kind": "mv-aov-point"}
v._lv_apex = APEX.copy()
files = {"valve_mitral": v._lv_mv_payload(), "apex": v._lv_apex_payload()}


def reset():
    v._lv_valves["mitral"] = None
    v._lv_mvaov = None
    v._lv_apex = None
    v._frame["A"] = v._ortho(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    v._frame["B"] = v._ortho(np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    v._cross_ang["A"] = 0.0


class _Active:
    def current_viewer(self):
        return v

    def is_still(self):
        return False


class _Win:
    _active = _Active()

    def _coronary_display_uid(self, uid):
        return True


Hp = unit(np.array([0.0, 0.0, 1.0]) - A[2] * A)     # pbasis None: head = +Z


def home_checks(tag):
    uA, vA, nA = (np.asarray(x, float) for x in v._frame["A"])
    uB, vB, nB = (np.asarray(x, float) for x in v._frame["B"])
    check(f"{tag}: the MV-AoV point + apex applied",
          v._lv_apex is not None and v._lv_mvaov_on())
    check(f"{tag}: right = the long axis apex → MV-AoV point, θ = 0 = head",
          float(vB @ A) > 0.999 and float(uB @ Hp) > 0.999, (uB, vB))
    check(f"{tag}: left = the short axis seen apex → base, head up",
          np.allclose(nA, -A, atol=1e-6) and np.allclose(vA, Hp, atol=1e-6),
          (nA, vA))
    check(f"{tag}: the left crossline vertical (▶ right)",
          abs(float(v._cross_ang["A"]) - 90.0) < 1e-6, v._cross_ang["A"])


reset()
MainWindow._poll_lv_apply(_Win(), "lv-tl-uid", dict(files), 0)
for _ in range(5):
    app.processEvents()
home_checks("MV-AoV + Apex dropped")

# + a Bld: applying it opens Blood/Endo editing (stand-in: the real one needs
# a whole Blood analysis) → back to the selector, then the view
calls = []


def _fake_bld(data):
    calls.append("apply")
    v._lvv = {"observe": False}


def _fake_observe_exit():
    calls.append("observe")
    v._lvv["observe"] = True


v._lvv_apply_data = _fake_bld
v._lvv_observe_exit = _fake_observe_exit
reset()
MainWindow._poll_lv_apply(_Win(), "lv-tl-uid",
                          dict(files, blood={"type": "lvvol"}), 0)
for _ in range(5):
    app.processEvents()
check("+ Bld: Blood/Endo editing back to the selector (observe)",
      calls[:2] == ["apply", "observe"] and v._lv_current_submode() is None,
      (calls, v._lv_current_submode()))
home_checks("+ Bld dropped")
v._lvv = None

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
