# -*- coding: utf-8 -*-
"""AoRoute.json / LMend.json dropped — each file, or the folder they were
saved in — open their 3DCT and show the AoRoute点 / LMend点 (user
2026-12-19). LM_log.json is never read (dropped with them, it is left out —
no warning, no DICOM scan of it).

- a point file now records the CT's folder (src_dir) → the CT opened from
  it; an older file without it → the CT by its series UID where it was last
  opened on this PC; neither → the folder is asked (here: cancelled — no
  crash, the points still kept);
- dropped while the CT is open: shown at once.

Fake HOME, a made-up CT, no real dialogs.

    python tools/test_landmark_drop_opens_ct.py
"""
import glob
import json
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_lmdrop_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QFileDialog, QMenu,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QMenu.exec = lambda *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import pydicom  # noqa: E402

import make_test_data as mk  # noqa: E402
from multi_dicomviewer.core import coronary_landmark_files as lmf  # noqa: E402
from multi_dicomviewer.ui import main_window as mwmod  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

if os.environ.get("MDV_PYGFX"):          # the Mac viewer (no VTK there)
    import multi_dicomviewer.viewers.ct_viewer_pygfx as cvp  # noqa: E402
    mwmod._CTViewer = cvp.CTViewer

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def wait(cond, ms=60000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


D = os.path.join(HOME, "data")
mk.make_ct(D, slices=20, size=64)
CT = os.path.join(D, "ct")
f0 = sorted(glob.glob(os.path.join(CT, "*")))[0]
UID = str(pydicom.dcmread(f0, stop_before_pixels=True).SeriesInstanceUID)
SER = {"series_uid": UID, "series_number": "1", "date": "20260101",
       "src_dir": CT}
CPR = os.path.join(HOME, "cases", "CPR@001")
AO, LM = [10.0, 11.0, 12.0], [14.0, 15.0, 16.0]
pa = lmf.save_point(CPR, "AoRoute", AO, SER)
pl = lmf.save_point(CPR, "LMend", LM, SER)
plog = os.path.join(CPR, "LM_log.json")
with open(plog, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-LMlog", "log": [{"ok": False}]}, f)

check("a point file records the CT's folder",
      json.load(open(pa, encoding="utf-8")).get("src_dir") == CT)
check("LM_log.json is not a point file", not lmf.is_landmark_json(plog)
      and lmf.is_lm_log(plog))


def shown_viewer(m):
    for p in m._panes:
        if p.shown_series_uid() and UID.split("#")[0] in str(
                p.shown_series_uid()):
            return p.current_viewer()
    return None


def ct_points(v):
    ao = v._coro_ao_root() if v is not None else None
    lms = (v._coro_ostia_get() if v is not None and hasattr(
        v, "_coro_ostia_get") else None)
    return ao, lms


# ---- 1. the 3 files dropped (no CT open) ------------------------------------
m = MainWindow()
m.show()
app.processEvents()
warned = []
m._coro_ct_missing_ask = lambda: warned.append(1) or False
m._load_paths([pa, pl, plog])
ok = wait(lambda: shown_viewer(m) is not None
          and getattr(shown_viewer(m), "_vol", None) is not None)
QTest.qWait(2500)
v = shown_viewer(m)
check("files dropped: the 3DCT opened and shown", ok, ok)
w = m._corotree_win
ao = w.ao_root_for_series(UID) if w is not None else None
got = w.landmarks_for_series(UID) if w is not None else None
check("… the AoRoute点 on it", ao is not None and np.allclose(ao, AO), ao)
check("… the LMend点 on it", got is not None
      and np.allclose(got["ostia"].get("LM"), LM), got)
vao = v._coro_ao_root() if v is not None else None
check("… the viewer has them (drawn)", vao is not None
      and np.allclose(vao, AO), vao)
check("… LM_log.json ignored: no question, no warning", not warned)
m.close()
m.deleteLater()
app.processEvents()

# ---- 2. an older file (no src_dir): the CT where it was last opened --------
OLD = os.path.join(HOME, "old", "CPR@002")
SER_OLD = dict(SER)
SER_OLD.pop("src_dir")
po = lmf.save_point(OLD, "AoRoute", [20.0, 21.0, 22.0], SER_OLD)
d = json.load(open(po, encoding="utf-8"))
d.pop("src_dir", None)
json.dump(d, open(po, "w", encoding="utf-8"))
check("(setup) the CT's place remembered on this PC from step 1",
      bool(settings.load_ct_location(UID)))
m2 = MainWindow()
m2.show()
app.processEvents()
m2._coro_ct_missing_ask = lambda: False
m2._load_paths([OLD])                   # the folder dropped
ok = wait(lambda: shown_viewer(m2) is not None
          and getattr(shown_viewer(m2), "_vol", None) is not None)
QTest.qWait(500)
w2 = m2._corotree_win
ao2 = w2.ao_root_for_series(UID) if w2 is not None else None
check("an older file's folder dropped: the CT opened (where it was last "
      "opened)", ok, ok)
check("… its AoRoute点", ao2 is not None and np.allclose(ao2, [20, 21, 22]),
      ao2)

# ---- 3. dropped while the CT is open: shown at once ------------------------
pl2 = lmf.save_point(os.path.join(HOME, "x", "CPR@003"), "LMend",
                     [30.0, 31.0, 32.0], SER)
m2._load_paths([pl2])
QTest.qWait(500)
got = w2.landmarks_for_series(UID)
check("dropped with the CT open: the LMend点 at once",
      np.allclose(got["ostia"].get("LM"), [30, 31, 32]), got)
m2.close()
m2.deleteLater()
app.processEvents()

# ---- 4. nowhere to find it: asked (cancelled) — no crash --------------------
QTest.qWait(2500)                # (the last window's late re-remember done)
settings.save_ct_location(UID, os.path.join(HOME, "gone"))
NONE = os.path.join(HOME, "none", "CPR@004")
pn = lmf.save_point(NONE, "AoRoute", [1.0, 2.0, 3.0],
                    {"series_uid": UID, "src_dir": os.path.join(HOME, "gone")})
m3 = MainWindow()
m3.show()
app.processEvents()
asked = []
m3._coro_ct_missing_ask = lambda: asked.append(1) or False
m3._load_paths([pn])
wait(lambda: bool(asked), 60000)
w3 = m3._corotree_win
ao3 = w3.ao_root_for_series(UID) if w3 is not None else None
check("not found: the folder asked (cancelled), the point still kept",
      asked and ao3 is not None and np.allclose(ao3, [1, 2, 3]),
      (asked, ao3))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
