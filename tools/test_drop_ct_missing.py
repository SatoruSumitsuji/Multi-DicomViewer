# -*- coding: utf-8 -*-
"""Dropping another case's FullLv / corotree.json onto a viewer that holds
data (user 2026-12-02):
- no 「冠動脈ツリーと FullLv の元CT(SeriesUID)が一致しません…続行しますか？」 —
  the file goes to its own CT's slot and that CT is looked for at once;
- only when the CT is not found: 「元3DCTデータが見当たりません。手動で
  3DCTデータを探すか解析データのロードをキャンセルしてください」;
  キャンセル → the dropped data leaves the panel, the CT shown before is
  active again; 探す → the folder picked is scanned.
Real MainWindow + real CoronaryTreeWindow, synthetic CT, fake HOME; the
dialogs patched (none really shown).

    python tools/test_drop_ct_missing.py
"""
import json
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
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
boxes = []
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, _n=nm, **k: boxes.append((_n, a[2] if len(a) > 2 else ""))
        or QMessageBox.StandardButton.No))
folders = []
PICK = {"dir": ""}
QFileDialog.getExistingDirectory = staticmethod(
    lambda *a, **k: folders.append(a[1] if len(a) > 1 else "") or PICK["dir"])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def wait(cond, ms=20000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


asks = []
ANS = {"find": False}
MainWindow._coro_ct_missing_ask = lambda self: asks.append(1) or ANS["find"]

D = os.path.join(HOME, "data")
mk.make_ct(D, slices=30, size=96)
m = MainWindow()
m.resize(1300, 850)
m.show()
app.processEvents()
m._load_paths([os.path.join(D, "ct")], m._panes[0])
check("(setup) case 1's CT shown",
      wait(lambda: m._active.shown_series_uid() is not None))
QTest.qWait(300)
uid1 = m._active.shown_series_uid()
w = m._open_coronary_tree()
w._use_uid(uid1)
w._tree.add_root("rca", "RCA", "RCA", CenterLine.from_points(
    np.array([[0, 0, 0], [10, 0, 0]], float), step_mm=0.5).points)
w._populate()
key1 = w._active_uid

# another case's files, in a folder with no CT in it
OTHER = os.path.join(HOME, "case2")
os.makedirs(OTHER)
FL = os.path.join(OTHER, "case2.FullLv.json")
with open(FL, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-FullLV",
               "src": {"series_uid": "9.9.9.2", "src_dir": OTHER}}, f)
CT2 = os.path.join(OTHER, "case2.corotree.json")
with open(CT2, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-CoroTree",
               "series": {"series_uid": "9.9.9.3", "src_dir": OTHER},
               "vessels": []}, f)


def has_uid(u):
    return any(k and k.split("#", 1)[0] == u for k in w._by_uid)


# 1. FullLv of another case dropped → no question; CT not found → asked;
#    キャンセル → taken back out
boxes.clear()
asks.clear()
ANS["find"] = False
m._load_paths([FL])
app.processEvents()
check("FullLv of another case: no 「元CT(SeriesUID)が一致しません」 question",
      not any("一致しません" in b[1] or "SeriesUID" in b[1] for b in boxes),
      boxes)
check("… loaded into its own CT's slot first", has_uid("9.9.9.2"))
check("CT not in its folder: 「元3DCTデータが見当たりません…」 asked (once)",
      wait(lambda: asks == [1], 15000) and len(asks) == 1, asks)
QTest.qWait(300)
check("キャンセル: the dropped FullLv taken out of the panel",
      not has_uid("9.9.9.2"), list(w._by_uid))
check("… case 1 active again (its tree still there)",
      w._active_uid == key1 and "rca" in w._tree.vessels,
      (w._active_uid, key1))
check("… no folder dialog (cancelled before it)", folders == [], folders)

# 2. a corotree of another case: the same
asks.clear()
boxes.clear()
m._load_paths([CT2])
check("corotree of another case: asked when its CT is not found",
      wait(lambda: asks == [1], 15000), asks)
QTest.qWait(300)
check("キャンセル: the dropped corotree taken out, case 1 active again",
      not has_uid("9.9.9.3") and w._active_uid == key1, list(w._by_uid))
check("… no other question on the way",
      not any("一致しません" in b[1] for b in boxes), boxes)

# 3. 探す: the folder picked is scanned (the CT really there → shown)
ANS["find"] = True
FL1 = os.path.join(OTHER, "case1.FullLv.json")
with open(FL1, "w", encoding="utf-8") as f:
    json.dump({"format": "MDV-FullLV",
               "src": {"series_uid": "9.9.9.4", "src_dir": OTHER}}, f)
asks.clear()
folders.clear()
PICK["dir"] = OTHER
m._load_paths([FL1])
check("探す: the folder dialog follows the message",
      wait(lambda: len(folders) == 1, 15000) and asks == [1], (asks, folders))
check("… the dropped data stays (the CT is being looked for)",
      has_uid("9.9.9.4"))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
