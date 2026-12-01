# -*- coding: utf-8 -*-
"""Which info-tab row is highlighted after a folder drop (user 2026-12-01):
- a folder dropped ON an image pane: the image file shown (its series row,
  study opened) — not the study name — from the first display on, also in
  the thumbnail grid;
- a folder dropped on the info tab (no image shown): the new study's name.
Synthetic 2-image CR folder, real MainWindow, fake HOME, no dialogs.

    python tools/test_drop_highlight.py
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
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
from pydicom.uid import generate_uid  # noqa: E402
from multi_dicomviewer.ui import study_browser as sb  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def make_folder(name):
    d = os.path.join(HOME, name)
    os.makedirs(d)
    mk.STUDY_UID = generate_uid()          # one new study per folder
    for i in (1, 2):
        ds = mk._base("1.2.840.10008.5.1.4.1.1.1", "CR")
        ds.SeriesInstanceUID = generate_uid()
        ds.SeriesNumber = 1
        ds.InstanceNumber = i
        ds.Rows = ds.Columns = 64
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0
        ds.PixelData = (np.random.default_rng(i).integers(
            0, 4000, (64, 64))).astype(np.uint16).tobytes()
        ds.save_as(os.path.join(d, f"im{i}.dcm"), enforce_file_format=True)
    return d


def wait(cond, ms=8000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


m = MainWindow()
m.resize(1200, 800)
m.show()
app.processEvents()
tree = m.browser.tree

# ---- dropped on an image pane: the shown file is highlighted --------------
m._load_paths([make_folder("pane")], m._panes[0])
check("pane drop: an image is shown",
      wait(lambda: m._active.shown_series_uid() is not None))
QTest.qWait(200)
uid = m._active.shown_series_uid()
it = tree.currentItem()
se = it.data(0, sb._ROLE) if it is not None else None
check("… its file row is highlighted (not the study name)",
      isinstance(se, sb.Series) and se.series_uid == uid,
      it.text(0) if it is not None else None)
check("… the row is visible (study opened)",
      it is not None and it.isSelected() and it.parent().isExpanded())
th = m.browser._current_thumb_series()
check("… and the same file in the thumbnail grid",
      th is not None and th.series_uid == uid)

# ---- dropped on the info tab: the new study's name ------------------------
m._load_paths([make_folder("tab")])
check("tab drop: the new study's name is highlighted",
      wait(lambda: tree.currentItem() is not None
           and tree.currentItem().data(0, sb._ROLE) is None
           and tree.current_study_key() is not None
           and tree.current_study_key()[0] == mk.STUDY_UID),
      tree.currentItem().text(0) if tree.currentItem() else None)
check("… selected, no image loaded for it",
      tree.currentItem().isSelected()
      and m._active.shown_series_uid() == uid)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
