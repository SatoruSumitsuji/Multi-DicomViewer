# -*- coding: utf-8 -*-
"""Anonymize and DICOM Info (shown / hidden) are kept across a restart
(user 2026-12-19): the app opens as it was closed — the View menu, the
top-row buttons and the Studies panel's buttons all in that state, and a
CT opened then anonymized / without its tag text. The tag selection and
the anonymize profile were kept already. A second MainWindow stands in for
the restart. Fake HOME; no real dialogs.

    python tools/test_anon_dicom_info_restart.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_anonrs_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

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
import make_test_data as mk  # noqa: E402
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


def wait(cond, ms=30000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


def controls(m):
    return {"anon_act": m._anon_act.isChecked(),
            "anon_btn": m._anon_btn.isChecked(),
            "browser_anon": m.browser.btn_anon.isChecked(),
            "hide_act": m._hide_overlay_act.isChecked(),
            "tags_btn": m._tags_btn.isChecked(),
            "browser_dicom": m.browser.btn_dicom.isChecked()}


# ---- first run: the defaults, then both switched -----------------------------
m1 = MainWindow()
m1.show()
app.processEvents()
check("first start: not anonymized, DICOM Info shown",
      not m1._anon and not m1._overlay_hidden
      and controls(m1) == {"anon_act": False, "anon_btn": False,
                           "browser_anon": False, "hide_act": False,
                           "tags_btn": True, "browser_dicom": True},
      controls(m1))
m1._anon_btn.click()                     # Anonymous on (top row)
m1._tags_btn.click()                     # DICOM Info off (top row)
app.processEvents()
check("switched: kept in ui_state.json",
      settings.load_ui_state("anonymize_on") is True
      and settings.load_ui_state("dicom_overlay_hidden") is True)
m1.close()
m1.deleteLater()
app.processEvents()

# ---- "restart": as it was closed ---------------------------------------------
m2 = MainWindow()
m2.show()
app.processEvents()
check("restart: anonymized and DICOM Info off",
      m2._anon and m2._overlay_hidden)
check("… every control shows it (View menu, top row, Studies panel)",
      controls(m2) == {"anon_act": True, "anon_btn": True,
                       "browser_anon": True, "hide_act": True,
                       "tags_btn": False, "browser_dicom": False},
      controls(m2))
D = os.path.join(HOME, "data")
mk.make_ct(D, slices=20, size=64)
pane = m2._panes[0]
m2._load_paths([os.path.join(D, "ct")], pane)
ok = wait(lambda: pane.shown_series_uid() is not None)
QTest.qWait(300)
v = pane.current_viewer()
check("a CT opened: anonymized, no tag text",
      ok and v is not None and getattr(v, "_anon", None) is True
      and not m2._effective_kw(v), (ok, getattr(v, "_anon", None)))
m2.browser.btn_anon.click()              # Studies panel: Anonymous off
m2.browser.btn_dicom.click()             # Studies panel: DICOM Info on
app.processEvents()
check("switched back from the Studies panel: kept too",
      settings.load_ui_state("anonymize_on") is False
      and settings.load_ui_state("dicom_overlay_hidden") is False
      and not v._anon and m2._effective_kw(v))
m2.close()
m2.deleteLater()
app.processEvents()
m3 = MainWindow()
app.processEvents()
check("the next start: as switched back",
      not m3._anon and not m3._overlay_hidden
      and controls(m3)["tags_btn"] and not controls(m3)["anon_btn"],
      controls(m3))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
