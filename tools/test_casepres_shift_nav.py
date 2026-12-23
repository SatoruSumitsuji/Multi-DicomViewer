# -*- coding: utf-8 -*-
"""Case Presentation: Shift+F / Shift+A (次 / 前) work while the panel is open
(user 2026-12-23: they did nothing, Shift+Alt+F / A did). The main window's
own Shift+F / Shift+A (the active pane's last / first image) are off while
the panel is open — also after the active pane changes (it used to turn
them back on: two app-wide shortcuts on one key → Qt fires neither); back
on when the panel is closed. Fake HOME; no real dialogs.

    python tools/test_casepres_shift_nav.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp(prefix="mdv_cpnav_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QShortcut  # noqa: E402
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
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


mw = MainWindow()
mw.resize(1200, 800)
mw.show()
app.processEvents()


def live(seq):
    """the ENABLED app-wide shortcuts on *seq* (the main window's + the
    panel's)"""
    return [sc for sc in mw.findChildren(QShortcut)
            if sc.isEnabled() and sc.key().toString() == seq
            and sc.context() == Qt.ShortcutContext.ApplicationShortcut]


def as_active(kind):
    """the active pane shows a viewer of *kind* (XA / CT / '')"""
    mw._active.current_viewer = lambda: SimpleNamespace(
        handles_modality=kind)
    mw._sync_xa_shortcuts()
    app.processEvents()


as_active("XA")
check("panel closed: the main window's Shift+F / Shift+A on (one each)",
      len(live("Shift+F")) == 1 and len(live("Shift+A")) == 1
      and live("Shift+F")[0] in mw._nav_shift_scs)

mw._open_case_presentation()
app.processEvents()
cp = mw._casepres_win
check("panel open", cp.isVisible())
check("panel open: Shift+F / Shift+A = the panel's only",
      [s for s in live("Shift+F")] == [cp._series_nav_scs[0]]
      and [s for s in live("Shift+A")] == [cp._series_nav_scs[1]],
      (live("Shift+F"), live("Shift+A")))
for kind in ("CT", "IVUS", "XA"):
    as_active(kind)
    check(f"… the active pane changes ({kind}): still the panel's only "
          "(the cause: the main window's turned back on)",
          len(live("Shift+F")) == 1 and len(live("Shift+A")) == 1
          and live("Shift+F")[0] is cp._series_nav_scs[0],
          (kind, live("Shift+F")))

# the keys themselves reach the panel
went = []
cp._nav_shortcut = lambda target: went.append(target)
for sc in cp._series_nav_scs:            # (re-bind to the recorder)
    sc.activated.disconnect()
cp._series_nav_scs[0].activated.connect(lambda: cp._nav_shortcut(+1))
cp._series_nav_scs[1].activated.connect(lambda: cp._nav_shortcut(-1))
amb = []
for sc in mw.findChildren(QShortcut):
    sc.activatedAmbiguously.connect(lambda s=sc: amb.append(s.key().toString()))
mw.activateWindow()
mw.setFocus()
app.processEvents()
QTest.keyClick(mw, Qt.Key.Key_F, Qt.KeyboardModifier.ShiftModifier)
QTest.keyClick(mw, Qt.Key.Key_A, Qt.KeyboardModifier.ShiftModifier)
app.processEvents()
check("Shift+F → 次, Shift+A → 前 (no ambiguity)",
      went == [+1, -1] and not amb, (went, amb))

cp.hide()
app.processEvents()
as_active("XA")
check("panel closed again: the main window's Shift+F / Shift+A back, the "
      "panel's off", len(live("Shift+F")) == 1
      and live("Shift+F")[0] in mw._nav_shift_scs
      and not cp._series_nav_scs[0].isEnabled())
as_active("")
check("… and off where the active pane has no series list (as before)",
      not live("Shift+F"))

mw.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
