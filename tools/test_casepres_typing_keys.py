# -*- coding: utf-8 -*-
"""Case Presentation: typing in the table never fires the main window's
one-letter shortcuts (user 2026-12-23: typing a コメント on a selected,
not-yet-editing cell stepped series / reloaded CTs — F / A, the cine
S / T / E / D / R / W / V / Z — and a crash followed). Now:

* a selected コメント cell + a typing key → the editor opens with that
  character (F / A too); no shortcut fires;
* another column: F / A step rows (navRow), other typing keys do nothing;
* Shift+F / Shift+A stay the panel's 次 / 前; Ctrl+… untouched;
* an open editor works as before.

And the operation records (crash_log.op) in the session log: numbered, a
repeat written too; a layout change, a series step, a CT viewer freed, a
Case Presentation row shown. Real MainWindow; fake HOME; no real dialogs.

    python tools/test_casepres_typing_keys.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp(prefix="mdv_cptype_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QShortcut  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QFileDialog, QLineEdit,  # noqa: E402
                             QMenu, QMessageBox, QTableWidgetItem)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QMenu.exec = lambda *a, **k: None
from multi_dicomviewer.core import crash_log, settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import case_presentation_window as cpw  # noqa: E402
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
mw._open_case_presentation()
app.processEvents()
cp = mw._casepres_win
tb = cp._table

# record, never run, the main window's / the panel's shortcuts and row steps
fired = []
for sc in mw.findChildren(QShortcut):
    k = sc.key().toString()
    try:
        sc.activated.disconnect()
    except TypeError:
        pass
    sc.activated.connect(lambda k=k: fired.append(k))
nav = []
try:
    tb.navRow.disconnect()
except TypeError:
    pass
tb.navRow.connect(lambda d: nav.append(d))

tb.setRowCount(2)
for r in range(2):
    for c in range(tb.columnCount()):
        it = QTableWidgetItem("")
        if c != cpw.C_COMMENT:
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
        tb.setItem(r, c, it)

LETTERS = "fastedrwvz"


def type_on(col, text, kind):
    mw._active.current_viewer = lambda: SimpleNamespace(handles_modality=kind)
    mw._sync_xa_shortcuts()
    if tb.state() == tb.State.EditingState:
        tb.closePersistentEditor(tb.currentItem())
        tb.setCurrentItem(None)
    tb.setCurrentCell(0, col)
    tb.setFocus()
    app.processEvents()
    fired.clear()
    nav.clear()
    for ch in text:
        w = QApplication.focusWidget() or tb
        QTest.keyClick(w, ch)
        app.processEvents()


for kind in ("XA", "IVUS", "CT"):
    type_on(cpw.C_COMMENT, LETTERS, kind)
    ed = QApplication.focusWidget()
    check(f"{kind}: typing on a selected コメント → no main-window shortcut",
          fired == [], fired)
    check(f"{kind}: … the editor opened with every character (f / a too)",
          tb.state() == tb.State.EditingState and isinstance(ed, QLineEdit)
          and ed.text() == LETTERS, (type(ed).__name__,
                                     getattr(ed, "text", lambda: "")()))
    check(f"{kind}: … no row step", nav == [], nav)
    tb.closePersistentEditor(tb.item(0, cpw.C_COMMENT))
    tb.item(0, cpw.C_COMMENT).setText("")

    type_on(cpw.C_TIME, "fa", kind)
    check(f"{kind}: another column: F / A step rows, no shortcut",
          nav == [1, -1] and fired == [], (nav, fired))
    type_on(cpw.C_TIME, "stedrwvz1 ", kind)
    check(f"{kind}: … other typing keys do nothing (no shortcut, no edit)",
          fired == [] and nav == []
          and tb.state() != tb.State.EditingState, (fired, nav))

# Shift+F / Shift+A: still the panel's 次 / 前 (not taken by the table)
type_on(cpw.C_COMMENT, "", "XA")
QTest.keyClick(tb, Qt.Key.Key_F, Qt.KeyboardModifier.ShiftModifier)
QTest.keyClick(tb, Qt.Key.Key_A, Qt.KeyboardModifier.ShiftModifier)
app.processEvents()
check("Shift+F / Shift+A from the table: the panel's 次 / 前 shortcuts",
      fired == ["Shift+F", "Shift+A"] and tb.state() != tb.State.EditingState,
      fired)
fired.clear()
QTest.keyClick(tb, "D", Qt.KeyboardModifier.ShiftModifier)
app.processEvents()
check("Shift+letter (not F / A) on コメント: typed (an upper-case start)",
      tb.state() == tb.State.EditingState
      and QApplication.focusWidget().text() == "D" and fired == [],
      (fired,))
tb.closePersistentEditor(tb.item(0, cpw.C_COMMENT))
tb.item(0, cpw.C_COMMENT).setText("")
# an editor already open: the keys type (as before)
type_on(cpw.C_COMMENT, "", "XA")
tb.editItem(tb.item(0, cpw.C_COMMENT))
app.processEvents()
ed = QApplication.focusWidget()
for ch in "fa st":
    QTest.keyClick(ed, ch)
app.processEvents()
check("editor open: keys type, no shortcut", fired == []
      and ed.text() == "fa st", (fired, ed.text()))
tb.closePersistentEditor(tb.item(0, cpw.C_COMMENT))

# ---- operation records in the session log -------------------------------
crash_log.op("probe")
crash_log.op("probe")
path = crash_log._note["path"]
txt = Path(path).read_text(encoding="utf-8") if path else ""
check("op records: in the session log (crash_logs, this HOME)",
      bool(path) and path.startswith(HOME) and "[op]" in txt, path)
probes = [ln for ln in txt.splitlines() if ln.endswith(" probe")]
check("… numbered, a repeat written too", len(probes) == 2
      and probes[0] != probes[1], probes)
mw._apply_layout("1x1")
mw._apply_layout("2x2")
mw._nav_pane_series(mw._panes[0], "next")
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
pane = mw._panes[1]
# a stand-in CT viewer (no VTK needed): the free path's calls only
stub = SimpleNamespace(clear=lambda: None, finalize_gl=lambda: None,
                       setParent=lambda p: None, deleteLater=lambda: None)
pane._viewers[Modality.CT] = stub
_rw = pane._stack.removeWidget
pane._stack.removeWidget = lambda w: None
mw._free_pane_ct_for_reload(pane)
pane._stack.removeWidget = _rw
cp._rows = [{"comment": "", "k": 1}, {"comment": "", "k": 2}]
try:
    cp._show_row(cp._rows[1])
except Exception:                                        # noqa: BLE001
    pass                       # (no study behind the row — fine here)
txt = Path(path).read_text(encoding="utf-8")
for want in ("layout 1x1", "layout 2x2", "series step next (pane 1)",
             "CT viewer freed (pane 2)", "Case Presentation: row 2 shown"):
    check(f"… records '{want}'", want in txt, txt[-600:])
check("… no patient detail: only the action and pane numbers",
      all(("[op]" not in ln) or len(ln) < 120 for ln in txt.splitlines()))

mw.close()
print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
