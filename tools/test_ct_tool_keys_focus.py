# -*- coding: utf-8 -*-
"""The CT tool keys (Z V R S G T W, C) work whatever has the focus (user
2026-12-01: R did nothing after a click in the vessel list — a key reached
the CT only while its image had the focus): the shell's window-wide keys
route them to the active pane's CT. A text box still takes the letters it
types; the image itself focused still works (no two shortcuts on a key).
Synthetic CT folder, real MainWindow, fake HOME, no dialogs.

    python tools/test_ct_tool_keys_focus.py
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

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QComboBox, QLineEdit,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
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


D = os.path.join(HOME, "data")
mk.make_ct(D, slices=40, size=128)
m = MainWindow()
m.resize(1400, 900)
m.show()
m.activateWindow()
app.processEvents()
m._load_paths([os.path.join(D, "ct")], m._panes[0])
check("a CT shown", wait(lambda: m._active.shown_series_uid() is not None))
QTest.qWait(300)
v = m._active.current_viewer()
check("… in the active pane", getattr(v, "handles_modality", "") == "CT")
if v is not None and getattr(v, "_mode", "") != "3D" and hasattr(v,
                                                                  "_set_mode"):
    v._set_mode("3D")
    app.processEvents()


def press(widget, ch):
    widget.setFocus()
    app.processEvents()
    QTest.keyClick(widget, getattr(Qt.Key, "Key_" + ch))
    app.processEvents()


tree = m.browser.tree
press(tree, "R")
check("focus in the info tab's list: R → Rotate",
      getattr(v, "_tool", None) == "ROTATE", getattr(v, "_tool", None))
press(tree, "Z")
check("… Z → Zoom", getattr(v, "_tool", None) == "ZOOM")
btn = next((b for b in m.findChildren(QComboBox) if b.isVisible()
            and not b.isEditable() and v.isAncestorOf(b)), None)
if btn is not None:
    press(btn, "G")
    check("focus on the CT's W/L combo: G → Paging",
          getattr(v, "_tool", None) == "PAGING", getattr(v, "_tool", None))
canvas = getattr(v, "canvas_a", None) or v
press(canvas, "T")
check("the image itself focused: T → Thick (not ambiguous)",
      getattr(v, "_tool", None) == "THICK", getattr(v, "_tool", None))
le = QLineEdit(m)
le.show()
before = getattr(v, "_tool", None)
press(le, "R")
check("a text box: the letter is typed, the tool stays",
      le.text().lower() == "r" and getattr(v, "_tool", None) == before,
      (le.text(), getattr(v, "_tool", None)))
le.deleteLater()
check("the shell's keys are on only for a CT (cine keys off)",
      all(sc.isEnabled() for sc in m._ct_key_shortcuts)
      and not any(sc.isEnabled() for sc in m._xa_shortcuts))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
