# -*- coding: utf-8 -*-
"""The move arrows of a draggable menu (menu_drag) only on its frame (user
2026-12-21: they stayed on over the items and the image now and then — a
cursor set on the open menu's own window was not put back once the mouse
left the menu from its frame). Now an application override cursor: on over
the frame, off over an item, outside the menu, on leaving and on closing;
kept while dragging. No real menu is opened.

    python tools/test_menu_drag_cursor.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu  # noqa: E402

app = QApplication.instance() or QApplication([])
import multi_dicomviewer.ui.menu_drag as md  # noqa: E402
from multi_dicomviewer.ui.menu_drag import make_draggable  # noqa: E402
md.WIDGET_CURSOR = False                 # the override way (Windows) first

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


mn = make_draggable(QMenu())
a1 = mn.addAction("one")
mn.addSeparator()
mn.addAction("two")
mn.resize(mn.sizeHint())
mn.move(300, 300)
f = mn._mdv_drag


def ov():
    c = QApplication.overrideCursor()
    return None if c is None else c.shape()


def ev(typ, local, btn=Qt.MouseButton.NoButton, btns=None):
    g = mn.mapToGlobal(local)
    return QMouseEvent(typ, QPointF(local), QPointF(g), btn,
                       btn if btns is None else btns,
                       Qt.KeyboardModifier.NoModifier)


def move(p, held=False):
    f.eventFilter(mn, ev(QEvent.Type.MouseMove, p, Qt.MouseButton.NoButton,
                         Qt.MouseButton.LeftButton if held
                         else Qt.MouseButton.NoButton))


item = mn.actionGeometry(a1).center()
frame = QPoint(2, item.y())
outside = QPoint(mn.width() + 40, item.y())
SA = Qt.CursorShape.SizeAllCursor
check("no override at first", ov() is None)
move(frame)
check("on the frame: the move arrows", ov() == SA, ov())
move(item)
check("frame → an item: normal", ov() is None, ov())
move(frame)
move(outside)
check("frame → outside the menu (the image): normal", ov() is None, ov())
move(frame)
move(frame)
check("still on the frame: one override only (not stacked)",
      ov() == SA and f._arrows)
f.eventFilter(mn, QEvent(QEvent.Type.Leave))
check("leaving the menu: normal", ov() is None, ov())
move(frame)
f.eventFilter(mn, ev(QEvent.Type.MouseButtonPress, frame,
                     Qt.MouseButton.LeftButton))
move(item, held=True)                            # dragging over an item
check("dragging: the arrows kept", ov() == SA, ov())
f.eventFilter(mn, QEvent(QEvent.Type.Leave))
check("… a leave while dragging: kept", ov() == SA, ov())
f.eventFilter(mn, ev(QEvent.Type.MouseButtonRelease, item,
                     Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
check("released over an item: normal", ov() is None, ov())
move(frame)
f.eventFilter(mn, QEvent(QEvent.Type.Hide))
check("the menu closed on the frame: no override left", ov() is None, ov())
move(frame)
f.eventFilter(mn, QEvent(QEvent.Type.Close))
check("… closed: none left", ov() is None, ov())
QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
move(frame)
move(item)
check("someone else's override (wait) is left as it was",
      ov() == Qt.CursorShape.WaitCursor, ov())
QApplication.restoreOverrideCursor()
check("(and gone when they restore it)", ov() is None, ov())

# ---- the watch (user 2027-01-02: the arrows found on over the image while
# editing CPR lines): with no leave / hide arriving, the override still goes
import time  # noqa: E402


def wait(ms):
    t_end = time.time() + ms / 1000.0
    while time.time() < t_end:
        app.processEvents()
        time.sleep(0.01)


move(frame)
check("(watch) the arrows on, the menu not shown", ov() == SA, ov())
wait(md.WATCH_MS * 3)
check("(watch) the menu hidden, no Hide event seen → the arrows off",
      ov() is None and not f._arrows and not md._ON, (ov(), md._ON))

mn2 = make_draggable(QMenu())
b1 = mn2.addAction("one")
mn2.resize(mn2.sizeHint())
mn2.move(300, 300)
f2 = mn2._mdv_drag
f2.eventFilter(mn2, QMouseEvent(
    QEvent.Type.MouseMove, QPointF(2, 5),
    QPointF(mn2.mapToGlobal(QPoint(2, 5))), Qt.MouseButton.NoButton,
    Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
check("(watch) a second menu: the arrows on", ov() == SA, ov())
from PyQt6 import sip  # noqa: E402
sip.delete(mn2)                      # deleted with the arrows on
app.processEvents()
wait(md.WATCH_MS * 3)
check("(watch) the menu deleted with the arrows on → off, none left",
      ov() is None and not md._ON, (ov(), md._ON))

# shown, the cursor off its frame, no move / leave reaching the menu
# (offscreen only: a real menu is never put on the screen)
if app.platformName() == "offscreen":
    mn3 = make_draggable(QMenu())
    mn3.addAction("one")
    mn3.resize(mn3.sizeHint())
    mn3.move(300, 300)
    mn3.show()
    app.processEvents()
    f3 = mn3._mdv_drag
    f3.eventFilter(mn3, QMouseEvent(
        QEvent.Type.MouseMove, QPointF(2, 5),
        QPointF(mn3.mapToGlobal(QPoint(2, 5))), Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    from PyQt6.QtGui import QCursor  # noqa: E402
    cp = mn3.mapFromGlobal(QCursor.pos())
    off_frame = not f3._on_frame(cp)
    wait(md.WATCH_MS * 3)
    check("(watch) shown, the cursor off its frame → the arrows off",
          (ov() is None and not md._ON) if off_frame else True,
          (ov(), cp, off_frame))
    f3._off = (0, 0)                     # dragging: kept whatever the cursor
    f3._arrows = False
    f3._set_arrows(True)
    wait(md.WATCH_MS * 3)
    check("(watch) while dragging: kept", ov() == SA, ov())
    f3._off = None
    mn3.hide()
    app.processEvents()
    check("(watch) closed (aboutToHide): off", ov() is None and not md._ON,
          (ov(), md._ON))
    mn3.deleteLater()
    app.processEvents()

# ---- macOS (user 2026-12-30): the menu's own cursor, never an override ----
md.WIDGET_CURSOR = True
mn = make_draggable(QMenu())
a1 = mn.addAction("one")
mn.addSeparator()
mn.addAction("two")
mn.resize(mn.sizeHint())
mn.move(300, 300)
f = mn._mdv_drag
item = mn.actionGeometry(a1).center()
frame = QPoint(2, item.y())
outside = QPoint(mn.width() + 40, item.y())


def cur():
    """None = the normal cursor (the menu's own unset → the arrow)."""
    s = mn.cursor().shape()
    return None if s == Qt.CursorShape.ArrowCursor else s


move(frame)
check("mac: on the frame → the menu's own cursor = the move arrows, "
      "no override", cur() == SA and ov() is None, (cur(), ov()))
move(item)
check("mac: frame → an item: normal", cur() is None and ov() is None,
      (cur(), ov()))
move(frame)
move(outside)
check("mac: frame → outside (the image): normal, nothing left on",
      cur() is None and ov() is None, (cur(), ov()))
move(frame)
f.eventFilter(mn, QEvent(QEvent.Type.Leave))
check("mac: leaving: normal", cur() is None and ov() is None)
move(frame)
f.eventFilter(mn, ev(QEvent.Type.MouseButtonPress, frame,
                     Qt.MouseButton.LeftButton))
move(item, held=True)
check("mac: dragging: the arrows kept", cur() == SA and ov() is None)
f.eventFilter(mn, ev(QEvent.Type.MouseButtonRelease, item,
                     Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
check("mac: released over an item: normal", cur() is None)
move(frame)
f.eventFilter(mn, QEvent(QEvent.Type.Hide))
check("mac: closed on the frame: nothing left", cur() is None
      and ov() is None)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
