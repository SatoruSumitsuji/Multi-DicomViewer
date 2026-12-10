"""IVUS long axis: the mouse cursor tells what a drag does (user 2026-12-10)
— the system's plain four-way arrow over the strip (up/down = rotate the cut
plane, left/right = width); while dragging, the locked axis' arrow; the normal
cursor with no strip. Synthetic data."""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from multi_dicomviewer.viewers.long_axis_canvas import LongAxisCanvas  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        FAILS.append(name)


c = LongAxisCanvas()
c.resize(600, 200)
c.show()
app.processEvents()


def shape():
    if not c.testAttribute(Qt.WidgetAttribute.WA_SetCursor):
        return None
    return c.cursor().shape()


def mouse(kind, x, y, buttons, button=Qt.MouseButton.LeftButton):
    g = c.mapToGlobal(QPointF(x, y))
    ev = QMouseEvent(kind, QPointF(x, y), g, button, buttons,
                     Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(c, ev)
    app.processEvents()


S = Qt.CursorShape
mouse(QEvent.Type.MouseMove, 100, 100, Qt.MouseButton.NoButton,
      Qt.MouseButton.NoButton)
check("no strip → the normal cursor", shape() is None, shape())

c.set_image(np.full((64, 120), 100, np.uint8))
app.processEvents()
mouse(QEvent.Type.MouseMove, 100, 100, Qt.MouseButton.NoButton,
      Qt.MouseButton.NoButton)
check("over the strip → four-way arrow", shape() == S.SizeAllCursor, shape())

mouse(QEvent.Type.MouseButtonPress, 300, 100, Qt.MouseButton.LeftButton)
check("pressed, not yet dragged → still four-way", shape() == S.SizeAllCursor)
mouse(QEvent.Type.MouseMove, 300, 130, Qt.MouseButton.LeftButton)
check("vertical drag (rotate) → up/down arrow", shape() == S.SizeVerCursor,
      shape())
mouse(QEvent.Type.MouseMove, 340, 135, Qt.MouseButton.LeftButton)
check("stays up/down for the whole drag", shape() == S.SizeVerCursor)
mouse(QEvent.Type.MouseButtonRelease, 340, 135, Qt.MouseButton.NoButton)
check("released → four-way again", shape() == S.SizeAllCursor, shape())

mouse(QEvent.Type.MouseButtonPress, 300, 100, Qt.MouseButton.LeftButton)
mouse(QEvent.Type.MouseMove, 340, 102, Qt.MouseButton.LeftButton)
check("horizontal drag (width) → left/right arrow",
      shape() == S.SizeHorCursor, shape())
mouse(QEvent.Type.MouseButtonRelease, 340, 102, Qt.MouseButton.NoButton)
check("released → four-way", shape() == S.SizeAllCursor)

c.clear()
check("strip cleared → the normal cursor",
      shape() in (None, S.ArrowCursor), shape())

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
os._exit(0 if not FAILS else 1)
