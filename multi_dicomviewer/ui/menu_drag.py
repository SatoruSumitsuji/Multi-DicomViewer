# -*- coding: utf-8 -*-
"""A right-click menu that can be moved by dragging its frame (user
2026-12-19: the CPR line's edit menu covered the line being edited).

``make_draggable(menu)`` widens the menu's outer frame a little; a left-drag
that starts on the frame — or on a separator — moves the open menu, the
cursor showing the move arrows there. The items work as before, and the
menu stays open after the drag (its release is not passed on, which would
close it)."""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, Qt

#: the frame (px) round the items that grabs the menu
FRAME_PX = 8


class _MenuDrag(QObject):
    def __init__(self, menu):
        super().__init__(menu)
        self._menu = menu
        self._off = None             # cursor − menu top-left while dragging

    def _on_frame(self, pos) -> bool:
        m = self._menu
        if not m.rect().contains(pos):
            return False
        a = m.actionAt(pos)
        return a is None or a.isSeparator()

    def eventFilter(self, obj, ev):          # noqa: N802 (Qt name)
        et = ev.type()
        if et == QEvent.Type.MouseButtonPress:
            if (ev.button() == Qt.MouseButton.LeftButton
                    and self._on_frame(ev.position().toPoint())):
                self._off = (ev.globalPosition().toPoint()
                             - self._menu.pos())
                return True
        elif et == QEvent.Type.MouseMove:
            if self._off is not None:
                self._menu.move(ev.globalPosition().toPoint() - self._off)
                return True
            if self._on_frame(ev.position().toPoint()):
                self._menu.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self._menu.unsetCursor()
        elif et == QEvent.Type.MouseButtonRelease:
            if self._off is not None:
                self._off = None
                return True          # (a release off the items closes it)
        elif et == QEvent.Type.Hide:
            self._off = None
        return False


def make_draggable(menu):
    """Let *menu* (a QMenu) be moved by dragging its frame. Returns it."""
    if menu is None or getattr(menu, "_mdv_drag", None) is not None:
        return menu
    try:
        menu.setContentsMargins(FRAME_PX, FRAME_PX, FRAME_PX, FRAME_PX)
        menu.setMouseTracking(True)
        f = _MenuDrag(menu)
        menu.installEventFilter(f)
        menu._mdv_drag = f
    except Exception:                                  # noqa: BLE001
        pass
    return menu
