# -*- coding: utf-8 -*-
"""A right-click menu that can be moved by dragging its frame (user
2026-12-19: the CPR line's edit menu covered the line being edited).

``make_draggable(menu)`` widens the menu's outer frame a little; a left-drag
that starts on the frame — or on a separator — moves the open menu, the
cursor showing the move arrows there. The items work as before, and the
menu stays open after the drag (its release is not passed on, which would
close it).

The move arrows are an application override cursor, on only while the
cursor is on the frame (user 2026-12-21: they stayed on over the image and
the items now and then): the open menu holds the mouse, so a cursor set on
the menu window itself was not put back once the mouse left the menu from
its frame (Windows) — the override is set and removed on the screen at
once, wherever the mouse is.

On macOS the arrows are the menu's own cursor instead (user 2026-12-30:
there the override came out the other way round — the arrows over the
image and the normal cursor over the menu: the open menu window puts its
own cursor back over itself, and once the mouse has left it the menu gets
no move / leave to take the override away). The menu's own cursor shows
only over the menu, so it cannot stay on over the image."""
from __future__ import annotations

import sys

from PyQt6.QtCore import QEvent, QObject, Qt

#: the frame (px) round the items that grabs the menu
FRAME_PX = 8
#: the move arrows as the menu's own cursor (macOS), not an override
WIDGET_CURSOR = sys.platform == "darwin"


class _MenuDrag(QObject):
    def __init__(self, menu):
        super().__init__(menu)
        self._menu = menu
        self._off = None             # cursor − menu top-left while dragging
        self._arrows = False         # the move-arrows override is on

    def _set_arrows(self, on: bool) -> None:
        """The move arrows on (the frame) / off (anywhere else)."""
        on = bool(on)
        if on == self._arrows:
            return
        try:
            if WIDGET_CURSOR:                            # macOS (12-30)
                if on:
                    self._menu.setCursor(Qt.CursorShape.SizeAllCursor)
                else:
                    self._menu.unsetCursor()
                self._arrows = on
                return
            from PyQt6.QtWidgets import QApplication     # (here: a stand-in
            if on:                                       # QtWidgets in tests)
                QApplication.setOverrideCursor(Qt.CursorShape.SizeAllCursor)
            else:
                QApplication.restoreOverrideCursor()
            self._arrows = on
        except Exception:                              # noqa: BLE001
            pass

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
            self._set_arrows(self._on_frame(ev.position().toPoint()))
        elif et == QEvent.Type.MouseButtonRelease:
            if self._off is not None:
                self._off = None
                self._set_arrows(self._on_frame(ev.position().toPoint()))
                return True          # (a release off the items closes it)
        elif et == QEvent.Type.Leave:
            if self._off is None:
                self._set_arrows(False)          # (a submenu, the image)
        elif et in (QEvent.Type.Hide, QEvent.Type.Close):
            self._off = None
            self._set_arrows(False)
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
