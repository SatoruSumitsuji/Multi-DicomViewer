"""A guide window floating over the top of an image pane (user 2026-12-25:
the Epi trace's steps, shown as the CPR Auto-Track's floating window — the
yellow 「AutoTrack描画停止・計算継続」 box over the top of the images).

A frameless, click-through tool window owned by the viewer (a child widget
would hide under the GL canvas; owned, it stays above the main window only
and goes with the viewer). ``GuideBox.show(anchor, main, sub)`` puts it at
the top centre of *anchor* (40 px below its top, as the Auto-Track stop
button), wrapping to the pane's width; called again it only follows the
pane / changes the text when needed.
"""
from __future__ import annotations

from html import escape

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import QLabel

#: the CPR Auto-Track's yellow box (autotrack_progress 「AutoTrack描画停止…」)
GUIDE_CSS = ("QLabel { background:#fff3c4; color:black; font-weight:bold;"
             " font-size:16px; padding:6px 14px;"
             " border:2px solid #b8860b; border-radius:6px; }")
#: below the pane's top (px) — where the Auto-Track stop button sits
TOP_PX = 40


class GuideBox:
    def __init__(self, owner):
        self._owner = owner            # the viewer (the window goes with it)
        self._lab = None
        self._html = None
        self._geo = None

    def label(self):
        return self._lab

    def _make(self) -> QLabel:
        lab = QLabel(self._owner)
        lab.setWindowFlags(Qt.WindowType.Tool
                           | Qt.WindowType.FramelessWindowHint
                           | Qt.WindowType.WindowDoesNotAcceptFocus
                           | Qt.WindowType.WindowTransparentForInput)
        lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lab.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        lab.setTextFormat(Qt.TextFormat.RichText)
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lab.setStyleSheet(GUIDE_CSS)
        return lab

    def show(self, anchor, main: str, sub: str = "") -> None:
        """Show *main* (and the smaller *sub* line) over the top centre of
        the widget *anchor*."""
        if self._lab is None:
            self._lab = self._make()
        lab = self._lab
        html = ("<div>" + escape(main) + "</div>"
                + ("<div style='font-size:12px;font-weight:normal;"
                   "color:#5a4500'>" + escape(sub) + "</div>" if sub else ""))
        maxw = max(200, anchor.width() - 24)
        top = anchor.mapToGlobal(QPoint(anchor.width() // 2, 0))
        geo = (html, maxw, top.x(), top.y())
        if geo == self._geo and lab.isVisible():
            return
        self._geo = geo
        if html != self._html or lab.maximumWidth() != maxw:
            self._html = html
            lab.setText(html)
            lab.setWordWrap(False)
            lab.setMinimumWidth(0)
            lab.setMaximumWidth(16777215)
            lab.adjustSize()
            if lab.width() > maxw:              # long: wrap to the pane
                lab.setWordWrap(True)
                lab.setFixedWidth(maxw)
                lab.adjustSize()
            else:
                lab.setMaximumWidth(maxw)
        lab.move(top.x() - lab.width() // 2, top.y() + TOP_PX)
        if not lab.isVisible():
            lab.show()
        lab.raise_()

    def hide(self) -> None:
        if self._lab is not None and self._lab.isVisible():
            self._lab.hide()
        self._geo = None

    def text(self) -> str:
        return self._lab.text() if self._lab is not None else ""

    def visible(self) -> bool:
        return self._lab is not None and self._lab.isVisible()
