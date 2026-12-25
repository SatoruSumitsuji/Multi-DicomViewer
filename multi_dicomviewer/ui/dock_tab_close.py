"""A 「×」 on the main window's dock tabs (user 2026-12-25).

The info tabs (Studies / LV/Coronary/Territory / Coronary Tree / Case
Presentation …) are QDockWidgets tabbed by QMainWindow, whose tab bars Qt
builds itself — no API gives them close buttons. This keeps every dock tab
bar closable and strips the 「×」 from the docks that must always stay
(Studies): a click on a 「×」 closes that dock as its own title-bar button
would (Case Presentation still asks about unsaved data); the Tools menu shows
it again.

Qt keeps a tab tied to its dock (tabData = the dock's pointer) and builds new
tab bars / tabs as docks are tabbed, shown or dragged, so the bars are
re-checked (once, deferred) whenever one is added to the window or gains /
loses a child (a new tab's close button).
"""
from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QTimer
from PyQt6.QtWidgets import QDockWidget, QStyle, QTabBar


class DockTabCloser(QObject):
    """Install on a QMainWindow. *keep_open* → the docks shown without 「×」."""

    _MARK = "_mdv_dock_tab_close"

    def __init__(self, win, keep_open):
        super().__init__(win)
        self._win = win
        self._keep_open = keep_open
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.sync)
        win.installEventFilter(self)
        self.schedule()

    # ---- watching ---------------------------------------------------------
    def schedule(self) -> None:
        self._timer.start()

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt override)
        try:
            if ev.type() in (QEvent.Type.ChildAdded,
                             QEvent.Type.ChildRemoved):
                if obj is self._win:
                    if isinstance(ev.child(), QTabBar):
                        self.schedule()
                else:
                    self.schedule()
        except Exception:                                # noqa: BLE001
            pass
        return False

    # ---- the tab bars -----------------------------------------------------
    def bars(self) -> list:
        """The window's dock tab bars (its direct QTabBar children)."""
        return [c for c in self._win.children() if isinstance(c, QTabBar)]

    def dock_at(self, bar, i):
        """The dock shown by tab *i* of *bar* (None if not found)."""
        docks = self._win.findChildren(QDockWidget)
        try:
            data = bar.tabData(i)
            if data is not None:
                for d in docks:
                    if int(data) == sip.unwrapinstance(d):
                        return d
        except Exception:                                # noqa: BLE001
            pass
        text = bar.tabText(i).replace("&", "")
        for d in docks:
            if d.windowTitle().replace("&", "") == text:
                return d
        return None

    @staticmethod
    def close_side(bar):
        pos = bar.style().styleHint(
            QStyle.StyleHint.SH_TabBar_CloseButtonPosition, None, bar)
        return (QTabBar.ButtonPosition.LeftSide
                if pos == QTabBar.ButtonPosition.LeftSide.value
                else QTabBar.ButtonPosition.RightSide)

    def _kept(self) -> list:
        try:
            return [d for d in (self._keep_open() or []) if d is not None]
        except Exception:                                # noqa: BLE001
            return []

    def sync(self) -> None:
        keep = self._kept()
        for bar in self.bars():
            try:
                self._sync_bar(bar, keep)
            except RuntimeError:                         # (deleted)
                pass

    def _sync_bar(self, bar, keep) -> None:
        if not bar.property(self._MARK):
            bar.setProperty(self._MARK, True)
            bar.installEventFilter(self)
            bar.tabCloseRequested.connect(
                lambda i, b=bar: self.close_tab(b, i))
        side = self.close_side(bar)
        docks = [self.dock_at(bar, i) for i in range(bar.count())]
        missing = any(d not in keep and bar.tabButton(i, side) is None
                      for i, d in enumerate(docks))
        if not bar.tabsClosable() or missing:
            # (re)build every tab's 「×」; the kept ones are stripped below
            bar.setTabsClosable(False)
            bar.setTabsClosable(True)
        for i, d in enumerate(docks):
            if d is not None and d in keep:
                btn = bar.tabButton(i, side)
                if btn is not None:
                    bar.setTabButton(i, side, None)
                    btn.deleteLater()

    def close_tab(self, bar, i) -> None:
        d = self.dock_at(bar, i)
        if d is None or d in self._kept():
            return
        if d.features() & QDockWidget.DockWidgetFeature.DockWidgetClosable:
            d.close()                       # its own closeEvent (unsaved data)
        else:
            d.hide()                        # Qt refuses close() without it
