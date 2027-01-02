# -*- coding: utf-8 -*-
"""「Hide Info Tabs」 only tucks the left tabs away (user 2026-12-13): the
Coronary Tree tab hidden that way is NOT a closed tab, so the CT keeps its
Territory review / VR (no leave to 標準, no colour off). 「Show Info Tabs」
brings it back without a change. A real close (×) still leaves the review,
also after the tabs were tucked away and shown again by another route.
Real MainWindow methods on a small QMainWindow host. No dialogs, fake HOME.

    python tools/test_info_tabs_keep_territory.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QDockWidget, QLabel,  # noqa: E402
                             QMainWindow, QMessageBox, QPushButton)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
from multi_dicomviewer.core import settings  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


class Viewer:
    def _ct_current_mode(self):
        return "territory"


class Pane:
    def __init__(self, v):
        self.v = v

    def all_viewers(self):
        return [self.v]


class Tree(QDockWidget):
    _territory_on = True

    def set_territory_color(self, on):
        self._territory_on = bool(on)


class Host(QMainWindow):
    _toggle_info = MainWindow._toggle_info
    _chrome_left_docks = MainWindow._chrome_left_docks
    _update_info_btn_text = MainWindow._update_info_btn_text
    _corotree_dock_hidden = MainWindow._corotree_dock_hidden
    _info_tabs_pending = MainWindow._info_tabs_pending
    _info_tabs_restore = MainWindow._info_tabs_restore
    _hook_left_dock_vis = MainWindow._hook_left_dock_vis
    _on_left_dock_vis = MainWindow._on_left_dock_vis
    corotree_dock_shown_changed = MainWindow.corotree_dock_shown_changed

    def __init__(self):
        super().__init__()
        self.setCentralWidget(QLabel("ct"))
        self._info_btn = QPushButton()
        self.left = []
        self.studies = QDockWidget("Studies", self)
        self.studies.setWidget(QLabel("s"))
        self._corotree_win = Tree("Coronary Tree", self)
        self._corotree_win.setWidget(QLabel("t"))
        for d in (self.studies, self._corotree_win):
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d)
        self.tabifyDockWidget(self.studies, self._corotree_win)
        self._panes = [Pane(Viewer())]

    def _ct_leave_to_standard(self, v, kinds):
        self.left.append(set(kinds))

    def coronary_overlay_refresh(self):
        pass

    def refresh_ct_mode_bars(self):
        pass


h = Host()
h.resize(900, 600)
h.show()
app.processEvents()
h.corotree_dock_shown_changed()          # the start state: tab open
h._update_info_btn_text()
check("start: the tab counts as open", h._corotree_dock_hidden() is False)
check("start: Hide Info Tabs label", "Hide" in h._info_btn.text())

h._toggle_info()                          # 「Hide Info Tabs」
app.processEvents()
check("tucked away: the tree dock is hidden", h._corotree_win.isHidden())
h.corotree_dock_shown_changed()          # what its hideEvent schedules
check("tucked away: NOT counted as closed", h._corotree_dock_hidden() is False)
check("tucked away: the Territory review is kept", h.left == [], h.left)
check("tucked away: the territory colours stay on",
      h._corotree_win._territory_on is True)
check("button now reads Show Info Tabs", "Show" in h._info_btn.text())

h._toggle_info()                          # 「Show Info Tabs」
app.processEvents()
h.corotree_dock_shown_changed()
check("shown again: the tree dock is back", not h._corotree_win.isHidden())
check("shown again: still nothing left", h.left == [], h.left)

h._corotree_win.close()                   # a real × close
app.processEvents()
h.corotree_dock_shown_changed()
check("× close: counted as closed", h._corotree_dock_hidden() is True)
check("× close: the review is left (tree + terr)",
      h.left == [{"tree", "terr"}], h.left)
check("× close: the territory colours go off",
      h._corotree_win._territory_on is False)

# tucked away, then the tab opened by another route, then × → a real close
h._corotree_win._territory_on = True
h.left.clear()
h._corotree_win.show()
app.processEvents()
h.corotree_dock_shown_changed()
h._toggle_info()                          # hide both
app.processEvents()
h.corotree_dock_shown_changed()
check("re-tucked: kept", h.left == [], h.left)
h._corotree_win.show()                    # opened again by e.g. the menu
app.processEvents()
h.corotree_dock_shown_changed()
h._corotree_win.close()
app.processEvents()
h.corotree_dock_shown_changed()
check("opened again then ×: a real close", h.left == [{"tree", "terr"}], h.left)

print("OK" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
