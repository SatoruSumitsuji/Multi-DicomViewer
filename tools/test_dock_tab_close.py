# -*- coding: utf-8 -*-
"""Dock tabs 「×」 (user 2026-12-25): LV/Coronary/Territory, Coronary Tree,
Case Presentation … close from their tab's 「×」; Studies has none and stays;
the Tools menu shows a closed tab again. Fake HOME, offscreen, no dialogs.

    python tools/test_dock_tab_close.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QMessageBox, QTabBar  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for _n in ("warning", "information", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMessageBox.exec = lambda *a, **k: 0
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


def spin(n=4):
    for _ in range(n):
        app.processEvents()


w = MainWindow()
w.show()
spin()
closer = w._dock_tab_closer


def tabs():
    """{dock title: close button or None} over the visible dock tab bars."""
    out = {}
    for bar in closer.bars():
        if not bar.isVisible():
            continue
        side = closer.close_side(bar)
        for i in range(bar.count()):
            d = closer.dock_at(bar, i)
            out[d.windowTitle() if d else bar.tabText(i)] = (
                bar, i, bar.tabButton(i, side))
    return out


def has_x(title):
    e = tabs().get(title)
    return e is not None and e[2] is not None and e[2].isVisibleTo(e[0])


STU, ANA, CT = t("Studies"), t("LV/Coronary/Territory"), t("Coronary Tree")

tb = tabs()
check("start: Studies and LV/Coronary/Territory tabbed",
      STU in tb and ANA in tb, list(tb))
check("Studies: no 「×」", STU in tb and tb[STU][2] is None)
check("LV/Coronary/Territory: 「×」", has_x(ANA))
check("the bars are closable", all(b.tabsClosable() for b in closer.bars()))

w._open_coronary_tree()
spin()
check("Coronary Tree tab: 「×」 too", has_x(CT), list(tabs()))
check("… Studies still without", tabs()[STU][2] is None)

# a close request for Studies (e.g. a stray signal) does nothing
bar, i, _ = tabs()[STU]
bar.tabCloseRequested.emit(i)
spin()
check("Studies cannot be closed", w._studies_dock.isVisible())

# 「×」 on LV/Coronary/Territory → closed; Studies stays
tabs()[ANA][2].click()
spin()
check("「×」 closes LV/Coronary/Territory",
      not w._analysis_panel.isVisible() and ANA not in tabs(), list(tabs()))
check("… Studies and Coronary Tree stay",
      w._studies_dock.isVisible() and w._corotree_win.isVisible())
check("… Studies still without 「×」", tabs()[STU][2] is None)

# 表示 ▸ LV/Coronary/Territory shows it again, with its 「×」 (moved from
# Tools, user 2027-01-02)
vm = next(a.menu() for a in w.menuBar().actions()
          if a.menu() is not None and a.text() == t("&View"))
check("View menu has LV/Coronary/Territory",
      w._analysis_act in vm.actions())
w._analysis_act.trigger()
spin()
check("表示 ▸ LV/Coronary/Territory shows it again",
      w._analysis_panel.isVisible() and has_x(ANA), list(tabs()))

# 「×」 on Coronary Tree → closed as by its title bar (CT loads see it closed)
tabs()[CT][2].click()
spin()
check("「×」 closes Coronary Tree",
      not w._corotree_win.isVisible() and w._corotree_dock_hidden())
w._corotree_act.trigger()
spin()
check("CoroTree Tab brings it back with its 「×」", has_x(CT))

# float + re-dock: still 「×」, Studies still none
w._corotree_win.setFloating(True)
spin()
w._corotree_win.setFloating(False)
spin()
check("after float / re-dock: Coronary Tree 「×」, Studies none",
      (CT not in tabs() or has_x(CT)) and tabs()[STU][2] is None,
      list(tabs()))

# Case Presentation (no data → closes without asking)
w._open_case_presentation()
spin()
cp = t("Case Presentation")
check("Case Presentation tab: 「×」", has_x(cp), list(tabs()))
tabs()[cp][2].click()
spin()
check("「×」 closes Case Presentation", not w._casepres_win.isVisible())

# Hide / Show Info Tabs keeps it right
w._toggle_info()
spin()
w._toggle_info()
spin()
check("after Hide / Show Info Tabs: Studies none, others 「×」",
      tabs()[STU][2] is None and has_x(ANA), list(tabs()))

# a freshly built tab bar (Studies alone, then tabbed again) is covered too
w._analysis_panel.hide()
w._corotree_win.hide()
spin()
w._analysis_act.trigger()
spin()
check("re-tabbed: LV/Coronary/Territory 「×」, Studies none",
      has_x(ANA) and tabs()[STU][2] is None, list(tabs()))
check("only QTabBar children are watched",
      all(isinstance(b, QTabBar) for b in closer.bars()))

src = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text(
    encoding="utf-8")
check("source: Studies is the dock kept open",
      'DockTabCloser(\n            self, lambda: [getattr(self, "_studies_dock"'
      in src)
w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
# leave without the Qt teardown: it crashed now and then AFTER every check
# passed (the full suite 2027-01-02, 1 run in ~13; as test_tools_menu)
sys.stdout.flush()
os._exit(1 if fails else 0)
