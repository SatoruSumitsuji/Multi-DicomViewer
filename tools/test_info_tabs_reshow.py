# -*- coding: utf-8 -*-
"""「◀ 情報タブを隠す」 / 「情報タブを表示 ▶」 when the app shows a tucked-away
panel again (user 2027-01-02: after SyncCT and hide / show, the info area
showed the Coronary Tree alone and Studies never came back).

While the info tabs are tucked away, LVモード etc. bring the Coronary Tree
tab forward (ct_tree_show → show()). That panel used to sit alone; the next
click took it for the 「shown」 set, hid it, and from then on only it came
back. Now:
- a tucked-away panel shown by the app brings the rest back with it, and
  stays in front; the button says 「◀ 情報タブを隠す」;
- a click with any tucked-away panel still hidden always restores them all;
- a panel closed with × before hiding stays closed.
Fake HOME; no real dialogs.

    python tools/test_info_tabs_reshow.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_infotabs_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QMenu, QMessageBox,  # noqa: E402
                             QTabBar)

app = QApplication.instance() or QApplication([])
for _n in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _n,
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
QMenu.exec = lambda *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


m = MainWindow()
m.resize(1400, 900)
m.show()
QTest.qWait(300)
m._open_coronary_tree()
QTest.qWait(200)
S, A, C = m._studies_dock, m._analysis_panel, m._corotree_win
ALL = (S, A, C)


def shown():
    return {d.windowTitle()[:8]: not d.isHidden() for d in ALL}


def all_shown():
    return all(not d.isHidden() for d in ALL)


def none_shown():
    return all(d.isHidden() for d in ALL)


def front_tab():
    for tb in m.findChildren(QTabBar):
        texts = [tb.tabText(i) for i in range(tb.count())]
        if "Studies" in texts and tb.isVisible():
            return tb.tabText(tb.currentIndex())
    return None


def click():
    m._toggle_info()
    QTest.qWait(150)


HIDE, SHOW = "◀ Hide Info Tabs", "Show Info Tabs ▶"
click()
check("hide: all three tucked away", none_shown(), shown())
check("… button 「情報タブを表示 ▶」", m._info_btn._full_text == SHOW)
check("… the Coronary Tree counts as present (tucked, not closed)",
      not m._corotree_dock_hidden())
click()
check("show: all three back", all_shown(), shown())

# ---- the app shows the Coronary Tree while tucked away (LVモード) ----------
click()
C.show()
C.raise_()                                # what ct_tree_show(raise_tab) does
QTest.qWait(200)
check("app shows the Coronary Tree: Studies / LV tab come back with it",
      all_shown(), shown())
check("… the Coronary Tree in front", front_tab() == C.windowTitle(),
      front_tab())
check("… button 「◀ 情報タブを隠す」", m._info_btn._full_text == HIDE,
      m._info_btn._full_text)
click()
check("then hide: all three tucked away", none_shown(), shown())
click()
check("then show: all three back (Studies too)", all_shown(), shown())

# ---- the LV/Coronary/Territory tab shown by the app ----------------------
click()
m._open_analysis_tab()
QTest.qWait(200)
check("app shows the LV/Coronary/Territory tab: the rest come back",
      all_shown(), shown())

# ---- a click with a tucked-away panel still hidden always restores -------
click()
C.removeEventFilter(C._info_show_watch)   # as if shown unseen
C.show()
QTest.qWait(150)
check("(set-up) the Coronary Tree alone", not C.isHidden() and S.isHidden())
m._update_info_btn_text()
check("… the button says 「情報タブを表示 ▶」 (what a click does)",
      m._info_btn._full_text == SHOW, m._info_btn._full_text)
click()
check("the click restores all (it used to hide the Coronary Tree and lose "
      "Studies)", all_shown(), shown())
C.installEventFilter(C._info_show_watch)
for _ in range(4):
    click()
check("hide / show ×4 after it: all three back", all_shown(), shown())

# ---- a panel closed with × before hiding stays closed --------------------
A.hide()                                  # its tab's × (dock_tab_close)
QTest.qWait(100)
click()
click()
check("closed with × before hiding: stays closed; the rest back",
      A.isHidden() and not S.isHidden() and not C.isHidden(), shown())
click()
C.show()
QTest.qWait(200)
check("… also when the app shows a tucked-away one",
      A.isHidden() and not S.isHidden() and not C.isHidden(), shown())

m.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
