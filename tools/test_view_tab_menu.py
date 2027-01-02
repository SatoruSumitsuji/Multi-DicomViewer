# -*- coding: utf-8 -*-
"""表示 ▸ the left tabs by name (user 2027-01-02): Studies,
LV/Coronary/Territory, Coronary Tree, Case Presentation, then
「すべてのタブを再表示」 — a safety net: a tab gone for any reason comes back
from the menu.

- ✓ = shown (a tab behind another counts as shown);
- a click shows it and brings it to the front — hidden, tucked away by
  「情報タブを隠す」 (the rest come back with it), or floating off the
  screen; a click on a ✓ one never hides it (closing stays the tab's 「×」);
- the three former Tools items are gone from Tools.
Fake HOME; no real dialogs or menus.

    python tools/test_view_tab_menu.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_viewtabs_")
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
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def spin(ms=150):
    QTest.qWait(ms)


def menu(w, title):
    return next(a.menu() for a in w.menuBar().actions()
                if a.menu() is not None and a.text() == t(title))


def front_tab(w):
    for tb in w.findChildren(QTabBar):
        texts = [tb.tabText(i) for i in range(tb.count())]
        if t("Studies") in texts and tb.isVisible():
            return tb.tabText(tb.currentIndex())
    return None


w = MainWindow()
w.resize(1400, 900)
w.show()
spin(300)
vm, tm = menu(w, "&View"), menu(w, "&Tools")
items = [("---" if a.isSeparator() else a.text()) for a in vm.actions()]
TABS = [t("Studies"), t("LV/Coronary/Territory"), t("Coronary Tree"),
        t("Case Presentation"), t("Show all tabs")]
check("表示: the tab names, then すべてのタブを再表示, after a separator",
      items[-6:] == ["---"] + TABS, items)
tools = [a.text() for a in tm.actions()]
check("ツール: the three tab items are gone",
      not any(x in tools for x in (
          t("Case Presentation…"), t("CoroTree Tab"),
          t("LV/Coronary/Territory Tab"), *TABS)), tools)

acts = {a.text(): a for a in vm.actions() if a.text() in TABS}


def checks():
    w._sync_tab_menu()
    return {k: a.isChecked() for k, a in acts.items() if a.isCheckable()}


c0 = checks()
check("✓: Studies / LV shown; Coronary Tree / Case Presentation not yet",
      c0 == {t("Studies"): True, t("LV/Coronary/Territory"): True,
             t("Coronary Tree"): False, t("Case Presentation"): False}, c0)

S, A = w._studies_dock, w._analysis_panel
acts[t("Coronary Tree")].trigger()
spin()
C = w._corotree_win
check("Coronary Tree: opened and in front",
      not C.isHidden() and front_tab(w) == C.windowTitle(), front_tab(w))
acts[t("Studies")].trigger()
spin()
check("Studies (behind a tab): brought to the front",
      front_tab(w) == S.windowTitle(), front_tab(w))
acts[t("Studies")].trigger()                  # a click on a ✓ one
spin()
check("a click on a ✓ one never hides it",
      not S.isHidden() and acts[t("Studies")].isChecked())

# the case reported: Studies hidden for some reason
S.hide()
spin()
check("(set-up) Studies gone, ✓ off", not checks()[t("Studies")])
acts[t("Studies")].trigger()
spin()
check("Studies: back and in front",
      not S.isHidden() and front_tab(w) == S.windowTitle()
      and checks()[t("Studies")], front_tab(w))

# tucked away by 「情報タブを隠す」: the menu brings them all back
w._toggle_info()
spin()
check("(set-up) info tabs tucked away",
      S.isHidden() and A.isHidden() and C.isHidden())
acts[t("LV/Coronary/Territory")].trigger()
spin()
check("LV/Coronary/Territory from the menu: the rest back, it in front",
      not S.isHidden() and not A.isHidden() and not C.isHidden()
      and front_tab(w) == A.windowTitle()
      and w._info_btn._full_text == t("◀ Hide Info Tabs"), front_tab(w))
w._toggle_info()
spin()
acts[t("Studies")].trigger()
spin()
check("Studies from the menu while tucked away: all back, Studies in front",
      not S.isHidden() and not A.isHidden() and not C.isHidden()
      and front_tab(w) == S.windowTitle(), front_tab(w))

# floating off the screen comes back
S.setFloating(True)
spin()
S.move(-5000, -5000)
spin()
acts[t("Studies")].trigger()
spin()
scr = w.screen().availableGeometry()
check("a floating Studies off the screen comes back on it",
      scr.intersects(S.frameGeometry()), S.frameGeometry())
S.setFloating(False)
spin()

# すべてのタブを再表示
A.hide()
C.hide()
S.hide()
spin()
acts[t("Show all tabs")].trigger()
spin()
c1 = checks()
check("すべてのタブを再表示: Studies / LV / Coronary Tree back, Studies front",
      c1[t("Studies")] and c1[t("LV/Coronary/Territory")]
      and c1[t("Coronary Tree")] and front_tab(w) == S.windowTitle(),
      (c1, front_tab(w)))
check("… Case Presentation (never opened) not made",
      getattr(w, "_casepres_win", None) is None and not c1[t("Case Presentation")])
acts[t("Case Presentation")].trigger()
spin()
check("Case Presentation: opened from the menu",
      getattr(w, "_casepres_win", None) is not None
      and checks()[t("Case Presentation")])

# a language switch rebuilds the menu: the items follow
w._set_language("ja")
spin()
vm = menu(w, "&View")
items = [a.text() for a in vm.actions() if not a.isSeparator()]
check("日本語: すべてのタブを再表示 in 表示",
      "すべてのタブを再表示" in items and t("Studies") in items, items)
w._sync_tab_menu()
check("… ✓ still follows", w._studies_tab_act.isChecked())
w._set_language("en")
spin()

w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
