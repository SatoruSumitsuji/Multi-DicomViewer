"""Settings opens wide enough for its whole content (user 2026-12-21: on
Windows the 3DCT 同時操作画面数 box's right edge was cut off; Windows and Mac
both opened narrow, with a sideways scroll bar, though the screen had room):
in each language the first show has no horizontal scroll bar and every field
ends inside the visible area; never wider than the screen; a width the user
sets afterwards is kept (the fit runs on the first show only).

    python tools/test_settings_initial_width.py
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

from PyQt6.QtCore import QPoint, QRect  # noqa: E402
from PyQt6.QtWidgets import (QAbstractSpinBox, QApplication,  # noqa: E402
                             QScrollArea, QWidget)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.core import settings as st  # noqa: E402

assert str(st.SETTINGS_DIR).startswith(HOME), st.SETTINGS_DIR
from multi_dicomviewer.ui.settings_dialog import SettingsDialog  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


def make():
    return SettingsDialog({"CT": 2}, st.load_display_quality(), None,
                          coronary=st.load_coronary_params(),
                          mouse_grid=st.load_mouse_grid(),
                          mem_budget=(True, 12.5), mem_used=int(1.4e9))


# a wide screen (the offscreen test screen is only 800 px wide)
_real_rect = SettingsDialog._screen_rect
SettingsDialog._screen_rect = lambda self: QRect(0, 0, 2560, 1400)
scr_w = 2560
for lang in ("ja", "en", "zh", "es"):
    i18n.set_language(lang)
    d = make()
    d.show()
    app.processEvents()
    sc = d.findChild(QScrollArea)
    c = sc.widget()
    need = c.minimumSizeHint().width()
    if True:
        check(f"[{lang}] no sideways scroll bar on the first show",
              sc.horizontalScrollBar().maximum() == 0
              and sc.viewport().width() >= need,
              f"viewport {sc.viewport().width()} content {need}")
        vp = sc.viewport()
        right = vp.mapToGlobal(QPoint(vp.width(), 0)).x()
        cut = [type(w).__name__ for w in c.findChildren(QWidget)
               if w.isVisible() and isinstance(w, QAbstractSpinBox)
               and w.mapToGlobal(QPoint(w.width(), 0)).x() > right + 1]
        check(f"[{lang}] every field ends inside the visible area "
              "(3DCT 同時操作画面数 too)", not cut, cut)
    if lang == "ja":
        # the user's own width kept after the first show
        d.resize(d.width() - 40, d.height())
        w0 = d.width()
        d.hide()
        d.show()
        app.processEvents()
        check("a width set after the first show is kept", d.width() == w0,
              f"{d.width()} vs {w0}")
    d.close()
    d.deleteLater()
    app.processEvents()

# a narrow screen: as wide as the screen allows, no wider
SettingsDialog._screen_rect = lambda self: QRect(0, 0, 700, 700)
i18n.set_language("es")
d = make()
d.show()
app.processEvents()
check("a narrow screen: never wider than it (95 %), on it",
      d.width() <= 665 and d.x() >= 0 and d.x() + d.width() <= 700,
      f"{d.width()} x {d.x()}")
d.close()
SettingsDialog._screen_rect = _real_rect

i18n.set_language("ja")
print("ALL PASS" if not fails else f"{len(fails)} FAILED")
os._exit(1 if fails else 0)
