# -*- coding: utf-8 -*-
"""マウス操作グリッド — the right button and the pointer leaving the image
(user 2026-12-22).

In use:
* items shown → a right-click hides them (no menu); they stay hidden until
  the pointer moves on (a jitter / a repeated move event at the same spot
  does not count), then show after 起動時間 as usual — also with 表示時間 継続
* items hidden → a right-click opens the normal right-click (export) menu;
  a quick second right-click right after hiding them (a double-click event)
  opens it too
* the pointer leaving the image keeps the grid as it is: shown items stay
  shown (their 表示時間 auto-hide runs on), hidden ones are not revealed while
  the pointer is away
* the Settings 表示時間 tooltip says so (en / es / zh)
* no cell background (user 2026-12-22): away from the labels and lines
  every cell — drag (yellow label) and click (white label) alike — shows
  the image unchanged

Not in use but kept (image_canvas.GRID_RIGHT_CLICK_HOLD, 表示固定 of
a2bfbf5 / 14fab25), checked with the flag turned on so it can come back:
* a right-click on the shown items holds them up (no 表示時間 auto-hide;
  the corner hint says how to let go); a right-click (or a quick second
  one) lets them go, clicking an item runs it and ends the hold; after the
  click that ended it no flash of the items until the pointer moves on;
  the grid turned off ends it; 継続 → the right-click hides them as usual

Synthetic frame; fake HOME; no real dialogs or menus.

    python tools/test_mouse_grid_pin.py
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QEnterEvent, QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers import image_canvas as ic_mod  # noqa: E402
from multi_dicomviewer.viewers import mouse_grid as mg_mod  # noqa: E402
from multi_dicomviewer.viewers.image_canvas import ImageCanvas  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def pump(ms):
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


W, H = 300, 300
c = ImageCanvas()
c.resize(W, H)
c.set_frame(np.full((64, 64), 90, np.uint8))
menus = []
c._export_menu = lambda sx, sy: menus.append((sx, sy))    # never a real menu
dispatched = []
c._grid_dispatch_cb = lambda act, arg=None: dispatched.append(act)
c.set_grid_display_time(200)
c.set_grid_enabled(True)
c._grid_pointer_inside = True
c._grid_hover_timer.stop()
g = c._grid
HELD_HINT = "マウス操作グリッド ON（表示固定中：右クリックで解除）"


def mouse(kind, button, x, y):
    ev = QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, button,
                     Qt.KeyboardModifier.NoModifier)
    if kind == QEvent.Type.MouseButtonPress:
        c.mousePressEvent(ev)
    elif kind == QEvent.Type.MouseButtonRelease:
        c.mouseReleaseEvent(ev)
    else:
        c.mouseDoubleClickEvent(ev)


def right_click(x=W / 2, y=H / 2):
    mouse(QEvent.Type.MouseButtonPress, Qt.MouseButton.RightButton, x, y)
    mouse(QEvent.Type.MouseButtonRelease, Qt.MouseButton.RightButton, x, y)


def right_double(x=W / 2, y=H / 2):
    mouse(QEvent.Type.MouseButtonDblClick, Qt.MouseButton.RightButton, x, y)
    mouse(QEvent.Type.MouseButtonRelease, Qt.MouseButton.RightButton, x, y)


def left_click(x, y):
    mouse(QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton, x, y)
    mouse(QEvent.Type.MouseButtonRelease, Qt.MouseButton.LeftButton, x, y)


def move_to(x, y):
    ev = QMouseEvent(QEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier)
    c.mouseMoveEvent(ev)


def reveal():
    c._grid_quiet_at = None
    c._grid.show_overlay = False
    c._grid_hover_show()
    c._grid_hover_timer.stop()


def hint_texts():
    seen = []
    orig = mg_mod.t
    mg_mod.t = lambda s, **kw: (seen.append(s), orig(s, **kw))[1]
    try:
        c.grab()
    finally:
        mg_mod.t = orig
    return seen


def quiet_then_back(label, x, y):
    """Just hidden by a click at (x, y): no flash of the items until the
    pointer moves on, then the usual 起動時間 reveal."""
    check(f"{label}: no 起動時間 timer right after",
          not c._grid_hover_timer.isActive())
    pump(450)                                 # > 起動時間 (200 ms)
    check(f"{label}: the items do not show again at rest", not g.show_overlay)
    move_to(x, y)                             # a repeated move, same spot
    move_to(x + 3, y - 2)                     # jitter
    pump(450)
    check(f"{label}: a move event at the spot / a jitter does not bring them "
          "back", not g.show_overlay and not c._grid_hover_timer.isActive())
    move_to(x + 25, y + 25)                   # moved on
    check(f"{label}: moving on re-arms 起動時間", c._grid_hover_timer.isActive())
    # (表示時間 may be 200 ms here, so catch the reveal as it happens)
    shown = False
    end = time.time() + 1.5
    while time.time() < end and not shown:
        app.processEvents()
        shown = g.show_overlay
        time.sleep(0.005)
    check(f"{label}: then they show at rest as usual", shown)
    c._grid_display_timer.stop()
    c._grid.show_overlay = False


# =========================== in use ===========================================
check("the right-click hold is not in use", ic_mod.GRID_RIGHT_CLICK_HOLD is False)

# ---- items hidden: the right-click opens the menu ----------------------------
right_click()
check("hidden → right-click opens the normal menu",
      len(menus) == 1 and not g.show_overlay and not g.pinned, menus)

# ---- items shown: the right-click hides them ---------------------------------
reveal()
check("revealed with a 表示時間 timer running",
      g.show_overlay and c._grid_display_timer.isActive())
right_click()
check("shown → right-click hides them (no menu, no hold)",
      not g.show_overlay and not g.pinned and len(menus) == 1
      and not c._grid_display_timer.isActive(), (g.show_overlay, menus))
quiet_then_back("hidden by a right-click", W / 2, H / 2)

# a right-click right after hiding them → the menu (plain and quick-second)
reveal()
right_click()
right_click()
check("hidden by a right-click → the next right-click opens the menu",
      len(menus) == 2 and not g.show_overlay, menus)
reveal()
right_click()
right_double()
check("hidden by a right-click → a quick second right-click (double-click) "
      "opens the menu", len(menus) == 3 and not g.show_overlay, menus)
c._grid_quiet_at = None

# a left-click on an item (no hold) runs it and re-arms 起動時間 as before
reveal()
x, y = W * 5 / 6, H / 6
check("default layout: top-right is next_frame", g.layout[2] == "next_frame")
dispatched.clear()
left_click(x, y)
check("left-click on an item runs it, re-arms 起動時間 as before",
      dispatched == ["next_frame"] and not g.show_overlay
      and c._grid_hover_timer.isActive(), dispatched)
c._grid_hover_timer.stop()

# ---- the pointer leaving keeps the grid as it is -----------------------------
reveal()
c.leaveEvent(QEvent(QEvent.Type.Leave))
check("leaving → shown items stay shown", g.show_overlay)
check("leaving → their 表示時間 auto-hide runs on",
      c._grid_display_timer.isActive())
pump(450)
check("leaving → they hide after 表示時間 as usual", not g.show_overlay)
c._grid_pointer_inside = True
c._grid_hover_timer.start()
c.leaveEvent(QEvent(QEvent.Type.Leave))
check("leaving → hidden items are not revealed while away",
      not c._grid_hover_timer.isActive())
pump(450)
check("leaving → still hidden", not g.show_overlay)
c.enterEvent(QEnterEvent(QPointF(W / 2, H / 2), QPointF(W / 2, H / 2),
                         QPointF(W / 2, H / 2)))
check("re-entering → 起動時間 re-armed", c._grid_hover_timer.isActive())
c._grid_hover_timer.stop()

# ---- 継続: the right-click hides them too ------------------------------------
c.set_grid_display_time(0)
c._grid_pointer_inside = True
reveal()
c.leaveEvent(QEvent(QEvent.Type.Leave))
pump(300)
check("継続 → leaving keeps them shown", g.show_overlay)
c._grid_pointer_inside = True
right_click()
check("継続 → right-click hides them (no menu)",
      not g.show_overlay and len(menus) == 3, menus)
right_click()
check("継続 → hidden → right-click opens the menu", len(menus) == 4, menus)
c._grid_quiet_at = None
c.set_grid_display_time(200)

# ---- grid off: the right-click is the normal one -----------------------------
c.set_grid_enabled(False)
right_click()
check("grid off → right-click opens the normal menu", len(menus) == 5, menus)
c.set_grid_enabled(True)
c._grid_pointer_inside = True
c._grid_hover_timer.stop()

# =========================== kept: 表示固定 (flag on) ==========================
ic_mod.GRID_RIGHT_CLICK_HOLD = True
n0 = len(menus)
reveal()
right_click()
check("[hold] shown → right-click holds them (no menu, no auto-hide)",
      g.pinned and g.show_overlay and len(menus) == n0
      and not c._grid_display_timer.isActive())
pump(450)
check("[hold] still shown after 表示時間", g.show_overlay and g.pinned)
c._grid_display_hide()
check("[hold] a stray auto-hide tick does not hide them", g.show_overlay)
check("[hold] the corner hint says how to let go", HELD_HINT in hint_texts())
right_click()
check("[hold] right-click lets them go (hidden, no menu)",
      not g.pinned and not g.show_overlay and len(menus) == n0)
quiet_then_back("[hold] let go by a right-click", W / 2, H / 2)
reveal()
check("[hold] not held → the plain corner hint",
      "マウス操作グリッド ON" in hint_texts() and HELD_HINT not in hint_texts())
right_click()
right_double()
check("[hold] a quick second right-click lets them go",
      not g.pinned and not g.show_overlay and len(menus) == n0)
quiet_then_back("[hold] let go by a quick second right-click", W / 2, H / 2)
reveal()
right_click()
dispatched.clear()
left_click(x, y)
check("[hold] clicking an item runs it and ends the hold",
      dispatched == ["next_frame"] and not g.pinned and not g.show_overlay)
quiet_then_back("[hold] item clicked while held", x, y)
reveal()
right_click()
c.leaveEvent(QEvent(QEvent.Type.Leave))
check("[hold] leaving keeps the hold", g.pinned and g.show_overlay)
c._grid_pointer_inside = True
c.set_grid_enabled(False)
check("[hold] grid turned off ends it", not g.pinned and not g.show_overlay)
c.set_grid_enabled(True)
c._grid_pointer_inside = True
c._grid_hover_timer.stop()
c.set_grid_display_time(0)
reveal()
right_click()
check("[hold] 継続 → the right-click hides them as usual",
      not g.pinned and not g.show_overlay and len(menus) == n0)
ic_mod.GRID_RIGHT_CLICK_HOLD = False

# =========================== no cell background ===============================
c.set_grid_display_time(0)
c._grid_pointer_inside = True
c._grid.show_overlay = False
img_off = c.grab().toImage()
reveal()
img_on = c.grab().toImage()
c._grid.show_overlay = False
# a spot in each cell away from its centred label and the divider lines
diff = []
for idx in range(9):
    r, col = divmod(idx, 3)
    px, py = int(col * W / 3 + W / 12), int(r * H / 3 + H / 3 * 0.8)
    a, b = img_off.pixelColor(px, py), img_on.pixelColor(px, py)
    if (a.red(), a.green(), a.blue()) != (b.red(), b.green(), b.blue()):
        diff.append((g.layout[idx], a.name(), b.name()))
check("no cell background: every cell shows the image unchanged",
      not diff, diff)
c.set_grid_display_time(200)

# =========================== Settings / i18n ==================================
TIP = ("グリッドが表示されてから自動で消えるまでの時間。「継続」でずっと表示したままに"
       "なります。表示中に右クリックすると表示を消します"
       "（消えているときの右クリックは書き出しメニュー）。")
src = (ROOT / "multi_dicomviewer" / "ui" / "settings_dialog.py").read_text(
    encoding="utf-8")
check("Settings 表示時間 tooltip: right-click hides, hidden → export menu",
      "表示中に右クリックすると表示を消します" in src
      and "表示を固定します" not in src)
I18N = ROOT / "multi_dicomviewer" / "resources" / "i18n"
for lang in ("en", "es", "zh"):
    d = json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))
    check(f"{lang}: the 表示時間 tooltip and the held hint translated",
          TIP in d and HELD_HINT in d)
check("t() of the held hint resolves", bool(t(HELD_HINT)))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
