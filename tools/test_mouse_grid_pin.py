# -*- coding: utf-8 -*-
"""マウス操作グリッドの表示固定 (user 2026-12-22): while the 3×3 grid's items
are shown, a right-click holds them up (no 表示時間 auto-hide) so they can be
read at leisure; clicking an item (it runs as usual) or a second right-click
ends the hold. The pointer leaving the image or the grid being turned off ends
it too.

* overlay hidden (or 表示時間 継続, never auto-hidden) → a right-click is
  NOT taken (the normal right-click menu)
* overlay shown → a right-click holds it: still shown after 表示時間
* held → a right-click lets it go (hidden), no menu; a quick second
  right-click (a double-click event) does the same
* held → a left-click on an item runs it and ends the hold
* held → the pointer leaving / the grid turned off ends the hold
* after the click (left or right) that ended the hold the items do NOT
  flash up again: they stay hidden until the pointer moves on (a jitter
  of a few px does not count), then show after 起動時間 as usual
  (user 2026-12-22); a plain click (no hold) still re-arms as before
* the corner hint says how to let it go while held

Synthetic frame; fake HOME; no real dialogs or menus.

    python tools/test_mouse_grid_pin.py
"""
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
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from multi_dicomviewer.i18n import t  # noqa: E402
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


def move_to(x, y):
    ev = QMouseEvent(QEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier)
    c.mouseMoveEvent(ev)


def quiet_after_hold(label, x, y):
    """The hold was just ended by a click at (x, y): no flash of the items
    until the pointer moves on, then the usual 起動時間 reveal."""
    check(f"{label}: no 起動時間 timer right after",
          not c._grid_hover_timer.isActive())
    pump(450)                                 # > 起動時間 (200 ms)
    check(f"{label}: the items do not show again at rest",
          not g.show_overlay)
    move_to(x, y)                             # a repeated move, same spot
    move_to(x + 3, y - 2)                     # jitter
    pump(450)
    check(f"{label}: a move event at the spot / a jitter does not bring "
          "them back", not g.show_overlay
          and not c._grid_hover_timer.isActive())
    move_to(x + 25, y + 25)                   # moved on
    check(f"{label}: moving on re-arms 起動時間",
          c._grid_hover_timer.isActive())
    # (表示時間 is 200 ms here, so catch the reveal as it happens)
    shown = False
    end = time.time() + 1.5
    while time.time() < end and not shown:
        app.processEvents()
        shown = g.show_overlay
        time.sleep(0.005)
    check(f"{label}: then they show at rest as usual", shown)
    c._grid_display_timer.stop()
    c._grid.show_overlay = False


def reveal():
    c._grid.show_overlay = False
    c._grid_hover_show()
    c._grid_hover_timer.stop()


g = c._grid

# ---- overlay hidden: the right-click goes to the normal menu -----------------
right_click()
check("hidden → right-click not taken (the normal menu)",
      len(menus) == 1 and not g.pinned and not g.show_overlay, (menus, g.pinned))

# ---- shown: a right-click holds it ------------------------------------------
reveal()
check("revealed with a 表示時間 timer running",
      g.show_overlay and c._grid_display_timer.isActive())
right_click()
check("shown → right-click holds it (no menu, no auto-hide timer)",
      g.pinned and g.show_overlay and len(menus) == 1
      and not c._grid_display_timer.isActive(), (g.pinned, menus))
pump(500)
check("held → still shown after 表示時間", g.show_overlay and g.pinned)
c._grid_display_hide()                       # a stray tick changes nothing
check("held → a stray auto-hide tick does not hide it", g.show_overlay)
c._grid_hover_bump()                         # moving over the cells: unchanged
check("held → moving the pointer keeps it", g.show_overlay and g.pinned)

# the corner hint while held
seen = []
_orig_t = mg_mod.t
mg_mod.t = lambda s, **kw: (seen.append(s), _orig_t(s, **kw))[1]
c.grab()
mg_mod.t = _orig_t
check("held → the corner hint says how to let it go",
      "マウス操作グリッド ON（表示固定中：右クリックで解除）" in seen, seen[-3:])

# ---- held: a second right-click lets it go ----------------------------------
right_click()
check("held → right-click lets it go (hidden, no menu)",
      not g.pinned and not g.show_overlay and len(menus) == 1,
      (g.pinned, g.show_overlay, menus))
quiet_after_hold("let go by a right-click", W / 2, H / 2)
seen = []
reveal()
mg_mod.t = lambda s, **kw: (seen.append(s), _orig_t(s, **kw))[1]
c.grab()
mg_mod.t = _orig_t
check("not held → the plain corner hint", "マウス操作グリッド ON" in seen
      and "マウス操作グリッド ON（表示固定中：右クリックで解除）" not in seen)

# a quick second right-click arrives as a double-click event
right_click()
check("re-held", g.pinned and g.show_overlay)
mouse(QEvent.Type.MouseButtonDblClick, Qt.MouseButton.RightButton, W / 2, H / 2)
mouse(QEvent.Type.MouseButtonRelease, Qt.MouseButton.RightButton, W / 2, H / 2)
check("held → a quick second right-click (double-click) lets it go",
      not g.pinned and not g.show_overlay and len(menus) == 1)
quiet_after_hold("let go by a quick second right-click", W / 2, H / 2)

# ---- held: clicking an item runs it and ends the hold -----------------------
reveal()
right_click()
dispatched.clear()
# next_frame sits top-right in the default layout
x, y = W * 5 / 6, H / 6
check("default layout: top-right is next_frame", g.layout[2] == "next_frame")
mouse(QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton, x, y)
mouse(QEvent.Type.MouseButtonRelease, Qt.MouseButton.LeftButton, x, y)
check("held → clicking an item runs it",
      dispatched == ["next_frame"], dispatched)
check("held → clicking an item ends the hold (hidden)",
      not g.pinned and not g.show_overlay)
quiet_after_hold("item clicked while held", x, y)

# a plain click (no hold) re-arms 起動時間 at once, as before
reveal()
dispatched.clear()
mouse(QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton, x, y)
mouse(QEvent.Type.MouseButtonRelease, Qt.MouseButton.LeftButton, x, y)
check("no hold → clicking an item runs it and re-arms 起動時間 as before",
      dispatched == ["next_frame"] and not g.show_overlay
      and c._grid_hover_timer.isActive(), dispatched)
c._grid_hover_timer.stop()

# ---- held: leaving the image / grid off ends it -----------------------------
reveal()
right_click()
c.leaveEvent(QEvent(QEvent.Type.Leave))
check("held → the pointer leaving ends the hold",
      not g.pinned and not g.show_overlay)
c._grid_pointer_inside = True
reveal()
right_click()
c.set_grid_enabled(False)
check("held → grid turned off ends the hold", not g.pinned
      and not g.show_overlay)
right_click()
check("grid off → right-click goes to the normal menu", len(menus) == 2
      and not g.pinned)

# ---- 継続: never auto-hides, so the right-click keeps its menu ---------------
c.set_grid_display_time(0)
c.set_grid_enabled(True)
c._grid_pointer_inside = True
c._grid_hover_timer.stop()
reveal()
right_click()
check("継続 → right-click is not taken (the normal menu), stays shown",
      not g.pinned and g.show_overlay and len(menus) == 3, (g.pinned, menus))

# ---- i18n -------------------------------------------------------------------
import json  # noqa: E402
I18N = ROOT / "multi_dicomviewer" / "resources" / "i18n"
TIP = ("グリッドが表示されてから自動で消えるまでの時間。「継続」でずっと表示したままに"
       "なります。表示中に右クリックすると表示を固定します"
       "（項目をクリックするか、もう一度右クリックで解除）。")
for lang in ("en", "es", "zh"):
    d = json.loads((I18N / f"{lang}.json").read_text(encoding="utf-8"))
    check(f"{lang}: the held hint and the 表示時間 tooltip translated",
          "マウス操作グリッド ON（表示固定中：右クリックで解除）" in d and TIP in d)
src = (ROOT / "multi_dicomviewer" / "ui" / "settings_dialog.py").read_text(
    encoding="utf-8")
check("Settings 表示時間 tooltip mentions the right-click hold",
      "表示中に右クリックすると表示を固定します" in src)
check("t() of the hint resolves", bool(t("マウス操作グリッド ON（表示固定中：右クリックで解除）")))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
