# -*- coding: utf-8 -*-
"""種類 by hand (user 2026-11-30): the Coronary Tree right-click has
「種類を範囲にする」「種類を延長にする」 just above 「状況を ◯ / × にする」,
on every selected row (or the clicked one) — existing lines too (an auto
side branch came with 種類 blank, so 自動延長 never took it). Each line's
.cpr.json keeps it; 状況 is left as it is. Temp files, fake HOME, the menu
patched.

    python tools/test_tree_kind_menu.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QPoint  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.information = staticmethod(lambda *a, **k: None)
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


D = tempfile.mkdtemp(dir=HOME)
UID = "kind-ct"
w = ctw.CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]


def add(vid, name, x0, mode="", fin=False):
    ctrl = np.array([[x0, 0, 0], [x0 + 10.0, 0, 0]], float)
    p = os.path.join(D, f"{name}.cpr.json")
    d = {"format": "MDV-CPR", "version": 1, "type": "cpr",
         "series": {"series_uid": UID}, "src_dir": "",
         "ctrl": ctrl.tolist(), "state": {"idx": 0}, "auto_traced": True}
    if mode:
        d["draw_mode"] = mode
        d["batch_pending"] = True
    if fin:
        d["fin_traced"] = True
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f)
    tree.add_vessel(vid, name, "branch",
                    CenterLine.from_points(ctrl, step_mm=0.5).points,
                    ctrl=ctrl)
    v = tree.vessels[vid]
    v.draw_mode = mode
    v.batch_pending = bool(mode)
    v.fin_traced = fin
    b["paths"][vid] = p


add("a", "A01", 0.0)                             # blank (old auto branch)
add("b", "B02", 20.0, fin=True)                  # blank, 状況 ◯
add("c", "C03", 40.0, mode="extend")             # 延長, not drawn yet
w._populate()


def file_of(vid):
    with open(b["paths"][vid], encoding="utf-8") as f:
        return json.load(f)


# the menu: the two items just above 状況 ◯ / ×, counting the selection
seen = {}


def open_menu(vid, pick, select=()):
    def _exec(self, *a, **k):
        acts = [x for x in self.actions() if not x.isSeparator()]
        seen["texts"] = [x.text() for x in acts]
        for x in acts:
            if x.text() == pick:
                return x
        return None
    QMenu.exec = _exec
    w._tree_w.clearSelection()
    for s_ in select:
        w._item_for_vid(s_).setSelected(True)
    rect = w._tree_w.visualItemRect(w._item_for_vid(vid))
    w._menu(QPoint(rect.center()))


n2 = t("種類を延長にする ({n}本)", n=2)
open_menu("a", n2, select=("a", "b"))
tx = seen.get("texts", [])
try:
    i_r = tx.index(t("種類を範囲にする ({n}本)", n=2))
    i_e = tx.index(n2)
    i_f = tx.index(t("状況を ◯ にする ({n}本)", n=2))
except ValueError:
    i_r = i_e = i_f = -1
check("menu: 種類を範囲 / 種類を延長 just above 状況を ◯ / ×",
      i_r >= 0 and i_e == i_r + 1 and i_f == i_e + 1, tx)
check("two rows selected → both set to 延長",
      tree.vessels["a"].draw_mode == "extend"
      and tree.vessels["b"].draw_mode == "extend"
      and tree.vessels["c"].draw_mode == "extend")
check("… shown as 延長 in 種類",
      w._kind_text("a") == t("延長") and w._kind_text("b") == t("延長"))
check("… their files keep it (draw_mode extend, not pending)",
      file_of("a").get("draw_mode") == "extend"
      and not file_of("a").get("batch_pending")
      and file_of("b").get("draw_mode") == "extend")
check("… 状況 left as it was (B02 still ◯)",
      tree.vessels["b"].fin_traced and file_of("b").get("fin_traced")
      and not tree.vessels["a"].fin_traced)
check("… 自動延長 now takes the × one (A01), not the ◯ one",
      ("extend", "a") in w.batch_plans()
      and ("extend", "b") not in w.batch_plans())

# one clicked row, nothing selected → 範囲
open_menu("c", t("種類を範囲にする ({n}本)", n=1))
check("clicked row only → 範囲 (its file too, no longer pending)",
      tree.vessels["c"].draw_mode == "range"
      and not tree.vessels["c"].batch_pending
      and file_of("c").get("draw_mode") == "range"
      and not file_of("c").get("batch_pending")
      and tree.vessels["a"].draw_mode == "extend")

# reload from the files: kept
v2 = tree.vessels["a"]
v2.draw_mode = ""
w._apply_cpr_meta(v2, file_of("a"))
check("a reload keeps 延長", v2.draw_mode == "extend")

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
