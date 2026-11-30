# -*- coding: utf-8 -*-
"""種類 removed (user 2026-11-30, later the same day): no 種類 column in the
Coronary Tree list, no 「種類を範囲 / 延長にする」 in its right-click;
自動延長 and 中心点補正 take every line with 状況 × and leave the ◯ ones,
whatever the line's kind. Temp files, fake HOME, the menu patched.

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


open_menu("a", t("状況を ◯ にする ({n}本)", n=2), select=("a", "c"))
tx = seen.get("texts", [])
check("menu: no 種類 items any more (状況を ◯ / × are there)",
      not any("種類" in x or "Kind" in x for x in tx)
      and t("状況を ◯ にする ({n}本)", n=2) in tx
      and t("状況を × にする ({n}本)", n=2) in tx, tx)
check("… 状況を ◯ on the two selected rows",
      tree.vessels["a"].fin_traced and tree.vessels["c"].fin_traced)
for vid in ("a", "c"):
    tree.vessels[vid].fin_traced = False

hdr = [w._tree_w.headerItem().text(c) for c in range(ctw._N_COLS)
       if not w._tree_w.isColumnHidden(c)]
check("the 種類 column is not shown (the other columns stay)",
      w._tree_w.isColumnHidden(ctw._C_BR) and t("種類") not in hdr
      and t("状況") in hdr and t("役割") in hdr, hdr)
w._set_col_folded(ctw._C_BR, False)
w._populate()
check("… also after an unfold / a rebuild",
      w._tree_w.isColumnHidden(ctw._C_BR))

# 自動延長 / 中心点補正: by 状況 alone, whatever the line's kind
plans = [vid for _k, vid in w.batch_plans()]
check("自動延長: every × line (blank / 延長 alike), not the ◯ one",
      sorted(plans) == ["a", "c"], plans)
check("中心点補正: every × line too, not the ◯ one",
      sorted(w.recentre_targets()) == ["a", "c"], w.recentre_targets())

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
