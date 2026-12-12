# -*- coding: utf-8 -*-
"""Draw Point groups on the lines (user 2026-12-13): a line grown from
points of ONE group (LAD / LCX / RCA) takes that group, mixed points → なし;
the 「未接続」 part of the vessel list is split LAD / LCX / RCA / なし (only
once a loose line has a group); split keeps the group on both parts, a join
of two groups → なし; right-click ▸ グループ changes it; .cpr.json and
.corotree.json keep it. Temp files, fake HOME, no dialogs.

    python tools/test_seed_group_list.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
warned = []
QMessageBox.warning = staticmethod(lambda *a, **k: warned.append(a))
QMessageBox.information = staticmethod(lambda *a, **k: warned.append(a))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
from multi_dicomviewer.core.coronary_territory import (  # noqa: E402
    CoronaryTree, seed_group_common)
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    _SGRP_ROLE, _UID_ROLE, CoronaryTreeWindow)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


check("common group: one group → it; mixed / none → なし",
      seed_group_common(["LAD", "LAD"]) == "LAD"
      and seed_group_common(["LAD", "LCX"]) == ""
      and seed_group_common(["LAD", None]) == ""
      and seed_group_common([]) == "")

D = tempfile.mkdtemp(dir=HOME)
UID = "seedgrp-ct"
w = CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]


def line(a, z, n=9):
    return np.c_[np.linspace(a[0], z[0], n), np.linspace(a[1], z[1], n),
                 np.linspace(a[2], z[2], n)]


def read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# a line without a group first (Draw Line) → the list stays flat
tree.add_vessel("plain", "PLAIN", "branch", line((0, 200, 0), (30, 200, 0)),
                ctrl=line((0, 200, 0), (30, 200, 0), 4))
w._populate()


def loose_header():
    for i in range(w._tree_w.topLevelItemCount()):
        top = w._tree_w.topLevelItem(i)
        for j in range(top.childCount()):
            ch = top.child(j)
            if ch.text(0).startswith(t("（未接続 {n}）", n=0)[:3]):
                return ch
    return None


lg = loose_header()
check("no loose line with a group: 未接続 lists its lines flat (as before)",
      lg is not None and lg.childCount() == 1
      and lg.child(0).data(0, _UID_ROLE) == "plain")

groups = ["LAD", "LAD", "LCX", "RCA", "LAD"]
lines = [SimpleNamespace(ctrl=line((0, 0, 0), (40, 0, 0), 5), seeds=[0, 1]),
         SimpleNamespace(ctrl=line((0, 30, 0), (40, 30, 0), 5), seeds=[2]),
         SimpleNamespace(ctrl=line((0, 60, 0), (40, 60, 0), 5), seeds=[3, 4]),
         SimpleNamespace(ctrl=line((0, 90, 0), (40, 90, 0), 5), seeds=[1])]
out = w.install_seed_lines(lines, os.path.join(D, "DrawPoint_x"),
                           series={"series_uid": UID}, groups=groups)
vids = out["vids"]
got = [tree.vessels[v].seed_group for v in vids]
check("lines take their points' group (mixed RCA+LAD → なし)",
      got == ["LAD", "LCX", "", "LAD"], got)
fg = [read(p).get("seed_group", "") for p in out["paths"]]
check("… written into each .cpr.json", fg == got, fg)

lg = loose_header()
heads = [lg.child(j) for j in range(lg.childCount())] if lg else []
texts = [h.text(0) for h in heads]
want = [t("{g}（{n}）", g="LAD", n=2), t("{g}（{n}）", g="LCX", n=1),
        t("{g}（{n}）", g=t("なし"), n=2)]
check("未接続 split LAD / LCX / なし (RCA none → no header), in that order",
      texts == want, texts)
nada = heads[-1] if heads else None
check("… the Draw Line line under なし with the mixed one",
      nada is not None and {nada.child(k).data(0, _UID_ROLE) for k in
                            range(nada.childCount())} == {"plain", vids[2]})
check("… a group header row key survives a rebuild (folding)",
      heads and w._row_key(heads[0]) == ("s", UID, "LAD"))

# split keeps the group on both parts (file too)
v0 = vids[0]
nv = w.split_vessel(v0, tree.vessels[v0].n // 2, gap_mm=0, quiet=True)
check("split: both parts keep the group (and the new file has it)",
      nv and tree.vessels[nv].seed_group == "LAD"
      and tree.vessels[v0].seed_group == "LAD"
      and read(b["paths"][nv]).get("seed_group") == "LAD")

# join LAD + LAD → LAD; LAD + LCX → なし
k = w.connect_vessels(v0, "last", nv, "first")
check("join of the same group keeps it", k and tree.vessels[k].seed_group
      == "LAD", k)
# put the LCX line's start at the LAD line's end for a join
lcx = vids[1]
w._set_vessel_ctrl(tree, lcx, line((41, 0, 0), (60, 30, 0), 5))
k2 = w.connect_vessels(k, "last", lcx, "first")
check("join of LAD + LCX → なし (file too)",
      k2 and tree.vessels[k2].seed_group == ""
      and "seed_group" not in read(b["paths"][k2]), k2)

# right-click ▸ グループ ▸ RCA on a row
w.show()
w._populate()
row = next(it for it in w._walk_rows() if it.data(0, _UID_ROLE) == vids[3])
w._tree_w.setCurrentItem(row)
row.setSelected(True)
pos = w._tree_w.visualItemRect(row).center()
seen = {}


def fake_exec(menu, *a, **k):
    for act in menu.actions():
        sub = act.menu()
        if sub is not None and act.text().startswith(t("グループ ({n}本)",
                                                        n=1)[:4]):
            seen["checked"] = [x.text() for x in sub.actions()
                               if x.isChecked()]
            return next(x for x in sub.actions() if x.text() == "RCA")
    return None


QMenu.exec = fake_exec
w._menu(pos)
check("right-click ▸ グループ: the current one checked, RCA chosen → RCA",
      seen.get("checked") == ["LAD"]
      and tree.vessels[vids[3]].seed_group == "RCA"
      and read(b["paths"][vids[3]]).get("seed_group") == "RCA", seen)
check("… set to なし removes it from the file",
      w.set_seed_group([vids[3]], "") == 1
      and "seed_group" not in read(b["paths"][vids[3]]))
w.set_seed_group([vids[3]], "RCA")

# saved in .corotree.json and read back; .cpr.json meta read back
tr2 = CoronaryTree.from_json(json.loads(json.dumps(tree.to_json())))
check(".corotree.json keeps the groups",
      tr2.vessels[vids[3]].seed_group == "RCA"
      and tr2.vessels["plain"].seed_group == "")
vv = SimpleNamespace(seed_group="", ctrl_manual=None)
w._apply_cpr_meta(vv, {"seed_group": "LCX"})
check(".cpr.json seed_group read onto the line", vv.seed_group == "LCX")
w._apply_cpr_meta(vv, {"seed_group": "XYZ"})
check("… an unknown value → なし", vv.seed_group == "")
check("no dialog", not warned, warned)
w.close()

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
