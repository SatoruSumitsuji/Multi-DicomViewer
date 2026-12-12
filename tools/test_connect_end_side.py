# -*- coding: utf-8 -*-
"""Connect, 端側 (user 2026-12-12): a line's END touching the MIDDLE of a loose
line (5 mm) cuts that line there (no question) so the three ends meet;
no parent is set — whichever reaches a trunk takes the other two end to
end. A connected line is never cut (an end on it = an ordinary branch).

    python tools/test_connect_end_side.py
"""
import json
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

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QInputDialog,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
warned = []
QMessageBox.warning = staticmethod(lambda *a, **k: warned.append(a))
QMessageBox.information = staticmethod(lambda *a, **k: warned.append(a))
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui.coronary_tree_window import CoronaryTreeWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


D = tempfile.mkdtemp(dir=HOME)
UID = "endside-ct"


def write_cpr(path, ctrl):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"format": "MDV-CPR", "version": 1, "type": "cpr",
                   "series": {"series_uid": UID}, "src_dir": "",
                   "ctrl": np.asarray(ctrl, float).tolist(),
                   "state": {"idx": 0}, "auto_traced": True}, f)


def read_ctrl(path):
    with open(path, encoding="utf-8") as f:
        return np.asarray(json.load(f)["ctrl"], float)


lad_ctrl = np.c_[np.linspace(0, 40, 9), np.zeros(9), np.zeros(9)]
# D1 drawn FROM near the LAD (start 3 mm off it at x=20)
d1_ctrl = np.array([[20.0, 3.0, 0.0], [20.0, 12.0, 0.0], [20.0, 22.0, 0.0]])
# D2 drawn the other way (distal → proximal), its end 4 mm off at x=30
d2_ctrl = np.array([[30.0, -24.0, 0.0], [30.0, -14.0, 0.0], [30.0, -4.0, 0.0]])
w = CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]


def line(a, z, n=9):
    return np.c_[np.linspace(a[0], z[0], n), np.linspace(a[1], z[1], n),
                 np.linspace(a[2], z[2], n)]


def add(vid, ctrl, root=None):
    pts = CenterLine.from_points(ctrl, step_mm=0.5).points
    if root:
        tree.add_root(vid, root, root, pts)
        tree.vessels[vid].ctrl = ctrl
        return
    p = os.path.join(D, vid + ".cpr.json")
    write_cpr(p, ctrl)
    tree.add_vessel(vid, vid.upper(), "branch", pts, ctrl=ctrl)
    b["paths"][vid] = p


add("lad", line((0, 0, 0), (40, 0, 0)), root="LAD")
# B: loose, the LAD's END 2 mm from its MIDDLE (端側)
add("b", line((42, -20, 0), (42, 20, 0)))
# D: loose, ITS end on the LAD's middle — an ordinary branch (no cut)
add("d", line((20, 3, 0), (20, 25, 0)))
# A2 (loose, far from the tree) with its END on the middle of B2 (loose)
add("a2", line((100, 0, 0), (130, 0, 0)))
add("b2", line((132, -20, 0), (132, 20, 0)))
n0 = len(tree.vessels)

w._connect()
hint = w._hint.text()
kids = [k for k, v in tree.vessels.items() if v.parent == "lad"]
pieces = [k for k in kids if k not in ("d",)]
check("端側: B cut at the LAD's end into two lines, both connected to the "
      "LAD's END (end to end)",
      len(pieces) == 2 and "b" in pieces
      and all(tree.vessels[k].junction == tree.vessels["lad"].n - 1
              for k in pieces), (kids, hint))
check("… no question asked", not warned, warned)
check("… the message tells the cut", "分割" in hint or "split" in hint.lower(),
      hint)
nb = [k for k in pieces if k != "b"][0] if len(pieces) == 2 else None
check("… the new part has its own NN.cpr.json; B's file rewritten (shorter)",
      nb is not None and os.path.isfile(b["paths"].get(nb, ""))
      and len(read_ctrl(b["paths"]["b"])) < 9)
check("an ordinary branch (its end on the LAD's middle): attached, the LAD "
      "not cut", tree.vessels["d"].parent == "lad"
      and len(tree.roots()) == 1 and "lad" in tree.vessels)
loose2 = [k for k, v in tree.vessels.items()
          if v.parent is None and v.role not in ("LAD", "LCX", "RCA", "LM")]
check("loose–loose: B2 cut at A2's end, all three left loose (no parent)",
      len(tree.vessels) == n0 + 2 and set(loose2) >= {"a2", "b2"}
      and len(loose2) == 3, loose2)
# a trunk reaches A2 later → Connect: trunk–A2–B2a, trunk–A2–B2b
add("rca", line((60, 30, 0), (97, 0, 0)), root="RCA")
w._connect()
check("A2 connected to a trunk → Connect: A2 on it, both B2 parts on A2's "
      "end", tree.vessels["a2"].parent == "rca"
      and sorted(k for k, v in tree.vessels.items() if v.parent == "a2")
      == sorted(k for k in loose2 if k != "a2"),
      {k: v.parent for k, v in tree.vessels.items()})
check("nothing cut again", len(tree.vessels) == n0 + 3)
# a CONNECTED line: an end on its middle is a branch, never a cut
add("e", line((44, 10, 0), (60, 10, 0)))        # its end 2 mm off B's part
w._connect()
check("an end on a connected line's middle: a branch (no cut)",
      tree.vessels["e"].parent is not None and len(tree.vessels) == n0 + 4,
      (tree.vessels["e"].parent, len(tree.vessels)))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(0 if not fails else 1)
