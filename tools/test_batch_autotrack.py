# -*- coding: utf-8 -*-
"""自動延長 = the image's Auto-Track on every 種類 延長 / 状況 × line
(user 2026-11-30):
* the same settings (manual_params — not the old restrained ones);
* side branches it finds become their own 延長 lines hung on the line;
  one traced to its distal end (thinned out / contrast faded) is 状況 ◯,
  one stopped on its way ×;
* the line itself: ◯ when it met another line or was traced to its end;
* a stop is tried once more from the stop section (as Auto-Track);
* the next 自動延長 takes only the × lines (no endless growing).
extend_vessel faked; temp files, fake HOME, no dialogs.

    python tools/test_batch_autotrack.py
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.information = staticmethod(lambda *a, **k: None)
from multi_dicomviewer.core import cpr_autoextend as CAE  # noqa: E402
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


D = tempfile.mkdtemp(dir=HOME)
UID = "bat-ct"
w = ctw.CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]


def add(vid, name, ctrl, fin=False):
    ctrl = np.asarray(ctrl, float)
    p = os.path.join(D, f"{name}.cpr.json")
    d = {"format": "MDV-CPR", "version": 1, "type": "cpr",
         "series": {"series_uid": UID}, "src_dir": "",
         "ctrl": ctrl.tolist(), "state": {"idx": 0}, "draw_mode": "extend"}
    if fin:
        d["fin_traced"] = True
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f)
    tree.add_root(vid, name, "LCX", CenterLine.from_points(
        ctrl, step_mm=0.5).points)
    v = tree.vessels[vid]
    v.ctrl = ctrl
    v.draw_mode = "extend"
    v.fin_traced = fin
    b["paths"][vid] = p


add("lcx", "LCX", [[0, 0, 0], [10, 0, 0], [20, 0, 0]])
w._populate()

calls = []
script = []


def seg(p0, d, n, stop, parent=-1):
    path = np.array([np.asarray(p0, float) + np.asarray(d, float) * k
                     for k in range(n)], float)
    return CAE.Segment(path=path, ctrl=path[::2], parent=parent, depth=1,
                       stop=stop)


def fake(vol, dims, base, prm=None, cancel=None, progress=None,
         on_step=None, guided=False, log=None):
    kind = script.pop(0)
    base = np.asarray(base, float)
    calls.append({"kind": kind, "end": base[-1].tolist(), "guided": guided,
                  "prm": prm})
    end = base[-1]
    lg = [{"lumen": 380, "bg": -80, "start": True,
           "params": {"step_mm": 3.0}},
          {"line": 0, "step": 1, "P": end.tolist(), "d": [1.0, 0, 0],
           "event": "", "regions": 0, "rejected": []}]
    if log is not None:
        log.extend(lg)
    if kind == "trunk+branches":
        tr = seg(end, [1, 0, 0], 31, "thin")              # 30 mm to its end
        br = [seg(end + [10, 0, 0], [0, 1, 0], 25, "thin"),     # to its end
              seg(end + [20, 0, 0], [0, -1, 0], 25, "lumen")]   # stopped
        return CAE.ExtendResult(trunk=tr, branches=br, stop="thin", log=lg)
    if kind == "go":
        return CAE.ExtendResult(trunk=seg(end, [1, 0, 0], 21, "lumen"),
                                stop="lumen", log=lg)
    return CAE.ExtendResult(trunk=None, stop=kind, log=lg)


CAE.extend_vessel = fake
lcx0 = np.asarray(tree.vessels["lcx"].ctrl, float).copy()
VOL = np.zeros((10, 10, 10), np.int16)
DIMS = (1.0, 1.0, 1.0)

# 自動側枝抽出 is off by default (user 2026-11-30: 「なし」)
check("自動側枝抽出: off by default", CAE.AUTO_SIDE_BRANCHES is False)
script[:] = ["trunk+branches", "thin"]
n0 = len(tree.vessels)
off = w.batch_extend(VOL, DIMS)
check("… off: the trunk extended, no side-branch lines added",
      len(tree.vessels) == n0 and float(np.asarray(
          tree.vessels["lcx"].ctrl)[-1][0]) > 45
      and all(int(d.get("branches", 0) or 0) == 0 for d in off["done"]),
      (len(tree.vessels), n0))
# put the line back and switch the branches on for the checks below
w._set_vessel_ctrl(tree, "lcx", lcx0)
tree.vessels["lcx"].fin_traced = False
CAE.AUTO_SIDE_BRANCHES = True
calls.clear()
script[:] = ["trunk+branches", "thin"]     # (+ the one retry: no further)
out = w.batch_extend(VOL, DIMS)
lcx = tree.vessels["lcx"]
check("the Auto-Track's own settings (not the old restrained ones)",
      calls and calls[0]["prm"] is not None
      and calls[0]["prm"].ask_at_fork is False
      and calls[0]["prm"].fork_follow_straight is True
      and calls[0]["prm"].min_contrast_hu
      == CAE.ExtendParams().min_contrast_hu, calls and calls[0]["prm"])
# (user 2026-11-30, later the same day) 状況 is never judged by itself
check("the line extended from its end; 状況 left × (no automatic ◯)",
      float(np.asarray(lcx.ctrl)[-1][0]) > 45 and not lcx.fin_traced,
      (np.asarray(lcx.ctrl)[-1], lcx.fin_traced))
kids = [vv for vv in tree.vessels.values() if vv.parent == "lcx"]
check("its 2 side branches: own lines hung on it, 種類 延長",
      len(kids) == 2 and all(vv.draw_mode == "extend" for vv in kids),
      [(vv.name, vv.draw_mode) for vv in kids])
fins = sorted(bool(vv.fin_traced) for vv in kids)
check("… both 状況 × (no automatic ◯)", fins == [False, False], fins)
fl = [json.load(open(b["paths"][k], encoding="utf-8"))
      for k, vv in tree.vessels.items() if vv.parent == "lcx"]
check("… their files: 延長, no ◯",
      all(f.get("draw_mode") == "extend" and not f.get("fin_traced")
          for f in fl))
txt = ctw.CoronaryTreeWindow.batch_extend_text(out)
check("the result text: a summary (30 mm, 2 side branches), no ◯ / × lines",
      "LCX" not in txt and "◯ [" not in txt and "× [" not in txt
      and "30" in txt and "2" in txt, txt)
check("the next 自動延長 takes every × line (the user sets ◯ by hand)",
      sorted(vid for _k, vid in w.batch_plans())
      == sorted(["lcx"] + [k for k, vv in tree.vessels.items()
                           if vv.parent == "lcx"]))

# a stop: tried once more from the stop section, kept when it goes on
for vv in list(tree.vessels.values()):
    vv.fin_traced = True
lcx.fin_traced = False
e0 = float(np.asarray(lcx.ctrl)[-1][0])
calls.clear()
script[:] = ["lumen", "go"]
out = w.batch_extend(VOL, DIMS)
check("a stop → retried once from the stop section (3 mm on, guided)",
      len(calls) == 2 and calls[1]["guided"] is True
      and abs(calls[1]["end"][0] - (e0 + 3.0)) < 1e-6, calls)
check("… it went on: the line longer", float(np.asarray(
    lcx.ctrl)[-1][0]) > e0 + 15 and not lcx.fin_traced)

# the retry gets nowhere: the line as it was, ×, once each
e1 = float(np.asarray(lcx.ctrl)[-1][0])
calls.clear()
script[:] = ["lumen", "lumen"]
w.batch_extend(VOL, DIMS)
check("retry gets nowhere: tried twice, the line unchanged, ×",
      len(calls) == 2 and abs(float(np.asarray(lcx.ctrl)[-1][0]) - e1) < 1e-6
      and not lcx.fin_traced, (len(calls), np.asarray(lcx.ctrl)[-1]))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
