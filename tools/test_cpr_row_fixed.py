# -*- coding: utf-8 -*-
"""(user 2026-12-03)
* the CPR seek row stays shown the whole time the CPR rows are (no show /
  hide per Draw / confirm / トレース再開 — that resized the panes and the
  1st click landed a row off); greyed and blank with no short axis open;
* Draw is greyed while a line is open in the short axis (a left-click
  there does not draw), enabled again when it is closed / with 側枝候補;
* 一括自動延長 ends with 接続 (nearest end, 5 mm, line bridged to the
  junction); 自動延長 (one line) does not connect; no root → skipped.
Temp files, fake HOME, no dialogs.

    python tools/test_cpr_row_fixed.py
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
from PyQt6.QtWidgets import (QApplication, QFileDialog, QLabel,  # noqa: E402
                             QMessageBox, QPushButton, QSlider, QWidget,
                             QHBoxLayout)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))

from multi_dicomviewer.core import cpr_autoextend as CAE  # noqa: E402
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


# ---- 1. the seek row / Draw (CPRMixin methods on a stub) -----------------
class Stub(CPRMixin):
    def __init__(self):
        self.host = QWidget()
        lay = QHBoxLayout(self.host)
        self._cpr_slider = QSlider()
        self._cpr_slider.setMaximum(40)
        self._cpr_slider.setValue(12)
        self._cpr_lbl = QLabel("13 / 41")
        self._cpr_rev_btn = QPushButton("rev")
        self._cpr_scrub_widgets = (self._cpr_rev_btn, self._cpr_slider,
                                   self._cpr_lbl)
        for w in self._cpr_scrub_widgets:
            lay.addWidget(w)
        self._cpr_draw_btn = QPushButton("Draw")
        self._cpr_draw_btn.setCheckable(True)
        lay.addWidget(self._cpr_draw_btn)
        self.host.show()
        self._cpr = None
        self._branch = False
        self._LV_STY = {"trace": "background: red;", "off": ""}

    def _cpr_branch_tidy(self):
        pass

    def _cpr_branch_on(self):
        return self._branch


s = Stub()
s._cpr_scrub_sync(True, True)
check("row shown + usable with a short axis",
      all(not w.isHidden() and w.isEnabled() for w in s._cpr_scrub_widgets))
s._cpr_scrub_sync(True, False)
check("no short axis: the row stays SHOWN (no pane resize)",
      all(not w.isHidden() for w in s._cpr_scrub_widgets))
check("no short axis: greyed, the label blank, the slider at 0",
      all(not w.isEnabled() for w in s._cpr_scrub_widgets)
      and s._cpr_lbl.text() == "" and s._cpr_slider.maximum() == 0,
      (s._cpr_lbl.text(), s._cpr_slider.maximum()))
s._cpr_scrub_sync(False, False)
check("CPR rows closed: the row hidden with them",
      all(w.isHidden() for w in s._cpr_scrub_widgets))

s._cpr = {"cl": None}
s._cpr_draw_btns_sync(False, "")
check("Draw greyed while a line is open in the short axis",
      not s._cpr_draw_btn.isEnabled())
s._branch = True
s._cpr_draw_btns_sync(False, "")
check("Draw usable with 側枝候補 on (it turns it off)",
      s._cpr_draw_btn.isEnabled())
s._branch = False
s._cpr = None
s._cpr_draw_btns_sync(True, "")
check("Draw usable again after Save&Exit / Exit (armed: checked)",
      s._cpr_draw_btn.isEnabled() and s._cpr_draw_btn.isChecked())

# ---- 2. 一括自動延長 → 接続 ------------------------------------------------
D = tempfile.mkdtemp(dir=HOME)
UID = "conn-ct"


def make_dock(with_root=True):
    w = ctw.CoronaryTreeWindow(None)
    w._use_uid(UID + str(with_root))
    b = w._bundle()
    tree = b["tree"]

    def add(vid, name, ctrl_, role, fin):
        ctrl_ = np.asarray(ctrl_, float)
        p = os.path.join(D, f"{name}{with_root}.cpr.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"format": "MDV-CPR", "version": 1, "type": "cpr",
                       "series": {"series_uid": UID}, "src_dir": "",
                       "ctrl": ctrl_.tolist(), "state": {"idx": 0},
                       "fin_traced": fin}, f)
        tree.add_vessel(vid, name, role, CenterLine.from_points(
            ctrl_, step_mm=0.5).points)
        v = tree.vessels[vid]
        v.ctrl = ctrl_
        v.fin_traced = fin
        b["paths"][vid] = p

    add("a", "LAD", [[0, 0, 0], [20, 0, 0], [40, 0, 0]],
        "LAD" if with_root else "branch", True)
    # a branch whose start is 3 mm off the LAD (◯: no extension run)
    add("d", "D1", [[20, 3, 0], [20, 15, 0], [20, 30, 0]], "branch", True)
    w._populate()
    return w, tree, b


CAE.extend_vessel = lambda *a, **k: (_ for _ in ()).throw(
    AssertionError("no extension expected"))
VOL = np.zeros((10, 10, 10), np.int16)
DIMS = (1.0, 1.0, 1.0)

w, tree, b = make_dock()
out = w.batch_extend(VOL, DIMS, mode="all", ao_root=None)
check("一括自動延長: the loose branch is connected to the LAD",
      tree.vessels["d"].parent == "a" and out.get("connected") == ["d"],
      (tree.vessels["d"].parent, out.get("connected")))
P0 = np.asarray(tree.vessels["d"].ctrl, float)[0]
check("一括自動延長: the line bridged to its junction on the LAD",
      abs(P0[1]) < 0.6, P0)
check("一括自動延長: the rewritten file is listed as changed",
      "d" in out["changed"], out["changed"])
with open(b["paths"]["d"], encoding="utf-8") as f:
    fc = np.asarray(json.load(f)["ctrl"], float)
check("一括自動延長: the .cpr.json got the bridge",
      len(fc) == 4 and abs(fc[0][1]) < 0.6, fc[:2])
txt = ctw.CoronaryTreeWindow.batch_extend_text(out)
check("一括自動延長: the result says 接続 1 本",
      ("接続" in txt or "Connect" in txt)
      and "1" in txt.splitlines()[-1], txt)

w, tree, b = make_dock()
CAE.extend_vessel = lambda vol_, dims, base, **k: CAE.ExtendResult(
    trunk=CAE.Segment(np.asarray(base, float)[-1:], np.asarray(base, float)[-1:],
                      -1, 0, "thin"), branches=[], stop="thin", log=[])
out = w.batch_extend(VOL, DIMS, only=["d"], mode="one", ao_root=None)
check("自動延長 (one line): no 接続",
      tree.vessels["d"].parent is None and "connected" not in out,
      (tree.vessels["d"].parent, out.get("connected")))

w, tree, b = make_dock(with_root=False)
CAE.extend_vessel = lambda *a, **k: (_ for _ in ()).throw(
    AssertionError("no extension expected"))
out = w.batch_extend(VOL, DIMS, mode="all", ao_root=None)
txt = ctw.CoronaryTreeWindow.batch_extend_text(out)
check("no root: 接続 skipped and said so",
      out.get("connect_skipped") and tree.vessels["d"].parent is None
      and ("ルート" in txt or "root" in txt), txt)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
