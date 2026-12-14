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

# ---- 3. 一括自動延長: each line's distal end shown as it is done ------------
w, tree, b = make_dock()
tree.vessels["d"].fin_traced = False            # × → in 一括自動延長
CAE.extend_vessel = lambda vol_, dims, base, **k: CAE.ExtendResult(
    trunk=CAE.Segment(np.asarray(base, float)[-1:], np.asarray(base, float)[-1:],
                      -1, 0, "thin"), branches=[], stop="thin", log=[])
seen = []
out = w.batch_extend(VOL, DIMS, only=["d"], mode="all", ao_root=None,
                     on_line=lambda vid: seen.append(
                         (vid, np.asarray(tree.vessels[vid].points[-1]))))
check("一括自動延長: on_line called for the line done, with its distal end",
      [x[0] for x in seen] == ["d"] and np.allclose(seen[0][1], [20, 30, 0],
                                                       atol=0.6), seen)

# ---- 4. the CPR rows kept after Exit while in CoronaryTreeモード -----------
class RowStub(CPRMixin):
    def __init__(self):
        self.cur = "coronary"
        self._mode = "3D"

    def _ct_current_mode(self):
        return self.cur


r = RowStub()
check("rows: not shown before any CPR session", not r._cpr_rows_on(False, False))
check("rows: shown with a CPR session", r._cpr_rows_on(True, False))
check("rows: KEPT after Save&Exit / Exit (still CoronaryTreeモード)",
      r._cpr_rows_on(False, False))
r.cur = "lv"
check("rows: gone when CoronaryTreeモード is left", not r._cpr_rows_on(False, False))
r.cur = "coronary"
check("rows: not back by themselves on return (until a CPR session)",
      not r._cpr_rows_on(False, False))

# ---- 5. 中心点補正: along the right pane's depth to the highest HU ---------
from multi_dicomviewer.core.lumen_centre import centre_in_search  # noqa: E402

vol = np.full((60, 60, 60), -50.0, np.float32)          # (z, y, x), 1 mm
zz, yy, xx = np.mgrid[0:60, 0:60, 0:60]
# the vessel along z at x=32, y=30 (radius 1.5 mm), 400 HU
vol[((xx - 32) ** 2 + (yy - 30) ** 2) <= 2.25] = 400.0
# a brighter speck OFF the depth line (y + 3 mm): must not win
vol[25:35, 33, 30] = 900.0
P = np.array([[30.0, 30.0, 30.0]])                     # 2 mm left of it (x)
T = np.array([[0.0, 0.0, 1.0]])
# right pane = the y-z plane → its normal (depth) is x
got = centre_in_search(vol, (1.0, 1.0, 1.0), P, T, depth=(1.0, 0.0, 0.0))
check("depth: moved along x onto the vessel (the speck at y+3 ignored)",
      abs(got[0][0] - 32.0) <= 0.6 and abs(got[0][1] - 30.0) <= 0.9
      and abs(got[0][2] - 30.0) < 1e-6, got[0])
got2 = centre_in_search(vol, (1.0, 1.0, 1.0), P, T, depth=(0.0, 0.0, 1.0))
check("depth parallel to the section's normal: the old search is used",
      np.all(np.isfinite(got2)))
ch = np.full((60, 60, 60), -50.0, np.float32)
ch[((xx - 36) ** 2 + (yy - 30) ** 2) <= 12.25] = 400.0   # 3.5 mm: wide
got3 = centre_in_search(ch, (1.0, 1.0, 1.0), P, T, depth=(1.0, 0.0, 0.0))
check("depth: no chamber check (user 2026-12-03: the lumen was seen)",
      abs(got3[0][0] - 36.0) <= 3.5 and got3[0][0] > 31.0, got3)

# ---- 6. (user 2026-12-04) slab-wide search + the strict lumen circle -------
PB = np.array([30.0, 0.0, 0.0])          # right pane plane x = 30, slab 2 mm
kw = dict(depth=(1.0, 0.0, 0.0), depth_origin=PB, depth_half=1.0)
v6 = np.full((60, 60, 60), -50.0, np.float32)
v6[((xx - 31.8) ** 2 + (yy - 30.6) ** 2) <= 2.25] = 400.0   # r 1.5, off-centre
recs = []
g6 = centre_in_search(v6, (1.0, 1.0, 1.0), P, T,
                      on_point=lambda i, r: recs.append(r), **kw)
check("slab: the line spans only the slab (x 29..31)",
      abs(recs[0]["line"][0][0] - 29.0) < 0.11
      and abs(recs[0]["line"][1][0] - 31.0) < 0.11, recs[0]["line"])
check("circle: the peak in the slab, then the lumen circle's centre "
      "(out of the slab, sideways too)",
      recs[0].get("circle") and abs(g6[0][0] - 31.8) < 0.5
      and abs(g6[0][1] - 30.6) < 0.5, (g6[0], recs[0].get("peak")))
v7 = np.full((60, 60, 60), -50.0, np.float32)
v7[((xx - 36) ** 2 + (yy - 30) ** 2) <= 2.25] = 400.0       # beyond the slab
g7 = centre_in_search(v7, (1.0, 1.0, 1.0), P, T, **kw)
check("slab: a lumen beyond the slab is not reached (the point stays)",
      np.allclose(g7, P), g7)
v8 = np.full((60, 60, 60), -50.0, np.float32)
v8[((xx - 31.5) ** 2 + (yy - 30) ** 2) <= 1.44] = 400.0     # the lumen
v8[((xx - 37.5) ** 2 + (yy - 30) ** 2) <= 30.0] = 400.0     # a chamber on it
recs = []
g8 = centre_in_search(v8, (1.0, 1.0, 1.0), P, T,
                      on_point=lambda i, r: recs.append(r), **kw)
check("circle: merged with a chamber → the highest-HU point itself",
      not recs[0].get("circle") and 29.0 <= g8[0][0] <= 31.0
      and np.allclose(g8[0], recs[0]["peak"]), (g8[0], recs[0]))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)                 # (no Qt teardown crash)
