# -*- coding: utf-8 -*-
"""「自動延長」 (user 2026-11-30; was 側枝抽出, 2026-11-25): every 種類 延長
line with 状況 × (a few points drawn towards the tree) is extended from
its END by the Auto-Track and connected where it meets a line — 状況 ◯ then,
× when it stopped (the next line still runs; the next 自動延長 retries it).
An older loose line without a Draw mode is no longer taken. The AutoTrace column is gone; the button
sits between Draw and Auto on both viewers. Synthetic tubes, fake HOME,
dialogs patched.

    python tools/test_cpr_batch_draw.py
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
from scipy import ndimage  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- synthetic CT: LAD along x, branch 1 reaches it, branch 2 occluded ------
h = 0.4
n = 150
z, y, x = (np.mgrid[0:n // 3, 0:n, 0:n].astype(np.float32) * h)
dims = (h, h, h)
ZC = 9.0
vol = np.full(x.shape, -60.0, np.float32)


def seg(a, b, r, hu):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    tt = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]
                  + (z - a[2]) * ab[2]) / float(ab @ ab), 0, 1)
    d2 = ((x - a[0] - tt * ab[0]) ** 2 + (y - a[1] - tt * ab[1]) ** 2
          + (z - a[2] - tt * ab[2]) ** 2)
    rr = r[0] + (r[1] - r[0]) * tt if isinstance(r, tuple) else r
    vol[d2 <= rr * rr] = hu


LAD = np.c_[np.linspace(4, 56, 18), np.full(18, 10.0), np.full(18, ZC)]
seg(LAD[0], LAD[-1], 1.8, 420.0)
J1, E1 = np.array([18.0, 10.0, ZC]), np.array([34.0, 52.0, ZC])
seg(J1, E1, (1.4, 0.8), 400.0)
J2, E2 = np.array([46.0, 10.0, ZC]), np.array([50.0, 54.0, ZC])
u2 = (E2 - J2) / np.linalg.norm(E2 - J2)
M2 = J2 + 0.5 * (E2 - J2)
seg(J2, M2 - 3.0 * u2, 1.3, 400.0)
seg(M2 + 3.0 * u2, E2, (1.1, 0.8), 400.0)            # occluded midway
vol = ndimage.gaussian_filter(vol, 0.5 / h)
vol += np.random.default_rng(3).normal(0, 15, vol.shape).astype(np.float32)


def tip(J, E):
    u = (E - J) / np.linalg.norm(E - J)
    return np.array([E - 7.0 * u, E - 3.5 * u, E - 0.5 * u])


D = tempfile.mkdtemp(dir=HOME)
UID = "bd-ct"
w = ctw.CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]


def add(vid, name, ctrl, role="branch", mode=""):
    p = os.path.join(D, f"{name}.cpr.json")
    d = {"format": "MDV-CPR", "version": 1, "type": "cpr",
         "series": {"series_uid": UID}, "src_dir": "",
         "ctrl": np.asarray(ctrl).tolist(), "state": {"idx": 0}}
    if mode:
        d["draw_mode"] = mode
        d["batch_pending"] = True
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f)
    pts = CenterLine.from_points(ctrl, step_mm=0.5).points
    if role == "branch":
        tree.add_vessel(vid, name, "branch", pts, ctrl=np.asarray(ctrl))
    else:
        tree.add_root(vid, name, role, pts)
        tree.vessels[vid].ctrl = np.asarray(ctrl)
    w._apply_cpr_meta(tree.vessels[vid], d)
    b["paths"][vid] = p
    return p


add("lad", "LAD", LAD, role="LAD")
# Draw(延長) lines, drawn distal → proximal (extended from their END)
p1 = add("d1", "D1", tip(J1, E1)[::-1], mode="extend")
p2 = add("d2", "D2", tip(J2, E2)[::-1], mode="extend")
# an older loose branch line (no Draw mode)
add("d3", "D3", np.array([[4.0, 50.0, ZC], [6.0, 54.0, ZC], [8.0, 58.0, ZC]]))
# (user 2026-11-30: 種類 removed) 自動延長 goes by 状況 alone: the LAD and
# the loose line are ◯ (done) here, so they are left alone
for _v in ("lad", "d3"):
    tree.vessels[_v].fin_traced = True
w._populate()

check("targets = the lines with 状況 × (the ◯ ones left alone)",
      sorted(w.batch_targets_to_tree()) == ["d1", "d2"],
      w.batch_targets_to_tree())
seen = []
out = w.batch_extend(vol, dims, progress=lambda *a: seen.append(a))
d1, d2 = tree.vessels["d1"], tree.vessels["d2"]
# (user 2026-11-30) 状況 is not judged by itself: ◯ / × only by hand
check("reached: extended from its end to the LAD, connected there, 状況 "
      "left ×",
      d1.parent == "lad" and not d1.fin_traced and not d1.batch_pending
      and abs(tree.vessels["lad"].points[d1.junction][0] - J1[0]) < 4.0,
      (d1.parent, d1.junction, d1.fin_traced))
check("reached: the line spans the branch (drawn end → the LAD)",
      min(np.linalg.norm(d1.points[0] - J1), np.linalg.norm(
          d1.points[-1] - J1)) < 8.0
      and min(np.linalg.norm(d1.points[0] - E1), np.linalg.norm(
          d1.points[-1] - E1)) < 2.5, (d1.points[0], d1.points[-1]))
data = json.load(open(p1, encoding="utf-8"))
check("reached: its .cpr.json rewritten with the whole line, not ◯",
      len(data["ctrl"]) > 3 and np.allclose(data["ctrl"], d1.ctrl)
      and not data.get("fin_traced") and "batch_pending" not in data)
# (user 2026-12-14: 1.7倍 removed) bridging the occlusion is welcome but
# not required: either it stops at the occlusion, left unconnected, or it
# goes on through it to the LAD along the branch's real course
_end_m2 = min(np.linalg.norm(d2.points[0] - M2),
              np.linalg.norm(d2.points[-1] - M2)) < 6.0
_bridged = (d2.parent == "lad"
            and abs(tree.vessels["lad"].points[d2.junction][0] - J2[0]) < 4.0
            and min(np.linalg.norm(d2.points[0] - J2), np.linalg.norm(
                d2.points[-1] - J2)) < 8.0)
check("occluded: stopped there left unconnected, or bridged to the LAD at "
      "its own junction; 状況 ×",
      ((d2.parent is None and _end_m2) or _bridged)
      and not d2.fin_traced and not d2.batch_pending,
      (d2.parent, d2.junction, d2.points[0], d2.points[-1]))
check("… its file: not ◯",
      not json.load(open(p2, encoding="utf-8")).get("fin_traced"))
check("the older loose line untouched",
      tree.vessels["d3"].parent is None and len(tree.vessels["d3"].ctrl) == 3)
_sp1 = np.linalg.norm(np.diff(d1.ctrl, axis=0), axis=1)
check("the extension's points 自動CPR編集点距離 (5 mm) apart (the drawn "
      "points kept as they were)",
      abs(float(np.median(_sp1)) - 5.0) < 1.0, np.round(_sp1, 1))
check("progress: 'line k of n' with the line's name",
      any(a[0] == "batch_ext" and a[3] == 1 and a[4] == 2 for a in seen)
      and any(a[0] == "batch_ext" and a[3] == 2 for a in seen), seen[:2])
txt = ctw.CoronaryTreeWindow.batch_extend_text(out)
check("summary only: no ◯ / × per line",
      "◯ [" not in txt and "× [" not in txt and "D1" not in txt
      and txt.strip() != "", txt)


def fin_cell(vid):
    it = w._item_for_vid(vid)
    return it.text(ctw._C_FIN) if it is not None else None


def kind_cell(vid):
    it = w._item_for_vid(vid)
    return it.text(ctw._C_BR) if it is not None else None


w._set_fin_traced(["d1"], True)                  # ◯ by hand
check("状況 column shows ◯ / × (◯ set by hand)",
      fin_cell("d1") == ctw._MARK_YES and fin_cell("d2") == ctw._MARK_NO,
      (fin_cell("d1"), fin_cell("d2")))
check("種類 column not shown; where it hangs: the name's tooltip",
      w._tree_w.isColumnHidden(ctw._C_BR) and kind_cell("d1") == ""
      and w._item_for_vid("d1").toolTip(ctw._C_NAME).startswith("@"),
      (kind_cell("d1"), w._item_for_vid("d1").toolTip(ctw._C_NAME)))
hdr = [w._tree_w.headerItem().text(c) for c in range(ctw._N_COLS)
       if not w._tree_w.isColumnHidden(c)]
check("AutoTrace / 種類 columns gone; 状況 (was FinTrace)",
      t("AutoTrace") not in hdr and t("種類") not in hdr
      and t("状況") in hdr and t("FinTrace") not in hdr,
      hdr)

# a second run: only the still-× line is tried again
seen.clear()
w.batch_extend(vol, dims, progress=lambda *a: seen.append(a))
check("run again: only the × line is retried",
      {a[5] for a in seen if a[0] == "batch_ext"} == {"D2"}
      and tree.vessels["d1"].parent == "lad", {a[5] for a in seen})

# cancel at once: nothing traced, reported
tree.vessels["d2"].parent = None
tree.vessels["d2"].fin_traced = False
out = w.batch_extend(vol, dims, cancel=lambda: True)
check("stop: cancelled, reported", out["cancelled"]
      and t("（停止しました。残りの線は未処理です）")
      in ctw.CoronaryTreeWindow.batch_extend_text(out))

# ---- a line whose trace never finishes: given up, the GUI stays alive ----
import threading  # noqa: E402
import time  # noqa: E402

from PyQt6.QtCore import QTimer  # noqa: E402

from multi_dicomviewer.core import cpr_autoextend as _CAE  # noqa: E402

# (user 2026-11-30) 自動延長 = the Auto-Track itself (extend_vessel)
_orig_tt = _CAE.extend_vessel
stuck = {"n": 0}


def _tt(vol_, dims_, seed_, **kw):
    if np.linalg.norm(np.asarray(seed_)[-1] - E2) < 8.0 or             np.linalg.norm(np.asarray(seed_)[0] - E2) < 8.0:
        stuck["n"] += 1
        while True:                       # a hang that ignores the stop
            time.sleep(0.05)
    return _orig_tt(vol_, dims_, seed_, **kw)


_CAE.extend_vessel = _tt
tree.vessels["d2"].parent = None
for vid in ("d1", "d2"):
    # both 自動延長's again (d1, connected at its start, goes on distally)
    tree.vessels[vid].fin_traced = False
w.BATCH_LINE_TIMEOUT_S = 1.5
w.BATCH_AT_TIMEOUT_S = 1.5
ticks = []
tm = QTimer()
tm.timeout.connect(lambda: ticks.append(time.monotonic()))
tm.start(50)
t0 = time.monotonic()
out = w.batch_extend(vol, dims)
tm.stop()
_CAE.extend_vessel = _orig_tt
st = {d["name"]: d["stop"] for d in out["done"]}
check("a hanging line is given up after the time limit (×, timeout)",
      stuck["n"] == 1 and st.get("D2") == "timeout"
      and not tree.vessels["d2"].fin_traced, st)
check("… and the other lines still run", tree.vessels["d1"].parent == "lad"
      and "D1" in st, st)
gaps = np.diff(ticks) if len(ticks) > 1 else np.array([99.0])
check("the GUI keeps running meanwhile (no frozen window)",
      len(ticks) >= 20 and float(gaps.max()) < 0.5,
      (len(ticks), float(gaps.max())))
check("the line not finished named in the summary",
      t("終わらなかった線：{names}", names="D2")
      in ctw.CoronaryTreeWindow.batch_extend_text(out))

# ---- loops (X → Y → X) can never freeze the app -------------------------
tree.vessels["d1"].parent = "d2"
tree.vessels["d1"].junction = 0
tree.vessels["d2"].parent = None
check("a line hanging on this one is never its target (no loop made)",
      "d1" in tree.descendants("d2"))
tree.vessels["d2"].parent = "d1"                 # force a loop
res = {}


def _walk():
    res["a"] = tree.descendants("d1")
    res["b"] = tree.ancestors("d1")
    res["c"] = w._root_role("d1")


th = threading.Thread(target=_walk, daemon=True)
th.start()
th.join(5.0)
check("a loop in the tree: walking it ends (no endless loop)",
      not th.is_alive() and res.get("a") == ["d2"], res)
tree.vessels["d2"].parent = None
tree.vessels["d1"].parent = "lad"

# ---- a long result never fixes the list height: the dividers go down -----
w._hint.setText("\n".join(f"◯ line {i}" for i in range(60)))
w.resize(420, 700)
w.show()
app.processEvents()
sp = w._split
tot = sum(sp.sizes())
sp.setSizes([tot, 0])
app.processEvents()
check("the list can be dragged down to the bottom (result text scrolls)",
      sp.indexOf(w._hint_area) == 1 and sp.sizes()[0] >= tot - 4
      and w._hint.wordWrap(), (sp.sizes(), tot))
sp.setSizes([tot // 2, tot - tot // 2])
app.processEvents()
check("… and the result pane opened again shows the text (scrollable)",
      sp.sizes()[1] > 50 and w._hint_area.widgetResizable())
w.hide()

# ---- the button between Draw and Auto, on both viewers ---------------------
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    i_d = src.find("self._cpr_draw_btn = self._coro_manual_make_btn(row)")   # ManualTrack (12-19)
    i_b = src.find("row.addWidget(self._cpr_batch_btn)")
    i_a = src.find("row.addWidget(self._cpr_auto_btn)")
    check(f"{f}: 自動延長 between Draw and Auto",
          0 < i_d < i_b < i_a and 'FitButton(t("自動延長"))' in src)
    i_s = src.find("def _coronary_sync_ui")
    body = src[i_s:src.find("\n    def ", i_s + 10)]
    check(f"{f}: 自動延長 greyed out while drawing (and LOOKS grey)",
          "self._cpr_batch_btn.setEnabled(not pend)" in body
          and "self._cpr_batch_btn.setStyleSheet(self._BTN_DIS)" in src)
mw = (ROOT / "multi_dicomviewer" / "ui" / "main_window.py").read_text(
    encoding="utf-8")
check("shell: coronary_batch_extend runs it under the stop button",
      "def coronary_batch_extend" in mw and "w.batch_extend(" in mw)
print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
