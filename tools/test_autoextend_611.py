# -*- coding: utf-8 -*-
"""自動延長 / 一括自動延長 (user 2026-12-03, 6.1.0):
* 点数の上限: one Auto-Track run adds at most AUTOTRACK_MAX_PTS (50)
  points in one direction (core: stop "points");
* 自動延長 (mode "one"): the line selected only, whatever its 状況 —
  from its START toward the Ao 基部点 first (trunk only, the Ao given),
  then from its END; skipped proximally without the Ao 基部点 / with the
  start on another line; 状況 unchanged;
* 一括自動延長 (mode "all"): every × line, each then 状況 △ (also in
  its .cpr.json); △ is left out of 一括自動延長 and 中心点補正; ◯ / ×
  set by hand clears △; △ survives the .corotree round trip;
* the CoronaryTree tab: フォルダ更新 / 一括自動延長 / 接続 / 全消去, the
  new one outlined like 接続;
* the vessel list: a right-click does not select;
* the Ao 基部点 asked for first, then 自動延長 goes on by itself;
* SaveEdit after トレース再開 opens the line on the resumed section;
* the line just confirmed (parked) / open is drawn orange.
extend_vessel faked for the dock; temp files, fake HOME, no dialogs.

    python tools/test_autoextend_611.py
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
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.exec = lambda self, *a, **k: 0   # no real window (LMend 12-15)
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
from multi_dicomviewer.core import bg_precompute  # noqa: E402


class _FakePC:
    def take(self, *a, **k):
        return None

    def pending(self, *a, **k):
        return False

    def wait(self, *a, **k):
        return None

    def submit(self, *a, **k):
        return None


bg_precompute._PC = _FakePC()
from multi_dicomviewer.core import cpr_autoextend as CAE  # noqa: E402
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.ui import autotrack_progress as atp  # noqa: E402

atp.show_result = lambda *a, **k: -1
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- 1. core: the point limit ------------------------------------------
sp = 0.5
nz, ny, nx = 160, 80, 80
z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32) * sp
vol = np.full((nz, ny, nx), 40.0, np.float32)
P0, P1 = np.array([20.0, 20, 5]), np.array([20.0, 20, 75])
d = (P1 - P0) / np.linalg.norm(P1 - P0)
X = np.stack([x - P0[0], y - P0[1], z - P0[2]], -1)
tt = np.clip(X @ d, 0, 70)
vol[np.linalg.norm(X - tt[..., None] * d, axis=-1) <= 1.8] = 400.0
vol = vol + np.random.default_rng(0).normal(0, 15, vol.shape).astype(
    np.float32)
ctrl = np.array([[20, 20, 8.0], [20, 20, 14.0], [20, 20, 20.0]])
EV = CAE.extend_vessel
r_free = EV(vol, (sp, sp, sp), ctrl, prm=CAE.manual_params(ctrl_mm=3.0))
r_cap = EV(vol, (sp, sp, sp), ctrl,
           prm=CAE.manual_params(ctrl_mm=3.0, max_pts=5))
L_free = float(np.linalg.norm(np.diff(r_free.trunk.path, axis=0),
                              axis=1).sum())
L_cap = float(np.linalg.norm(np.diff(r_cap.trunk.path, axis=0),
                             axis=1).sum())
check("core: without a limit the tube is traced far", L_free > 40, L_free)
check("core: max_pts=5 stops at ~15 mm with stop 'points'",
      r_cap.stop == "points" and 14.0 <= L_cap <= 19.0
      and len(r_cap.trunk.ctrl) - 1 <= 6, (r_cap.stop, L_cap))
check("core: the app's limit is 50 points", CAE.AUTOTRACK_MAX_PTS == 50)

# ---- 2. the dock: 自動延長 / 一括自動延長 ----------------------------------
D = tempfile.mkdtemp(dir=HOME)
UID = "ext-ct"
w = ctw.CoronaryTreeWindow(None)
w._use_uid(UID)
b = w._bundle()
tree = b["tree"]


def add(vid, name, ctrl_, fin=False, auto=False, role="LCX"):
    ctrl_ = np.asarray(ctrl_, float)
    p = os.path.join(D, f"{name}.cpr.json")
    dd = {"format": "MDV-CPR", "version": 1, "type": "cpr",
          "series": {"series_uid": UID}, "src_dir": "",
          "ctrl": ctrl_.tolist(), "state": {"idx": 0}}
    if fin:
        dd["fin_traced"] = True
    if auto:
        dd["auto_ext"] = True
    with open(p, "w", encoding="utf-8") as f:
        json.dump(dd, f)
    tree.add_root(vid, name, role, CenterLine.from_points(
        ctrl_, step_mm=0.5).points)
    v = tree.vessels[vid]
    v.ctrl = ctrl_
    v.fin_traced = fin
    v.auto_ext = auto
    b["paths"][vid] = p


add("a", "LAD", [[0, 0, 0], [10, 0, 0], [20, 0, 0]], role="LAD")
add("c", "LCX", [[0, 50, 0], [10, 50, 0], [20, 50, 0]])
add("r", "RCA", [[0, 100, 0], [10, 100, 0], [20, 100, 0]], fin=True,
    role="RCA")
add("t", "D1", [[0, 150, 0], [10, 150, 0], [20, 150, 0]], auto=True,
    role="RCA")
w._populate()
calls = []
script = []


def fake(vol_, dims, base, prm=None, cancel=None, progress=None,
         on_step=None, guided=False, log=None):
    n_, stop = script.pop(0) if script else (5, "length")
    base = np.asarray(base, float)
    calls.append({"base": base.copy(), "prm": prm, "guided": guided})
    end = base[-1]
    dirv = base[-1] - base[-2]
    dirv = dirv / (np.linalg.norm(dirv) or 1.0)
    path = np.array([end + dirv * k for k in range(2 * n_ + 1)], float)
    lg = [{"lumen": 380, "bg": -80, "start": True,
           "params": {"step_mm": 3.0}}]
    if log is not None:
        log.extend(lg)
    return CAE.ExtendResult(trunk=CAE.Segment(path, path[::2], -1, 0, stop),
                            branches=[], stop=stop, log=lg)


CAE.extend_vessel = fake
VOL = np.zeros((10, 10, 10), np.int16)
DIMS = (1.0, 1.0, 1.0)
AO = (-30.0, 0.0, 0.0)

# mode "one" on the ◯ line r: proximal then distal, 状況 kept
calls.clear()
script[:] = [(4, "aorta"), (6, "thin")]
out = w.batch_extend(VOL, DIMS, only=["r"], mode="one", ao_root=AO)
rec = (out.get("done") or [{}])[0]
v_r = tree.vessels["r"]
check("one: the selected line runs whatever its 状況 (◯ here)",
      len(out["done"]) == 1 and rec.get("vid") == "r", out["done"])
check("one: two runs — first from the START toward the Ao, then the END",
      len(calls) == 2
      and np.allclose(calls[0]["base"][-1], [0, 100, 0])
      and calls[0]["prm"].ao_root == AO
      and calls[1]["prm"].ao_root is None, [c["base"][-1] for c in calls])
check("one: trunk only, 50 points a direction",
      all(c["prm"].trunk_only and c["prm"].max_pts == 50 for c in calls))
C_r = np.asarray(v_r.ctrl, float)
check("one: 4 points added before the start, 6 after the end",
      len(C_r) == 3 + 4 + 6 and C_r[0][0] < -3.5 and C_r[-1][0] > 25.5,
      (len(C_r), C_r[0], C_r[-1]))
check("one: the result has both stops",
      rec.get("prox_stop") == "aorta" and rec.get("stop") == "thin"
      and rec.get("prox_mm", 0) > 0, rec)
check("one: 状況 △ (user 2026-12-03: 自動延長 too), ◯ no longer",
      v_r.auto_ext and not v_r.fin_traced)
txt = ctw.CoronaryTreeWindow.batch_extend_text(out)
check("one: the text says where each end stopped + the distal message",
      "RCA" in txt and "8 mm" in txt and "12 mm" in txt
      and "Auto-Track" in txt and txt.count("\n") >= 1, txt)

# no Ao 基部点: the proximal pass is skipped
calls.clear()
script[:] = [(3, "thin")]
out = w.batch_extend(VOL, DIMS, only=["a"], mode="one", ao_root=None)
rec = out["done"][0]
check("one: without the Ao 基部点 only the distal run",
      len(calls) == 1 and rec.get("prox_stop") == "no_ao", rec)

# the point limit in the dock: a run of 120 points keeps 50
calls.clear()
script[:] = [(120, "length"), (120, "length")]
n0 = len(tree.vessels["a"].ctrl)
out = w.batch_extend(VOL, DIMS, only=["a"], mode="one", ao_root=AO)
check("one: at most 50 points each direction",
      len(tree.vessels["a"].ctrl) == n0 + 100, len(tree.vessels["a"].ctrl))
script[:] = [(120, "points")]
calls.clear()
out = w.batch_extend(VOL, DIMS, only=["a"], mode="one", ao_root=None)
txt = ctw.CoronaryTreeWindow.batch_extend_text(out)
check("one: the point limit is warned", "⚠" in txt, txt)

# a branch on its parent: no proximal run
tree.set_parent("c", "a", None)
calls.clear()
script[:] = [(2, "thin")]
out = w.batch_extend(VOL, DIMS, only=["c"], mode="one", ao_root=AO)
check("one: a branch (start on its parent) — no proximal run",
      len(calls) == 1 and out["done"][0].get("prox_stop") == "start_on_line",
      out["done"][0])

# mode "all": the × lines only, each △
for vid in ("a", "c"):
    tree.vessels[vid].fin_traced = False
    tree.vessels[vid].auto_ext = False
targets = w.batch_targets_to_tree()
check("all: targets = the × lines (not ◯ r, not △ t)",
      sorted(targets) == ["a", "c"], targets)
calls.clear()
script[:] = []
seen_rows = []
_pop0 = w._populate


def _pop_spy():
    _pop0()
    seen_rows.append({x: (w._item_for_vid(x).text(ctw._C_FIN)
                          if w._item_for_vid(x) is not None else "")
                      for x in ("a", "c")})


w._populate = _pop_spy
out = w.batch_extend(VOL, DIMS, only=targets, mode="all", ao_root=AO)
w._populate = _pop0
check("all: both lines ran", len(out["done"]) == 2, out["done"])
check("all: the list shows △ line by line (1st △ while the 2nd is ×)",
      any(r[targets[0]] == "△" and r[targets[1]] == "×"
          for r in seen_rows), seen_rows)
check("all: each 状況 △",
      tree.vessels["a"].auto_ext and tree.vessels["c"].auto_ext
      and not tree.vessels["a"].fin_traced)
fa = json.load(open(b["paths"]["a"], encoding="utf-8"))
check("all: △ in the .cpr.json", fa.get("auto_ext") is True, fa.keys())
check("all: nothing left for 一括自動延長", w.batch_targets_to_tree() == [])
check("all: △ left out of 中心点補正", w.recentre_targets() == [],
      w.recentre_targets())
txt = ctw.CoronaryTreeWindow.batch_extend_text(out)
check("all: the summary marks the lines △, no distal warning",
      txt.count("△") >= 3 and "⚠" not in txt, txt)
check("list: △ shown", w._fin_text(tree.vessels["a"]) == "△")
w._populate()
it = w._item_for_vid("a")
check("list: the 状況 cell reads △", it is not None and it.text(
    ctw._C_FIN) == "△")

# ◯ / × by hand clears △; a double-click on △ → ◯
w._set_fin_traced(["a"], True)
fa = json.load(open(b["paths"]["a"], encoding="utf-8"))
check("hand ◯ clears △ (memory + file)",
      tree.vessels["a"].fin_traced and not tree.vessels["a"].auto_ext
      and "auto_ext" not in fa and fa.get("fin_traced"))
w._set_fin_traced(["c"], False)
check("hand × clears △", not tree.vessels["c"].auto_ext
      and not tree.vessels["c"].fin_traced)
tree.vessels["c"].auto_ext = True
w.mark_fin_saved("c")
check("SaveNext (◯) clears △", tree.vessels["c"].fin_traced
      and not tree.vessels["c"].auto_ext)

# the .corotree round trip keeps △
tree.vessels["t"].auto_ext = True
d2 = CoronaryTree.from_json(json.loads(json.dumps(tree.to_json())))
check("corotree: △ survives", d2.vessels["t"].auto_ext
      and not d2.vessels["a"].auto_ext)
v_t = tree.vessels["t"]
v_t.auto_ext = False
w._apply_cpr_meta(v_t, {"auto_ext": True})
check("cpr.json: △ read back", v_t.auto_ext)

# ---- 3. the CoronaryTree tab -------------------------------------------
from PyQt6.QtWidgets import QPushButton  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
lay_btns = [bb.text() for bb in w.findChildren(QPushButton)]
# (全表示 / 全非表示 between 保存 and 全消去 since 2026-12-19)
want = [t("フォルダ更新"), t("一括自動延長"), t("接続"), t("保存"),
        t("全表示"), t("全非表示"), t("全消去")]
i0 = lay_btns.index(want[0]) if want[0] in lay_btns else -1
check("tab: フォルダ更新 / 一括自動延長 / 接続 / 保存 / 全表示 / 全非表示 / 全消去",
      i0 >= 0 and lay_btns[i0:i0 + len(want)] == want, lay_btns)
check("tab: 保存 has the purple outline (#7b3fa0)",
      "#7b3fa0" in w._corotree_save_btn.styleSheet())
saved = []
w._save_as_orig = w._save_as
check("tab: 一括自動延長 outlined like 接続",
      w._batch_all_btn.styleSheet() == w._connect_btn.styleSheet()
      and "border:2px" in w._batch_all_btn.styleSheet())
got = []


class _Sh:
    def coronary_batch_extend(self, v, mode="one"):
        got.append((v, mode))


w._shell = _Sh()
w._source_viewer = lambda: "VIEWER"
w._batch_all_btn.click()
check("tab: the button runs mode 'all' on the tree's CT viewer",
      got == [("VIEWER", "all")], got)

# ---- 4. the vessel list: a right-click does not select ------------------
w.resize(400, 600)
w.show()
app.processEvents()
w._tree_w.expandAll()
w.select_row("a")
app.processEvents()
it_r = w._item_for_vid("r")
rect = w._tree_w.visualItemRect(it_r)
QTest.mouseClick(w._tree_w.viewport(), Qt.MouseButton.RightButton,
                 Qt.KeyboardModifier.NoModifier, rect.center())
app.processEvents()
check("list: a right-click leaves the selection (a, not r)",
      w.selected_vid() == "a", w.selected_vid())
QTest.mouseClick(w._tree_w.viewport(), Qt.MouseButton.LeftButton,
                 Qt.KeyboardModifier.NoModifier, rect.center())
app.processEvents()
check("list: a left-click still selects", w.selected_vid() == "r",
      w.selected_vid())
w.hide()

# ---- 5. the shell: the Ao 基部点 first, then it goes on --------------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402


class _Win:
    _corotree_win = w

    def _pane_of_viewer(self, v):
        return None

    def statusBar(self):
        return None


class _V:
    _coro_ao_pick = False
    _coro_edit_vid = ""

    def _coro_ao_root(self):
        return None

    def _coro_ao_require(self, force=False):
        self._coro_ao_pick = True
        return False


ran = []
w_be = w.batch_extend
w.batch_extend = lambda *a, **k: ran.append(k) or {"done": []}
vv = _V()
w.select_row("a")
r0 = MainWindow.coronary_batch_extend(_Win(), vv, mode="one")
check("shell: no Ao 基部点 → asked for, nothing run yet, it waits",
      r0 is None and not ran and callable(getattr(vv, "_coro_ao_then", None)))
w.batch_extend = w_be

from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402


class _Host(CPRMixin):
    _coronary_mode = True

    def __init__(self):
        self._measures = {"A": [], "B": []}
        self._cpr = None

    def _ct_mode_shell(self):
        return None

    def _coro_ao_sync_btn(self):
        pass

    def _cpr_autotrack_hint(self, *_a):
        pass

    def _refresh(self):
        pass

    def window(self):
        return None


h = _Host()
hit = []
h._coro_ao_then = lambda: hit.append(1)
h._coro_ao_set([1.0, 2.0, 3.0])
for _ in range(5):
    app.processEvents()
check("viewer: the Ao 基部点 set → the waiting 自動延長 runs", hit == [1], hit)
h._coro_ao_then = lambda: hit.append(2)
h._coro_ao_require = lambda force=False: False
h._coro_ao_btn_clicked()
check("viewer: the Ao button pressed by hand → nothing waits",
      "_coro_ao_then" not in h.__dict__)

# ---- 6. SaveEdit after トレース再開 → the resumed section -----------------
h._cpr = {"idx": 99, "cl": None}
P3 = [[0, 0, 0], [5, 0, 0], [10, 0, 0], [15, 0, 0]]
h._cpr_ctrl_pts3d = lambda: P3
h._cpr_ctrl_indices = lambda: [0, 10, 20, 30]
h._cpr_sync_bar = lambda: None
h._cpr_resume_mark(np.asarray(P3[:3], float), 2)        # resumed at the end
moved = h._cpr_show_resume_point()
check("SaveEdit: the resumed point's section first",
      moved and h._cpr["idx"] == 20, h._cpr)
h._cpr["idx"] = 30
check("SaveEdit: only once", not h._cpr_show_resume_point()
      and h._cpr["idx"] == 30)
h._cpr_resume_mark(np.asarray(P3[1:], float), 0)        # resumed at the start
h._cpr_show_resume_point()
check("SaveEdit: a start-resume shows its start point", h._cpr["idx"] == 10,
      h._cpr)

# ---- 7. the line operated on = orange ------------------------------------
m = {"type": "polyline", "_cpr_src": True}
m2 = {"type": "polyline", "_cpr_src": True}
h._cpr = None
h._measures = {"A": [m, m2], "B": []}
h._cpr_parked = {"m": m}
check("orange: the line just confirmed (parked)",
      h._cpr_line_is_target(m) and not h._cpr_line_is_target(m2))
h._cpr_parked = None
h._cpr = {"src": "A", "src_mi": 1}
check("orange: the line open in the short-axis",
      h._cpr_line_is_target(m2) and not h._cpr_line_is_target(m))
h._coronary_mode = False
check("orange: not outside CoronaryTreeモード",
      not h._cpr_line_is_target(m2))

# ---- 8. sources: the VR confirm saves; SaveNext / SaveEdit selection -----
mx = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text(
    encoding="utf-8")
check("VR confirm: saved + selected at the right-click",
      "QTimer.singleShot(0, lambda: self._cpr_vr_confirm_save(m))" in mx
      and "def _cpr_vr_confirm_save" in mx)
check("SaveNext: no line selected (kept)",
      "self._coro_deselect_all()        # SaveNext: no line selected" in mx)
check("SaveEdit: the same line reopened (selected) + the resumed section",
      "shell.coronary_resume_edit(vid, state=st)\n"
      "        self._cpr_show_resume_point()" in mx.replace("\r\n", "\n"))
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer/viewers" / f).read_text(encoding="utf-8")
    check(f"{f}: orange rule + resume mark",
          "_cpr_line_is_target(m)" in src
          and "self._cpr_resume_mark(pts3d, endpoint_vi)" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
