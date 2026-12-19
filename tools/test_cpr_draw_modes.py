# -*- coding: utf-8 -*-
"""Draw(範囲内) / Draw(延長) (user 2026-11-29):
- ONE Draw button on the Coronary row (both viewers; user 2026-11-30:
  種類 removed, the two buttons made one) — red while armed; every new
  line is 延長;
- each NEW line keeps the mode it was drawn in and waits for 側枝抽出
  (pending) — saved in its .cpr.json, back on load, and in the Coronary
  Tree (Vessel + .corotree.json, 種類 「範囲 / 延長」);
- the end points' right-click 「始点にする」/「終点にする」 swap start / end
  (the point order is reversed).
No image / patient data needed.

    python tools/test_cpr_draw_modes.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM", "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.coronary_territory import (CoronaryTree,  # noqa: E402
                                                       Vessel)
from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


v = CTViewer()
# (user 2026-12-19: Draw Line/Point → AutoTrack; the old Draw Line /
# 側枝候補 button → ManualTrack)
check("ManualTrack + AutoTrack, checkable; no Draw(延長)",
      v._cpr_draw_btn is not None and v._cpr_draw_btn.isCheckable()
      and getattr(v._cpr_draw_btn, "_full_text", "") == t("ManualTrack")
      and getattr(v._cpr_pt_btn, "_full_text", "") == t("AutoTrack")
      and getattr(v, "_cpr_draw_ext_btn", None) is None)

# user 2026-11-30: 全自動抽出 / RCA想定空間 / LCA想定空間 hidden (the
# buttons, their handlers and the algorithm kept)
v._cpr_wrap.show()
v._coronary_sync_ui()
check("全自動抽出 / RCA想定空間 / LCA想定空間 hidden on the CPR row",
      all(b is not None and b.isHidden() for b in (
          v._cpr_autotree_btn, v._rca_space_btn, v._lca_space_btn)))
check("… still built and wired (to show again later)",
      v._cpr_autotree_btn.receivers(v._cpr_autotree_btn.clicked) > 0
      and v._rca_space_btn.receivers(v._rca_space_btn.toggled) > 0
      and hasattr(v, "_coro_auto_tree"))
# user 2026-12-13: 自動延長 hidden too (Draw Line / Draw Point / editing
# only); 中心点補正 still shown
check("… 自動延長 hidden (still wired), 中心点補正 still shown",
      v._cpr_batch_btn.isHidden()
      and v._cpr_batch_btn.receivers(v._cpr_batch_btn.clicked) > 0
      and not v._cpr_recentre_btn.isHidden())
check("pygfx viewer: 自動延長 hidden too",
      "self._cpr_batch_btn.setVisible(False)" in (
          Path(__file__).resolve().parents[1] / "multi_dicomviewer/viewers"
          / "ct_viewer_pygfx.py").read_text(encoding="utf-8"))
check("CoronaryTree tab: 一括自動延長 hidden (still wired)",
      "self._batch_all_btn.setVisible(False)" in (
          Path(__file__).resolve().parents[1] / "multi_dicomviewer/ui"
          / "coronary_tree_window.py").read_text(encoding="utf-8"))
_ps = (Path(__file__).resolve().parents[1] / "multi_dicomviewer/viewers"
       / "ct_viewer_pygfx.py").read_text(encoding="utf-8")
check("pygfx viewer: the same three hidden",
      all(f"self.{b}.setVisible(False)" in _ps for b in (
          "_cpr_autotree_btn", "_rca_space_btn", "_lca_space_btn")))
v._cpr_wrap.hide()

# arm / disarm without an image: stand-in for _coronary_draw's toggle
calls = []


def fake_draw():
    calls.append(1)
    v._coronary_mpr_pending = not v._coronary_mpr_pending
    v._coronary_sync_ui()


v._coronary_draw = fake_draw
v._coronary_mode = True
v._coronary_mpr_pending = False
v._coronary_sync_ui()
check("no AoRoute点 yet: Draw Line / Draw Point greyed (not red)",
      not v._cpr_draw_btn.isEnabled() and not v._cpr_pt_btn.isEnabled()
      and not v._cpr_draw_btn.isChecked())
v._coro_ao_local = [1.0, 2.0, 3.0]              # the AoRoute点 set
v._coronary_sync_ui()
check("AoRoute点 set: both usable, neither red",
      v._cpr_draw_btn.isEnabled() and v._cpr_pt_btn.isEnabled()
      and not v._cpr_draw_btn.isChecked() and not v._cpr_pt_btn.isChecked())
v._cpr_draw_btn.click()
check("Draw click: armed (延長), checked + red",
      v._coronary_mpr_pending and v._cpr_draw_mode_get() == "extend"
      and v._cpr_draw_btn.isChecked()
      and v._cpr_draw_btn.styleSheet() == v._LV_STY["trace"])
v._cpr_draw_btn.click()
check("Draw again: disarms, not checked",
      not v._coronary_mpr_pending and not v._cpr_draw_btn.isChecked()
      and len(calls) == 2 and v._cpr_draw_mode_get() == "extend")

# a new line keeps its mode; a resumed / saved one is left alone
m = {"type": "polyline", "pts": [(0, 0), (1, 1), (2, 2)],
     "pts3d": [[0, 0, 0], [1, 1, 1], [2, 2, 2]]}
v._cpr_mark_mode(m)
check("a new line: draw_mode extend, pending",
      m.get("_cpr_mode") == "extend" and m.get("_cpr_pending"))
v._cpr_draw_mode = "range"
v._cpr_mark_mode(m)
check("… not changed when the mode is switched later",
      m["_cpr_mode"] == "extend")
old = {"type": "polyline", "pts": [(0, 0), (1, 1)], "_cpr_src": True,
       "pts3d": [[0, 0, 0], [1, 1, 1]]}
v._cpr_mark_mode(old)
check("an existing CPR line (resume): no mode, not pending",
      "_cpr_mode" not in old and "_cpr_pending" not in old)

# saved / loaded with the line
v._measures["A"] = [m]
v._cpr_parked = {"m": m, "data": {}, "vid": "", "sug": ""}
meta = v._cpr_save_meta(m["pts3d"])
check(".cpr.json: draw_mode + batch_pending",
      meta.get("draw_mode") == "extend" and meta.get("batch_pending") is True,
      meta)
m2 = {"type": "polyline", "pts": [(0, 0), (1, 1)],
      "pts3d": [[0, 0, 0], [1, 1, 1]]}
v._measures["A"] = [m2]
v._cpr_parked = {"m": m2, "data": {}, "vid": "", "sug": ""}
v._cpr_adopt_file_meta({"draw_mode": "range", "batch_pending": True})
check("load: draw_mode / batch_pending back on the line",
      m2.get("_cpr_mode") == "range" and m2.get("_cpr_pending") is True, m2)

# 始点にする / 終点にする
m3 = {"type": "polyline", "pts": [(0, 0), (5, 5), (9, 9)],
      "pts3d": [[0, 0, 0], [5, 5, 5], [9, 9, 9]], "_cpr_src": True}
v._measures["A"] = [m3]
v._mode = "3D"
menu = QMenu()
acts = v._cpr_se_menu_add(menu, "A", 0, 2)
check("the END point's menu: 始点にする (on) / 終点（現在） (off)",
      acts and acts["start"].isEnabled() and not acts["end"].isEnabled())
menu0 = QMenu()
acts0 = v._cpr_se_menu_add(menu0, "A", 0, 0)
check("the START point's menu: 始点（現在） (off) / 終点にする (on)",
      acts0 and not acts0["start"].isEnabled() and acts0["end"].isEnabled())
_mid = v._cpr_se_menu_add(QMenu(), "A", 0, 1)
check("a middle point: no start / end items (only 手動補正, 12-15)",
      "start" not in _mid and "end" not in _mid and "manual" in _mid, _mid)
v._redraw_meas = lambda *a: None
v._cpr_se_menu_run(acts["start"], acts, "A", 0)
check("始点にする: the line is reversed (the old end is the start)",
      m3["pts3d"][0] == [9, 9, 9] and m3["pts3d"][-1] == [0, 0, 0]
      and tuple(m3["pts"][0]) == (9, 9))
plain = {"type": "polyline", "pts": [(0, 0), (1, 1)], "pts3d": None}
v._measures["B"] = [plain]
v._coronary_mode = False
check("a plain measurement polyline: no start / end items",
      v._cpr_se_menu_add(QMenu(), "B", 0, 1) == {})

# no waiting between lines (user 2026-11-29): a Draw(範囲内) / (延長) line
# is confirmed as placed — no auto trace, no short-axis — Draw re-armed,
# and SaveNext saves it without building a short-axis
built, traced = [], []
v._enter_cpr = lambda *a, **k: built.append(a)
v._cpr_auto_run = lambda *a, **k: traced.append(a)
v._coronary_draw = fake_draw
v._coronary_mode = True
v._coronary_mpr_pending = False              # _commit_draft clears it
v._cpr_draw_mode = "range"
mp = {"type": "polyline", "pts": [(0, 0), (3, 3), (6, 6)],
      "pts3d": [[10.0, 10.0, 10.0], [13.0, 13.0, 10.0], [16.0, 16.0, 10.0]]}
v._measures["A"] = [mp]
v._cpr = None
v._cpr_auto = True
import multi_dicomviewer.core.bg_precompute as BG  # noqa: E402


class FakePC:
    jobs = []

    def submit(self, vol, dims, pts):
        self.jobs.append((vol, dims, pts))
        return True


BG._PC = FakePC()
v._vol = np.zeros((4, 4, 4), np.float32)
v._cpr_confirm_save_edit = lambda m: None   # (its SaveEdit: test_draw_confirm_save_edit)
v._cpr_finish_trace("A", mp)
check("… its line queued for the background worker (側枝抽出 takes it)",
      len(FakePC.jobs) == 1 and FakePC.jobs[0][2][0] == [10.0, 10.0, 10.0],
      FakePC.jobs)
check("finished Draw(範囲内) line: no auto trace, no short-axis built",
      not built and not traced, (built, traced))
check("… confirmed (a CPR line, parked; the right-click = SaveEdit next, "
      "user 2026-12-02)",
      mp.get("_cpr_src") and mp.get("_cpr_pending")
      and v._cpr_parked_target() == ("A", 0))
v._dims = (0.5, 0.5, 0.5)
ok = v._cpr_ensure_built(("A", 0))
check("SaveNext: saved WITHOUT building its short-axis (headless)",
      ok and not built and getattr(v, "_cpr_headless", None) is not None
      and v._cpr_headless["ctrl"][0] == [10.0, 10.0, 10.0],
      (ok, built, getattr(v, "_cpr_headless", None)))
v._cpr_headless = None
mo = {"type": "polyline", "pts": [(0, 0), (6, 6)], "_cpr_src": True,
      "pts3d": [[10.0, 10.0, 10.0], [16.0, 16.0, 10.0]]}
v._measures["A"] = [mo]
v._cpr_finish_trace("A", mo)
check("an older line (no Draw mode): its trace / short-axis as before",
      traced and not mo.get("_cpr_pending"), traced)
src = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text(
    encoding="utf-8")
i = src.index("    def _cpr_plan_confirm")
body = src[i:src.index(chr(10) + "    def ", i + 10)]
check("the confirm does no lumen work (no trace / snap / short-axis)",
      "_cpr_snap_ctrl_to_lumen" not in body and "_enter_cpr" not in body
      and "_cpr_auto_run" not in body)

# both viewers: wired in the handle menu, the two buttons on the row
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(encoding="utf-8")
    check(f"{f}: one Draw on the row, menu wired",
          'FitButton(t("Draw"))' in s and "_cpr_draw_ext_btn" not in s
          and 'FitButton(t("Draw(' not in s
          and 0 < s.find("self._cpr_draw_btn = self._coro_manual_make_btn(row)")
          < s.find("row.addWidget(self._cpr_batch_btn)")
          and "self._cpr_se_menu_add(menu, which, mi, vi)" in s
          and "self._cpr_se_menu_run(chosen, se_acts, which, mi)" in s
          and "self._cpr_draw_btns_sync(pend," in s)

# Coronary Tree: Vessel / .corotree.json
tr = CoronaryTree()
tr.vessels["a"] = Vessel(vid="a", name="01", role="branch",
                         points=np.zeros((2, 3)), draw_mode="range",
                         batch_pending=True)
tr.vessels["b"] = Vessel(vid="b", name="02", role="branch",
                         points=np.zeros((2, 3)))
back = CoronaryTree.from_json(tr.to_json())
check(".corotree.json: draw_mode / batch_pending round trip; older lines none",
      back.vessels["a"].draw_mode == "range" and back.vessels["a"].batch_pending
      and back.vessels["b"].draw_mode == "" and not back.vessels["b"].batch_pending)
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    CoronaryTreeWindow)
vv = Vessel(vid="c", name="03", role="branch", points=np.zeros((2, 3)))
CoronaryTreeWindow._apply_cpr_meta(vv, {"draw_mode": "extend",
                                        "batch_pending": True})
meta2 = CoronaryTreeWindow._vessel_file_meta(vv)
check(".cpr.json → vessel → .cpr.json keeps the mode / pending",
      vv.draw_mode == "extend" and vv.batch_pending
      and meta2.get("draw_mode") == "extend" and meta2.get("batch_pending"))
CoronaryTreeWindow._apply_cpr_meta(vv, {"draw_mode": "extend"})
check("… a file without batch_pending: drawn (not pending)",
      not vv.batch_pending)
w = CoronaryTreeWindow(None)
w._tree = back
# user 2026-11-30: the 種類 column shows 範囲 / 延長 only (drawn yet or
# not is not shown); where it hangs is its tooltip
check("tree list 種類: 範囲 for a range line (pending or not)",
      w._kind_text("a") == t("範囲"), w._kind_text("a"))
back.vessels["a"].batch_pending = False
check("… still 範囲 once drawn", w._kind_text("a") == t("範囲"))
back.vessels["a"].draw_mode = "extend"
check("… 延長 for an extend line", w._kind_text("a") == t("延長"))
back.vessels["a"].draw_mode = ""
check("… empty for any other line", w._kind_text("a") == "")
check("… the junction kept for the tooltip",
      w._junction_text("a") in (t("未接続"), t("root"))
      or w._junction_text("a").startswith("@"))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
