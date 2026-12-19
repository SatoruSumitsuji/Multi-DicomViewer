# -*- coding: utf-8 -*-
"""(user 2026-12-05)
1. 中心点補正 remembers which edit points were corrected: a click corrects
   only the points not corrected yet; a point moved by hand afterwards stays
   corrected; an added point is not; Shift+click (all_pts) corrects every
   point. Ctrl+Z restores the record with the points. The record is saved
   with the line (.cpr.json "recentred", the tree vessel, .corotree.json).
   The button's tooltip says so.
2. Right-click ▸ 「この点含め以降の遠位点全削除」 (12-19: this point too) right below 「点の削除」:
   every edit point after that one goes (it stays); one Ctrl+Z.
3. トレース再開 of a tree vessel: its saved line (with the points deleted
   since) is left out of the tree overlay while the resumed line is shown.
Real VTK CTViewer on a synthetic vessel; fake HOME; no dialogs.

    python tools/test_recentre_once_cut_distal.py
"""
import os
import re
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
from multi_dicomviewer.core.coronary_territory import (  # noqa: E402
    CoronaryTree, Vessel)
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


sx, sy, sz = 0.4, 0.4, 0.5
nz, ny, nx = 120, 150, 150
z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
X, Y, Z = x * sx, y * sy, z * sz
vol = np.full((nz, ny, nx), -80.0, np.float32)
vol[(Y - 30) ** 2 + (Z - 30) ** 2 <= 1.6 ** 2] = 380
vol += np.random.default_rng(0).normal(0, 15, vol.shape).astype(np.float32)
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(0.4, 0.4), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="rc1-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "rc1")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v.RECENTRE_STEP_S = 0.01
v.RECENTRE_HOLD_S = 0.01
line = [[10.0, 31.0, 30.6], [20.0, 29.2, 29.5], [30.0, 30.9, 30.4],
        [40.0, 30.6, 29.4]]
v._cpr_apply_saved([list(q) for q in line], None, {}, keep_view=True)
app.processEvents()
v._coronary_sync_ui()

tip = v._cpr_recentre_btn.toolTip() + (
    getattr(v._cpr_recentre_btn, "_help_tip", "") or "")
src_txt = (ROOT / "multi_dicomviewer/viewers/ct_viewer.py").read_text("utf-8")
mix_txt = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text("utf-8")
check("right-click menu (12-15): 未補正点 / 全点 を今すぐ補正",
      "開いている線の未補正点を今すぐ補正" in mix_txt
      and "開いている線の全点を今すぐ補正" in mix_txt
      and "self._coro_recentre(all_pts=True)" in mix_txt)

shown = []
_hint = v._cpr_autotrack_hint


def spy(text):
    lk = v._cpr_at_look
    if lk is not None and lk.get("moved_to") is None:
        shown.append(int(lk["ci"]))
    _hint(text)


v._cpr_autotrack_hint = spy
m = v._cpr_src_measure()
res = v._coro_recentre(all_pts=False)
check("1st click: every point corrected (none recorded yet)",
      res and res["n"] == 4 and sorted(set(shown)) == [0, 1, 2, 3], shown)
check("… all four recorded as corrected", v._cpr_rc_flags(m) == [True] * 4)
corrected = [list(q) for q in m["pts3d"]]

# a point moved by hand afterwards stays corrected
before = v._meas_pane_snap(v._cpr["src"])
p3 = [np.asarray(q, float) for q in m["pts3d"]]
p3[1] = p3[1] + np.array([0.0, 0.8, 0.0])          # hand correction
v._cpr_set_ctrl(m, v._cpr["src"], p3)
v._cpr_edit_rebuild()
v._meas_record(v._cpr["src"], before)
check("hand-moved after the correction: still corrected",
      v._cpr_rc_flags(m) == [True] * 4, v._cpr_rc_flags(m))
# an added point between 2 and 3 is not corrected
p3 = [np.asarray(q, float) for q in m["pts3d"]]
p3.insert(3, np.array([35.0, 31.2, 30.5]))
v._cpr_set_ctrl(m, v._cpr["src"], p3)
v._cpr_edit_rebuild()
check("an added point: not corrected, the others still are",
      v._cpr_rc_flags(m) == [True, True, True, False, True],
      v._cpr_rc_flags(m))
shown.clear()
hand = list(m["pts3d"][1])
res = v._coro_recentre(all_pts=False)
check("click again: only the new point is corrected",
      res["n"] == 1 and res["skipped"] == 4 and set(shown) == {3},
      (res, shown))
check("… the hand-moved point left as it is",
      np.allclose(m["pts3d"][1], hand))
check("… now all recorded", v._cpr_rc_flags(m) == [True] * 5)
shown.clear()
res = v._coro_recentre(all_pts=False)
check("click with all corrected: nothing done, told so",
      res["n"] == 0 and res["skipped"] == 5 and not shown)
shown.clear()
res = v._coro_recentre(all_pts=True)
check("Shift+click: every point corrected again",
      res["n"] == 5 and sorted(set(shown)) == [0, 1, 2, 3, 4], (res, shown))
v._cpr_autotrack_hint = _hint

# undo restores the record with the points
v._undo_last()                                     # the Shift run (moved 1)
v._undo_last()                                     # the 2nd click's move
m = v._cpr_src_measure()
check("Ctrl+Z: the record back with the points (new point uncorrected)",
      v._cpr_rc_flags(m) == [True, True, True, False, True],
      v._cpr_rc_flags(m))

# saved with the line
meta = v._cpr_save_meta(m["pts3d"])
check(".cpr.json: recentred saved (a flag per point)",
      meta.get("recentred") == [True, True, True, False, True], meta)
data = {"ctrl": [list(q) for q in m["pts3d"]], **meta}
vv = Vessel(vid="v1", name="LAD", role="LAD", points=np.array(data["ctrl"]),
            ctrl=np.array(data["ctrl"]))
ctw.CoronaryTreeWindow._apply_cpr_meta(vv, data)
check("tree vessel: the record taken from the file",
      vv.recentred == [True, True, True, False, True])
check("… written back for 編集", ctw.CoronaryTreeWindow._vessel_file_meta(vv)
      .get("recentred") == [True, True, True, False, True])
tr = CoronaryTree()
tr.vessels["v1"] = vv
back = CoronaryTree.from_json(tr.to_json())
check(".corotree.json: kept", back.vessels["v1"].recentred
      == [True, True, True, False, True])
m["_cpr_rc"] = None
v._cpr_adopt_file_meta(data)
check("reopened (編集 / load): the record on the line again",
      v._cpr_rc_flags(v._cpr_src_measure())
      == [True, True, True, False, True])

# ---- この点含め以降の遠位点全削除 (12-19: this point goes too) ---------------
src, mi = v._cpr["src"], v._cpr["src_mi"]
menu = QMenu()
dp = menu.addAction(t("Delete point"))
cut = v._cpr_cut_distal_add(menu, src, mi, 3, after=dp)
v._cpr_multi_del_add(menu, src, mi)
acts = menu.actions()
check("menu: 「この点含め以降の遠位点全削除」 right below 「点の削除」",
      cut is not None and acts.index(cut) == acts.index(dp) + 1
      and cut.text() == t("この点含め以降の遠位点全削除") and cut.isEnabled())
m4, m1, m0 = QMenu(), QMenu(), QMenu()
check("… usable on the last point (it goes), greyed on #2 / #1 (2 stay)",
      v._cpr_cut_distal_add(m4, src, mi, 4).isEnabled()
      and not v._cpr_cut_distal_add(m1, src, mi, 1).isEnabled()
      and not v._cpr_cut_distal_add(m0, src, mi, 0).isEnabled())
pts_before = [list(q) for q in v._cpr_src_measure()["pts3d"]]
u0 = v._undo_idx
ok = v._cpr_cut_distal(src, mi, int(cut.data()))
after = v._cpr_src_measure()["pts3d"]
check("#4 and the points after it deleted, #1-#3 kept",
      ok and len(after) == 3 and np.allclose(after, pts_before[:3]))
check("… the short-axis rebuilt on the shorter line",
      float(np.asarray(v._cpr["cl"].points)[-1][0]) < 31.0)
check("… one Ctrl+Z", v._undo_idx == u0 + 1)
v._undo_last()
check("Ctrl+Z: all points back",
      np.allclose(v._cpr_src_measure()["pts3d"], pts_before))
for name in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / name).read_text("utf-8")
    check(f"{name}: offered on the point / line / short-axis menus",
          s.count("self._cpr_cut_distal_add(") == 2
          and s.count("self._cpr_cut_distal(which, mi, int(cut_act.data()))")
          == 2 and "self._cpr_cut_distal_here()" in s)

# ---- トレース再開: the saved line of the vessel stays hidden ---------------
mm = v._cpr_src_measure()
mm["id"] = mm.get("id") or 77
v._cpr_resume_origin = {"path": "x", "vid": "v1", "id": int(mm["id"])}
check("resumed vessel hidden while its line is on screen",
      v._coro_resume_hidden_vid() == "v1")
v._draft = {"type": "polyline", "pts": [], "resume_id": int(mm["id"])}
v._cpr_resume_origin["id"] = int(mm["id"])
saved_id = mm["id"]
mm["id"] = -1
check("… also while it is the draft being extended",
      v._coro_resume_hidden_vid() == "v1")
v._draft = None
check("… shown again once neither is there (resume dropped)",
      v._coro_resume_hidden_vid() == "")
mm["id"] = saved_id
mw = (ROOT / "multi_dicomviewer/ui/main_window.py").read_text("utf-8")
check("shell: the overlay leaves that vessel out",
      "_coro_resume_hidden_vid()" in mw)
for name in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer/viewers" / name).read_text("utf-8")
    # (+ the band's gap points, Draw Line/Point stage 3)
    check(f"{name}: the record carried through トレース再開",
          len(re.findall(r'\("color", "smooth", "transp", "_cpr_rc", '
                         r'"_cpr_man_pts",\s*"_cpr_gap_pts"\)', s)) == 2)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
