# -*- coding: utf-8 -*-
"""(user 2026-12-01)
1. 中心点補正 works on the line open in the short-axis (a Draw confirmed
   with a right-click / a line opened with 編集) — not on the list's
   状況 × lines; the button is usable whenever a short-axis is open.
2. Each hand-placed point in turn: Auto-Track's search circle (5 mm), the
   lumen candidates in it and the one taken (the lumen the point is in) —
   the point goes to its centre; no points added; one Ctrl+Z.
3. 側枝候補: Ctrl+Z / Ctrl+Y take back its own points and its confirm
   (off the list, file to _deleted) — the main line's edits are left.
4. 自動延長 one line at a time from the top of the list; the next press
   the next line; the line opened at its end afterwards.
Real VTK CTViewer on synthetic vessels; fake HOME; no dialogs.

    python tools/test_recentre_open_line.py
"""
import os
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lumen_centre import centre_in_search  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# a vessel along x (y 30, z 30, r 1.6 mm) and a second one 3.6 mm beside
sx, sy, sz = 0.4, 0.4, 0.5
nz, ny, nx = 120, 150, 150
z, y, x = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
X, Y, Z = x * sx, y * sy, z * sz
vol = np.full((nz, ny, nx), -80.0, np.float32)
vol[(Y - 30) ** 2 + (Z - 30) ** 2 <= 1.6 ** 2] = 380
vol[(Y - 33.6) ** 2 + (Z - 30) ** 2 <= 1.2 ** 2] = 380
vol += np.random.default_rng(0).normal(0, 15, vol.shape).astype(np.float32)
DIMS = (sx, sy, sz)

# ---- core ---------------------------------------------------------------
P = np.array([[15.0, 31.0, 30.6], [25.0, 29.2, 29.5], [35.0, 30.9, 30.4]])
T = np.tile([1.0, 0.0, 0.0], (3, 1))
recs = []
out = centre_in_search(vol, DIMS, P, T, on_point=lambda i, r: recs.append(r))
check("core: every hand point reported once, none added",
      len(recs) == 3 and out.shape == (3, 3))
check("… Auto-Track's search circle (5 mm)",
      all(abs(r["R"] - 5.0) < 1e-9 for r in recs))
check("… both lumens in the circle are candidates",
      all(len(r["cands"]) >= 2 for r in recs),
      [len(r["cands"]) for r in recs])
check("… the one taken is the lumen the point is in (y 30, not 33.6)",
      all(r["lumen"] is not None and abs(r["lumen"][0][1] - 30.0) < 0.5
          for r in recs), [r["lumen"] for r in recs])
check("… each point to its centre",
      np.all(np.abs(out[:, 1] - 30.0) < 0.5)
      and np.all(np.abs(out[:, 2] - 30.0) < 0.5), out)
far = centre_in_search(vol, DIMS, np.array([[20.0, 30.0, 40.0]]),
                       np.array([[1.0, 0.0, 0.0]]))
check("… a point with no lumen near it stays",
      np.allclose(far, [[20.0, 30.0, 40.0]]))

# ---- viewer: the open line ------------------------------------------------
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(0.4, 0.4), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=0.5, patient_basis=None,
                   series_uid="rc-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "rc")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True
v.RECENTRE_STEP_S = 0.01
v.RECENTRE_HOLD_S = 0.01
v._cpr_recentre_open.__func__  # noqa: B018 (exists)
v._coronary_sync_ui()
# (12-15: 中心点補正 = the Center Correction switch, always usable; the
# open line is corrected now from its right-click → _coro_recentre)
check("no short-axis open: 中心点補正 (a switch) still usable",
      v._cpr_recentre_btn.isEnabled() and v._cpr_recentre_btn.isCheckable())
check("… and a click only tells how", v._coro_recentre() is None)
line = [[10.0, 31.0, 30.6], [20.0, 29.2, 29.5], [30.0, 30.9, 30.4],
        [40.0, 30.6, 29.4]]
v._cpr_apply_saved([list(q) for q in line], None, {}, keep_view=True)
app.processEvents()
v._coronary_sync_ui()
check("a line open in the short-axis (Draw confirmed): usable",
      v._cpr is not None and v._cpr_recentre_btn.isEnabled())
looks = []
glides = []          # (ci, drawn yellow point (du, dv), the cyan + (du, dv))
_hint = v._cpr_autotrack_hint


def spy(text):
    lk = v._cpr_at_look
    if lk is not None:
        a2 = v._cpr_at_look_2d()
        if lk.get("moved_to") is None:
            looks.append((v._cpr["idx"], a2))
        else:                       # 「中心へ移動しました」: the point moved
            # the yellow point drawn on this section (keyed by the edit
            # point _cpr_at_ctrl names — the first of two on one section)
            drawn = [p_ for _k, p_ in (getattr(v, "_cpr_marker_pts", [])
                                        or [])]
            glides.append((lk["ci"], drawn[0] if len(drawn) == 1 else None,
                           a2["pick"][0] if a2 and a2["pick"] else None,
                           a2.get("cross") if a2 else None))
    _hint(text)


v._cpr_autotrack_hint = spy
m = v._cpr_src_measure()
before = [list(q) for q in m["pts3d"]]
undo0 = v._undo_idx
res = v._coro_recentre()
v._cpr_autotrack_hint = _hint
check("each hand point shown in turn (4)", len(looks) == 4, len(looks))
# (user 2026-12-03/04) the depth line searched — across the right pane's
# line, as wide as its slab (between the dotted lines; no slab: 2 mm) —
# is shown instead of the search circle
_th = float((getattr(v, "_thick", None) or {}).get("B", 0.0) or 0.0)
_wd = _th if _th > 0.05 else 2.0
check("… paged to it, with the slab-wide depth line and the point taken",
      all(a is not None and a["search"] is None and a["line"] is not None
          and float(np.hypot(a["line"][1][0] - a["line"][0][0],
                             a["line"][1][1] - a["line"][0][1]))
          <= _wd + 0.2
          and a["pick"] is not None for _i, a in looks),
      [a and (a["line"], a["pick"]) for _i, a in looks])
# (user 2026-12-03) with the right pane an MPR each point moves along its
# viewing depth (the line across the short axis perpendicular to that
# pane's line / dotted lines) to the highest HU — no circle candidates
check("… the highest-HU point shown (white), its lumen circle taken",
      all(len(a["cands"]) <= 1 and a["pick"] is not None
          and a["pick"][1] > 0.5 for _i, a in looks))
check("first the yellow point and the cyan + apart (the + shown)",
      all(a is not None and a.get("cross") for _i, a in looks))
check("then the yellow point put on the cyan + (the lumen centre) of each "
      "moved point, the + hidden under it (user 2026-12-02)",
      len(glides) >= 3 and all(
          d is not None and pk is not None and cr is False
          and abs(d[0] - pk[0]) < 0.05 and abs(d[1] - pk[1]) < 0.05
          for _ci, d, pk, cr in glides), glides)
after = v._cpr_src_measure()["pts3d"]
check("the points moved along the depth (y) into the lumen, none added",
      res is not None and len(after) == 4
      and all(abs(q[1] - 30.0) < 0.5 and abs(q[2] - 30.0) < 0.9
              for q in after)
      and all(abs(a[2] - b_[2]) < 0.9 for a, b_ in zip(after, before)),
      after)
check("… the look gone afterwards", v._cpr_at_look is None)
_cl = np.asarray(v._cpr["cl"].points, float)
_last = int(np.argmin(np.linalg.norm(_cl - np.asarray(after[-1]), axis=1)))
check("… it stays at the most distal point's section (no jump back)",
      v._cpr["idx"] == _last and _last > 0.8 * (len(_cl) - 1),
      (v._cpr["idx"], _last, len(_cl)))
check("… one Ctrl+Z step", v._undo_idx == undo0 + 1, (undo0, v._undo_idx))
v._undo_last()
check("Ctrl+Z: the points as before",
      np.allclose(v._cpr_src_measure()["pts3d"], before))

# ---- 側枝候補: its own Ctrl+Z / Ctrl+Y --------------------------------------
removed = []


class TW:
    def remove_saved_path(self, p):
        removed.append(p)
        return True


v._coro_tree_win = lambda: TW()
saved = []
v._cpr_branch_save = lambda p3: (saved.append(len(p3))
                                 or os.path.join(HOME, f"b{len(saved)}.cpr.json"))
v._cpr_branch_start()
idx_main = v._undo_idx
v._cpr_branch_press(True, False, 1.0, 1.0)
v._cpr_branch_press(True, False, 2.0, 2.5)
v._undo_last()
check("側枝候補: Ctrl+Z takes back its last point",
      len(v._cpr_branch["pts3d"]) == 1)
check("… not the main line's edits", v._undo_idx == idx_main)
v._redo_last()
check("… Ctrl+Y puts it back", len(v._cpr_branch["pts3d"]) == 2)
v._cpr_branch_press(False, True, 0.0, 0.0)            # confirm
check("confirmed (saved)", saved == [2] and v._cpr_branch["pts3d"] == [])
v._undo_last()
check("Ctrl+Z on a confirm: off the list (file to _deleted), points back",
      removed and len(v._cpr_branch["pts3d"]) == 2, (removed,))
v._redo_last()
check("… Ctrl+Y confirms it again", saved == [2, 2]
      and v._cpr_branch["pts3d"] == [])
v._undo_last()
v._undo_last()
v._undo_last()
v._undo_last()
check("… nothing left: the main line still untouched",
      v._undo_idx == idx_main)
v._cpr_branch_cancel()

# ---- 自動延長: one line at a time, from the top of the list ----------------
w = ctw.CoronaryTreeWindow(None)
w._use_uid("ext-ct")
tree = w._bundle()["tree"]
for vid, nm, yy in (("rca", "RCA", 0), ("lad", "LAD", 10), ("lcx", "LCX", 20)):
    tree.add_root(vid, nm, nm, CenterLine.from_points(
        np.array([[0, yy, 0], [10, yy, 0]], float), step_mm=0.5).points)
w._populate()
app.processEvents()
order = w.list_order_vids()
check("the list order known", sorted(order) == ["lad", "lcx", "rca"], order)
first = w.batch_next_vid()
check("the first press: the top line", first == order[0], (first, order))
left = w.batch_mark_run(first)
check("… 2 left", left == 2, left)
nxt = w.batch_next_vid()
check("the next press: the next line (also if the first stayed ×)",
      nxt == order[1], (nxt, order))
w.batch_mark_run(nxt)
w.batch_mark_run(w.batch_next_vid())
check("all run: the round starts again from the top",
      w.batch_next_vid() == order[0])
ran = []
w._batch_plan_line = lambda vol_, dims_, kind, vid, *a: ran.append(vid)
w.batch_extend(vol, DIMS, only=[order[1]])
check("batch_extend(only=): that one line only", ran == [order[1]], ran)
mw = (ROOT / "multi_dicomviewer" / "ui" / "main_window.py").read_text(
    encoding="utf-8")
i = mw.index("    def coronary_batch_extend(")
j = mw.index("    def _cpr_open_file(")
# (user 2026-12-03: 自動延長 = the line selected / being edited, not the
# top × line any more; 一括自動延長 runs every × line)
check("shell: 自動延長 runs one line and opens it at its end",
      "w.selected_vid()" in mw[i:j] and "only=only" in mw[i:j]
      and "mode=mode" in mw[i:j]
      and "self._batch_open_at_end(viewer, w, vid1)" in mw[i:j]
      and 'c["idx"] = int(c["cl"].n) - 1' in mw[i:j])


# the last two points on one section (close together): the last point's
# yellow point still put on its + (user 2026-12-02: the last section did
# not show it)
v._exit_cpr(keep_view=True)
dup = [[10.0, 31.0, 30.6], [25.0, 29.2, 29.5], [40.0, 30.9, 30.4],
       [40.05, 30.9, 30.4]]
v._cpr_apply_saved([list(q) for q in dup], None, {}, keep_view=True)
app.processEvents()
glides.clear()
v._cpr_autotrack_hint = spy
v._coro_recentre()
v._cpr_autotrack_hint = _hint
last = [g for g in glides if g[0] == 3]
check("last two points on one section: the last one's yellow point on its +",
      len(last) == 1 and last[0][1] is not None and last[0][2] is not None
      and abs(last[0][1][0] - last[0][2][0]) < 0.05
      and abs(last[0][1][1] - last[0][2][1]) < 0.05, glides)
print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
