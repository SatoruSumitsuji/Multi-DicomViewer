# -*- coding: utf-8 -*-
"""「ここでCPR線を分割する」 (user 2026-11-30): splitting a CPR line is an
EDIT function — on the line open for editing, right-click ▸ right below
「複数点の削除」 (the line's own edit-point menu and its outline menu).
The edits are saved first (as SaveNext), the line is cut at the clicked
point (the edit point right-clicked, or the nearest place on the line),
then the proximal part (= the line) is opened for editing again.
Real VTK CTViewer on a synthetic vessel, a real Coronary Tree window, a
stand-in shell; fake HOME; no dialogs.

    python tools/test_cpr_split_in_edit.py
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
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for nm in ("information", "warning", "critical"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
from multi_dicomviewer.core.centerline import CenterLine  # noqa: E402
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


# a straight vessel along x (380 HU, r 1.5 mm) in -80 HU
sx, sy, sz = 0.4, 0.4, 0.5
z, y, x = np.mgrid[0:100, 0:120, 0:150].astype(np.float32)
vol = np.full(z.shape, -80.0, np.float32)
vol[(y * sy - 24) ** 2 + (z * sz - 25) ** 2 <= 1.5 ** 2] = 380
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(sx, sy), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=sz, patient_basis=None,
                   series_uid="split-uid")
v = ctv.CTViewer()
v.resize(1200, 700)
v.load_series(ser, "split")
v._set_mode("3D")
app.processEvents()
v._coronary_mode = True

ctrl = np.array([[x_, 24.0, 25.0] for x_ in (8.0, 16.0, 24.0, 32.0, 40.0,
                                            48.0)])
w = ctw.CoronaryTreeWindow(None)
w._show_source_ct = lambda *a, **k: ""
w._use_uid("split-uid")
tree = w._bundle()["tree"]
tree.add_root("lad", "LAD", "LAD",
              CenterLine.from_points(ctrl, step_mm=0.5).points)
tree.vessels["lad"].ctrl = ctrl.copy()
path = os.path.join(HOME, "LAD.cpr.json")
open(path, "w").write("{}")
w._bundle()["paths"]["lad"] = path

calls = []


class Shell:
    _corotree_win = w

    def coronary_split_vessel(self, viewer, vid, idx):
        calls.append(("split", vid, int(idx)))
        return bool(w.split_vessel(vid, idx, folder=HOME))

    def coronary_resume_edit(self, vid, state=None):
        calls.append(("resume", vid))
        d = w.cpr_resume_data(vid)
        v.apply_cpr_data({"ctrl": d["ctrl"]}, keep_view=True)
        v._coro_edit_vid = vid


sh = Shell()
v._ct_mode_shell = lambda: sh


def _reg(save_as=False, rearm=True):
    calls.append(("save", rearm))
    return True


v._cpr_register_to_tree = _reg


def open_edit():
    v.apply_cpr_data({"ctrl": ctrl.tolist()}, keep_view=True)
    v._coro_edit_vid = "lad"
    app.processEvents()
    m = v._cpr_source_measure()
    pane, mi = v._cpr_find_measure(m)
    return pane, mi, m


pane, mi, m = open_edit()
check("(setup) the line open for editing", v._cpr is not None and mi is not None)

orig_exec = QMenu.exec
seen = []


def pick(label):
    def _exec(self, *a, **k):
        acts = [x for x in self.actions() if x.text()]
        seen.append([x.text() for x in acts])
        for x in acts:
            if x.text() == label:
                return x
        return None
    return _exec


# ---- the edit-point menu: right below 「複数点の削除」, cut at that point --
QMenu.exec = pick(t("ここでCPR線を分割する"))
k = 3                                       # the edit point at x = 32
P2 = m["pts"][k]
scr = v._cpr_screen_xy(pane, P2)
v._handle_right(pane, (mi, k), scr[0], scr[1])
QMenu.exec = orig_exec
labels = seen[-1]
i_md = labels.index(t("Delete multiple points")) \
    if t("Delete multiple points") in labels else -9
check("edit-point menu: 「ここでCPR線を分割する」 right below 「複数点の削除」",
      i_md >= 0 and labels[i_md + 1] == t("ここでCPR線を分割する"), labels)
check("… saved first (no re-arm), cut, the line reopened for editing",
      [c[0] for c in calls] == ["save", "split", "resume"]
      and calls[1][1] == "lad" and calls[2][1] == "lad", calls)
pts = np.asarray(CenterLine.from_points(ctrl, step_mm=0.5).points)
cut_x = float(pts[calls[1][2]][0])
check("… cut at the right-clicked edit point (x 32)", abs(cut_x - 32.0) < 0.6,
      cut_x)
vs = tree.vessels
check("two lines now: LAD ends at the cut, the new one starts there",
      len(vs) == 2 and float(np.max(vs["lad"].points[:, 0])) < 32.5
      and any(float(np.min(vv.points[:, 0])) > 31.5
              for kk, vv in vs.items() if kk != "lad"),
      {kk: (float(vv.points[0, 0]), float(vv.points[-1, 0]))
       for kk, vv in vs.items()})
check("… the edit goes on, on the proximal part (short axis at the cut end)",
      v._cpr is not None and v._coro_edit_vid == "lad"
      and v._cpr["idx"] == len(v._cpr["cl"].points) - 1)

# ---- the outline menu: cut at the place clicked on the line ---------------
calls.clear()
pane, mi, m = open_edit()
pp = m["pts"]
a2 = np.asarray(v._cpr_screen_xy(pane, pp[0]), float)
b2 = np.asarray(v._cpr_screen_xy(pane, pp[1]), float)
mid = 0.5 * (a2 + b2)                       # between the first two points
QMenu.exec = pick(t("ここでCPR線を分割する"))
v._outline_right(pane, mi, float(mid[0]), float(mid[1]))
QMenu.exec = orig_exec
labels = seen[-1]
i_md = labels.index(t("Delete multiple points")) \
    if t("Delete multiple points") in labels else -9
check("outline menu: 「ここでCPR線を分割する」 right below 「複数点の削除」",
      i_md >= 0 and labels[i_md + 1] == t("ここでCPR線を分割する"), labels)
p0 = np.asarray(m["pts3d"][0], float)
p1 = np.asarray(m["pts3d"][1], float)
check("… cut between the two points clicked between",
      [c[0] for c in calls] == ["save", "split", "resume"], calls)
check("… LAD now ends there (≈ halfway between them)",
      abs(float(np.max(tree.vessels["lad"].points[:, 0]))
          - 0.5 * (p0[0] + p1[0])) < 1.5,
      float(np.max(tree.vessels["lad"].points[:, 0])))

# ---- the save cancelled: nothing cut, the edit untouched -------------------
calls.clear()
n_before = len(tree.vessels)
v._cpr_register_to_tree = lambda save_as=False, rearm=True: (
    calls.append(("save", rearm)) or False)
pane, mi, m = open_edit()
QMenu.exec = pick(t("ここでCPR線を分割する"))
v._handle_right(pane, (mi, 1), *v._cpr_screen_xy(pane, m["pts"][1]))
QMenu.exec = orig_exec
check("save cancelled: nothing cut, still editing the same line",
      calls == [("save", False)] and len(tree.vessels) == n_before
      and v._cpr is not None, calls)

# ---- not offered on a line that is not being edited ------------------------
v._exit_cpr(keep_view=True)
seen.clear()
QMenu.exec = pick("")
v._outline_right(pane, mi, float(mid[0]), float(mid[1]))
QMenu.exec = orig_exec
check("a line not open for editing: no 「ここでCPR線を分割する」",
      seen and t("ここでCPR線を分割する") not in seen[-1], seen[-1:])

# both viewers wired the same way
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    check(f"{f}: split added after 複数点の削除 in both menus, run wired",
          s.count("self._cpr_split_add(menu, which, mi, after=multi_del") == 2
          and s.count("self._cpr_split_run(split_act, which, mi, sx, sy)")
          == 2)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
