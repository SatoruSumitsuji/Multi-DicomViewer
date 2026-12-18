# -*- coding: utf-8 -*-
"""Three fixes of 2026-12-17 (user, cd9508e on Mac).

- Ctrl+Z while a CPR line is open: a step from BEFORE the line was opened
  (e.g. an edit of the line opened before it) is refused — the line stays
  on screen and can be saved (it hid every point; Save&Exit then said
  there was no line); steps of the line itself still undo / redo
- Draw Point 「no line could be made」: 「OK」 and 「Make Line」 when the
  points can make a line (a Draw Line series, or a group's ≥ 2 points);
  Make Line = the CPR line through the points as they are, each on the
  brightest sample within 0.5 mm (a series': through its slab's depth
  too) — registered like a run's line, logged ("forced"); a single point
  → only OK
- the LM made after the LMend: never silent — no AoRoute点 / no folder →
  a note says why; every attempt appended to LM_log.json in the CPR
  folder (result, stop, the trace's steps; no patient data) — user
  2026-12-18

Synthetic CT, fake HOME, no real dialogs. VTK, else pygfx.

    python tools/test_cpr_undo_make_line.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QFileDialog, QMenu,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
QMessageBox.exec = lambda self: 0
QMessageBox.information = staticmethod(lambda *a, **k: None)
QMessageBox.warning = staticmethod(lambda *a, **k: None)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
QMenu.exec = lambda self, *a, **k: None
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import multi_dicomviewer.ui.autotrack_progress as atp  # noqa: E402

RES = {"log": [], "answer": False}


def _show(parent, text, ok=True, extra="", modeless=False):
    RES["log"].append((text, extra))
    return RES["answer"] if extra else False


atp.show_result = _show
from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- a phantom: an aorta, a bright vessel and a faint one (~110 HU) --------
h = 0.5
dims = (h, h, h)
nz, ny, nx = 80, 120, 160
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
XYZ = np.stack([xx, yy, zz], -1)


def tube_d(p0, p1):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    d /= L
    tt = np.clip((XYZ - p0) @ d, 0, L)
    return np.linalg.norm(XYZ - (p0 + tt[..., None] * d), axis=-1)


def tube(p0, p1, r):
    return tube_d(p0, p1) < r


v0 = np.full((nz, ny, nx), 20.0, np.float32)
v0[np.hypot(xx - 20, yy - 30) < 13] = 420.0      # aorta
v0[tube((30, 30, 20), (45, 30, 20), 2.2)] = 420.0          # bright
v0[tube((45, 30, 20), (70, 55, 20), 1.8)] = 420.0
vol0 = ndimage.gaussian_filter(v0, 0.4 / h).astype(np.float32)
dF = tube_d((50, 50, 30), (75, 50, 30))         # faint: peak 110 HU on its
vol0 = np.maximum(vol0, (20.0 + 90.0 * np.exp(   # axis, fading out
    -dF ** 2 / (2 * 0.8 ** 2)))).astype(np.float32)
AOR = np.array([20.0, 30.0, 20.0])

# =============================== core ======================================
P_off = np.array([60.0, 50.4, 30.0])             # 0.4 mm off the faint axis
F = st.force_point(vol0, dims, P_off)
check("force_point: the brightest sample within 0.5 mm (toward the axis)",
      np.linalg.norm(F - P_off) <= 0.5 + 1e-6 and abs(F[1] - 50.0) < 0.15,
      F)
P_deep = np.array([60.0, 50.0, 31.5])            # 1.5 mm deep in the slab
F0 = st.force_point(vol0, dims, P_deep)
F1 = st.force_point(vol0, dims, P_deep, normal=(0, 0, 1), depth_mm=2.5)
check("… with the slab's normal: through its depth too (radius only: not)",
      abs(F1[2] - 30.0) < 0.15 and abs(F0[2] - 30.0) > 0.9, (F0, F1))
check("forced_sets: a single point → none",
      st.forced_sets(1, ["LAD"], None) == [])
fs = st.forced_sets(4, ["LAD", "RCA", "LAD", "RCA"], None)
check("forced_sets: no series → each group's ≥ 2 points in order",
      [s[0] for s in fs] == [[0, 2], [1, 3]] and fs[0][1] is None, fs)
fs = st.forced_sets(4, ["", "", "", ""],
                    [{"idx": [1, 2, 3],
                      "plane": (np.zeros(3), np.array([0, 0, 2.0]), 5.0)}])
check("forced_sets: a series → its points, its normal, half its slab",
      len(fs) == 1 and fs[0][0] == [1, 2, 3]
      and np.allclose(fs[0][1], [0, 0, 1]) and abs(fs[0][2] - 2.5) < 1e-9,
      fs)
SEEDS = [np.array([70.0, 50.3, 30.0]), np.array([62.0, 49.7, 30.0]),
         np.array([54.0, 50.2, 30.0])]
fl = st.forced_lines(vol0, dims, SEEDS, groups=["LAD"] * 3, ao_root=AOR)
check("forced_lines: one line through the 3 points, the end nearer the "
      "AoRoute点 first, stops 'forced'",
      len(fl) == 1 and len(fl[0].ctrl) == 3 and fl[0].ctrl[0][0] < 56
      and fl[0].stops == ("forced", "forced")
      and np.all(np.abs(fl[0].ctrl[:, 1] - 50.0) < 0.15), fl and fl[0].ctrl)
tr = st.trace_from_seeds(vol0, dims, SEEDS, ao_root=AOR,
                         groups=["LAD"] * 3)
check("the faint vessel: no line, each point 'no-lumen' (the user's case)",
      not tr.lines and [r for _i, r in tr.skipped] == ["no-lumen"] * 3,
      (tr.lines, tr.skipped))

# ====================== Make Line in the shell ==============================
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

m = MainWindow()
m.show()
app.processEvents()
out_dir = os.path.join(HOME, "CPR@t")
os.makedirs(out_dir, exist_ok=True)
AO_HOLD = {"ao": AOR.copy(), "dir": out_dir}
fake = SimpleNamespace(
    _vol=vol0, _dims=dims, _coro_ao_root=lambda: AO_HOLD["ao"],
    _lv_series_meta=lambda: {"series_uid": "ml-uid"},
    _lv_series_dir=lambda: "", _cpr_next_dir=lambda: AO_HOLD["dir"],
    _cpr_next_pick_dir=lambda: "",
    pane={}, _full_lv_epi_dict=lambda: None, _cc_on=lambda: True)
m._pane_of_viewer = lambda _v: None
w = m._open_coronary_tree()
n0 = len(w._tree.vessels) if w is not None else -1
RES["log"].clear()
RES["answer"] = False
r1 = m.coronary_seed_trace(fake, [SEEDS[0]], groups=["LAD"])
txt, extra = RES["log"][-1] if RES["log"] else ("", "")
check("one point, no lumen: 「no line」 with only OK (one point cannot make "
      "a line)", r1 is None and extra == ""
      and t("Draw Point：線を作れませんでした。") in txt, RES["log"])
RES["log"].clear()
r2 = m.coronary_seed_trace(fake, SEEDS, groups=["LAD"] * 3)
txt, extra = RES["log"][-1] if RES["log"] else ("", "")
check("3 LAD points, no lumen: 「OK」 + 「Make Line」 offered",
      extra == t("Make Line") and t("Draw Point：線を作れませんでした。")
      in txt and "Make Line" in txt, RES["log"])
check("… OK: nothing registered", r2 is None
      and len(w._tree.vessels) == n0)
RES["log"].clear()
RES["answer"] = True
r3 = m.coronary_seed_trace(fake, SEEDS, groups=["LAD"] * 3)
check("… Make Line: one line registered (a .cpr.json in a DrawPoint_ "
      "folder)", isinstance(r3, dict) and r3.get("lines") == 1
      and len(w._tree.vessels) == n0 + 1
      and all(os.path.isfile(p) for p in r3.get("paths", [])), r3)
vid = (r3 or {}).get("vids", [""])[0]
P3 = np.asarray(w._tree.vessels[vid].points, float) if vid else None
check("… through the points as they are (on the faint vessel's axis)",
      P3 is not None and np.all(np.abs(P3[:, 1] - 50.0) < 0.15)
      and P3[:, 0].min() < 56 and P3[:, 0].max() > 68,
      None if P3 is None else P3[[0, -1]])
lg = {}
try:
    lg = json.load(open(os.path.join(os.path.dirname(r3["paths"][0]),
                                     "drawpoint_log.json"), encoding="utf-8"))
except Exception as exc:                                 # noqa: BLE001
    lg = {"err": str(exc)}
check("… the log keeps the forced line (points, group)",
      len(lg.get("forced") or []) == 1
      and lg["forced"][0]["seeds"] == [0, 1, 2]
      and lg["forced"][0]["group"] == "LAD", lg.get("forced", lg))
check("… the result says Make Line",
      RES["log"] and RES["log"][-1][0].startswith(t("Make Line：")),
      RES["log"])
# a series (Draw Line) that made no line: Make Line through its points
RES["log"].clear()
res0 = st.SeedTraceResult()
ser = [{"idx": [0, 1, 2], "plane": (np.array([60.0, 50, 30]),
                                    np.array([0, 0, 1.0]), 5.0)}]
deep = [P + np.array([0, 0, 1.6]) for P in SEEDS]
n1 = len(w._tree.vessels)
prep = m._seed_trace_prep(fake, deep)
wq, ser_meta, src_dir, lines, line_names, ao, epi = prep
r4 = m._seed_trace_finish(fake, res0, deep, ["", "", ""], wq, ao,
                          line_names, os.path.join(out_dir, "DrawPoint_x"),
                          ser_meta, src_dir, run_series=ser)
vid4 = (r4 or {}).get("vids", [""])[0]
P4 = np.asarray(w._tree.vessels[vid4].points, float) if vid4 else None
check("a series with no line: Make Line through its points, each brought "
      "back through the slab's depth", RES["log"]
      and RES["log"][0][1] == t("Make Line") and len(w._tree.vessels) == n1 + 1
      and P4 is not None and np.all(np.abs(P4[:, 2] - 30.0) < 0.15),
      (RES["log"], None if P4 is None else P4[[0, -1]]))

# ====================== the LM: never silent =================================
RES["log"].clear()
AO_HOLD["ao"] = None
r5 = m.coronary_lm_trace(fake, np.array([45.0, 30.0, 20.0]))
check("LM with no AoRoute点: a note says why",
      r5 is None and RES["log"] and t("AoRoute点がありません")
      in RES["log"][-1][0], RES["log"])
RES["log"].clear()
AO_HOLD["ao"] = AOR.copy()
AO_HOLD["dir"] = ""
r6 = m.coronary_lm_trace(fake, np.array([45.0, 30.0, 20.0]))
check("LM with no folder chosen: a note says why",
      r6 is None and RES["log"] and t("CPR線の保存先フォルダが選ばれていません")
      in RES["log"][-1][0], RES["log"])
AO_HOLD["dir"] = out_dir
LMLOG = os.path.join(out_dir, "LM_log.json")


def lm_runs():
    try:
        return json.load(open(LMLOG, encoding="utf-8")).get("runs") or []
    except (OSError, ValueError):
        return []


runs = lm_runs()
check("LM_log.json: the no-AoRoute attempt logged (the folder known); the "
      "no-folder one not (nowhere to write)",
      len(runs) == 1 and runs[0]["result"] == "no-aoroute"
      and runs[0]["lm_end_mm"] == [45.0, 30.0, 20.0]
      and runs[0]["ao_root_mm"] is None and runs[0].get("app")
      and runs[0].get("platform") == sys.platform, runs)
RES["log"].clear()
r7 = m.coronary_lm_trace(fake, np.array([45.0, 30.0, 20.0]))
runs = lm_runs()
last = runs[-1] if runs else {}
check("LM made: logged 'ok' with its file, stop, length and the trace's "
      "steps", isinstance(r7, dict) and len(runs) == 2
      and last.get("result") == "ok" and last.get("file") == "LM.cpr.json"
      and last.get("stop") == "aorta" and last.get("mm", 0) > 5
      and len(last.get("ctrl_mm") or []) >= 2
      and isinstance(last.get("trace"), list) and last["trace"]
      and last.get("centre") is True
      and os.path.isfile(os.path.join(out_dir, "LM.cpr.json")),
      {k: v for k, v in last.items() if k != "trace"})
RES["log"].clear()
r8 = m.coronary_lm_trace(fake, np.array([60.0, 50.0, 30.0]))   # faint
runs = lm_runs()
last = runs[-1] if runs else {}
check("no line (the faint vessel): logged 'no-line' with why it stopped",
      r8 is None and len(runs) == 3 and last.get("result") == "no-line"
      and last.get("stop") and isinstance(last.get("trace"), list)
      and RES["log"], {k: v for k, v in last.items() if k != "trace"})
raw = open(LMLOG, encoding="utf-8").read()
check("… no patient data in it (no series / patient keys)",
      '"patient"' not in raw and '"series"' not in raw
      and '"src_dir"' not in raw)
MW_MAX = MainWindow.LM_LOG_MAX
MainWindow.LM_LOG_MAX = 2
MainWindow._lm_log_write(out_dir, {"result": "x"})
runs = lm_runs()
check("… the last LM_LOG_MAX attempts kept",
      len(runs) == 2 and runs[-1]["result"] == "x"
      and runs[0]["result"] == "no-line", [r_["result"] for r_ in runs])
MainWindow.LM_LOG_MAX = MW_MAX

# ====================== Ctrl+Z with a CPR line open ==========================
srs = LoadedSeries(modality=Modality.CT, volume=np.round(vol0).astype(np.int16),
                   spacing_mm=(h, h), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=h, patient_basis=None,
                   series_uid="undo-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(srs, "u")
app.processEvents()
v._set_mode("3D")
app.processEvents()
HINT = []
v._cpr_autotrack_hint = lambda s: HINT.append(s)
L1 = [[30.0, 30, 20], [38, 30, 20], [45, 30, 20]]
L2 = [[45.0, 30, 20], [55, 40, 20], [70, 55, 20]]


def src_ctrl():
    sm = v._cpr_source_measure()
    return None if sm is None else [list(map(float, q)) for q in sm["pts3d"]]


v.apply_cpr_data({"ctrl": L1}, keep_view=True)
c = v._cpr
v._cpr_reverse_line(c["src"], c["src_mi"])
check("line 1 reversed (a recorded step)", src_ctrl() == L1[::-1],
      src_ctrl())
v._undo_last()
app.processEvents()
check("Ctrl+Z on the line's own step: undone (the line kept, its order "
      "back)", src_ctrl() == L1 and v._cpr is not None, src_ctrl())
v._redo_last()
app.processEvents()
check("Ctrl+Y: done again", src_ctrl() == L1[::-1], src_ctrl())
v.apply_cpr_data({"ctrl": L2}, keep_view=True)   # the next line opened
app.processEvents()
HINT.clear()
v._undo_last()
app.processEvents()
check("line 2 open, Ctrl+Z: line 1's step refused — line 2 stays",
      src_ctrl() == L2 and v._cpr is not None, src_ctrl())
check("… a note: これ以上戻せません",
      HINT and HINT[-1] == t("これ以上戻せません（ここから前は、今のCPR線を開く前の"
                             "操作です）。"), HINT)
check("… it can still be saved (Save&Exit finds the line)",
      v._cpr_can_save() and v._cpr_state_dict() is not None
      and v._cpr_state_dict()["ctrl"] == L2)
v._undo_last()
app.processEvents()
check("… Ctrl+Z again: still refused", src_ctrl() == L2)
c = v._cpr
v._cpr_reverse_line(c["src"], c["src_mi"])
v._undo_last()
app.processEvents()
check("line 2's own step: undone", src_ctrl() == L2
      and v._cpr_source_measure() is v._measures[c["src"]][c["src_mi"]])
v.close()
m.hide()
print("VTK" if VTK else "pygfx", "—", "ALL PASS" if not fails
      else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
