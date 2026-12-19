# -*- coding: utf-8 -*-
"""Draw Line / Draw Point on the CPR row (user 2026-12-11).

- the row: AoRoute, LMend, Graft, Draw Line, Draw Point; both
  Draw greyed until the
  AoRoute点 is set; entering CoronaryTreeモード arms nothing
- Draw Point: red while points are set; a click on a vessel sets a point
  (the brightest along the slab's line of sight); a click with no lumen →
  「この点は内腔が選択されていません。再設定してください。」, no point; a
  point can be dragged; Ctrl+Z / Ctrl+Y undo / redo the points; the points
  are drawn numbered; Draw Line greyed meanwhile
- Draw Point again → green + 「これらのPointから内腔中心線を設定していいです
  か？」: No → red again (points kept); Cancel → 「Cancelを進めると全ての点が
  消去されますがいいですか？」 No → points kept, Yes → all deleted; Yes →
  the centrelines grown (MainWindow.coronary_seed_trace) and the points
  cleared
- MainWindow.coronary_seed_trace: the lines go into the Coronary Tree's
  vessel list (unconnected, a .cpr.json each)
Synthetic CT (a vessel tree), fake HOME, no real dialogs. VTK, else pygfx.

    python tools/test_draw_point_ui.py
"""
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
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
ASK = {"answers": [], "log": [], "warn": []}


def _q(*a, **k):
    ASK["log"].append(str(a[2] if len(a) > 2 else ""))
    return (ASK["answers"].pop(0) if ASK["answers"]
            else QMessageBox.StandardButton.No)


QMessageBox.question = staticmethod(_q)
QMessageBox.warning = staticmethod(
    lambda *a, **k: ASK["warn"].append(str(a[2] if len(a) > 2 else "")))
QMessageBox.information = staticmethod(lambda *a, **k: None)
BOXES = []


def _exec(self):                     # no real dialog: recorded, not shown
    BOXES.append(self)
    ASK["warn"].append(self.text())
    return 0


QMessageBox.exec = _exec
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import multi_dicomviewer.ui.autotrack_progress as atp  # noqa: E402

atp.show_result = lambda *a, **k: ASK["log"].append(
    "result: " + str(a[1] if len(a) > 1 else ""))
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer
    VTK = True
except Exception:                                        # noqa: BLE001
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer
    VTK = False
Y, N, C = (QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No,
           QMessageBox.StandardButton.Cancel)
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


# ---- a synthetic CT: an 'aorta' ball and a curved vessel ------------------
H = 0.5
NZ, NY, NX = 120, 140, 140
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in (NZ, NY, NX)),
                         indexing="ij")
vol = np.full((NZ, NY, NX), -50.0, np.float32)
AO = np.array([20.0, 35.0, 30.0])
vol[np.linalg.norm(np.stack([xx, yy, zz], -1) - AO, axis=-1) <= 11.0] = 420.0
s = np.linspace(0, 1, 60)
trunk = np.stack([30.0 + 30 * s, 35.0 + 8 * np.sin(np.pi * s),
                  30.0 + 0.0 * s], -1)
for a, b in zip(trunk[:-1], trunk[1:]):
    Q = np.stack([xx, yy, zz], -1)
    ab = b - a
    tt = np.clip(((Q - a) @ ab) / float(ab @ ab), 0, 1)
    d = np.linalg.norm(Q - (a + tt[..., None] * ab), axis=-1)
    vol[d <= 1.6] = 420.0
ser = LoadedSeries(modality=Modality.CT, volume=vol.astype(np.int16),
                   spacing_mm=(H, H), cine_fps=None, window=800.0,
                   level=200.0, slice_mm=H, patient_basis=None,
                   series_uid="draw-point-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "dp")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
runs = []
shell = SimpleNamespace(
    coronary_seed_trace=lambda viewer, pts, groups=None: runs.append(
        [np.asarray(p, float) for p in pts]) or {"lines": 1})
v._ct_mode_shell = lambda: shell
v._coronary_mode = True
v._coronary_sync_ui()

# ---- the row ----------------------------------------------------------------
def _row_of(btn, lay):
    for i in range(lay.count()):
        it = lay.itemAt(i)
        if it.widget() is btn:
            return lay
        if it.layout() is not None:
            r = _row_of(btn, it.layout())
            if r is not None:
                return r
    return None


lay = _row_of(v._cpr_draw_btn, v._cpr_wrap.layout())
order = [lay.itemAt(i).widget() for i in range(lay.count())]
i_ao = order.index(v._coro_ao_btn2)
# (user 2026-12-19: AutoTrack (its LM / LAD / LCX / RCA) then ManualTrack)
check("row: AoRoute, LMend, Graft, AutoTrack, ManualTrack",
      order[i_ao + 1:i_ao + 3] == list(v._coro_ao_btn2.lm_btns)
      and order[i_ao + 3] is v._cpr_pt_btn
      and order.index(v._cpr_draw_btn) > order.index(v._cpr_pt_btn)
      and getattr(v._cpr_draw_btn, "_full_text", v._cpr_draw_btn.text())
      == t("ManualTrack")
      and getattr(v._cpr_pt_btn, "_full_text", v._cpr_pt_btn.text())
      == t("AutoTrack"))
check("no AoRoute点: both Draw greyed, nothing armed",
      not v._cpr_draw_btn.isEnabled() and not v._cpr_pt_btn.isEnabled()
      and not getattr(v, "_coronary_mpr_pending", False))
src = (ROOT / "multi_dicomviewer/viewers/ct_viewer.py").read_text("utf-8")
srcg = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(
    "utf-8")
check("entering CoronaryTreeモード no longer arms Draw (both viewers)",
      "auto-arm Draw on entering CPR mode" not in src
      and "auto-arm Draw on entering CPR mode" not in srcg)
v._coro_ao_local = AO.copy()                     # the AoRoute点 set
v._coro_lm_local = {"ostia": {"LAD": np.array([1.0, 1.0, 1.0]),
                                "LCX": np.array([2.0, 1.0, 1.0])},
                      "grafts": []}     # LADos / LCXos set (12-14)
v._coronary_sync_ui()
check("AoRoute点 set: both usable, neither red",
      v._cpr_draw_btn.isEnabled() and v._cpr_pt_btn.isEnabled()
      and not v._cpr_pt_btn.isChecked() and not v._cpr_draw_btn.isChecked())

# ---- Draw Point: set points ---------------------------------------------------
v._cpr_pt_btn.click()
app.processEvents()
v._seed_grp_btns["LAD"].click()                  # a group first (12-12)
app.processEvents()
red = v._LV_STY["trace"]
check("Draw Point: red, Draw Line greyed meanwhile",
      v._cpr_pt_btn.isChecked() and v._cpr_pt_btn.styleSheet() == red
      and not v._cpr_draw_btn.isEnabled() and v._seed_on())
fr = v._frames[v._active_pane].styleSheet()
check("Draw Point: the active pane's frame is orange (as Measure: Alt+)",
      "#ff8c00" in fr, fr)

P1 = trunk[40]
v.sync_center_on(P1)                             # the plane through it
app.processEvents()


def scr(P, key="B"):
    return v._seed_screen(key, P)


x, y = scr(P1)
ok = v._seed_press("B", x, y)
app.processEvents()
pts = v._seed_pts_get()
check("a click on the vessel: a point set (on its lumen)",
      ok and len(pts) == 1
      and float(np.linalg.norm(pts[0] - P1)) < 2.0,
      pts and float(np.linalg.norm(pts[0] - P1)))
P2 = trunk[15]
v.sync_center_on(P2)
app.processEvents()
x2, y2 = scr(P2)
v._seed_press("B", x2, y2)
app.processEvents()
check("a second point", len(v._seed_pts_get()) == 2)
# the first click off the lumen centre on a vessel running IN the plane
# (the old snap refused it as "too wide", user 2026-12-11): the plane 2 mm
# deep of the vessel, the cursor 1 mm beside its centreline
_u, _v, _n = v._axes_for("B")
P3 = trunk[28]
v.sync_center_on(P3 + 2.0 * np.asarray(_n, float))
app.processEvents()
xo, yo = scr(P3 + 2.0 * np.asarray(_n, float) + 1.0 * np.asarray(_v, float))
ASK["warn"].clear()
v._seed_press("B", xo, yo)
app.processEvents()
pts = v._seed_pts_get()
dcl = (float(np.min(np.linalg.norm(trunk - pts[-1], axis=1)))
       if len(pts) == 3 else None)
check("first click beside the centre / off the depth: the point set "
      "in the lumen (the highest HU of the r 0.5 mm cylinder as deep as "
      "the slab)", len(pts) == 3 and not ASK["warn"]
      and dcl is not None and dcl < 1.6, (len(pts), dcl, ASK["warn"]))
v._undo_last()                                   # (back to 2 points)
v.sync_center_on(P2)
app.processEvents()
# no lumen: in the fat beside the vessel (in the shown plane)
ASK["warn"].clear()
_u, _v, _n = v._axes_for("B")
Pf = trunk[15] + 12.0 * np.asarray(_v, float)
xf, yf = scr(Pf)
v._seed_press("B", xf, yf)
app.processEvents()
check("a click with no lumen: the warning, no point",
      len(v._seed_pts_get()) == 2 and ASK["warn"]
      and t("この点は内腔が選択されていません。再設定してください。")
      in ASK["warn"][-1], ASK["warn"])
import time  # noqa: E402

bx = BOXES[-1]
t0 = time.time()
while bx.result() != QMessageBox.DialogCode.Accepted         and time.time() - t0 < 3.0:
    app.processEvents()
    time.sleep(0.02)
dt = time.time() - t0
check("the warning closes by itself after 1 s (as OK)",
      bx.result() == QMessageBox.DialogCode.Accepted and 0.8 < dt < 1.6
      and v._SEED_WARN_MS == 1000, dt)
# the marks
if VTK:
    mk = getattr(v.pane["B"], "seed_marks", []) or []
    nums = sorted(a.GetInput() for a in mk
                  if a.IsA("vtkBillboardTextActor3D"))
    dots = [a for a in mk if not a.IsA("vtkBillboardTextActor3D")]
    npt = [a.GetMapper().GetInput().GetNumberOfPoints() for a in dots]
    check("the points drawn as dots (a rim + orange, real point sprites — "
          "not the missing ● glyph), numbered (VTK)",
          len(dots) == 2 and npt == [2, 2] and nums == ["1", "2"]
          and all(a.GetProperty().GetPointSize() >= 11 for a in dots),
          (npt, nums))
else:
    check("the points drawn, numbered (pygfx)",
          [n for n, _xy in v._seed_mark_pts("B")] == [1, 2])
# drag the 2nd point along the vessel
# (12-15: a point set / moved pans the pane to it → screen spots afresh)
x2, y2 = scr(v._seed_pts_get()[1])
x3, y3 = scr(trunk[18])
v._seed_press("B", x2, y2)                       # on the point → grab
check("press on a point: it is grabbed (no new point)",
      v._seed_dragging() and len(v._seed_pts_get()) == 2)
v._seed_move("B", (x2 + x3) / 2, (y2 + y3) / 2)
v._seed_move("B", x3, y3)
v._seed_release()
app.processEvents()
p2 = v._seed_pts_get()[1]
check("dragged: the point moved (still on the vessel)",
      float(np.linalg.norm(p2 - trunk[18])) < 2.0
      and not v._seed_dragging(), float(np.linalg.norm(p2 - trunk[18])))
# dragging into the fat: refused, back where it was
x3, y3 = scr(p2)
xf, yf = scr(Pf)
v._seed_press("B", x3, y3)
v._seed_move("B", xf, yf)
ASK["warn"].clear()
v._seed_release()
check("dragged where there is no lumen: back, with the warning",
      np.allclose(v._seed_pts_get()[1], p2) and len(ASK["warn"]) == 1)
# Ctrl+Z / Ctrl+Y
v._undo_last()
check("Ctrl+Z: the move undone",
      float(np.linalg.norm(v._seed_pts_get()[1] - trunk[18])) > 1.0
      and len(v._seed_pts_get()) == 2)
v._undo_last()
check("Ctrl+Z again: the 2nd point removed", len(v._seed_pts_get()) == 1)
v._redo_last()
check("Ctrl+Y: back", len(v._seed_pts_get()) == 2)
x3, y3 = scr(trunk[18])
v._seed_press("B", x3, y3)                       # a third point (on trunk 18)
v._seed_release()
n_now = len(v._seed_pts_get())

# ---- Draw Point again: the question --------------------------------------------
ASK["log"].clear()
seen = {}
_orig_sync = v._seed_sync


def _spy_sync():
    _orig_sync()
    seen.setdefault("styles", []).append(v._cpr_pt_btn.styleSheet())


v._seed_sync = _spy_sync
ASK["answers"] = [N]
v._cpr_pt_btn.click()
app.processEvents()
check("Draw Point again: green while asked",
      any("2e8b57" in s for s in seen.get("styles", [])))
check("… 「これらのPointから内腔中心線を設定していいですか？」",
      ASK["log"] and "内腔中心線を設定していいですか" in ASK["log"][0]
      or (ASK["log"] and "centreline" in ASK["log"][0].lower()),
      ASK["log"])
check("No: red again, the points kept",
      v._seed_on() and v._cpr_pt_btn.styleSheet() == red
      and len(v._seed_pts_get()) == n_now)
ASK["answers"] = [C, N]
v._cpr_pt_btn.click()
app.processEvents()
check("Cancel → asked again; No: back, the points kept",
      v._seed_on() and len(v._seed_pts_get()) == n_now
      and any("Cancelを進めると" in s or "cancel" in s.lower()
              for s in ASK["log"]))
ASK["answers"] = [Y]
runs.clear()
v._cpr_pt_btn.click()
app.processEvents()
check("Yes: the centrelines grown from the points (MainWindow), "
      "the points cleared, Draw Point off",
      len(runs) == 1 and len(runs[0]) == n_now
      and v._seed_pts_get() == [] and not v._seed_on()
      and not v._cpr_pt_btn.isChecked())
check("… Draw Line usable again", v._cpr_draw_btn.isEnabled())
# Cancel → Yes: everything deleted
v._cpr_pt_btn.click()
v._seed_grp_btns["LAD"].click()
v._seed_press("B", x, y)
ASK["answers"] = [C, Y]
v._cpr_pt_btn.click()
app.processEvents()
check("Cancel → Yes: all points deleted, back to Draw Line / Point",
      v._seed_pts_get() == [] and getattr(v, "_seed_state", 1) is None
      and v._cpr_pt_btn.isEnabled() and v._cpr_draw_btn.isEnabled())
# a Draw Line still armed (a VR始点 trace) → Draw Line/Point turns it off
v._coro_draw_vr_arm = True
v._coronary_draw()
v._coro_draw_vr_arm = False
app.processEvents()
armed = bool(getattr(v, "_coronary_mpr_pending", False))
v._cpr_pt_btn.click()
app.processEvents()
check("Draw Line armed (no point yet) → Draw Point: Draw Line off",
      armed and not v._coronary_mpr_pending and v._seed_on())
v._cpr_pt_btn.click()                            # no points: just off
check("Draw Point with no points: just off (no question)",
      getattr(v, "_seed_state", 1) is None)
fr = v._frames[v._active_pane].styleSheet()
check("Draw Point off: the frame back to Measure's own colour (orange only "
      "while Measure is on — Draw Line armed it)",
      ("#ff8c00" in fr) == bool(v._meas_on), (fr, v._meas_on))

# ---- the progress text: no 「分枝 0 / 0・0 mm」 --------------------------------
from multi_dicomviewer.ui.autotrack_progress import AutoTrackProgress  # noqa

pgx = AutoTrackProgress(v, name="Draw Point")
from PyQt6.QtWidgets import QProgressDialog  # noqa: E402

pgx._dlg = QProgressDialog(v)
pgx.update("seed", 0, 0, name="点 1/2 から内腔中心線を延長中 12 mm")
txt = pgx.text()
check("Draw Point progress: its own text, no 分枝 0 / 0・0 mm",
      txt.startswith("点 1/2 から内腔中心線を延長中 12 mm")
      and "0 / 0" not in txt and "（合計" not in txt, txt)
pgx._dlg.close()
pgx._dlg = None

# ---- the window comes at once and keeps moving (user 2026-12-16) -------------
import time as _time  # noqa: E402

SEEN = []
with AutoTrackProgress(v, name="Draw Point") as pgr:
    check("the progress window is up at once (before any calculation)",
          pgr._dlg is not None and pgr._dlg.isVisible())

    def _slow():
        for i in range(6):
            pgr.set_status(f"step {i}")
            _time.sleep(0.1)
        return 42
    _orig_tick = pgr._tick

    def _spy(t0, k):
        _orig_tick(t0, k)
        SEEN.append(pgr.text())
    pgr._tick = _spy
    got = pgr.run(_slow, status="start")
check("run(): the worker's result back, the window ticked meanwhile (a "
      "turning mark + seconds, the worker's text)", got == 42
      and len(SEEN) >= 8 and len({s.split(chr(10))[1][0] for s in SEEN
                                  if s.count(chr(10)) >= 2}) >= 2
      and any("step " in s for s in SEEN), (got, len(SEEN), SEEN[:3]))
try:
    with AutoTrackProgress(v, name="Draw Point") as pgr:
        pgr.run(lambda: 1 / 0)
    err = None
except ZeroDivisionError as e:
    err = e
check("run(): the worker's error raised on the GUI thread",
      isinstance(err, ZeroDivisionError))

# ---- MainWindow.coronary_seed_trace: into the vessel list ---------------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

m = MainWindow()
m.show()
app.processEvents()
out_dir = os.path.join(HOME, "cpr")
os.makedirs(out_dir, exist_ok=True)
fake = SimpleNamespace(
    _vol=vol, _dims=(H, H, H), _coro_ao_root=lambda: AO.copy(),
    _lv_series_meta=lambda: {"series_uid": "draw-point-uid"},
    _lv_series_dir=lambda: "", _cpr_next_dir=lambda: out_dir,
    pane={}, _full_lv_epi_dict=lambda: None)
m._pane_of_viewer = lambda _v: None
w0 = m._open_coronary_tree()
w0._overlay_on = False                           # ツリー表示 off before
res = m.coronary_seed_trace(fake, [trunk[40], trunk[12]])
w = m._corotree_win
check("after the run every line is drawn at once (ツリー表示 on, the "
      "overlay holds the lines)", w is w0 and w._overlay_on
      and len(w.overlay_spec()) == (res or {}).get("lines", -1),
      (w._overlay_on, len(w.overlay_spec())))
names = [vv.name for vv in w._tree.vessels.values()]
check("coronary_seed_trace: ONE line in the vessel list, unconnected (the "
      "1st point's stopped ON the 2nd, which is beside the aorta: its own "
      "line adds nothing, 12-15)", res is not None and res["lines"] == 1
      and len(w._tree.vessels) == 1
      and all(vv.parent is None for vv in w._tree.vessels.values()),
      (res, names))
check("… its .cpr.json written",
      res is not None and all(os.path.isfile(p) for p in res["paths"])
      and len(res["paths"]) == 1)
check("… a log without patient data (drawpoint_log.json)",
      res is not None and os.path.isfile(os.path.join(
          os.path.dirname(res["paths"][0]), "drawpoint_log.json")))
vs = list(w._tree.vessels.values())[0] if w._tree.vessels else None
check("… the line runs along the vessel (proximal end near the aorta)",
      vs is not None
      and np.linalg.norm(np.asarray(vs.points[0]) - AO) < 20.0
      and np.linalg.norm(np.asarray(vs.points[-1]) - trunk[-1]) < 6.0,
      vs is not None and (np.linalg.norm(np.asarray(vs.points[0]) - AO),
                          np.linalg.norm(np.asarray(vs.points[-1])
                                         - trunk[-1])))
res2 = m.coronary_seed_trace(fake, [trunk[30]])
nm0 = str(vs.name or "") if vs is not None else ""
check("a point on a line already there: nothing new, told which line and "
      "how near (12-15)",
      res2 is None and len(w._tree.vessels) == 1
      and any(t("AutoTrack：線を作れませんでした。") in s
              and t("点 {k}：既存の線「{n}」から {d} mm（{lim} mm 以内の"
                    "点は既存の線の上とみなし、計算しません）", k=1, n=nm0,
                    d="§", lim=2.5).split("§")[0] in s
              for s in ASK["log"]),
      ASK["log"][-2:])
import glob  # noqa: E402
import json  # noqa: E402

logs = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(
    res["paths"][0])), "DrawPoint_*", "drawpoint_log.json")),
    key=os.path.getmtime)
lg = json.load(open(logs[-1], encoding="utf-8")) if logs else {}
sk = [e for e in lg.get("log", []) if e.get("skipped") == "on-line"]
check("… that run logged too: on-line, the line, the distance, the "
      "AoRoute点",
      lg.get("lines") == [] and len(sk) == 1 and sk[0]["line"] == 0
      and sk[0]["dist_mm"] <= 2.5 and lg.get("ao_root_mm") is not None
      and lg.get("existing_lines") == [nm0], (logs[-1:], sk, lg.get(
          "ao_root_mm"), lg.get("existing_lines")))

# ---- a point ON a line of the tree: refused when set (user 2026-12-15) -------
v._ct_mode_shell = lambda: SimpleNamespace(
    coronary_line_near=lambda _v, P: m.coronary_line_near(fake, P))
if not v._seed_on():
    v._cpr_pt_btn.click()
    app.processEvents()
if v._seed_group_cur() is None:
    v._seed_grp_btns["LAD"].click()
    app.processEvents()
n_before = len(v._seed_pts_get())
Pon = trunk[30]
v.sync_center_on(Pon)
app.processEvents()
ASK["warn"].clear()
v._seed_press("B", *scr(Pon))
app.processEvents()
msg_on = t("この点は既存の線「{n}」の上です（{d} mm。{lim} mm 以内の点は"
           "計算されません）。点は設定しませんでした。この線を延長・修正"
           "する場合は、線を削除してから点を設定してください。",
           n=nm0, d="§", lim="2.5").split("§")[0]
check("a click on a line already in the tree: not set, told which line",
      len(v._seed_pts_get()) == n_before and ASK["warn"]
      and msg_on in ASK["warn"][-1], (len(v._seed_pts_get()), ASK["warn"]))
Poff = trunk[5]                                  # 4–5 mm before its end
v.sync_center_on(Poff)
app.processEvents()
ASK["warn"].clear()
v._seed_press("B", *scr(Poff))
app.processEvents()
check("… a click on the vessel beyond the line's end (> 2.5 mm): set",
      len(v._seed_pts_get()) == n_before + 1 and not ASK["warn"],
      (len(v._seed_pts_get()), ASK["warn"]))

v.close()
m.hide()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
