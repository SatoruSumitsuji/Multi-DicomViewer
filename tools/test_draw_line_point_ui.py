"""Draw Line/Point series UI (user 2026-12-16): Shift + clicks on one image
= a series — the view locked while Shift is held (Paging / Rotation / Spin /
Thick / the crosshair / the wheel; Zoom / Move / WL stay), the spline with
its 5 mm band drawn, Shift released → closed (a stretch with no lumen in the
band told); changed only on its own image (else dotted, 「この一連の点の画面
に戻る」); 「点を追加」 into the nearest stretch; undo keeps the series; the
run passes the series on.

    python tools/test_draw_line_point_ui.py          (VTK viewer)
    MDV_PYGFX=1 python tools/test_draw_line_point_ui.py   (Mac viewer)
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
ASK = {"info": []}
QMessageBox.information = staticmethod(
    lambda *a, **k: ASK["info"].append(a[2] if len(a) > 2 else "") or
    QMessageBox.StandardButton.Ok)
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.Yes)
QMessageBox.exec = lambda self: 0
MENU = {"pick": None}


def _menu_exec(self, *a, **k):
    for act in self.actions():
        if act.text() == MENU["pick"]:
            return act
    return None


QMenu.exec = _menu_exec
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

PYGFX = bool(os.environ.get("MDV_PYGFX"))
if not PYGFX:
    try:
        from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa
    except ImportError:
        PYGFX = True
if PYGFX:
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer  # noqa

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


H = 0.5
N = 120
vol = np.full((N, N, N), -40, np.int16)
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(H, H),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=H,
                   patient_basis=None, series_uid="dlp-uid")
v = CTViewer()
v.resize(1300, 800)
v.show()
v.load_series(ser, "dlp")
app.processEvents()
v._set_mode("3D")
app.processEvents()
v._ct_current_mode = lambda: "coronary"
v._ct_mode_shell = lambda: SimpleNamespace()
v._coronary_mode = True
v._coronary_sync_ui()
# a vessel IN pane B's image: along its u axis through the plane centre
u, w_, n = (np.asarray(a, float) for a in v._frame["B"])
pc = np.asarray(v._pc["B"], float)
V = v._vol
sx, sy, sz = (float(d) for d in v._dims)
zz, yy, xx = np.meshgrid(np.arange(V.shape[0]) * sz,
                         np.arange(V.shape[1]) * sy,
                         np.arange(V.shape[2]) * sx, indexing="ij")
XYZ = np.stack([xx, yy, zz], -1)
D = XYZ - pc
along = D @ u
dist = np.linalg.norm(D - along[..., None] * u, axis=-1)
lumen = (dist < 1.6) & (np.abs(along) < 22)
gap = lumen & (np.abs(along - 8.0) < 1.5)        # an occluded stretch
V[lumen] = 420
V[gap] = 30
check("phantom vessel in pane B's image", int(lumen.sum()) > 100)

v._seed_state = "placing"
v._seed_group = "LAD"
v._seed_pts, v._seed_grps = [], []
v._seed_sync()
SHIFT = {"on": True}
v._seed_shift_held = lambda: SHIFT["on"]
v._seed_on_line = lambda P: None


def click(which, P):
    x, y = v._seed_screen(which, np.asarray(P, float))
    return v._seed_press(which, x, y)


tool0 = v._tool
v._set_tool("ZOOM")
app.processEvents()
A_ = [pc + s * u for s in (-15.0, -3.0, 13.0)]
click("B", A_[0])
check("Shift + click: a series begun, the view locked",
      v._seed_ser_open is not None and v._seed_view_locked())
sid = v._seed_ser_open
dis = {k: not b.isEnabled() for k, b in v._tool_btns.items()}
check("… Paging / Rotate / Spin / Thick greyed, Zoom / Move / WL usable",
      all(dis.get(k, True) for k in ("PAGING", "ROTATE", "SPIN", "THICK")
          if k in dis)
      and not any(dis.get(k, False) for k in ("ZOOM", "MOVE", "WL")), dis)
v._set_tool("PAGING")
check("… Paging cannot be chosen (its key too)", v._tool != "PAGING", v._tool)
check("… the crosshair cannot be grabbed",
      v._cross_press("B", *v._seed_screen("B", pc)) is False)
se = getattr(v, "_spin_eq_btn", None)
check("… Spin= greyed", se is None or not se.isEnabled())
click("B", A_[1])
SHIFT["on"] = False                     # Shift let go: the series goes on
click("B", A_[2])
sers = v._seed_sers_get()
check("Shift-click, then clicks (Shift or not): one series of 3 points, "
      "in click order, still open",
      sers == [sid] * 3 and len(v._seed_pts_get()) == 3
      and v._seed_ser_open == sid and v._seed_view_locked(), sers)
click("A", pc + 5.0 * n)
check("a Shift-click on the OTHER pane is refused (one image)",
      len(v._seed_pts_get()) == 3)
bl = v._seed_band_lines("B")
widths = sorted({round(w, 1) for _c, w, _xy in bl})
check("pane B draws the spline (solid) and the band edges (dashed)",
      2.0 in widths and 1.2 in widths
      and sum(1 for _c, w, _xy in bl if w == 1.2) >= 4, widths)
# the band: 5 mm wide around the spline
b = v._seed_band_spline(sid)
check("band edges 2.5 mm each side",
      b is not None and np.allclose(np.linalg.norm(b[1] - b[0], axis=1),
                                    2.5, atol=1e-6))
x, y = v._seed_screen("B", A_[0])     # (on a point: still the 確定)
k = v._seed_menu_hit("B", x, y)
check("a right-click while a series is open = 確定 (even on a point)",
      k == ("confirm", sid), k)
v._seed_menu("B", k, x, y)
check("確定: the series closed, the view unlocked, the tool back",
      v._seed_ser_open is None and not v._seed_view_locked()
      and v._tool == "ZOOM", v._tool)
check("… a stretch with no lumen in the band → told (the user's words)",
      any(t("範囲内に内腔がない部分があります。設定点の位置変更で修正可能であれば"
            "位置変更もしくは点追加をして範囲内に内腔が来るようにしてください")
          == s for s in ASK["info"]),
      ASK["info"])
check("… the series kept", v._seed_sers_get() == [sid] * 3)
# a single click (no Shift): a single point
click("B", pc - 19.0 * u)
check("a click without Shift: a single point",
      v._seed_sers_get() == [sid] * 3 + [None])
# 点を追加 into the middle stretch
P_ins = pc + 5.0 * u
x, y = v._seed_screen("B", P_ins)
hit = v._seed_menu_hit("B", x, y)
check("right press on the band → its menu", hit == ("band", sid), hit)
MENU["pick"] = t("点を追加")
v._seed_menu("B", hit, x, y)
pts = v._seed_pts_get()
check("「点を追加」: the point goes between the 2nd and 3rd (set order kept)",
      v._seed_sers_get()[:4] == [sid] * 4 and len(pts) == 5
      and abs(float((pts[2] - pc) @ u) - 5.0) < 1.0,
      [round(float((p - pc) @ u), 1) for p in pts])
fr = v._seed_series_for_run()
check("the run gets the series (indices in order, its plane)",
      len(fr) == 1 and fr[0]["idx"] == [0, 1, 2, 3]
      and np.allclose(fr[0]["plane"][1], n), fr)
# undo the insert: back to 3 points, still a series
v._seed_undo_step()
check("Ctrl+Z: the added point gone, the series kept",
      v._seed_sers_get() == [sid] * 3 + [None], v._seed_sers_get())
# another image: the series not changed there
v._pc["B"] = pc + 3.0 * n
v._refresh()
app.processEvents()
check("paged away: the series is off its image", not v._seed_ser_on_view(sid))
click("B", A_[1] + 3.0 * n)
check("… its point cannot be dragged there (and nothing added)",
      getattr(v, "_seed_drag", None) is None
      and len(v._seed_pts_get()) == 4)
bl = v._seed_band_lines("B")
check("… drawn dotted (no band edges)", bl and all(w == 1.5 for _c, w, _xy
                                                   in bl))
x, y = v._seed_screen("B", A_[1] + 3.0 * n)
k = v._seed_menu_hit("B", x, y)
MENU["pick"] = t("この一連の点の画面に戻る")
v._seed_menu("B", k, x, y)
check("「この一連の点の画面に戻る」: on its image again",
      v._seed_ser_on_view(sid) and abs(float((np.asarray(v._pc["B"]) - pc)
                                            @ n)) < 0.05)
# a single point, then Shift-clicks on the same image: that point is the
# series' first (user 2026-12-16: no band between 1 and 2)
SHIFT["on"] = False
click("B", pc + 16.0 * u)
SHIFT["on"] = True
click("B", pc + 18.5 * u)
sid2 = v._seed_ser_open
click("B", pc + 21.0 * u)
check("single point + Shift-clicks: the point taken as the series' first",
      sid2 is not None and v._seed_sers_get()[-3:] == [sid2] * 3,
      v._seed_sers_get())
v._seed_undo_step()
v._seed_undo_step()
check("… Ctrl+Z ×2: back to the single point alone",
      v._seed_sers_get()[-1] is None and len(v._seed_pts_get()) == 5,
      v._seed_sers_get())
click("B", pc + 18.5 * u)
SHIFT["on"] = False
click("B", pc + 21.0 * u)
sid2 = v._seed_ser_open
# the red button with a series still open: 確定 first (gap told), then
# the usual question
RUN = []
_run0 = v._seed_run
v._seed_run = lambda: RUN.append(1)
v._seed_btn_clicked()
v._seed_run = _run0
check("red button with a series open: it is confirmed first, then the run",
      sid2 is not None and v._seed_ser_open is None and RUN
      and v._seed_sers_get().count(sid2) == 3, (sid2, RUN))
v._seed_state = "placing"
# the run passes the series to the shell
GOT = {}
v._ct_mode_shell = lambda: SimpleNamespace(
    coronary_seed_trace=lambda viewer, pts, groups=None, series=None:
    GOT.update(pts=pts, groups=groups, series=series) or {"lines": 1})
v._seed_run()
check("Yes: coronary_seed_trace gets the points, groups and the series",
      GOT.get("series") and GOT["series"][0]["idx"] == [0, 1, 2]
      and len(GOT["series"]) == 2 and GOT["series"][1]["idx"] == [4, 5, 6]
      and len(GOT["pts"]) == 7, GOT.get("series"))
check("… done: the points and series cleared",
      not v._seed_pts_get() and not v._seed_sers_get())
# an old-style shell (no series argument) still works without a series
v._seed_state = "placing"
v._seed_group = "LAD"
SHIFT["on"] = False
click("B", A_[0])
v._ct_mode_shell = lambda: SimpleNamespace(
    coronary_seed_trace=lambda viewer, pts, groups=None: {"lines": 1})
v._seed_run()
check("single points only: no series argument passed",
      not v._seed_pts_get())

# Center Correction (user 2026-12-16): ON, no keyboard focus (Space never
# toggles it), and a point set is on its lumen centre at once
from PyQt6.QtCore import Qt  # noqa: E402

cb = v._cpr_recentre_btn
check("Center Correction on, the switch takes no keyboard focus",
      v._cc_on() and cb.isChecked()
      and cb.focusPolicy() == Qt.FocusPolicy.NoFocus)
v._seed_state = "placing"
v._seed_group = "LAD"
SHIFT["on"] = False
click("B", pc - 9.0 * u + 1.0 * w_)          # 1 mm off the vessel's axis
P = v._seed_pts_get()[-1]
s_ = float((P - pc) @ u)
off_ = float(np.linalg.norm((P - pc) - s_ * u))
check("a click 1 mm off the axis: the point set on the lumen centre",
      off_ < 0.35 and abs(s_ + 9.0) < 1.0, (round(s_, 2), round(off_, 2)))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
