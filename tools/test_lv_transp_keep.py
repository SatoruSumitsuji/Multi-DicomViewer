# -*- coding: utf-8 -*-
"""LV border transparency (user 2026-12-24): the Epi line's Change
Transparency (right-click) also changes the two orange lines of its HU補正
band — the three change together — a right-click on a band line changes all
three, and the transparency is kept on a plane step (every plane's Epi line).
「トレース透過度」 (user 2027-01-01): a slider right of SAX sets the same value
(the lines, the band, the candidate line being drawn) and follows the menu.
The 「トレース」 button is hidden (user 2027-01-01: not in use; a press turned
the Epi trace's clicks off — no 心基部心筋点 on the next plane).

Both CT viewers (VTK; pygfx where installed — the Mac venv); the context menu
never really opens (QMenu.exec answers the chosen %).

    python tools/test_lv_transp_keep.py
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
from multi_dicomviewer.core import lv_epi_template as et  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.ui.measure_style_menu import transp_to_alpha  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


for _n in ("question", "information", "warning"):
    setattr(QMessageBox, _n, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
MENU = {"pick": None, "n": 0}


def _exec(self, *a, **k):
    """Answer the menu with the action named MENU['pick'] (submenus too)."""
    MENU["n"] += 1

    def walk(menu):
        for act in menu.actions():
            if act.menu() is not None:
                hit = walk(act.menu())
                if hit is not None:
                    return hit
            elif act.text() == MENU["pick"]:
                return act
        return None
    return walk(self)


QMenu.exec = _exec

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
except Exception:                                        # noqa: BLE001
    VtkViewer = None
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxViewer
except Exception:                                        # noqa: BLE001
    GfxViewer = None

SHAPE = (120, 110, 110)
V_APEX = np.array([55.0, 55.0, 20.0])
V_DIR = np.array([0.0, -np.sin(np.radians(10)), np.cos(np.radians(10))])
V_POINT = V_APEX + 75.0 * V_DIR


def to_screen2d(v, pane, wx, wy):
    if hasattr(v, "_world_to_screen"):
        return v._world_to_screen(pane, wx, wy)
    return v._world_to_qt(pane, wx, wy)


def run(cls, tag):
    vol = np.full(SHAPE, -100.0, np.float32)
    s = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(1.0, 1.0),
                     cine_fps=None, window=800.0, level=200.0, slice_mm=1.0,
                     patient_basis=None, series_uid="1.2.3.transp")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.transp")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    v._lv_set_mvaov(V_POINT.copy(), apex=V_APEX.copy(), extra={"manual": True})
    ax_dir, r0 = v._lv_long_axis_from_apex(V_APEX)
    m0 = LVModel(n_planes=6)
    m0.set_axis_from_frame(V_APEX, ax_dir, r0, which="epi")
    m0.set_apex_point("epi", V_APEX)
    v._lvv_prompt = lambda *_a, **_k: None
    v._lv_apply_model(m0, sax=False)
    del v._lvv_prompt
    app.processEvents()
    m = v._lv["model"]
    pane = v._lv["pane"]
    angs = m.plane_angles()
    a = m.epi_axis
    for i in range(3):
        poly = et.plane_border(V_APEX, a.axis, a.radial0, V_POINT, angs[i],
                               {1: (45.0, 26.0), -1: (45.0, 24.0)})
        m.set_long_axis_contour(angs[i], poly, which="epi")
    v._lv_rebuild_measures()
    v._redraw_meas(pane)
    app.processEvents()

    def cur_line():
        i = v._lv["plane_idx"] % len(angs)
        return next(x for x in v._measures[pane] if x.get("_lv") == (i, "epi"))

    def epi_lines():
        return [x for x in v._measures[pane]
                if x.get("_lv") is not None and x["_lv"][1] == "epi"]

    bands = v._lv_epi_band_2d(pane)
    check(f"{tag}: the Epi line with its HU補正 band (2 lines), opaque",
          len(bands) >= 2 and cur_line().get("transp", 0) == 0
          and v._lv_band_alpha(200) == 200, f"{len(bands)} band lines")
    # right-click on the Epi line → Change Transparency 60 %
    q = cur_line()["pts"][4]
    sx, sy = to_screen2d(v, pane, q[0], q[1])
    MENU["pick"], MENU["n"] = "60 %", 0
    took = v._measure_right(pane, sx, sy)
    app.processEvents()
    want = round(200 * transp_to_alpha(60) / 255.0)
    check(f"{tag}: the line's 60 % → every Epi line and the band (the three)",
          took and MENU["n"] == 1 and v._lv_transp_of("epi") == 60
          and all(x.get("transp") == 60 for x in epi_lines())
          and v._lv_band_alpha(200) == want,
          f"band alpha {v._lv_band_alpha(200)} (want {want})")
    # F → the next plane: kept
    v.lv_nav_key("next")
    app.processEvents()
    check(f"{tag}: F → plane 2: its line still 60 %, the band too",
          v._lv["plane_idx"] == 1 and cur_line().get("transp") == 60
          and all(x.get("transp") == 60 for x in epi_lines())
          and v._lv_band_alpha(200) == want)
    v.lv_nav_key("next")
    app.processEvents()
    check(f"{tag}: F → plane 3: still 60 %",
          v._lv["plane_idx"] == 2 and cur_line().get("transp") == 60)
    # right-click on a band line → 20 % (the line too)
    bands = v._lv_epi_band_2d(pane)
    bc = bands[0]
    bq = bc[len(bc) // 2]
    sx, sy = to_screen2d(v, pane, bq[0], bq[1])
    hit = v._pick_measure(pane, sx, sy)
    MENU["pick"], MENU["n"] = "20 %", 0
    took = v._measure_right(pane, sx, sy)
    app.processEvents()
    check(f"{tag}: right-click on a band line → 20 % for the line and band",
          hit is None and took and MENU["n"] == 1
          and v._lv_transp_of("epi") == 20
          and cur_line().get("transp") == 20
          and v._lv_band_alpha(200) == round(200 * transp_to_alpha(20)
                                             / 255.0))
    v.lv_nav_key("prev")
    app.processEvents()
    check(f"{tag}: A → plane 2: 20 %", cur_line().get("transp") == 20)
    # far from everything → not handled, no menu
    MENU["n"] = 0
    took = v._measure_right(pane, 5.0, 5.0)
    app.processEvents()
    check(f"{tag}: a right-click away from the lines → not taken, no menu",
          not took and MENU["n"] == 0)
    # 「トレース透過度」 slider (user 2027-01-01)
    sl = v._lv_transp_sl
    lay = v._lv_grp_trace.layout()
    idx = [lay.indexOf(w) for w in (v._lv_sax_btn, v._lv_transp_lbl, sl,
                                    v._lv_transp_val)]
    check(f"{tag}: slider: in the trace group right of SAX (label, slider, %)",
          idx[0] >= 0 and idx[0] < idx[1] < idx[2] < idx[3]
          and v._lv_transp_lbl.text() == t("トレース透過度"), idx)
    check(f"{tag}: the 「トレース」 button is hidden (SAX / the slider not)",
          v._lv_trace_btn.isHidden() and not v._lv_sax_btn.isHidden()
          and not sl.isHidden())
    check(f"{tag}: slider: follows the menu's 20 %",
          sl.value() == 20 and v._lv_transp_val.text() == "20 %",
          (sl.value(), v._lv_transp_val.text()))
    sl.setValue(43)                       # → 45 (steps of 5)
    app.processEvents()
    want = round(200 * transp_to_alpha(45) / 255.0)
    check(f"{tag}: slider 45 % → every Epi line and the band",
          v._lv_transp_of("epi") == 45
          and all(x.get("transp") == 45 for x in epi_lines())
          and v._lv_band_alpha(200) == want
          and v._lv_transp_val.text() == "45 %",
          (v._lv_transp_of("epi"), v._lv_band_alpha(200)))
    v.lv_nav_key("next")
    app.processEvents()
    check(f"{tag}: F → kept (line + slider)",
          cur_line().get("transp") == 45 and sl.value() == 45)
    # the candidate line being drawn takes it too
    seen = []
    if hasattr(v.pane[pane], "meas_draft_mapper"):        # VTK
        cl = cur_line()
        p3 = [np.asarray(cl["pts3d"][k], float) for k in (2, 4, 6)]
        v._draft = {"type": "polyline", "pane": pane,
                    "pts": [v._world3d_to_out(pane, P) for P in p3],
                    "pts3d": p3}
        v._lv["target"] = "epi"
        v._redraw_meas(pane)
        app.processEvents()
        sc = v.pane[pane].meas_draft_mapper.GetInput().GetCellData() \
            .GetScalars()
        if sc is not None and sc.GetNumberOfTuples():
            seen = [sc.GetNumberOfComponents(),
                    int(sc.GetComponent(0, sc.GetNumberOfComponents() - 1))]
        v._draft = None
        check(f"{tag}: the candidate line (draft) drawn at 45 % (RGBA)",
              seen == [4, transp_to_alpha(45)], seen)
    else:                                                  # pygfx: source
        src = open(os.path.join(ROOT, "multi_dicomviewer", "viewers",
                                "ct_viewer_pygfx.py"), encoding="utf-8").read()
        check(f"{tag}: the candidate line (draft) pen at the transparency",
              "v._lv_transp_of(v._lv[\"target\"])" in src)
    v.close()


for cls, tag in ((VtkViewer, "VTK"), (GfxViewer, "pygfx")):
    if cls is None:
        print(f"SKIP {tag}: not installed here")
        continue
    run(cls, tag)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
