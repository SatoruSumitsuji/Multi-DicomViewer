# -*- coding: utf-8 -*-
"""Territory bar (user 2026-12-16): the order is Load, Save, VR書き出し,
LV-Blood, 壁厚短軸, 壁厚3D, then a new 壁厚 opacity slider — right end = the
heat map fully opaque (the territory colours under it hidden), left end =
fully transparent (the territory colours fully seen).

- both viewers (Windows VTK / Mac pygfx) build the row in that order
- the slider stores 0…1 per viewer and repaints the heat map
- Windows: the heat map's LUT alpha follows it, and it is drawn ABOVE the
  territory tint (z 0.12 > 0.11)
- Mac: the 壁厚 RGBA alpha follows it and the territory tint is now painted
  UNDER the heat map (it was over it)

    python tools/test_terr_thick_alpha.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QHBoxLayout, QWidget  # noqa: E402

from multi_dicomviewer.viewers.ct_mode_bar import CTModeBarMixin  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


root = Path(__file__).resolve().parents[1] / "multi_dicomviewer" / "viewers"

# ---- 1. order of the Territory bar (both viewers) -------------------------
ORDER = ("self._ct_terr_bar_file_buttons(row)",
         "row.addWidget(self._terr_export_btn)",
         "row.addWidget(self._terr_blood_btn)",
         "row.addWidget(self._terr_thicksax_btn)",
         "row.addWidget(self._terr_thick3d_btn)",
         "self._ct_terr_bar_thick_slider(row)",
         "row.addStretch(1)")
for fn in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (root / fn).read_text(encoding="utf-8")
    i = src.index("def _build_terr_bar(")
    j = src.index("\n    def ", i + 10)
    body = src[i:j]
    pos = [body.find(s) for s in ORDER]
    check(f"{fn}: every Territory item present once",
          all(p >= 0 for p in pos)
          and all(body.count(s) == 1 for s in ORDER), str(pos))
    check(f"{fn}: order Load/Save, VR書き出し, LV-Blood, 壁厚短軸, 壁厚3D, slider",
          pos == sorted(pos), str(pos))

# Mac: the territory tint is painted before (under) the 壁厚 heat map.
src = (root / "ct_viewer_pygfx.py").read_text(encoding="utf-8")
a = src.index("terr = v._terr_img.get(key)")
b = src.index("thick = v._lvv_thick_img.get(key)")
check("pygfx: territory tint painted UNDER the 壁厚 heat map", a < b)
# Windows: the heat map actor sits above the territory tint actor.
wsrc = (root / "ct_viewer.py").read_text(encoding="utf-8")
check("vtk: actor_thick z 0.12 over actor_terr z 0.11",
      "self.actor_thick.SetPosition(0.0, 0.0, 0.12)" in wsrc
      and "self.actor_terr.SetPosition(0.0, 0.0, 0.11)" in wsrc)
check("vtk: the 0.6 hard-coded heat-map alpha is gone",
      "_wall_thickness_lut(thr, 0.6)" not in wsrc)

# ---- 2. the slider on a stand-in viewer -----------------------------------
app = QApplication.instance() or QApplication(sys.argv)


class Stub(CTModeBarMixin):
    _THICK_ALPHA_DEFAULT = 0.6

    def __init__(self):
        self.applied = []

    def _lvv_thick_alpha_apply(self):
        self.applied.append(self._lvv_thick_alpha())


s = Stub()
host = QWidget()
row = QHBoxLayout(host)
s._ct_terr_bar_thick_slider(row)
sl = s._terr_thick_alpha_slider
check("slider starts at the viewer's default (60 %)", sl.value() == 60,
      str(sl.value()))
check("slider range 0…100", (sl.minimum(), sl.maximum()) == (0, 100))
sl.setValue(100)
check("right end → opacity 1.0, heat map repainted",
      s._lvv_thick_alpha() == 1.0 and s.applied[-1:] == [1.0], str(s.applied))
sl.setValue(0)
check("left end → opacity 0.0, heat map repainted",
      s._lvv_thick_alpha() == 0.0 and s.applied[-1:] == [0.0], str(s.applied))
# greyed out unless 壁厚短軸 / 壁厚3D is on (user 2026-12-16)
check("no 壁厚 on: the slider + its label greyed out",
      not sl.isEnabled() and not s._terr_thick_alpha_lbl.isEnabled())
for _m in ("sax", "3d"):
    s._lvv_thick_mode = _m
    s._terr_thick_alpha_sync()
    check(f"壁厚 {_m} on: the slider usable", sl.isEnabled()
          and s._terr_thick_alpha_lbl.isEnabled())
s._lvv_thick_mode = None
s._terr_thick_alpha_sync()
check("壁厚 off again: greyed out", not sl.isEnabled())
_mb = open(os.path.join(str(root),
                        "ct_mode_bar.py"), encoding="utf-8").read()
_bs = _mb[_mb.index("def _terr_btn_states"):]
_bs = _bs[:_bs.index("\n    def ", 10)]
check("every 壁厚 button update (_terr_btn_states) syncs the slider",
      _bs.count("self._terr_thick_alpha_sync()") == 2)
s2 = Stub()
s2._THICK_ALPHA_DEFAULT = 0.55
check("default per viewer class (Mac 0.55)", s2._lvv_thick_alpha() == 0.55)

# ---- 3. Windows: LUT alpha follows the slider ----------------------------
try:
    from multi_dicomviewer.viewers import ct_viewer as cv
    have_vtk = True
except Exception:                                    # noqa: BLE001
    have_vtk = False
if have_vtk:
    class Colors:
        def __init__(self):
            self.lut = None
            self.mod = 0

        def SetLookupTable(self, lut):
            self.lut = lut

        def Modified(self):
            self.mod += 1

    class Pane:
        def __init__(self):
            self.colors_thick = Colors()
            self.renders = 0

        def render(self):
            self.renders += 1

    class W:
        pass

    for nm in ("_lvv_thick_alpha_apply", "_wall_thresholds",
               "_THICK_ALPHA_DEFAULT"):
        setattr(W, nm, cv.CTViewer.__dict__[nm])
    W._lvv_thick_alpha = CTModeBarMixin._lvv_thick_alpha
    w = W()
    w.pane = {"A": Pane(), "B": Pane()}
    w._lvv_thick_mode = None
    w._lvv_thick_vol = None
    w._lvv_thick_alpha_v = 1.0
    w._lvv_thick_alpha_apply()
    check("vtk: no heat map → slider repaints nothing",
          w.pane["A"].renders == 0)
    w._lvv_thick_mode = "3d"
    w._lvv_thick_vol = object()
    for want in (1.0, 0.0, 0.3):
        w._lvv_thick_alpha_v = want
        w._lvv_thick_alpha_apply()
        lut = w.pane["A"].colors_thick.lut
        rgba = [0.0] * 4
        lut.GetTableValue(lut.GetNumberOfTableValues() // 3, rgba)
        check(f"vtk: heat-map LUT alpha = {want}",
              abs(rgba[3] - want) < 0.005   # 8-bit LUT
              and w.pane["B"].colors_thick.lut is lut, str(rgba))
    check("vtk: both panes repainted", w.pane["A"].renders == 3
          and w.pane["B"].renders == 3)
    check("vtk: default alpha unchanged (0.6)",
          cv.CTViewer._THICK_ALPHA_DEFAULT == 0.6)
else:
    print("SKIP vtk part (no vtkmodules)")

# ---- 4. Mac: the 壁厚 RGBA alpha follows the slider ----------------------
try:
    from multi_dicomviewer.viewers import ct_viewer_pygfx as cp
    have_gfx = True
except Exception:                                    # noqa: BLE001
    have_gfx = False
if have_gfx:
    import numpy as np
    mm = np.full((2, 2), 6.0, np.float32)
    thr = [5.0, 7.0, 9.0]
    check("pygfx: alpha 1.0 → 255", int(cp._wall_rgba_from_mm(
        mm, thr, 1.0)[0, 0, 3]) == 255)
    check("pygfx: alpha 0.0 → 0", int(cp._wall_rgba_from_mm(
        mm, thr, 0.0)[0, 0, 3]) == 0)
    msrc = (root / "ct_viewer_pygfx.py").read_text(encoding="utf-8")
    check("pygfx: the wall RGBA uses the slider's alpha",
          "_wall_rgba_from_mm(mm, self._wall_thresholds(),\n"
          "                                      self._lvv_thick_alpha())"
          in msrc)
    check("pygfx: default alpha unchanged (0.55)",
          cp.CTViewer._THICK_ALPHA_DEFAULT == 0.55)
else:
    print("SKIP pygfx part (no pygfx)")

print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)
