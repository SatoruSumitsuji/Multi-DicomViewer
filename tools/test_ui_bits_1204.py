# -*- coding: utf-8 -*-
"""(user 2026-12-04)
* Auto-Track: 「AutoTrack描画停止・計算継続」 checkbox above 停止 — checked,
  the trace is no longer drawn (no pause) and runs on to its end;
* Blood/Endo: its first image gets Spin= on the left pane;
* the Epi row: Draw, Save, Load, Exit first; Fit MV hidden;
* 壁厚短軸 stands LEFT of 壁厚3D wherever both are shown;
* the AoRoute点 set: no note — the LMend / No-LM window next (12-15).
Fake HOME, no dialogs.

    python tools/test_ui_bits_1204.py
"""
import os
import re
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
infos = []
QMessageBox.information = staticmethod(lambda *a, **k: infos.append(a))
QMessageBox.warning = staticmethod(lambda *a, **k: None)

from multi_dicomviewer.ui.autotrack_progress import AutoTrackProgress  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


VSRC = (ROOT / "multi_dicomviewer/viewers/ct_viewer.py").read_text("utf-8")
MSRC = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text("utf-8")
CSRC = (ROOT / "multi_dicomviewer/viewers/cpr_mixin.py").read_text("utf-8")

# ---- 1. Auto-Track: 描画停止・計算継続 ----------------------------------------
with AutoTrackProgress(None, draw_toggle=True) as pg:
    box = pg._stop_box
    chk = pg._draw_chk
    check("the checkbox is shown with the 停止 button",
          chk is not None and box is not None and pg._stop_btn is not None)
    lay = box.layout()
    check("… above 停止", lay.indexOf(chk) < lay.indexOf(pg._stop_btn))
    check("unchecked: drawing goes on", not pg.draw_off())
    chk.setChecked(True)
    check("checked: drawing stops (draw_off)", pg.draw_off())
check("closed with the run", pg._stop_box is None and not pg.draw_off())
with AutoTrackProgress(None) as pg2:
    check("other runs (一括 etc.): no checkbox", pg2._draw_chk is None
          and not pg2.draw_off())
# (2026-12-31: 端点の追加(Auto) runs quiet — no box, nothing drawn —
# test_cpr_autotrack_quiet; every other Auto-Track run has the box)
check("the Auto-Track run asks for it, and skips drawing when checked",
      "draw_toggle=not quiet" in CSRC and "pg.draw_off()" in CSRC)

# ---- 2. Blood/Endo: Spin= on the left pane ----------------------------------
for nm, src in (("ct_viewer", VSRC), ("ct_viewer_pygfx", MSRC)):
    i = src.find('elif sm == "blood":')
    seg = src[i:i + 900]
    check(f"{nm}: Blood/Endo entry runs Spin= on its first image",
          "QTimer.singleShot(0, self._lvv_spin_left)" in seg)
    j = src.find("def _lvv_spin_left")
    check(f"{nm}: … on the LEFT pane (A)",
          j > 0 and '_spin_eq_snap_pane("A")' in src[j:j + 700])


class SpinStub(CPRMixin):
    pass


ns = {}
fsrc = VSRC[VSRC.find("    def _lvv_spin_left"):]
fsrc = fsrc[:fsrc.find("\n    def ", 10)]
exec("import numpy as np\n" + "\n".join(
    ln[4:] for ln in fsrc.splitlines()), ns)
calls = []
s = SpinStub()
s._lvv = {"step": "ready"}
s._spin_eq_foot_dir = lambda k: (0.0, -1.0)
s._spin_eq_snap_pane = lambda k: calls.append(k) or True
s._spin_eq_refresh = lambda keys: calls.append(("refresh", tuple(keys)))
ns["_lvv_spin_left"](s)
check("Spin= rolled pane A and redrew it",
      calls == ["A", ("refresh", ("A",))], calls)
calls.clear()
s._lvv = None
ns["_lvv_spin_left"](s)
check("… nothing once Blood/Endo is gone", calls == [], calls)

# ---- 3. the Epi row: Draw, Save, Load, Exit; Fit MV hidden --------------------
for nm, src in (("ct_viewer", VSRC), ("ct_viewer_pygfx", MSRC)):
    m = re.search(r"for b in \(self\._lv_epi_draw_btn, (.*?)\):\s*\n\s*r2t\.addWidget",
                  src, re.S)
    names = re.findall(r"self\.(_lv_\w+_btn)", "self._lv_epi_draw_btn, "
                       + (m.group(1) if m else ""))
    # (2026-12-08: Copy Ref Epi Data sits with Load — Load / Copy Ref;
    # 2026-12-23: テンプレート after Copy Ref — the other way to start an Epi;
    # 2026-12-25: AutoTrack after テンプレート — extends the Epi trace)
    check(f"{nm}: Epi row starts Draw, Save, Load, Copy Ref, テンプレート, "
          f"AutoTrack, Exit",
          names[:7] == ["_lv_epi_draw_btn", "_lv_save_btn", "_lv_load_btn",
                        "_lv_copyref_btn", "_lv_tpl_btn", "_lv_at_btn",
                        "_lv_exit_btn"],
          names)
    check(f"{nm}: Fit MV not in the row's list, hidden",
          "_lv_fit_mv_btn" not in names
          and "self._lv_fit_mv_btn.setVisible(False)" in src)
    # (user 2026-12-25) テンプレート hidden — built, its code kept
    check(f"{nm}: テンプレート hidden on the Epi row",
          "self._lv_tpl_btn.setVisible(False)" in src)

# ---- 4. 壁厚短軸 left of 壁厚3D ------------------------------------------------
for nm, src in (("ct_viewer", VSRC), ("ct_viewer_pygfx", MSRC)):
    for pre in ("terr", "ctlv", "lvv"):
        a = src.find(f"addWidget(self._{pre}_thicksax_btn)")
        b = src.find(f"addWidget(self._{pre}_thick3d_btn)")
        check(f"{nm}: {pre}: 壁厚短軸 LEFT of 壁厚3D", 0 < a < b, (a, b))

# ---- 5. the AoRoute点 set: no note, the LMend window asked (12-15) -----------


class AoStub(CPRMixin):
    def __init__(self):
        self._root = None
        self.hints = []

    def _coro_ao_root(self):
        return self._root

    def _ct_mode_shell(self):
        return None

    def _coro_ao_sync_btn(self):
        pass

    def _cpr_autotrack_hint(self, m):
        self.hints.append(m)

    def _refresh(self):
        pass

    def window(self):
        return None


a = AoStub()
asked = []
a._coro_lmend_require = lambda: asked.append(1)
infos.clear()
a._coro_ao_set((1.0, 2.0, 3.0))
for _ in range(3):
    QApplication.processEvents()
check("first AoRoute点: no 「AoRoute点が設定されました」 note",
      infos == [], infos)
check("… the LMend / No-LM window asked next (once)", asked == [1], asked)
a._coro_ao_then = a._coro_lmend_require          # (the CPR線設定 entry)
asked.clear()
a._coro_ao_set((4.0, 5.0, 6.0))
for _ in range(3):
    QApplication.processEvents()
check("entry waiting with it: asked once, not twice", asked == [1], asked)

# ---- 6. CPR line setting: a right-pane Rotate / Paging drag redraws the
#         left pane only on release ------------------------------------------


class DragStub(CPRMixin):
    def __init__(self):
        self._cpr = None
        self._coronary_mode = True
        self._mode = "3D"
        self._vr_on = {"A": False, "B": False}


d = DragStub()
check("CPR line setting, right pane Rotate: the left pane held",
      d._cpr_defer_left("B", "ROTATE") and d._left_deferred)
check("… Paging too", DragStub()._cpr_defer_left("B", "PAGING"))
check("… not Zoom (single-pane already) / Move",
      not DragStub()._cpr_defer_left("B", "ZOOM")
      and not DragStub()._cpr_defer_left("B", "MOVE"))
check("… not a drag on the LEFT pane",
      not DragStub()._cpr_defer_left("A", "ROTATE"))
d2 = DragStub()
d2._cpr = {"cl": None}
check("… not with a short axis open", not d2._cpr_defer_left("B", "ROTATE"))
d3 = DragStub()
d3._coronary_mode = False
check("… not outside a CPR session", not d3._cpr_defer_left("B", "PAGING"))
d3._coronary_mpr_pending = True
check("… Draw armed counts as CPR line setting",
      d3._cpr_defer_left("B", "PAGING"))
for nm, src in (("ct_viewer", VSRC), ("ct_viewer_pygfx", MSRC)):
    i = src.find("    def _drag(self, which")
    seg = src[i:src.find("\n    def ", i + 10)]
    check(f"{nm}: the drag skips the left pane while deferred",
          "self._cpr_defer_left(which, t)" in seg and 'only_pane = "B"' in seg)
    j = src.find("    def _gesture_commit")
    seg = src[j:src.find("\n    def ", j + 10)]
    check(f"{nm}: … and redraws it on release",
          '_left_deferred' in seg and "self._refresh()" in seg)

# ---- 7. LV Clear: what it removes / keeps, on hover -------------------------
import json  # noqa: E402

EN = json.loads((ROOT / "multi_dicomviewer/resources/i18n/en.json")
                .read_text("utf-8"))
for nm, src in (("ct_viewer", VSRC), ("ct_viewer_pygfx", MSRC)):
    i = src.find("self._lv_redo_btn.setHelpToolTip(t(")
    seg = src[i:i + 900]
    check(f"{nm}: Clear's hover text says what goes and what stays",
          i > 0 and "消えるもの" in seg and "残るもの" in seg)
k = next((x for x in EN if x.startswith("クリア：この Epi")), None)
check("… translated (en)", k is not None and "Removed" in EN[k]
      and "Kept" in EN[k])

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
