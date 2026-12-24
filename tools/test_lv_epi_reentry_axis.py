"""LV Epi re-entry (both CT viewers, VTK + pygfx):

1. Entering Epi with NO traced border drops any axis / apex left from an
   earlier Draw, so the entry goes to 'align' like a fresh one (image NOT
   changed, trace starts only with Draw) and Draw seeds the axis from the
   CURRENT common apex + MV centre. Before, the leftover axis stayed on the OLD
   MV centre after the MV was re-done.
2. Draw while already in the trace ('contour') re-enters the contour; it no
   longer calls _lv_start_trace, which read that as UNDO → ready (apex
   cleared), so Draw had to be pressed twice and the dialog came back.
3. The base-cut line is placed at the WORLD base level (it floated above the
   LA when the kept view was not centred on the apex).
4. Mac: Exit before tracing resets in place (no frame / camera reset).
5. Mac: the Epi HU補正 band is drawn thicker / more opaque than the old thin
   1.2 px DotLine.

The viewers need VTK / pygfx (not in the sandbox), so the methods are pulled
out with AST and run on a small stand-in object.
"""
import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from multi_dicomviewer.core import lv_axis  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


class _Btn:
    def __init__(self, box):
        self.box, self._cb = box, []

    @property
    def clicked(self):
        btn = self

        class _Sig:
            def connect(self, f):
                btn._cb.append(f)
        return _Sig()


class _Box:
    """QMessageBox stand-in: exec() 'clicks' the Draw (AcceptRole) button."""
    class Icon:
        Information = 0

    class ButtonRole:
        AcceptRole = 0

    class StandardButton:
        Cancel = 1

    def __init__(self, *a):
        self._draw = None

    def setWindowTitle(self, *a): pass
    def setIcon(self, *a): pass
    def setText(self, *a): pass

    def addButton(self, *a):
        b = _Btn(self)
        if self._draw is None:
            self._draw = b
        return b

    def exec(self):
        for f in self._draw._cb:
            f()

    def clickedButton(self):
        return self._draw


class _Timer:
    @staticmethod
    def singleShot(*a):
        pass


class _Model:
    def __init__(self):
        self.epi_contours, self.epi_planes = [], {}
        self.endo_contours, self.endo_planes = [], {}
        self.epi_axis = self.endo_axis = self.axis = None
        self.epi_apex = self.endo_apex = None
        self.n_planes = 8

    def set_apex_point(self, which, p):
        setattr(self, which + "_apex", None if p is None else np.asarray(p, float))

    def _axis_for(self, which):
        return self.epi_axis if which == "epi" else self.endo_axis


def methods(fn, names):
    src = (ROOT / "multi_dicomviewer" / "viewers" / fn).read_text(encoding="utf-8")
    tree = ast.parse(src)
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names \
                and node.name not in out:
            mod = ast.Module(body=[node], type_ignores=[])
            ns = {"np": np, "t": t, "QTimer": _Timer}
            exec(compile(mod, fn, "exec"), ns)
            out[node.name] = ns[node.name]
    return src, out


NAMES = ("_lv_pass_has_border", "_lv_drop_pass_axis",
         "_lv_long_axis_from_apex", "_lv_epi_draw",
         "_lv_apply_common_apex_to_pass", "_lv_epi_auto_draw",
         "_lv_shift_keep_level", "_lv_epi_radial0", "_lv_head_dir",
         "_lv_head_radial")

import types  # noqa: E402
qtw = types.ModuleType("PyQt6.QtWidgets")
qtw.QMessageBox = _Box
import PyQt6  # noqa: E402,F401
sys.modules["PyQt6.QtWidgets"] = qtw            # only the stubs above use it

for fn in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src, M = methods(fn, NAMES)
    check(f"{fn}: helpers present", set(M) == set(NAMES), str(sorted(M)))

    class V:
        pass
    for k, f in M.items():
        setattr(V, k, f)
    v = V()
    apex = np.array([0.0, 0.0, 0.0])
    old_mv, new_mv = np.array([0.0, 0.0, 80.0]), np.array([20.0, 0.0, 80.0])
    v._lv_apex = apex
    v._lvv = None
    v._lv_valves = {"mitral": (old_mv, np.array([0, 0, 1.0]), 15.0)}
    v._lv = {"model": _Model(), "phase": "contour", "pass": "epi"}
    v._lv_sync_buttons = v._lv_update_text = v._lv_show_plane =         v._lv_redraw_all = v._reset_pointer_state = lambda *a: None
    v._lv_up_ref = None
    v.pane = None
    m = v._lv["model"]
    m.epi_axis = m.axis = "old-axis"
    m.epi_apex = apex
    v._lv_drop_pass_axis("epi")
    check(f"{fn}: untraced entry drops the leftover Epi axis + apex",
          m.epi_axis is None and m.axis is None and m.epi_apex is None)
    v._lv_valves["mitral"] = (new_mv, np.array([0, 0, 1.0]), 15.0)   # MV re-done
    ax = v._lv_long_axis_from_apex(apex)
    want = (new_mv - apex) / np.linalg.norm(new_mv - apex)
    check(f"{fn}: Draw's axis = apex → NEW MV centre",
          np.allclose(ax[0], want), f"{ax[0]}")
    check(f"{fn}: no border → has_border False",
          not v._lv_pass_has_border("epi"))
    v._lv["model"].epi_planes = {0: [1]}
    check(f"{fn}: traced border → has_border True", v._lv_pass_has_border("epi"))
    v._lv["model"].epi_planes = {}

    # Select-pass: the refresh runs (when no border) BEFORE the axis is used.
    fsrc = ast.get_source_segment(src, next(
        n for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "_lv_select_pass"))
    i_ref = fsrc.find("self._lv_drop_pass_axis(which)")
    i_ax = fsrc.find("ax = m._axis_for(which)")
    check(f"{fn}: untraced Epi/Endo entry drops the axis before using it",
          0 <= i_ref < i_ax and "_lv_pass_has_border(which)" in fsrc)

    # Draw while already tracing → enter contour, NOT _lv_start_trace (UNDO).
    calls = []
    v._lv_current_submode = lambda: "epi"
    v.window = lambda: None
    v._lv_enter_contour = lambda: calls.append("enter")
    v._lv_start_trace = lambda: calls.append("start")
    v._lv_update_submode_ui = lambda: None
    v._lv_mvaov_on = lambda: False
    v._lv_sync_buttons = v._lv_update_text = v._lv_show_plane = \
        v._lv_redraw_all = v._reset_pointer_state = lambda *a: None
    v._ps = {}

    class _Cam:
        def SetParallelScale(self, *a): pass

    class _Ren:
        def GetActiveCamera(self): return _Cam()

    class _P:
        ren = _Ren()

        def render(self): pass
    v.pane = {"A": _P(), "B": _P()}
    v._lv["phase"] = "contour"
    v._lv["sax"] = None
    v._lv_epi_draw()
    check(f"{fn}: Draw in 'contour' re-enters the trace (no UNDO)",
          calls == ["enter"], str(calls))
    check(f"{fn}: Draw keeps the Epi apex", v._lv["model"].epi_apex is not None)
    calls.clear()
    v._lv["phase"] = "ready"
    v._lv_epi_draw()
    check(f"{fn}: Draw in 'ready' still starts the trace", calls == ["start"],
          str(calls))

    # (user 2026-12-04) Epi chosen with no Epi border → Draw at once, no
    # dialog; with a border / already armed → nothing
    execs = []
    _ex0 = _Box.exec
    _Box.exec = lambda self: (execs.append(1), _ex0(self))[1]
    calls.clear()
    v._lv["phase"] = "ready"
    v._lv_epi_armed = False
    v._lv_epi_auto_draw()
    check(f"{fn}: Epi chosen, no border → the trace starts, no dialog",
          calls == ["start"] and not execs and v._lv_epi_armed,
          (calls, execs))
    calls.clear()
    v._lv_epi_auto_draw()
    check(f"{fn}: already armed → no second start", calls == [], calls)
    v._lv_epi_armed = False
    v._lv["model"].epi_planes = {0: [1]}
    v._lv_epi_auto_draw()
    check(f"{fn}: with an Epi border → no auto Draw", calls == [], calls)
    v._lv["model"].epi_planes = {}
    _Box.exec = _ex0
    sel = ast.get_source_segment(src, next(
        n for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "_lv_select_submode"))
    check(f"{fn}: choosing Epi calls the auto Draw",
          "self._lv_epi_auto_draw()" in sel)

    # (user 2026-12-04) Shift while dragging an Epi point on the long axis:
    # only left / right in its own section (the along-axis level kept)
    class _Ax:
        axis = np.array([0.0, 0.0, 2.0])         # (not unit on purpose)
    _sv = m.epi_axis
    m.epi_axis = _Ax()
    P0 = np.array([10.0, 0.0, 30.0])
    Pm = np.array([14.0, 1.0, 36.0])             # the mouse moved up too
    ep = {"_lv": (0, "epi")}
    v._meas_ortho = True
    Pk = v._lv_shift_keep_level(Pm, P0, ep)
    check(f"{fn}: Shift → the level kept, only sideways",
          np.allclose(Pk, [14.0, 1.0, 30.0]), Pk)
    v._meas_ortho = False
    check(f"{fn}: no Shift → free as before",
          np.allclose(v._lv_shift_keep_level(Pm, P0, ep), Pm))
    v._meas_ortho = True
    check(f"{fn}: Shift on an Endo point → unchanged (Epi only)",
          np.allclose(v._lv_shift_keep_level(Pm, P0, {"_lv": (0, "endo")}),
                      Pm))
    v._meas_ortho = False
    m.epi_axis = _sv
    check(f"{fn}: the drag applies it after the apex lock",
          "self._lv_shift_keep_level(" in src)

for fn in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer/viewers" / fn).read_text(encoding="utf-8")
    # (user 2026-12-14) the basal yellow line is no longer drawn at all
    # (Endo / Epi: with the MV-AoV point both basal ends run into the point)
    check(f"{fn}: no basal yellow line (base-cut) drawn",
          "rng = (lv[\"model\"].along_range(\"endo\")" not in src
          and "no longer drawn (Endo / Epi)" in src)

pg = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(encoding="utf-8")
body = ast.get_source_segment(pg, next(
    n for n in ast.walk(ast.parse(pg))
    if isinstance(n, ast.FunctionDef) and n.name == "_lv_reset_untraced"))
check("Mac Exit before tracing: in-place reset, view untouched",
      '"phase": "align"' in body and "_init_frames" not in body
      and "reset_cam" not in body and "_lv_apply_view_free()" in body)
i = pg.find("_ebands = v._lv_epi_band_2d(key)")
seg = pg[i:i + 700]
check("Mac Epi band: thicker + more opaque dashes (orange)",
      # (alpha 230 at the Epi line's transparency since 2026-12-24)
      "QColor(255, 140, 0, v._lv_band_alpha(230)), 2.2)" in seg
      and "PenStyle.DotLine" not in seg)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
