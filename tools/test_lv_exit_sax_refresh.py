"""Epi Exit from SAX (user 2026-12-05): leaving the short axis restores the
pane's frame AND re-slices it at once, so the image and the red Epi region
are on the same (long-axis) plane as the Epi line. Before, the Exit / Clear
paths only restored the frame: the pane kept the short-axis image + red
region under the new Epi line (a ズレ until Blood/Endo refreshed it).

Both CT viewers (VTK + pygfx); the method is pulled out with AST and run on
a stand-in object.

    python tools/test_lv_exit_sax_refresh.py
"""
import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def method(src, name):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            mod = ast.Module(body=[node], type_ignores=[])
            ns = {"np": np}
            exec(compile(mod, name, "exec"), ns)
            return ns[name]
    raise KeyError(name)


class _Btn:
    def __init__(self):
        self.checked = True

    def setChecked(self, on):
        self.checked = on


class _Model:
    axis = None

    def _axis_for(self, which):
        return "axis-" + str(which)


class Viewer:
    def __init__(self):
        sax_frame = (np.eye(3)[0], np.eye(3)[1], np.eye(3)[2])
        long_frame = (np.eye(3)[2], np.eye(3)[0], np.eye(3)[1])
        self._frame = {"A": sax_frame}
        self._pc = {"A": np.zeros(3)}
        self._cross_ang = {"A": 0.0}
        self._thick = {"A": 0.0}
        self._lv = {"sax_pane": "A", "pass": "epi", "model": _Model(),
                    "sax": {"level": 10.0},
                    "sax_saved": (long_frame, np.ones(3), 30.0, 5.0)}
        self._lv_sax_btn = _Btn()
        self.refreshed_with = []
        self.long_frame = long_frame

    def _refresh(self, *a, **k):
        # what the pane is re-sliced on at that moment
        self.refreshed_with.append(tuple(np.asarray(x).copy()
                                         for x in self._frame["A"]))


for name in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer/viewers" / name).read_text("utf-8")
    fn = method(src, "_lv_leave_sax")
    v = Viewer()
    fn(v)
    check(f"{name}: leaving SAX re-slices the pane",
          len(v.refreshed_with) == 1, v.refreshed_with)
    check(f"{name}: … on the RESTORED long-axis frame (image + red region "
          "follow the Epi line)",
          v.refreshed_with and all(np.allclose(a, b) for a, b in
                                   zip(v.refreshed_with[-1], v.long_frame)))
    check(f"{name}: SAX state cleared, SAX button off",
          v._lv["sax"] is None and v._lv["sax_saved"] is None
          and not v._lv_sax_btn.checked)
    # Epi re-click Exit and the Exit dialog path both go through it
    n = src.count("self._lv_leave_sax()\n")
    check(f"{name}: the Exit paths leave SAX through it", n >= 2, n)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
