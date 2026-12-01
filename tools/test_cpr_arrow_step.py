# -*- coding: utf-8 -*-
"""← / → step the short-axis seek bar one section (user 2026-12-01: a fast
move is a drag). Left / right as seen on the bar — also after Reverse —,
the arrow's tool action is skipped then; ↑ / ↓, and no short-axis open,
keep driving the tool as before.

    python tools/test_cpr_arrow_step.py
"""
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication, QSlider  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402
from multi_dicomviewer.viewers.ct_viewer import CTViewer  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


N = 100


def make(rev, idx):
    o = SimpleNamespace(_cpr={"reversed": rev, "idx": idx,
                              "cl": SimpleNamespace(n=N)})
    for nm in ("_cpr_arrow_step", "_cpr_set_index", "_cpr_disp"):
        setattr(o, nm, getattr(CPRMixin, nm).__get__(o))
    o._cpr_sync_bar = o._cpr_center_map_on_current = o._refresh = lambda: None
    o._cpr_overlay_refresh = lambda *a, **k: None
    o.cpr_index_changed = SimpleNamespace(emit=lambda d: None)
    sl = QSlider(Qt.Orientation.Horizontal)
    sl.setRange(0, N - 1)
    sl.setValue(N - 1 - idx if rev else idx)
    sl.valueChanged.connect(lambda d: o._cpr_set_index(d))
    o._cpr_slider = sl
    return o


for rev in (False, True):
    tag = "reversed" if rev else "normal"
    o = make(rev, 40)
    p0 = o._cpr_slider.value()
    i0 = o._cpr["idx"]
    claimed = o._cpr_arrow_step("right")
    check(f"{tag}: → claimed, bar one step right",
          claimed and o._cpr_slider.value() == p0 + 1)
    check(f"{tag}: … one section along the centreline",
          abs(o._cpr["idx"] - i0) == 1, (i0, o._cpr["idx"]))
    o._cpr_arrow_step("left")
    o._cpr_arrow_step("left")
    check(f"{tag}: then ← ← → one left of the start", o._cpr_slider.value() == p0 - 1)
    check(f"{tag}: ↑ / ↓ not claimed (tool keeps them)",
          not o._cpr_arrow_step("up") and not o._cpr_arrow_step("down"))
o = make(False, 0)
o._cpr_arrow_step("left")
check("at the left end: stays at 0", o._cpr_slider.value() == 0
      and o._cpr["idx"] == 0)
o._cpr = None
check("no short-axis: ← not claimed", not o._cpr_arrow_step("left"))

# _key_arrow: ←/→ go to the bar (tool skipped) with a short-axis open
h = SimpleNamespace(_image=object(), _active_pane="A", _tool="MOVE",
                    _cpr={"idx": 0}, dragged=[], stepped=[])
h._cpr_arrow_step = lambda d: (h.stepped.append(d) or True) \
    if h._cpr is not None and d in ("left", "right") else False
h._drag = lambda *a, **k: h.dragged.append(a)
h._lv_sax_active = lambda: False
h._mode = "3D"
ka = types.MethodType(CTViewer._key_arrow, h)
ka("right")
check("viewer: → with a short-axis → the bar, no Move",
      h.stepped == ["right"] and not h.dragged, (h.stepped, h.dragged))
ka("up")
check("viewer: ↑ still drives the tool (Move)", len(h.dragged) == 1)
h._cpr = None
ka("left")
check("viewer: no short-axis → ← is the tool (Move) as before",
      len(h.dragged) == 2 and h.stepped == ["right"])
src = (ROOT / "multi_dicomviewer/viewers/ct_viewer_pygfx.py").read_text(
    encoding="utf-8")
check("pygfx: _key_arrow routes ←/→ to the bar too",
      "if self._cpr_arrow_step(direction):" in src)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
