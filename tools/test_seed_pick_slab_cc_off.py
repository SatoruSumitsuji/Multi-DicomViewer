# -*- coding: utf-8 -*-
"""Draw Point with Center Correction OFF on a slab MIP (user 2026-12-16):
a point clicked on a vessel seen in the right pane (5 mm slab MIP) was
refused 「この点は内腔が選択されていません」 unless the crosshair was moved
onto the vessel first — with the switch off the click was taken ON the
plane, and the vessel seen in the MIP lies up to half the slab off it.

Now, switch off:
- a click whose plane point is in the lumen: taken as it is (unchanged)
- a click on a slab MIP with the vessel off the plane: the point keeps its
  in-plane position exactly, only its DEPTH goes to the lumen (the middle
  of the bright stretch on the line of sight, within half the slab)
- beyond the slab / on a thin MPR off the vessel / no lumen on the ray:
  still refused
- switch on: as before (found)
Synthetic CT, no patient data.

    python tools/test_seed_pick_slab_cc_off.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.viewers.cpr_mixin import CPRMixin  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


H = 0.4
N = (80, 80, 200)                                     # z, y, x
dims = (H, H, H)
zz, yy, xx = np.meshgrid(*(np.arange(n) * H for n in N), indexing="ij")
Y0, Z0 = 16.0, 16.0
vol = np.full(N, 0.0, np.float32)
vol[((yy - Y0) ** 2 + (zz - Z0) ** 2 <= 1.6 ** 2)
    & (xx >= 5.0) & (xx <= 70.0)] = 420.0


class Viewer:
    """A CT viewer stand-in: the plane z = *zp* (normal +z), slab *th*."""
    _seed_pick = CPRMixin._seed_pick
    _seed_lumen_ok = CPRMixin._seed_lumen_ok
    _cc_on = CPRMixin._cc_on
    _cc_point = CPRMixin._cc_point

    def __init__(self, P, th, cc):
        self._P = np.asarray(P, float)
        self._thick = {"B": th}
        self._vol = vol
        self._dims = dims
        self._cc_state = cc

    def _seed_raw(self, which, sx, sy):
        return self._P.copy()

    def _axes_for(self, which):
        return (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]),
                np.array([0, 0, 1.0]))


# the click: on the vessel in x / y, but the plane 2 mm above its axis
P_off = np.array([40.0, Y0 + 0.3, Z0 + 2.0])
v = Viewer(P_off, 5.0, False)
Q = v._seed_pick("B", 0, 0)
check("switch off, 5 mm slab, vessel 2 mm off the plane → point set",
      Q is not None, Q)
if Q is not None:
    check("… in-plane position exactly as clicked",
          abs(Q[0] - P_off[0]) < 1e-9 and abs(Q[1] - P_off[1]) < 1e-9, Q)
    check("… depth on the lumen (z within 0.5 mm of the axis)",
          abs(Q[2] - Z0) < 0.5, Q)
    check("… the point is in the lumen", st.has_lumen(vol, dims, Q))

P_on = np.array([40.0, Y0 + 0.3, Z0 + 0.4])           # plane through lumen
Q = Viewer(P_on, 5.0, False)._seed_pick("B", 0, 0)
check("switch off, plane point in the lumen → taken as it is",
      Q is not None and np.allclose(Q, P_on), Q)
check("switch off, thin MPR off the vessel → refused (as before)",
      Viewer(P_off, 0.0, False)._seed_pick("B", 0, 0) is None)
check("switch off, 1 mm slab (vessel beyond it) → refused",
      Viewer(P_off, 1.0, False)._seed_pick("B", 0, 0) is None)
P_bg = np.array([40.0, Y0 + 8.0, Z0 + 2.0])           # beside the vessel
check("switch off, no lumen on the ray → refused",
      Viewer(P_bg, 5.0, False)._seed_pick("B", 0, 0) is None)
Q = Viewer(P_off, 5.0, True)._seed_pick("B", 0, 0)
check("switch on, 5 mm slab → found (as before)",
      Q is not None and abs(Q[2] - Z0) < 0.6, Q)
check("… and on the lumen centre at once (user 2026-12-16)",
      Q is not None and np.hypot(Q[1] - Y0, Q[2] - Z0) < 0.35, Q)

# ---- Center Correction ON at every start / every new CT (12-16) --------
class Fresh:
    _cc_on = CPRMixin._cc_on
    _cc_reset = CPRMixin._cc_reset
    _cc_set = CPRMixin._cc_set

    def _cc_sync_btn(self):
        self.synced = getattr(self, "synced", 0) + 1

    def _cpr_autotrack_hint(self, _msg):
        pass


f = Fresh()
check("a new viewer (app start): Center Correction ON", f._cc_on())
f._cc_set(False)
check("switched off → off for this CT", not f._cc_on())
f._cc_reset()
check("a new CT loaded → ON again, button synced",
      f._cc_on() and f.synced >= 2)
check("a second new viewer starts ON whatever the first one is",
      (f._cc_set(False) or True) and Fresh()._cc_on())
root = Path(__file__).resolve().parents[1] / "multi_dicomviewer" / "viewers"
for fn in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (root / fn).read_text(encoding="utf-8")
    i = src.index("    def load_series(")
    j = src.index("self._loaded_uid = new_uid", i)
    check(f"{fn}: a NEW series resets Center Correction (same CT kept)",
          src.index("self._cc_reset()", j) - j < 80
          and src.index("return", i) < j)
msrc = (root / "cpr_mixin.py").read_text(encoding="utf-8")
k = msrc.index("    def _cc_set(")
check("the switch is no longer saved",
      "save_ui_state" not in msrc[k:msrc.index("\n    def ", k + 10)]
      and "load_ui_state(self._CC_STATE_KEY" not in msrc)

# core: depth_on_ray
R = st.depth_on_ray(vol, dims, P_off, np.array([0, 0, 2.0]), 2.5)
check("depth_on_ray: the lumen's depth, the click kept in the plane",
      R is not None and abs(R[2] - Z0) < 0.5
      and np.allclose(R[:2], P_off[:2]), R)
check("depth_on_ray: nothing bright → None",
      st.depth_on_ray(vol, dims, P_bg, np.array([0, 0, 1.0]), 2.5) is None)

print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
sys.stdout.flush()
os._exit(1 if fails else 0)
