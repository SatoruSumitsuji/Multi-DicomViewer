# -*- coding: utf-8 -*-
"""Auto-Track stops at the aorta (user 2026-12-02): tracing TOWARD the Ao
基部点, a step whose lumen holds a circle of radius 10 mm (diameter 20 mm)
round its centre is the aorta — the trace stops there ("aorta") and does
not run on into it. Without an Ao 基部点 the check is off.

Phantom: a coronary (r 1.6 mm, 420 HU) running along -x into an aorta
(a cylinder r 14 mm along z, 420 HU), blur + noise, 0.5 mm grid.

    python tools/test_autotrack_aorta_stop.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from multi_dicomviewer.core.cpr_autoextend import (  # noqa: E402
    _Vol, extend_vessel, lumen_inscribed_radius, manual_params)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


h = 0.5
dims = (h, h, h)
nz, ny, nx = 80, 80, 160
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
vol = np.full((nz, ny, nx), 20.0, np.float32)
AO_C = (25.0, 20.0)                                  # aorta axis (x, y)
vol[np.hypot(xx - AO_C[0], yy - AO_C[1]) < 14.0] = 420.0
vol[(np.hypot(yy - 20.0, zz - 20.0) < 1.6) & (xx > 30.0)] = 420.0
vol = ndimage.gaussian_filter(vol, 0.55 / h)
vol = vol + np.random.default_rng(3).normal(0, 15, vol.shape)

V = _Vol(vol, dims)
r_ao = lumen_inscribed_radius(V, (37.0, 20.0, 20.0), 230.0)
r_co = lumen_inscribed_radius(V, (60.0, 20.0, 20.0), 230.0)
check("a point just inside the aorta wall: its lumen holds a 10 mm sphere",
      r_ao >= 10.0, r_ao)
check("the coronary's does not", r_co < 3.0, r_co)

# a line placed distal → proximal, tracked from its end toward the aorta
ctrl = np.array([[70.0, 20.0, 20.0], [64.0, 20.0, 20.0],
                 [58.0, 20.0, 20.0]])
AO = (25.0, 20.0, 20.0)
res = extend_vessel(vol, dims, ctrl, prm=manual_params(ao_root=AO))
end = (np.asarray(res.trunk.ctrl, float)[-1] if res.trunk is not None
       else ctrl[-1])
check("toward the Ao point: stops with 'aorta'", res.stop == "aorta",
      res.stop)
check("… the line ends near the ostium, not inside the aorta",
      np.hypot(end[0] - AO_C[0], end[1] - AO_C[1]) > 11.0
      and end[0] < 50.0, end)
ev = [e for e in res.log if e.get("event") == "aorta"]
check("… logged with the radius seen (≥ 10 mm)",
      bool(ev) and ev[-1].get("aorta_r", 0) >= 10.0, ev[-1:] or None)

res2 = extend_vessel(vol, dims, ctrl, prm=manual_params())
check("no Ao point: the check is off (another stop)", res2.stop != "aorta",
      res2.stop)
# tracked AWAY from the Ao point: not checked
ctrl3 = np.array([[40.0, 20.0, 20.0], [46.0, 20.0, 20.0],
                  [52.0, 20.0, 20.0]])
res3 = extend_vessel(vol, dims, ctrl3, prm=manual_params(ao_root=AO))
check("away from the Ao point: never 'aorta'", res3.stop != "aorta",
      res3.stop)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
