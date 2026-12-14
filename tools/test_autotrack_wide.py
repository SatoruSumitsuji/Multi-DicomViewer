# -*- coding: utf-8 -*-
"""Auto-Track widening (user 2026-12-14): the 1.7× "sudden widening" stop
is gone (a thick proximal RCA stopped at its first step when its start
radius was not measured — the 1.2 mm fallback gave a 2.04 mm limit);
the chamber / aorta stop is a radius above 5 mm (was 3.5: a 7 mm
coronary exists), measured in a wider (8 mm) section.

- a thick vessel (r 3.4 mm) is traced all along
- a thin vessel (r 1.0) widening to r 3.0 goes on (no ×1.7 stop)
- a vessel running into a chamber (a ball r 12 mm, far from any Ao
  point) stops with "widening" before it
- Draw Point's log: a point traced nowhere records each way's stop

    python tools/test_autotrack_wide.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core.cpr_autoextend import (  # noqa: E402
    extend_vessel, manual_params)

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


h = 0.5
dims = (h, h, h)
nz, ny, nx = 70, 70, 200
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
rad = np.hypot(yy - 17.5, zz - 17.5)


def finish(v, seed):
    v = ndimage.gaussian_filter(v, 0.55 / h)
    return (v + np.random.default_rng(seed).normal(0, 15, v.shape)
            ).astype(np.float32)


def trace(vol, ctrl):
    res = extend_vessel(vol, dims, np.asarray(ctrl, float),
                        prm=manual_params(trunk_only=True))
    p = (np.asarray(res.trunk.path, float) if res.trunk is not None
         else np.asarray(ctrl, float))
    return res, p


# ---- a thick vessel, r 3.4 mm, x 10 … 90 -----------------------------------
v1 = np.full((nz, ny, nx), 20.0, np.float32)
v1[(rad < 3.4) & (xx > 10) & (xx < 90)] = 420.0
v1 = finish(v1, 1)
res, p = trace(v1, [[80.0, 17.5, 17.5], [76.0, 17.5, 17.5],
                    [72.0, 17.5, 17.5]])
check("a 7 mm vessel is traced all along (no chamber stop)",
      res.stop != "widening" and p[:, 0].min() < 16.0,
      (res.stop, p[:, 0].min()))
# the start's radius not measured (the points off-centre by 2 mm): on
res, p = trace(v1, [[80.0, 19.5, 17.5], [76.0, 19.5, 17.5],
                    [72.0, 19.5, 17.5]])
check("… also from points off its centre", res.stop != "widening"
      and p[:, 0].min() < 16.0, (res.stop, p[:, 0].min()))

# ---- thin (r 1.0) for x > 50, thick (r 3.0) for x ≤ 50 --------------------
v2 = np.full((nz, ny, nx), 20.0, np.float32)
v2[(rad < 1.0) & (xx > 50) & (xx < 95)] = 420.0
v2[(rad < 3.0) & (xx > 10) & (xx <= 50)] = 420.0
v2 = finish(v2, 2)
res, p = trace(v2, [[85.0, 17.5, 17.5], [81.0, 17.5, 17.5],
                    [77.0, 17.5, 17.5]])
check("r 1 → r 3: goes on (the ×1.7 stop is gone)",
      res.stop != "widening" and p[:, 0].min() < 16.0,
      (res.stop, p[:, 0].min()))

# ---- into a chamber: a ball r 12 mm at x 25 --------------------------------
v3 = np.full((nz, ny, nx), 20.0, np.float32)
v3[np.sqrt((xx - 25.0) ** 2 + (yy - 17.5) ** 2 + (zz - 17.5) ** 2) < 12.0] \
    = 420.0
v3[(rad < 1.6) & (xx > 30) & (xx < 95)] = 420.0
v3 = finish(v3, 3)
res, p = trace(v3, [[85.0, 17.5, 17.5], [81.0, 17.5, 17.5],
                    [77.0, 17.5, 17.5]])
check("into a chamber: stops with 'widening'", res.stop == "widening",
      res.stop)
check("… before going into it", p[:, 0].min() > 30.0, p[:, 0].min())
ev = [e for e in res.log if e.get("event") in ("widens", "chamber ahead")]
check("… logged (a chamber ahead / radius over 5 mm)", bool(ev)
      and (ev[-1]["event"] == "chamber ahead" or ev[-1]["rn"] > 5.0),
      ev[-1:])

# ---- Draw Point: a point inside the chamber is skipped — with its why -----
r = st.trace_from_seeds(v3, dims, [np.array([25.0, 17.5, 17.5])])
sk = [e for e in r.log if e.get("skipped")]
check("Draw Point log: a skipped point records its stops",
      r.skipped and (not sk or ("stops" in sk[0] and "detail" in sk[0])),
      (r.skipped, sk))

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
