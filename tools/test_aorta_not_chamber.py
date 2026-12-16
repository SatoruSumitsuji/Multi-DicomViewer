# -*- coding: utf-8 -*-
"""Auto-Track's aorta stop only at the aorta (user 2026-12-15: a Draw Point
on a clean LCX did not grow toward the LMend — its proximal end stopped
"aorta" at the first step).

The aorta test took any wide lumen (a 10 mm sphere in the 24 mm ball round
the next centre) within 60 mm of the AoRoute点: the left atrium beside the
LCX, joined to it by a small atrial branch, passed for the aorta. Now the
wide lumen must be joined to the AoRoute点 (lumen on ≥ 90 % of the straight
way from its widest spot), so:

- an LCX beside the left atrium (a small branch into it) grows to the
  LMend ("ostium"); with the old test (any wide lumen) it stopped "aorta"
  — the same log as the user's (event aorta, a not_connected region);
- the real aorta still stops: the LM traced from the LMend ends at the
  aorta; an RCA running into the aorta stops "aorta".

    python tools/test_aorta_not_chamber.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)
from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


h = 0.5
dims = (h, h, h)
nz, ny, nx = 80, 160, 200
zz, yy, xx = np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                         np.arange(nx) * h, indexing="ij")
XYZ = np.stack([xx, yy, zz], -1)


def poly(pts, r):
    m = np.zeros(xx.shape, bool)
    for a, b in zip(pts[:-1], pts[1:]):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        d = b - a
        L = np.linalg.norm(d)
        d /= L
        t = np.clip((XYZ - a) @ d, 0, L)
        m |= np.linalg.norm(XYZ - (a + t[..., None] * d), axis=-1) < r
    return m


AO = np.array([20.0, 35.0, 20.0])                # the AoRoute点
LA_C = np.array([52.0, 63.0, 20.0])
v0 = np.full(xx.shape, 20.0, np.float32)
v0[np.linalg.norm(XYZ - AO, axis=-1) < 11] = 430.0          # aorta
v0[np.linalg.norm(XYZ - LA_C, axis=-1) < 11] = 430.0        # left atrium
v0[poly([(30, 35, 20), (40, 35, 20)], 2.2)] = 430.0          # LM
v0[poly([(40, 35, 20), (46, 42, 20), (52, 48.5, 20), (60, 49, 20),
         (70, 46, 20), (85, 40, 20)], 1.8)] = 430.0          # LCX
v0[poly([(60, 49, 20), (60, 56, 20)], 1.0)] = 430.0          # atrial branch
v0[poly([(25, 25, 20), (25, 10, 20), (40, 4, 20), (60, 4, 20)],
        1.8)] = 430.0                            # an RCA off the aorta
vol = (ndimage.gaussian_filter(v0, 0.6 / h)
       + np.random.default_rng(3).normal(0, 12, v0.shape)).astype(np.float32)
LMEND = np.array([40.0, 35.0, 20.0])
ax.set_landmarks(vol, {"LM": LMEND})
SEED = np.array([80.0, 42.0, 20.0])


def lcx_run():
    res = st.trace_from_seeds(vol, dims, [SEED], ao_root=AO,
                              groups=["LCX"])
    if not res.lines:
        return None, None, res
    ln = res.lines[0]
    return np.asarray(ln.ctrl, float), ln.stops, res


c, stops, res = lcx_run()
check("LCX beside the left atrium: grows to the LMend ('ostium')",
      c is not None and stops[0] == "ostium"
      and float(np.linalg.norm(c[0] - LMEND)) < 0.5,
      (stops, None if c is None else c[0]))
check("… along the LCX (the atrial branch not taken)",
      c is not None and float(np.abs(c[:, 1]).max()) < 52.0,
      None if c is None else c[:, 1].max())

# the old test (any wide lumen near the root) — the user's stop
_keep = ax._Tracer._joined_to_root
ax._Tracer._joined_to_root = lambda self, Q, A, thr: True
c0, stops0, res0 = lcx_run()
ax._Tracer._joined_to_root = _keep
det = next((e["detail"][0] for e in res0.log if "detail" in e), {})
check("old test (any wide lumen): stopped 'aorta' short of the LMend "
      "(the user's log: event aorta, a not_connected region)",
      c0 is not None and stops0[0] == "aorta"
      and float(np.linalg.norm(c0[0] - LMEND)) > 10.0
      and det.get("event") == "aorta"
      and any(r.get("why") == "not_connected"
              for r in det.get("rejected") or []), (stops0, det))

# the real aorta still stops
r = st.trace_lm(vol, dims, LMEND, AO)
check("the LM from the LMend: stopped at the aorta, ends at its wall",
      r.stop == "aorta" and r.ctrl is not None
      and 29.0 <= float(r.ctrl[0][0]) <= 33.0,
      (r.stop, None if r.ctrl is None else r.ctrl[0]))
rca = np.array([[55.0, 4.0, 20.0], [50.0, 4.0, 20.0], [45.0, 4.0, 20.0]])
er = ax.extend_vessel(vol, dims, rca, prm=ax.manual_params(
    trunk_only=True, group="RCA", ao_root=tuple(AO)))
pe = np.asarray(er.trunk.path, float) if er.trunk is not None else rca
check("an RCA into the aorta: stops 'aorta' near it",
      er.stop == "aorta"
      and float(np.linalg.norm(pe[-1] - AO)) < 20.0,
      (er.stop, pe[-1]))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
