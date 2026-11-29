# -*- coding: utf-8 -*-
"""Draw(範囲内) / Draw(延長) core (user 2026-11-29) — core.cpr_between:
- trace_range: the line through the points the user set (start, middle
  points, end), by the Auto toggle's lumen path search; the start / end
  stay; it never stops on the way (a faint stretch is crossed); nothing
  beyond the end; no short cut through a chamber;
- extend_from_end: Draw(延長) — traced on from the END in the drawn
  direction (either way), ending ON a line it meets.
Synthetic data (tools/autotree_phantom.py), no patient data.

    python tools/test_cpr_between.py
"""
import os
import sys
import tempfile
import time

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from multi_dicomviewer.core.cpr_between import (extend_from_end,  # noqa: E402
                                                trace_range)
from tools.autotree_phantom import PHANTOM as PH, lad, lcx, rca  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


S = PH["S"]
D3 = (S, S, S)


def dense(P):
    P = np.asarray(P, float)
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.linalg.norm(b - a) / 0.25))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return np.asarray(out)


def score(path, truth):
    T = dense(truth)
    off = np.array([np.linalg.norm(T - q, axis=1).min() for q in path])
    cov = np.array([np.linalg.norm(path - q, axis=1).min() for q in T[::4]])
    return float(off.mean()), float(off.max()), float((cov < 1.2).mean())


for nm, truth, pts in (
        ("LAD: start + end only", lad, [lad[0], lad[-1]]),
        ("LCX round the LV: start + 1 middle + end", lcx,
         [lcx[0], lcx[10], lcx[-1]]),
        ("RCA (faint 7 mm stretch in the PD): start + 2 middle + end", rca,
         [rca[0], rca[8], rca[18], rca[-1]])):
    t0 = time.time()
    r = trace_range(PH["vol"], D3, pts)
    mo, mx, cv = score(r.path, truth)
    check(f"{nm}: on the vessel (mean {mo:.2f}, max {mx:.2f} mm), covers "
          f"it, never stops ({time.time() - t0:.1f} s)",
          r.ok and mo < 0.3 and mx < 2.0 and cv > 0.9,
          (r.stop, round(mo, 2), round(mx, 2), round(cv, 2)))
    check(f"{nm}: the start / end at the clicks (moved to the lumen "
          f"centre only); nothing beyond the end",
          np.linalg.norm(r.ctrl[0] - pts[0]) < 2.5
          and np.linalg.norm(r.ctrl[-1] - pts[-1]) < 2.5
          and len(r.ctrl) >= 3)
    k = np.rint(r.path / S).astype(int)[:, ::-1]
    k = np.clip(k, 0, np.array(PH["vol"].shape) - 1)
    check(f"{nm}: never through a chamber (LV cavity / LA / RV)",
          not PH["endo"][k[:, 0], k[:, 1], k[:, 2]].any()
          and not PH["la"][k[:, 0], k[:, 1], k[:, 2]].any()
          and not PH["rv"][k[:, 0], k[:, 1], k[:, 2]].any())
r = trace_range(PH["vol"], D3, [lad[0]])
check("one point only → not drawn (short)", not r.ok and r.stop == "short")
r = trace_range(PH["vol"], D3, [lad[0], lad[-1]], cancel=lambda: True)
check("cancel → stops, nothing drawn", not r.ok and r.stop == "cancel",
      r.stop)

# ---- Draw(延長): from the END, in the drawn direction ------------------------
seg = np.array([lad[2], lad[5]])
c1, r1 = extend_from_end(PH["vol"], D3, seg, [])
check("drawn proximal → distal: extended distally from the end",
      np.allclose(c1[0], seg[0]) and c1[-1][2] < seg[-1][2] - 20.0,
      (np.round(c1[-1], 1), r1.stop))
seg2 = np.array([lad[12], lad[9]])
lm_line = np.array([PH["LM0"], PH["BIF"]])
c2, r2 = extend_from_end(PH["vol"], D3, seg2, [lm_line])
check("drawn distal → proximal: extended proximally, meets the LM line",
      np.allclose(c2[0], seg2[0]) and r2.reached
      and float(np.linalg.norm(lm_line - c2[-1], axis=1).min()) < 4.0,
      (np.round(c2[-1], 1), r2.stop, r2.reached))

# ---- a stretch the trace cannot follow clearly is left as DRAWN (user
# 2026-11-29: 一括描出 went into the fine detail): a curved tube whose
# middle 8 mm fades to a faint lumen that bulges 2 mm sideways (z) —
# the trace would follow the bulge; start + end clicked on the tube
from scipy import ndimage as _nd  # noqa: E402
_h = 0.4
_z, _y, _x = np.mgrid[0:30, 0:40, 0:105].astype(np.float32) * _h
_CY, _CZ = 8.0, 6.0
_yc = _CY + 2.5 * np.sin(np.pi * _x / 42.0)
_faint = (_x > 17.0) & (_x < 25.0)
_zc = _CZ + 2.0 * np.where(_faint, np.sin(np.pi * (_x - 17.0) / 8.0) ** 2,
                           0.0)
_tube = (_y - _yc) ** 2 + (_z - _zc) ** 2 <= 1.5 ** 2
_v = np.where(_tube, np.where(_faint, 140.0, 420.0), 40.0).astype(np.float32)
_v = _nd.gaussian_filter(_v, 0.35 / _h)
_v += np.random.default_rng(7).normal(0, 12, _v.shape).astype(np.float32)


def _on_tube(q):
    return abs(q[1] - (_CY + 2.5 * np.sin(np.pi * q[0] / 42.0))) \
        + abs(q[2] - _CZ)


_clk = [np.array([2.0, _CY + 2.5 * np.sin(np.pi * 2 / 42), _CZ]),
        np.array([40.0, _CY + 2.5 * np.sin(np.pi * 40 / 42), _CZ])]
ru = trace_range(_v, (_h, _h, _h), _clk)
_mid = ru.path[(ru.path[:, 0] > 19.5) & (ru.path[:, 0] < 22.5)]
_clear = ru.path[((ru.path[:, 0] > 5) & (ru.path[:, 0] < 13))
                 | ((ru.path[:, 0] > 29) & (ru.path[:, 0] < 37))]
d_mid = max(abs(float(q[2]) - _CZ) for q in _mid)    # the bulge is +2 mm
d_clr = max(_on_tube(q) for q in _clear)
check("unclear (faint) stretch between the clicks: left as the drawn "
      "line (does not follow the faint bulge)",
      ru.ok and len(_mid) and d_mid < 0.6 and ru.kept_mm > 4.0,
      (ru.ok, round(d_mid, 2), round(ru.kept_mm, 1)))
check("… the clear parts traced on the vessel (< 0.5 mm)", d_clr < 0.5,
      round(d_clr, 2))
check("… one line: its edit points run start → end, no step back",
      np.all(np.diff(ru.ctrl[:, 0]) > 0), np.round(ru.ctrl[:, 0], 1))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.exit(1 if fails else 0)
