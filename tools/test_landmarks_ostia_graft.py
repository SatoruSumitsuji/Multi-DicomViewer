# -*- coding: utf-8 -*-
"""LADos / LCXos / Graft points in Auto-Track (user 2026-12-14).

- an ostium registered for the volume (set_landmarks): a trace reaching
  its own group's ostium ends ON it ("ostium"); another group's: stops
  just before it; not one near where the trace starts
- a Graft point: the trace never steps within 2 mm of it — at a Y the
  native vessel goes on instead of the (straighter) graft; with only the
  graft ahead it stops ("graft")
- CoronaryTree keeps ostia / grafts in its JSON (and carry_marks)

Phantom: tubes (r 1.6 mm, 420 HU) on a 0.5 mm grid, blur + noise.

    python tools/test_landmarks_ostia_graft.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from multi_dicomviewer.viewers.cpr_mixin import CPRMixin as _LMx  # noqa: E402
_LMx._coro_lm_ask_dir = lambda self, base: base   # Landmarks folder: the default (no real dialog, 12-16)
from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402
from multi_dicomviewer.core.coronary_territory import CoronaryTree  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


h = 0.5
dims = (h, h, h)
nz, ny, nx = 60, 100, 200


def grid():
    return np.meshgrid(np.arange(nz) * h, np.arange(ny) * h,
                       np.arange(nx) * h, indexing="ij")


def finish(vol, seed):
    vol = ndimage.gaussian_filter(vol, 0.55 / h)
    return (vol + np.random.default_rng(seed).normal(0, 15, vol.shape)
            ).astype(np.float32)


zz, yy, xx = grid()
# ---- a straight tube along x (y 25, z 15), x 10 … 90 -----------------------
v1 = np.full((nz, ny, nx), 20.0, np.float32)
v1[(np.hypot(yy - 25.0, zz - 15.0) < 1.6) & (xx > 10) & (xx < 90)] = 420.0
v1 = finish(v1, 1)
ctrl = np.array([[60.0, 25.0, 15.0], [56.0, 25.0, 15.0], [52.0, 25.0, 15.0]])
OS = np.array([30.0, 25.0, 15.0])                 # on the tube, ahead (−x)


def run(vol, prm):
    res = ax.extend_vessel(vol, dims, ctrl, prm=prm)
    path = (np.asarray(res.trunk.path, float) if res.trunk is not None
            else ctrl)
    return res, path


res0, p0 = run(v1, ax.manual_params(trunk_only=True))
check("no landmarks: the trace runs to the tube's end",
      p0[:, 0].min() < 16.0, (res0.stop, p0[:, 0].min()))

ax.set_landmarks(v1, {"LAD": OS})
res, p = run(v1, ax.manual_params(trunk_only=True, group="LAD"))
check("own group's ostium: stops with 'ostium'", res.stop == "ostium",
      res.stop)
check("… the line ends ON the ostium", np.allclose(p[-1], OS, atol=1e-6),
      p[-1])
ctrl_end = np.asarray(res.trunk.ctrl, float)[-1]
check("… its last edit point too", np.linalg.norm(ctrl_end - OS) < 0.6,
      ctrl_end)
ev = [e for e in res.log if e.get("event") == "ostium"]
check("… logged", bool(ev) and ev[-1]["ostium"][0] == "LAD", ev[-1:])

res, p = run(v1, ax.manual_params(trunk_only=True))
check("group not known: ends on it as well",
      res.stop == "ostium" and np.allclose(p[-1], OS), (res.stop, p[-1]))

ax.set_landmarks(v1, {"LCX": OS})
res, p = run(v1, ax.manual_params(trunk_only=True, group="LAD"))
check("another group's ostium: stops just before it",
      res.stop == "ostium" and not np.allclose(p[-1], OS)
      and np.linalg.norm(p[-1] - OS) < 4.0, (res.stop, p[-1]))

ax.set_landmarks(v1, {"LAD": ctrl[-1] + [2.0, 0, 0]})
res, p = run(v1, ax.manual_params(trunk_only=True, group="LAD"))
check("an ostium just behind the start is not a stop",
      res.stop != "ostium" and p[:, 0].min() < 16.0,
      (res.stop, p[:, 0].min()))
OS2 = ctrl[-1] + [-3.0, 0, 0]
ax.set_landmarks(v1, {"LAD": OS2, "LCX": ctrl[-1] + [-12.0, 0, 0]})
res, p = run(v1, ax.manual_params(trunk_only=True, group="LAD"))
check("an ostium just ahead of the start: ends ON it",
      res.stop == "ostium" and np.allclose(p[-1], OS2), (res.stop, p[-1]))

# ---- a Graft × on the tube: only the graft ahead → "graft" -----------------
ax.set_landmarks(v1, blocks=[np.array([35.0, 25.0, 15.0])])
res, p = run(v1, ax.manual_params(trunk_only=True))
check("Graft × on the only way: stops with 'graft'", res.stop == "graft",
      res.stop)
dmin = float(np.linalg.norm(p - [35.0, 25.0, 15.0], axis=1).min())
check("… never within 2 mm of the ×", dmin > 2.0, dmin)
ax.set_landmarks(v1)                              # cleared
res, p = run(v1, ax.manual_params(trunk_only=True))
check("× removed: runs on again", res.stop != "graft"
      and p[:, 0].min() < 16.0, (res.stop, p[:, 0].min()))

# ---- a Y: the straight limb = the graft, the bent limb = native ------------
v2 = np.full((nz, ny, nx), 20.0, np.float32)
J = np.array([50.0, 25.0, 15.0])                  # the junction
v2[(np.hypot(yy - 25.0, zz - 15.0) < 1.6) & (xx > 50) & (xx < 95)] = 420.0
v2[(np.hypot(yy - 25.0, zz - 15.0) < 1.6) & (xx > 10) & (xx <= 50)] = 420.0
u = np.array([-np.cos(np.radians(35)), np.sin(np.radians(35)), 0.0])
rel = np.stack([xx - J[0], yy - J[1], zz - J[2]], -1)
tt = rel @ u
dist = np.linalg.norm(rel - tt[..., None] * u, axis=-1)
v2[(dist < 1.6) & (tt > 0) & (tt < 35)] = 420.0   # the native (bent) limb
v2 = finish(v2, 2)
ctrl = np.array([[80.0, 25.0, 15.0], [76.0, 25.0, 15.0], [72.0, 25.0, 15.0]])
res, p = run(v2, ax.manual_params(trunk_only=True))
check("no ×: the straight limb is followed", p[-1][1] < 27.0
      and p[-1][0] < 30.0, p[-1])
GR = J + np.array([-5.0, 0.0, 0.0])               # on the straight limb
ax.set_landmarks(v2, blocks=[GR])
res, p = run(v2, ax.manual_params(trunk_only=True))
dmin = float(np.linalg.norm(p - GR, axis=1).min())
check("× on the graft limb: the native limb is followed",
      p[-1][1] > 32.0 and dmin > 2.0, (res.stop, p[-1], dmin))

# ---- the tree keeps them -----------------------------------------------------
tr = CoronaryTree()
tr.ostia = {"LM": np.array([4.0, 5, 6])}         # the LMend (12-15)
tr.grafts = [np.array([7.0, 8, 9])]
d = tr.to_json()
t2 = CoronaryTree.from_json(d)
check("corotree JSON: ostia (LMend) / graft_blocks round-trip",
      set(t2.ostia) == {"LM"}
      and np.allclose(t2.ostia["LM"], [4, 5, 6])
      and len(t2.grafts) == 1 and np.allclose(t2.grafts[0], [7, 8, 9]),
      d.get("ostia"))
d_old = dict(d)
d_old["ostia"] = {"LAD": [1.0, 2, 3], "LCX": [5.0, 6, 7]}
t_old = CoronaryTree.from_json(d_old)
check("… an older file's LADos / LCXos → one LMend at their middle",
      set(t_old.ostia) == {"LM"}
      and np.allclose(t_old.ostia["LM"], [3, 4, 5]), t_old.ostia)
t3 = CoronaryTree()
t3.carry_marks(tr)
check("carry_marks: kept on a new tree",
      "LM" in t3.ostia and len(t3.grafts) == 1)
check("no marks: not written", "ostia" not in CoronaryTree().to_json()
      and "graft_blocks" not in CoronaryTree().to_json())

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
