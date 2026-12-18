"""The LM always ends ON the LMend (user 2026-12-18: an automatically made
LM's distal end sometimes ran on past the LMend).

- end_on_lmend: the last point IS the LMend; a point level with or past it
  (a hook into the LAD / LCX, a centring that slid over the carina) is
  dropped, judged along the direction to the AoRoute点 and along the
  line's own course into the LMend; a clean LM is left as it is;
- trace_lm: a trace whose points pass the LMend (the tracer stubbed) →
  the LM ends on the LMend with nothing past it (logged);
- CoronaryTreeWindow.lm_to_lmend (a Draw Line LM): a line that hooks past
  the LMend before ending on it → nothing past it either.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from multi_dicomviewer.core import coronary_seedtrace as st  # noqa: E402
from multi_dicomviewer.core import cpr_autoextend as ax  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        FAILS.append(name)


LM = np.array([0.0, 0.0, 0.0])
AO = np.array([-20.0, 0.0, 0.0])                  # the aorta toward −x


def none_past(Q, d=None, margin=1.0):
    d = (AO - LM) if d is None else d
    d = d / np.linalg.norm(d)
    return all(float((q - LM) @ d) >= margin for q in Q[:-1])


clean = np.array([[-14.0, 0.5, 0], [-9, 0.3, 0], [-4, 0.1, 0], [0, 0, 0]])
out = st.end_on_lmend(clean, LM, AO)
check("a clean LM: left as it is", np.allclose(out, clean), out)
hook = np.array([[-14.0, 0, 0], [-8, 0, 0], [-3, 0, 0], [1.5, 2.0, 0],
                 [0.4, 0.3, 0]])
out = st.end_on_lmend(hook, LM, AO)
check("a hook past the LMend: dropped, ended ON the LMend",
      np.allclose(out[-1], LM) and none_past(out) and len(out) == 4, out)
slid = np.array([[-14.0, 0, 0], [-8, 0, 0], [-0.4, 1.8, 0], [0, 0, 0]])
out = st.end_on_lmend(slid, LM, AO)
check("a point slid level with the LMend (0.4 mm before): dropped",
      len(out) == 3 and none_past(out), out)
bent = np.array([[-6.0, -10, 0], [-5, -6, 0], [-3, -2.5, 0], [-0.3, 2.0, 0],
                 [0, 0, 0]])
out = st.end_on_lmend(bent, LM, None)
check("without the AoRoute点: along the line's own course",
      np.allclose(out[-1], LM) and len(out) == 4
      and not any(np.allclose(q, [-0.3, 2.0, 0]) for q in out), out)
check("the LMend alone left when all else is past: one point",
      len(st.end_on_lmend(np.array([[2.0, 0, 0], [0, 0, 0]]), LM, AO)) == 1)


# ---- trace_lm with a tracer that runs past the LMend -----------------------
class _Tr:
    ctrl = np.array([[0.0, 0, 0], [-2, 0, 0], [-6, 0.2, 0], [-11, 0.3, 0],
                     [-15, 0.3, 0]])


class _Res:
    trunk = _Tr()
    stop = "lumen"


def fake_extend(*a, **k):
    return _Res()


real = ax.extend_vessel
ax.extend_vessel = fake_extend


def fake_recentre(vol, dims, pts, keep=(), log=None, **k):
    Q = np.asarray(pts, float).copy()
    Q[1] = [1.2, 1.5, 0.0]                         # slid over the carina
    return Q


real_rc = st.recentre_line
st.recentre_line = fake_recentre
vol = np.zeros((8, 8, 8), np.float32)
r = st.trace_lm(vol, (1.0, 1.0, 1.0), LM, AO,
                prm=st.SeedTraceParams(centre=True))
st.recentre_line = real_rc
ax.extend_vessel = real
check("trace_lm: the aorta end first, ended ON the LMend",
      r.ctrl is not None and np.allclose(r.ctrl[-1], LM)
      and r.ctrl[0][0] < -10, None if r.ctrl is None else r.ctrl)
check("… the point slid past the LMend dropped (logged)",
      r.ctrl is not None and none_past(r.ctrl)
      and any(isinstance(e, dict) and e.get("event")
              == "past the LMend dropped" for e in r.log),
      None if r.ctrl is None else r.ctrl)

# ---- a Draw Line LM ---------------------------------------------------------
from multi_dicomviewer.ui.coronary_tree_window import \
    CoronaryTreeWindow as W  # noqa: E402

line = np.array([[-15.0, 0, 0], [-7, 1, 0], [-2, 3, 0], [2.0, 3.0, 0],
                 [0.5, 0.2, 0]])               # beside it, past, back
out = W.lm_to_lmend(line, LM, AO, 5.0, 1.0)
check("Draw Line LM hooking past the LMend: ON it, nothing past it",
      np.allclose(out[-1], LM) and none_past(out) and out[0][0] < -10, out)
out = W.lm_to_lmend(line[::-1], LM, AO, 5.0, 1.0)
check("… drawn the other way round: the same", np.allclose(out[-1], LM)
      and none_past(out) and out[0][0] < -10, out)
far = np.array([[-15.0, 9, 0], [-7, 9, 0], [-2, 9, 0]])
out = W.lm_to_lmend(far, LM, AO, 5.0, 1.0)
check("a line not near the LMend: not forced onto it",
      not np.allclose(out[-1], LM) and len(out) == 3, out)
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
sys.stdout.flush()
os._exit(1 if FAILS else 0)
