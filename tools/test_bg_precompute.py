# -*- coding: utf-8 -*-
"""Background pre-computation of the Draw(範囲内) / (延長) lines (user
2026-11-29: nobody waits between lines, the screen is not slowed) —
core.bg_precompute:
- a confirmed line is traced in a separate worker process (not a thread:
  the path search would hold the interpreter lock and stall the screen);
  submit() returns at once;
- the result equals tracing it directly (trace_range);
- the screen's thread stays free while the worker traces (a timer keeps
  ticking on time);
- 側枝抽出 takes the finished line instead of tracing it again; a line not
  queued is traced as before.
Synthetic phantom only.

    python tools/test_bg_precompute.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    import numpy as np

    from multi_dicomviewer.core.bg_precompute import Precompute
    from multi_dicomviewer.core.cpr_between import trace_range
    from tools.autotree_phantom import PHANTOM as PH, lad, lcx

    fails = []

    def check(name, ok, info=""):
        print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
        if not ok:
            fails.append(name)

    vol = PH["vol"]
    S = PH["S"]
    dims = (S, S, S)
    pts_a = [lad[0], lad[len(lad) // 2], lad[-1]]
    pts_b = [lcx[0], lcx[10], lcx[-1]]
    pc = Precompute()
    t0 = time.monotonic()
    ok_a = pc.submit(vol, dims, pts_a)
    ok_b = pc.submit(vol, dims, pts_b)
    dt = time.monotonic() - t0
    check("submit returns at once (< 0.5 s; the trace runs elsewhere)",
          ok_a and ok_b and dt < 0.5, (ok_a, ok_b, round(dt, 3)))
    check("… a separate worker process, not this one",
          pc._proc is not None and pc._proc.pid != os.getpid())
    check("… queued (not finished yet)", pc.pending(vol, dims, pts_b))

    # the screen's thread stays free: 20 ms ticks while the worker traces
    late = []
    t_last = time.monotonic()
    while (pc.pending(vol, dims, pts_a) or pc.pending(vol, dims, pts_b)) and time.monotonic() - t0 < 300:  # noqa: E501
        time.sleep(0.02)
        now = time.monotonic()
        late.append(now - t_last - 0.02)
        t_last = now
    lmax = max(late) if late else 0.0
    check("this thread is never held while the worker traces "
          "(worst tick late < 0.15 s)", lmax < 0.15, round(lmax, 3))

    ra = pc.take(vol, dims, pts_a)
    rb = pc.take(vol, dims, pts_b)
    da = trace_range(vol, dims, pts_a)
    check("the background line = the line traced directly",
          ra is not None and ra.ok and np.allclose(ra.ctrl, da.ctrl)
          and np.allclose(ra.path, da.path),
          None if ra is None else (ra.stop, len(ra.ctrl), len(da.ctrl)))
    check("… the second line too", rb is not None and rb.ok)
    check("an unknown line: nothing cached, not pending (traced as before)",
          pc.take(vol, dims, [lad[0], lad[5]]) is None
          and not pc.pending(vol, dims, [lad[0], lad[5]]))
    pts_c = [lcx[0], lcx[-1]]
    pc.submit(vol, dims, pts_c)
    rc = pc.wait(vol, dims, pts_c, timeout_s=300)
    check("wait() returns the line once traced", rc is not None and rc.ok)

    # 側枝抽出 takes the cached line (no trace_range call of its own)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt6.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication([])
    import multi_dicomviewer.core.bg_precompute as BG
    import multi_dicomviewer.ui.coronary_tree_window as CTW
    BG._PC = pc
    w = CTW.CoronaryTreeWindow.__new__(CTW.CoronaryTreeWindow)
    r1 = CTW.CoronaryTreeWindow._batch_precomputed(
        w, vol, dims, np.asarray(pts_a, float), None, lambda *a: None)
    check("側枝抽出: the precomputed line is used",
          r1 is not None and np.allclose(r1.ctrl, ra.ctrl))
    r2 = CTW.CoronaryTreeWindow._batch_precomputed(
        w, vol, dims, np.asarray([lad[0], lad[7]], float), None,
        lambda *a: None)
    check("… a line never queued → None (traced there as before)", r2 is None)
    pc.shutdown()
    check("shutdown ends the worker", pc._proc is None)
    print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
