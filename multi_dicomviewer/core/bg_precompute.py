"""Background pre-computation of the Draw(範囲内) / (延長) lines (user
2026-11-29: the user never waits between lines, and the work must not make
the screen slower).

The line between the clicked points (cpr_between.trace_range) is traced in
ONE separate worker process at below-normal priority — a thread would share
the interpreter lock with the screen (the path search holds it for long
stretches) and make it stutter. The volume goes to the worker once, through
shared memory (copied off the screen's thread); each line is a small job.
側枝抽出 then takes a finished line from the cache (or waits for the one
being traced) instead of tracing it again. If the worker cannot be started
the cache stays empty and 側枝抽出 traces as before.

    pc = get_precompute()
    pc.submit(vol, dims, pts)              # after a line is confirmed
    r = pc.take(vol, dims, pts)            # RangeResult | None (not ready)
    r = pc.wait(vol, dims, pts, idle=…)    # ... or wait for a queued one
"""
from __future__ import annotations

import atexit
import os
import threading
import time

import numpy as np

_PC = None


def _key(vol, dims, pts):
    P = np.round(np.asarray(pts, float).reshape(-1, 3), 2)
    return (id(vol), tuple(vol.shape), tuple(round(float(d), 4) for d in dims),
            tuple(map(tuple, P.tolist())))


def _low_priority():
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
        else:
            os.nice(10)
    except Exception:                                    # noqa: BLE001
        pass


def _worker_main(req_q, res_q):
    """The worker process: (\"vol\", name, shape, dtype) maps the shared
    volume; (\"job\", key, dims, pts) traces one line and answers (key,
    dict | None); None ends it."""
    _low_priority()
    from multiprocessing import shared_memory

    from multi_dicomviewer.core.cpr_between import trace_range
    shm, vol = None, None
    while True:
        msg = req_q.get()
        if msg is None:
            break
        if msg[0] == "vol":
            _n, name, shape, dtype = msg
            vol = None
            if shm is not None:
                shm.close()
            try:
                shm = shared_memory.SharedMemory(name=name)
                vol = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
            except Exception:                            # noqa: BLE001
                shm, vol = None, None
            continue
        _j, key, dims, pts = msg
        out = None
        if vol is not None:
            try:
                r = trace_range(vol, dims, pts)
                out = {"ctrl": np.asarray(r.ctrl, float),
                       "path": np.asarray(r.path, float), "ok": bool(r.ok),
                       "stop": r.stop, "gaps": list(r.gaps or []),
                       "gap_mm": float(r.gap_mm),
                       "kept_mm": float(getattr(r, "kept_mm", 0.0))}
            except Exception:                            # noqa: BLE001
                out = None
        res_q.put((key, out))
    if shm is not None:
        shm.close()


class Precompute:
    """One worker process + a cache of finished lines (by volume + points)."""

    def __init__(self):
        self._proc = None
        self._req = self._res = None
        self._shm = None
        self._vol_id = None          # id/shape of the volume the worker has
        self._vol_ready = None       # threading.Event: shared copy done
        self._pending = set()
        self._done = {}
        self._lock = threading.Lock()
        self.failed = False

    # ---- process / volume -------------------------------------------------
    def _start(self) -> bool:
        if self.failed:
            return False
        if self._proc is not None and self._proc.is_alive():
            return True
        try:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            self._req, self._res = ctx.Queue(), ctx.Queue()
            self._proc = ctx.Process(target=_worker_main,
                                     args=(self._req, self._res), daemon=True,
                                     name="mdv-line-precompute")
            self._proc.start()
            self._vol_id = None
            atexit.register(self.shutdown)
            return True
        except Exception:                                # noqa: BLE001
            self.failed = True
            self._proc = None
            return False

    def _send_vol(self, vol):
        vid = (id(vol), tuple(vol.shape), str(vol.dtype))
        if vid == self._vol_id:
            return
        from multiprocessing import shared_memory
        self._free_shm()
        a = np.asarray(vol)
        shm = shared_memory.SharedMemory(create=True, size=max(1, a.nbytes))
        self._shm = shm
        self._vol_id = vid
        ev = threading.Event()
        self._vol_ready = ev
        req = self._req

        def _copy(a=a, shm=shm, ev=ev):
            # a large numpy copy releases the interpreter lock: the screen's
            # thread is not held while the volume is copied
            try:
                np.copyto(np.ndarray(a.shape, a.dtype, buffer=shm.buf), a)
                req.put(("vol", shm.name, a.shape, str(a.dtype)))
            finally:
                ev.set()
        threading.Thread(target=_copy, daemon=True).start()

    def _free_shm(self):
        if self._shm is not None:
            try:
                self._shm.close()
                self._shm.unlink()
            except Exception:                            # noqa: BLE001
                pass
            self._shm = None

    # ---- jobs -------------------------------------------------------------
    def submit(self, vol, dims, pts) -> bool:
        """Queue the line through *pts* (start, middle points, end; world mm)
        on *vol*. Returns False when it cannot run in the background."""
        P = np.asarray(pts, float).reshape(-1, 3)
        if vol is None or len(P) < 2 or not self._start():
            return False
        k = _key(vol, dims, P)
        with self._lock:
            if k in self._done or k in self._pending:
                return True
            self._pending.add(k)
        try:
            self._send_vol(vol)
            ev, req = self._vol_ready, self._req

            def _put(k=k, ev=ev, req=req, d=tuple(map(float, dims)), P=P):
                ev.wait()                # after the volume (queue order)
                req.put(("job", k, d, P))
            threading.Thread(target=_put, daemon=True).start()
        except Exception:                                # noqa: BLE001
            with self._lock:
                self._pending.discard(k)
            return False
        return True

    def _drain(self):
        if self._res is None:
            return
        import queue
        while True:
            try:
                k, out = self._res.get_nowait()
            except queue.Empty:
                break
            except Exception:                            # noqa: BLE001
                break
            with self._lock:
                self._pending.discard(k)
                if out is not None:
                    self._done[k] = out

    def pending(self, vol, dims, pts) -> bool:
        self._drain()
        return _key(vol, dims, pts) in self._pending

    def take(self, vol, dims, pts):
        """The finished line through *pts* as a cpr_between.RangeResult, or
        None (not queued / not finished / failed)."""
        self._drain()
        d = self._done.get(_key(vol, dims, pts))
        if d is None:
            return None
        from multi_dicomviewer.core.cpr_between import RangeResult
        return RangeResult(d["ctrl"], d["path"], d["ok"], d["stop"],
                           list(d["gaps"]), d["gap_mm"],
                           d.get("kept_mm", 0.0))

    def wait(self, vol, dims, pts, cancel=None, idle=None, timeout_s=300.0):
        """take(), waiting while the line is still queued / being traced.
        *idle()* is called while waiting (keep the screen alive); *cancel()*
        → None. None also when it was never queued or the worker died."""
        t0 = time.monotonic()
        while True:
            r = self.take(vol, dims, pts)
            if r is not None or not self.pending(vol, dims, pts):
                return r
            if self._proc is None or not self._proc.is_alive():
                return None
            if (cancel is not None and cancel()) \
                    or time.monotonic() - t0 > timeout_s:
                return None
            if idle is not None:
                idle()
            time.sleep(0.03)

    def forget(self, vol=None):
        """Drop the cached lines (all, or those of *vol*)."""
        with self._lock:
            if vol is None:
                self._done.clear()
            else:
                for k in [k for k in self._done if k[0] == id(vol)]:
                    del self._done[k]

    def shutdown(self):
        try:
            if self._proc is not None and self._proc.is_alive():
                self._req.put(None)
                self._proc.join(2.0)
                if self._proc.is_alive():
                    self._proc.terminate()
        except Exception:                                # noqa: BLE001
            pass
        self._proc = None
        self._free_shm()


def get_precompute() -> Precompute:
    global _PC
    if _PC is None:
        _PC = Precompute()
    return _PC
