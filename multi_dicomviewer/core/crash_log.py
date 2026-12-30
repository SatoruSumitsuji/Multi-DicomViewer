"""Error records (user 2026-12-03): an uncaught Python error is written to
~/.multi-dicomviewer/crash_logs/ instead of ending the app.

PyQt6 ends the whole app (qFatal → Qt6Core.dll, 0xc0000409) when a Python
error escapes a mouse / key / paint handler and only the default
sys.excepthook is in place — the error itself then went nowhere once the
terminal was closed. With :func:`install`:

* every uncaught error (GUI thread, other threads) is written to
  ``crash_YYYYmmdd_HHMMSS.txt`` (the traceback, the Python / Qt / VTK
  versions — no patient data) and printed as before; the app goes on;
* the same error again (e.g. on every mouse move) is counted, not written
  again and again;
* a crash below Python (VTK / Qt / a driver) leaves its Python stack in
  ``native_crash.log`` (faulthandler);
* the newest KEEP files are kept.
"""
from __future__ import annotations

import datetime
import os
import sys
import threading
import traceback

KEEP = 30
#: an error seen this many times is no longer reported (only counted)
_REPEAT_QUIET = 3

_state = {"installed": False, "dir": "", "seen": {}, "notify": None,
          "fh": None, "busy": False}


def log_dir() -> str:
    """The folder of the error records."""
    if _state["dir"]:
        return _state["dir"]
    from multi_dicomviewer.core.settings import SETTINGS_DIR
    return os.path.join(str(SETTINGS_DIR), "crash_logs")


def set_notify(fn) -> None:
    """*fn(path)* is called (GUI thread) after an error was written — e.g. a
    status-bar note. None: no note."""
    _state["notify"] = fn


def _versions() -> list[str]:
    out = [f"Python {sys.version.split()[0]} ({sys.platform})"]
    try:
        from multi_dicomviewer.config import APP_VERSION
        out.append(f"Multi-DICOMviewer {APP_VERSION}")
    except Exception:                                    # noqa: BLE001
        pass
    try:
        from PyQt6.QtCore import PYQT_VERSION_STR, QT_VERSION_STR
        out.append(f"PyQt {PYQT_VERSION_STR} / Qt {QT_VERSION_STR}")
    except Exception:                                    # noqa: BLE001
        pass
    try:
        from vtkmodules.vtkCommonCore import vtkVersion
        out.append(f"VTK {vtkVersion.GetVTKVersion()}")
    except Exception:                                    # noqa: BLE001
        pass
    return out


def _prune(folder: str) -> None:
    try:
        old = sorted(n for n in os.listdir(folder)
                     if n.startswith("crash_") and n.endswith(".txt"))
        for n in old[:-KEEP]:
            try:
                os.remove(os.path.join(folder, n))
            except OSError:
                pass
    except OSError:
        pass


def record(exc_type, exc, tb, where: str = "") -> str:
    """Write one error record; returns its path ("" when not written: the
    same error seen too often, or the folder not writable)."""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    last = traceback.extract_tb(tb)[-1] if tb is not None else None
    sig = (getattr(exc_type, "__name__", str(exc_type)),
           (last.filename, last.lineno) if last is not None else None)
    n = _state["seen"].get(sig, 0) + 1
    _state["seen"][sig] = n
    if n > _REPEAT_QUIET:
        return ""
    folder = log_dir()
    try:
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = os.path.join(folder, f"crash_{stamp}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("Multi-DICOMviewer error record\n")
            f.write(datetime.datetime.now().isoformat(timespec="seconds")
                    + "\n")
            for line in _versions():
                f.write(line + "\n")
            if where:
                f.write(f"where: {where}\n")
            if n > 1:
                f.write(f"(the same error, {n}× this session)\n")
            f.write("\n" + text)
        _prune(folder)
        return path
    except OSError:
        return ""


#: VTK / Qt messages of one session (user 2026-12-05: the red VTK error
#: lines in the terminal were lost when it was closed): written to
#: ``session_YYYYmmdd_HHMMSS.log``; the same message again is counted, not
#: written again; the file stops at NOTE_MAX bytes; the newest NOTE_KEEP kept.
NOTE_MAX = 2_000_000
NOTE_KEEP = 20
#: a message seen this many times: written again only every NOTE_EVERY-th
NOTE_REPEAT = 3
NOTE_EVERY = 200
_note = {"path": "", "size": 0, "seen": {}, "full": False}
_note_lock = threading.Lock()


def note(kind: str, text) -> None:
    """Keep one VTK / Qt message (*kind* "vtk" / "qt") in this session's log
    file. Never raises."""
    try:
        txt = str(text or "").rstrip()
        if not txt:
            return
        with _note_lock:
            if _note["full"]:
                return
            sig = (kind, txt[:240])
            n = _note["seen"].get(sig, 0) + 1
            _note["seen"][sig] = n
            if n > NOTE_REPEAT and n % NOTE_EVERY:
                return
            if not _note["path"]:
                folder = log_dir()
                os.makedirs(folder, exist_ok=True)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                _note["path"] = os.path.join(folder, f"session_{stamp}.log")
                head = ("Multi-DICOMviewer session messages (VTK / Qt)\n"
                        + "\n".join(_versions()) + "\n\n")
                with open(_note["path"], "w", encoding="utf-8") as f:
                    f.write(head)
                _note["size"] = len(head.encode("utf-8"))
                try:
                    old = sorted(x for x in os.listdir(folder)
                                 if x.startswith("session_")
                                 and x.endswith(".log"))
                    for x in old[:-NOTE_KEEP]:
                        os.remove(os.path.join(folder, x))
                except OSError:
                    pass
            t = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
            rep = f" (×{n})" if n > 1 else ""
            line = f"{t} [{kind}]{rep} {txt}\n"
            if _note["size"] + len(line) > NOTE_MAX:
                line = f"{t} (log full — later messages not kept)\n"
                _note["full"] = True
            with open(_note["path"], "a", encoding="utf-8") as f:
                f.write(line)
            _note["size"] += len(line.encode("utf-8"))
    except Exception:                                    # noqa: BLE001
        pass


_op = {"n": 0}


def op(text) -> None:
    """One operation record (user 2026-12-23: which action came before a
    VTK error / a crash?) in this session's log — the kind of action and a
    pane number only, never a patient detail. Numbered, so a repeat is
    written too (note() would only count it). Never raises."""
    try:
        with _note_lock:
            _op["n"] += 1
            n = _op["n"]
        note("op", f"#{n} {text}")
    except Exception:                                    # noqa: BLE001
        pass


#: VTK's own errors / warnings (they go to the terminal from C++, past any
#: Python hook) — VTK writes them to ``vtk_YYYYmmdd_HHMMSS.log`` as well;
#: stopped once over VTK_LOG_MAX bytes (checked by vtk_log_check); the
#: newest NOTE_KEEP kept.
VTK_LOG_MAX = 20_000_000
_vtk = {"path": ""}


def vtk_log_start() -> str:
    """VTK errors / warnings of this session to a file too. Returns its
    path ("" when not possible). Never raises."""
    try:
        from vtkmodules.vtkCommonCore import vtkLogger
        folder = log_dir()
        os.makedirs(folder, exist_ok=True)
        try:
            old = sorted(x for x in os.listdir(folder)
                         if x.startswith("vtk_") and x.endswith(".log"))
            for x in old[:-(NOTE_KEEP - 1)]:
                os.remove(os.path.join(folder, x))
        except OSError:
            pass
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(folder, f"vtk_{stamp}.log")
        vtkLogger.LogToFile(path, vtkLogger.APPEND,
                            vtkLogger.VERBOSITY_WARNING)
        _vtk["path"] = path
        return path
    except Exception:                                    # noqa: BLE001
        return ""


def vtk_log_check() -> None:
    """Stop the VTK log file once it is over VTK_LOG_MAX (a flood of the
    same GL error on every frame must not fill the disk)."""
    p = _vtk["path"]
    if not p:
        return
    try:
        if os.path.getsize(p) > VTK_LOG_MAX:
            from vtkmodules.vtkCommonCore import vtkLogger
            vtkLogger.EndLogToFile(p)
            _vtk["path"] = ""
            with open(p, "a", encoding="utf-8") as f:
                f.write("\n(log full — later VTK messages not kept)\n")
    except Exception:                                    # noqa: BLE001
        pass


def _hook(exc_type, exc, tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    try:
        traceback.print_exception(exc_type, exc, tb)    # the terminal, too
    except Exception:                                    # noqa: BLE001
        pass
    if _state["busy"]:                                   # (an error in here)
        return
    _state["busy"] = True
    try:
        path = record(exc_type, exc, tb)
        fn = _state["notify"]
        if path and fn is not None:
            try:
                fn(path)
            except Exception:                            # noqa: BLE001
                pass
    finally:
        _state["busy"] = False


def _thread_hook(args) -> None:
    if args.exc_type is SystemExit:
        return
    try:
        traceback.print_exception(args.exc_type, args.exc_value,
                                  args.exc_traceback)
    except Exception:                                    # noqa: BLE001
        pass
    record(args.exc_type, args.exc_value, args.exc_traceback,
           where=f"thread {getattr(args.thread, 'name', '?')}")


def install(folder: str | None = None) -> None:
    """Catch and record uncaught errors from now on (once per process)."""
    if folder:
        _state["dir"] = folder
    if _state["installed"]:
        return
    _state["installed"] = True
    sys.excepthook = _hook
    threading.excepthook = _thread_hook
    try:                                     # a crash below Python
        import faulthandler
        d = log_dir()
        os.makedirs(d, exist_ok=True)
        fh = open(os.path.join(d, "native_crash.log"), "a",
                  encoding="utf-8")
        fh.write(f"--- start {datetime.datetime.now().isoformat()} "
                 f"pid {os.getpid()}\n")
        fh.flush()
        _state["fh"] = fh                    # kept open (faulthandler)
        faulthandler.enable(file=fh, all_threads=True)
    except Exception:                                    # noqa: BLE001
        pass


# ---- hang records (user 2026-12-30) ----------------------------------------
# The Mac app froze while the VR was turned (the macOS hang report: the GPU
# was reset, a wgpu thread waited for it for ever and the GUI thread waited
# for that thread) and nothing of the app's own state was left after the
# forced quit. A watchdog thread now writes every thread's Python stack to
# ``hang_YYYYmmdd_HHMMSS.txt`` once the GUI thread has not answered for
# HANG_S seconds (a heartbeat timer on the GUI thread stops then), again
# after HANG_AGAIN_S (still stuck at the same place?), and notes when it
# answers again. A long computation on the GUI thread is recorded too.
# Stacks and versions only — no patient data.
HANG_S = 8.0
HANG_AGAIN_S = 30.0
HANG_KEEP = 20
_hang = {"beat": 0.0, "stop": None, "thread": None, "timer": None,
         "path": "", "since": 0.0, "again": False}


def hang_beat() -> None:
    """The GUI thread is alive (its heartbeat timer)."""
    import time
    _hang["beat"] = time.monotonic()


def _hang_stacks() -> str:
    names = {t.ident: t.name for t in threading.enumerate()}
    main_id = threading.main_thread().ident
    frames = sys._current_frames()
    out = []
    for tid in sorted(frames, key=lambda i: i != main_id):
        if tid == threading.get_ident():
            continue                                 # (the watchdog itself)
        tag = " [GUI thread]" if tid == main_id else ""
        out.append(f"--- thread {names.get(tid, '?')} ({tid}){tag}\n"
                   + "".join(traceback.format_stack(frames[tid])))
    return "\n".join(out)


def hang_write(stuck_s: float) -> str:
    """Write a hang record now (every thread's stack); its path or ""."""
    folder = log_dir()
    try:
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(folder, f"hang_{stamp}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("Multi-DICOMviewer hang record — the GUI thread did not "
                    f"answer for {stuck_s:.0f} s (a long computation or a "
                    "real hang)\n")
            f.write(datetime.datetime.now().isoformat(timespec="seconds")
                    + "\n")
            for line in _versions():
                f.write(line + "\n")
            if _note["path"]:
                f.write(f"session log: {os.path.basename(_note['path'])}\n")
            f.write("\n" + _hang_stacks())
        try:
            old = sorted(n for n in os.listdir(folder)
                         if n.startswith("hang_") and n.endswith(".txt"))
            for n in old[:-HANG_KEEP]:
                os.remove(os.path.join(folder, n))
        except OSError:
            pass
        return path
    except OSError:
        return ""


def _hang_append(text: str) -> None:
    p = _hang["path"]
    if not p:
        return
    try:
        with open(p, "a", encoding="utf-8") as f:
            f.write(text)
    except OSError:
        pass


def _hang_loop(stop, limit: float, again: float, poll: float) -> None:
    import time
    while not stop.wait(poll):
        b = _hang["beat"]
        if not b:
            continue
        dt = time.monotonic() - b
        if dt >= limit and not _hang["path"]:
            _hang["since"] = b
            _hang["again"] = False
            _hang["path"] = hang_write(dt)
            note("hang", f"the GUI thread has not answered for {dt:.0f} s → "
                         f"{os.path.basename(_hang['path'])}")
        elif _hang["path"] and dt >= again and not _hang["again"]:
            _hang["again"] = True
            _hang_append(f"\n===== still not answering after {dt:.0f} s "
                         f"({datetime.datetime.now().isoformat(timespec='seconds')}"
                         ") =====\n" + _hang_stacks())
        elif _hang["path"] and dt < limit:
            took = max(0.0, b - _hang["since"])
            _hang_append(f"\n===== answering again after about {took:.0f} s "
                         "=====\n")
            note("hang", f"answering again after about {took:.0f} s")
            _hang["path"] = ""


def install_hang_watch(parent=None, limit: float = HANG_S,
                       again: float = HANG_AGAIN_S, beat_ms: int = 1000,
                       poll: float = 0.5) -> bool:
    """Start the hang watchdog (once): a heartbeat QTimer (parent *parent*)
    on the GUI thread + a daemon thread that writes the hang records. Call
    on the GUI thread. True when started. Never raises."""
    if _hang["thread"] is not None:
        return False
    try:
        from PyQt6.QtCore import QTimer
        tm = QTimer(parent)
        tm.timeout.connect(hang_beat)
        tm.start(int(beat_ms))
        hang_beat()
        stop = threading.Event()
        th = threading.Thread(target=_hang_loop, name="mdv-hang-watch",
                              args=(stop, float(limit), float(again),
                                    float(poll)), daemon=True)
        _hang.update(timer=tm, stop=stop, thread=th, path="")
        th.start()
        return True
    except Exception:                                    # noqa: BLE001
        return False


def stop_hang_watch() -> None:
    """Stop the watchdog (tests)."""
    st, th, tm = _hang["stop"], _hang["thread"], _hang["timer"]
    if st is not None:
        st.set()
    if th is not None:
        th.join(timeout=2)
    if tm is not None:
        try:
            tm.stop()
        except Exception:                                # noqa: BLE001
            pass
    _hang.update(stop=None, thread=None, timer=None, path="", beat=0.0)
