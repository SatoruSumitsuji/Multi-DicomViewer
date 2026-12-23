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
