"""Load-time measurement (user 2026-12-05: on Windows a .territory.json drop
takes much longer than on the Mac until the VR shows).

Off unless the environment variable ``MDV_PROFILE=1`` is set (e.g. started
with ``tools/Multi-DicomViewer-profile.bat``). When on, one session runs from
:func:`begin` (the drop) to :func:`finish`; it records

* wall-clock marks of the load steps (:func:`mark`), and
* a cProfile of the GUI thread over the whole session,

and writes ``~/.multi-dicomviewer/logs/territory_profile_YYYYmmdd_HHMMSS.txt``.
The file holds step names, function names and seconds only — no patient
data, no data paths (the home folder in code paths is written as ``~``).
"""
from __future__ import annotations

import datetime
import io
import os
import sys
import time

KEEP = 10
#: a session not finished by then is written anyway (a step failed)
_SAFETY_MS = 300_000

_state: dict = {"prof": None, "t0": 0.0, "marks": [], "label": "",
                "info": [], "dir": ""}


def enabled() -> bool:
    return os.environ.get("MDV_PROFILE", "") not in ("", "0")


def active() -> bool:
    return _state["prof"] is not None


def log_dir() -> str:
    if _state["dir"]:
        return _state["dir"]
    from multi_dicomviewer.core.settings import SETTINGS_DIR
    return os.path.join(str(SETTINGS_DIR), "logs")


def begin(label: str) -> bool:
    """Start a session (no-op when off or one already runs)."""
    if not enabled() or active():
        return False
    import cProfile
    _state.update(t0=time.perf_counter(), marks=[], label=str(label), info=[])
    prof = cProfile.Profile()
    try:
        prof.enable()
    except ValueError:                       # another profiler is active
        return False
    _state["prof"] = prof
    mark("start")
    try:
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(_SAFETY_MS, lambda: finish("timeout"))
    except Exception:                                    # noqa: BLE001
        pass
    return True


def mark(step: str) -> None:
    """Record the wall time of *step* (no-op without a session)."""
    if active():
        _state["marks"].append((time.perf_counter() - _state["t0"], str(step)))


def info(text: str) -> None:
    """A context line for the report (e.g. the volume size)."""
    if active():
        _state["info"].append(str(text))


def finish_later(ms: int, reason: str = "done") -> None:
    """Finish after *ms* — deferred renders / timers still land in it."""
    if not active():
        return
    from PyQt6.QtCore import QTimer
    QTimer.singleShot(int(ms), lambda: finish(reason))


def _clean(text: str) -> str:
    """Code paths without folders that name the user: the app folder → <app>,
    Python → <python>, the home folder → ~, the login name → <user>."""
    app = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    pairs = [(app, "<app>"), (sys.prefix, "<python>"),
             (sys.base_prefix, "<python>"), (os.path.expanduser("~"), "~")]
    for src, dst in sorted(pairs, key=lambda p: -len(p[0] or "")):
        for h in {src, src.replace("\\", "/")}:
            if h and len(h) > 3:
                text = text.replace(h, dst)
    for var in ("USERNAME", "USER", "LOGNAME"):
        name = os.environ.get(var, "")
        if len(name) >= 3:
            text = text.replace(name, "<user>")
    return text


def finish(reason: str = "done") -> str:
    """Stop the session and write the report; returns its path ("" if none)."""
    prof = _state["prof"]
    if prof is None:
        return ""
    mark(f"finish ({reason})")
    try:
        prof.disable()
    except Exception:                                    # noqa: BLE001
        pass
    _state["prof"] = None
    try:
        return _write(prof)
    except Exception:                                    # noqa: BLE001
        import traceback
        traceback.print_exc()
        return ""


def _versions() -> list[str]:
    out = [f"Python {sys.version.split()[0]} ({sys.platform})"]
    try:
        from multi_dicomviewer.config import APP_VERSION
        out.append(f"Multi-DICOMviewer {APP_VERSION}")
    except Exception:                                    # noqa: BLE001
        pass
    try:
        import vtkmodules
        out.append(f"VTK {getattr(vtkmodules, '__version__', '?')}")
    except Exception:                                    # noqa: BLE001
        pass
    out.append(f"CPU {os.cpu_count()}")
    return out


def _write(prof) -> str:
    import pstats
    folder = log_dir()
    os.makedirs(folder, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(folder, f"territory_profile_{stamp}.txt")
    lines = [f"Multi-DICOMviewer load profile — {_state['label']}",
             " / ".join(_versions())]
    lines += _state["info"]
    lines += ["", "== steps (seconds from the drop) ==",
              "    total    step  name"]
    prev = 0.0
    for t, name in _state["marks"]:
        lines.append(f"  {t:7.2f}  {t - prev:6.2f}  {name}")
        prev = t
    for sort, n in (("cumulative", 70), ("tottime", 40)):
        buf = io.StringIO()
        st = pstats.Stats(prof, stream=buf)
        st.sort_stats(sort).print_stats(n)
        lines += ["", f"== cProfile by {sort} (top {n}) ==", buf.getvalue()]
    with open(path, "w", encoding="utf-8") as f:
        f.write(_clean("\n".join(lines)) + "\n")
    try:
        old = sorted(p for p in os.listdir(folder)
                     if p.startswith("territory_profile_"))
        for p in old[:-KEEP]:
            os.remove(os.path.join(folder, p))
    except OSError:
        pass
    print(f"[perf] load profile written: {path}", flush=True)
    return path
