"""QApplication bootstrap (+ a force-restart helper for hung sessions)."""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import tempfile
import time

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QProxyStyle, QSplashScreen, QStyle,
)

from multi_dicomviewer.config import APP_NAME, APP_VERSION


class _LeftDockTabsStyle(QProxyStyle):
    """macOS centres the QMainWindow dock-area tab bar (Studies / Case
    Presentation / Coronary Tree); force it LEFT-aligned like Windows. Only the
    one tab-bar-alignment style hint is overridden — everything else delegates to
    the native style, so the look is unchanged otherwise."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        if hint == QStyle.StyleHint.SH_TabBar_Alignment:
            return int(Qt.AlignmentFlag.AlignLeft)
        return super().styleHint(hint, option, widget, returnData)

#: Minimum time (s) the start-up splash stays up — so the version/contact is
#: readable even when the heavy import finished sooner. Same on every platform.
_MIN_SPLASH_S = 3.0
# NOTE: MainWindow is imported LAZILY inside main(), AFTER the splash is shown.
# It pulls in pydicom/numpy/pylibjpeg/etc. (~1s+ — the bulk of startup), so
# importing it at module load would block with nothing on screen.

#: Where the running session records its PID + how to relaunch itself, so the
#: external "restart" shortcut can force-kill a hung instance and reopen it
#: WITHOUT the user touching Task Manager. In the system temp dir so it works
#: regardless of where the app was launched from.
_SESSION_FILE = os.path.join(tempfile.gettempdir(), "multi_dicomviewer_session.json")


def _relaunch_argv() -> list[str]:
    """The command that re-launches this app exactly as it was started.

    * Frozen macOS .app: relaunch the BUNDLE via `open -n` (running the inner
      Mach-O binary directly can mis-set the bundle environment / Gatekeeper).
    * Frozen Windows/Linux: argv[0] IS the executable, so [exe, *args].
    * Dev (`python run.py …`): [python, run.py, *args]."""
    extra = list(sys.argv[1:])
    if getattr(sys, "frozen", False):
        if sys.platform == "darwin":
            i = sys.executable.find(".app/")
            if i != -1:
                app = sys.executable[: i + 4]      # ".../Multi-DicomViewer.app"
                return ["open", "-n", app] + (["--args", *extra] if extra else [])
        return [sys.executable, *extra]
    return [sys.executable, os.path.abspath(sys.argv[0]), *extra]


def _write_session() -> None:
    """Record this process so the restart shortcut can find and relaunch it."""
    try:
        data = {"pid": os.getpid(), "argv": _relaunch_argv(), "cwd": os.getcwd()}
        with open(_SESSION_FILE, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        atexit.register(_clear_session)
    except OSError:
        pass            # recording is best-effort; never block startup


def _clear_session() -> None:
    try:
        os.remove(_SESSION_FILE)
    except OSError:
        pass


def _kill_pid(pid: int) -> None:
    """Force-kill *pid* and its children (Windows: taskkill /F /T). Best-effort
    — a stale/already-gone PID is fine (the relaunch below still runs)."""
    if pid <= 0:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            os.kill(pid, 9)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass


def _restart() -> int:
    """`--restart` entry: kill the (possibly hung) recorded instance, then
    relaunch it. Runs as a SEPARATE short-lived process, so it works even when
    the GUI is completely frozen. Falls back to a plain launch if no session
    file exists."""
    argv = [sys.executable, os.path.abspath(sys.argv[0])]
    cwd = os.getcwd()
    try:
        with open(_SESSION_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        _kill_pid(int(data.get("pid", 0)))
        argv = data.get("argv") or argv
        cwd = data.get("cwd") or cwd
    except (OSError, ValueError):
        # No/garbled session file → just open a fresh instance below.
        argv = [a for a in argv if a != "--restart"]
    # Strip --restart from the relaunch command so we don't recurse.
    argv = [a for a in argv if a != "--restart"]
    # Detach the relaunched app so it outlives this helper (and the Terminal
    # the macOS .command ran in): Windows → its own process group; POSIX →
    # a new session.
    kwargs: dict = {"cwd": cwd, "close_fds": True}
    if os.name == "nt":
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(argv, **kwargs)
    except OSError as exc:
        sys.stderr.write(f"[restart] failed to relaunch {argv!r}: {exc}\n")
        return 1
    return 0


def _make_splash() -> QSplashScreen:
    """In-code splash (no image asset) shown the instant Qt is up: app name,
    version, a one-line description, terms of use and contact. The SAME content is
    shown on every platform while the heavy DICOM stack imports."""
    pm = QPixmap(480, 340)
    pm.fill(QColor(28, 30, 36))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    rect = pm.rect()
    top = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop

    def line(y, text, size, color, bold=False):
        f = QFont()
        f.setPointSize(size)
        f.setBold(bold)
        p.setFont(f)
        p.setPen(color)
        p.drawText(rect.adjusted(0, y, 0, 0), top, text)

    line(48, APP_NAME, 22, QColor(236, 239, 245), bold=True)
    line(96, f"v{APP_VERSION}", 11, QColor(150, 200, 255))
    # The saved UI language is applied before the splash is drawn.
    try:
        from multi_dicomviewer import i18n
        from multi_dicomviewer.core import settings
        i18n.set_language(settings.load_language())
        from multi_dicomviewer.i18n import t
    except Exception:                        # noqa: BLE001 — never block start
        def t(s, **_k):
            return s
    line(142, t("研究用DICOMビューワ"), 13, QColor(210, 214, 222))
    line(178, t("研究・教育用"), 12, QColor(255, 200, 90), bold=True)
    line(206, t("本アプリの使用による不具合の責任は使用者にあります"),
         11, QColor(255, 200, 90), bold=True)
    line(248, t("問い合わせ先：") + "satoru@sumi2g.sakura.ne.jp",
         11, QColor(170, 176, 186))
    # Loading hint, bottom.
    f = QFont()
    f.setPointSize(10)
    p.setFont(f)
    p.setPen(QColor(120, 126, 136))
    p.drawText(rect.adjusted(0, 0, 0, -16),
               Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
               t("起動中…"))
    p.end()
    splash = QSplashScreen(pm)
    splash.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    return splash


def _install_vtk_log_filter() -> None:
    """Filter the benign, repetitive ``wglMakeCurrent failed`` message on VTK's
    classic ``vtkOutputWindow`` path. This is now just insurance: the real cause
    of the flood on opening a 2nd 3-D CT — the 1st CT's render windows being torn
    down with a live GL context — is fixed at the source (the demoted CT viewer is
    finalize_gl()'d before deleteLater in MainWindow._free_pane_ct_for_reload), so
    VTK's loguru stderr is left ON for full diagnosability. Best-effort."""
    try:
        from vtkmodules.vtkCommonCore import vtkOutputWindow
    except Exception:                                    # noqa: BLE001
        return
    _drop = ("wglMakeCurrent failed",)

    class _FilteredOutput(vtkOutputWindow):
        def DisplayText(self, txt):                      # noqa: N802 (VTK override)
            try:
                if txt and any(s in txt for s in _drop):
                    return                               # swallow the GL teardown spam
            except Exception:                            # noqa: BLE001
                pass
            try:
                sys.stderr.write(txt or "")
            except Exception:                            # noqa: BLE001
                pass
            # kept in crash_logs/session_*.log too (user 2026-12-05: the
            # terminal's red lines were lost when it was closed)
            try:
                from multi_dicomviewer.core import crash_log
                crash_log.note("vtk", txt)
            except Exception:                            # noqa: BLE001
                pass

    try:
        vtkOutputWindow.SetInstance(_FilteredOutput())
    except Exception:                                    # noqa: BLE001
        pass


def _install_qt_message_filter() -> None:
    """Drop the benign, repetitive Qt warning
    ``QWidgetWindow(...) must be a top level window.`` — emitted when a
    NON-top-level window (a VTK CT canvas / a docked panel) gets a geometry op
    during layout / VR realize / dock float. It is harmless (display + behaviour
    are fine) but floods the terminal. Every OTHER Qt message passes through.
    Best-effort."""
    try:
        from PyQt6.QtCore import qInstallMessageHandler
    except Exception:                                    # noqa: BLE001
        return
    _drop = ("must be a top level window",)

    def _handler(mode, context, message):
        try:
            if message and any(s in message for s in _drop):
                return
        except Exception:                                # noqa: BLE001
            pass
        try:
            sys.stderr.write((message or "") + "\n")
        except Exception:                                # noqa: BLE001
            pass
        try:
            from multi_dicomviewer.core import crash_log
            crash_log.note("qt", message)
        except Exception:                                # noqa: BLE001
            pass

    try:
        qInstallMessageHandler(_handler)
    except Exception:                                    # noqa: BLE001
        pass


def main(argv: list[str]) -> int:
    # External "restart" shortcut launches us with --restart: kill the hung
    # instance and reopen it, then exit (no GUI for this helper process).
    if "--restart" in argv:
        return _restart()

    app = QApplication(argv)
    # an uncaught Python error → a record in ~/.multi-dicomviewer/crash_logs
    # and the app goes on (user 2026-12-03: PyQt6 ended the app — Qt6Core
    # 0xc0000409 — and the error was lost with the terminal)
    try:
        from multi_dicomviewer.core import crash_log
        crash_log.install()
    except Exception:                                    # noqa: BLE001
        crash_log = None
    # Mac: the GUI thread not answering for 8 s → every thread's Python
    # stack in crash_logs/hang_*.txt (user 2026-12-30: a freeze under the VR,
    # the GPU reset, nothing of the app's state left after the forced quit)
    if crash_log is not None and sys.platform == "darwin":
        crash_log.install_hang_watch(app)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    _install_vtk_log_filter()               # silence the benign wglMakeCurrent spam
    _install_qt_message_filter()            # drop the benign "top level window" warning
    # VTK's own errors (red ERR| lines from C++) kept in crash_logs/vtk_*.log
    # too — they were lost with the terminal (user 2026-12-05); size-checked
    # every minute
    if crash_log is not None:
        crash_log.vtk_log_start()
        from PyQt6.QtCore import QTimer
        _vtk_log_timer = QTimer(app)
        _vtk_log_timer.timeout.connect(crash_log.vtk_log_check)
        _vtk_log_timer.start(60_000)

    # macOS centres dock tab bars; left-align them to match Windows. The proxy
    # (no explicit base) lazily recreates a fresh instance of the current native
    # style, so only the tab alignment changes and nothing is double-owned.
    if sys.platform == "darwin":
        try:
            app.setStyle(_LeftDockTabsStyle())
        except Exception:                                # noqa: BLE001
            pass

    # Windows: give the process an explicit AppUserModelID so every top-level
    # window it opens (main + CoSync + the other tool windows) is grouped under
    # ONE taskbar button — the app's own, not python.exe's. Hovering that button
    # then shows a live thumbnail per open window, each selectable. Without this
    # the windows scatter under Python's icon (or don't group at all).
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "Sumi2g.MultiDicomViewer")
        except Exception:
            pass          # best-effort; grouping is cosmetic, never block start

    # A frozen Windows/Linux build shows a NATIVE PyInstaller splash before
    # Python even starts (see the .spec) — the only thing that can cover the
    # first 2-3 s while the big Qt/DICOM DLLs cold-load. macOS / dev runs have
    # none.
    try:
        import pyi_splash                       # only exists in the native build
        have_native_splash = True
    except Exception:
        have_native_splash = False

    # Show our Qt info-splash (app name + version + contact) on EVERY platform
    # so the content is identical everywhere; close the native one once ours is
    # up so the two don't stack (option A).
    splash = _make_splash()
    splash.show()
    app.processEvents()
    if have_native_splash:
        try:
            import pyi_splash
            pyi_splash.close()
        except Exception:
            pass

    splash_start = time.monotonic()
    _write_session()
    from multi_dicomviewer.ui.main_window import MainWindow   # heavy import

    initial = argv[1] if len(argv) > 1 else None
    win = MainWindow(initial_folder=initial)
    if crash_log is not None:
        def _crash_note(path, _w=win):
            from multi_dicomviewer.i18n import t
            try:
                _w.statusBar().showMessage(t("エラーが発生したため記録しました（アプリはそのまま使えます）: {p}", p=path),
                                           30000)
            except Exception:                            # noqa: BLE001
                pass
        crash_log.set_notify(_crash_note)

    # Keep the splash up for at least _MIN_SPLASH_S, even if the import finished
    # sooner, then reveal the window and close the splash. singleShot(0) simply
    # fires on the next event-loop pass when the minimum has already elapsed.
    remaining_ms = max(
        0, int((_MIN_SPLASH_S - (time.monotonic() - splash_start)) * 1000)
    )

    def _reveal():
        win.showMaximized()
        splash.finish(win)

    QTimer.singleShot(remaining_ms, _reveal)
    # The CT viewer module (VTK) is imported on first CT open — ~2 s of a
    # .territory.json drop on Windows (user 2026-12-05). Import it on a
    # background thread a moment after start-up instead (no instance is
    # made; the window stays responsive).
    if sys.platform != "darwin":
        def _preload_ct():
            try:
                import multi_dicomviewer.viewers.ct_viewer  # noqa: F401
            except Exception:                            # noqa: BLE001
                pass
            # …and the Coronary Tree window (+ scipy.spatial): ~1.9 s of
            # the first .corotree / .territory drop (2026-12-06)
            try:
                import multi_dicomviewer.ui.coronary_tree_window  # noqa: F401
            except Exception:                            # noqa: BLE001
                pass
        import threading as _th
        QTimer.singleShot(remaining_ms + 1500, lambda: _th.Thread(
            target=_preload_ct, name="mdv-preload-ct", daemon=True).start())
    from multi_dicomviewer.ui import input_debug   # MDV_INPUT_DEBUG=1 only
    input_debug.install(app)
    return app.exec()
