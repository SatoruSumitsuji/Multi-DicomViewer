# -*- coding: utf-8 -*-
"""Hang records (user 2026-12-30: the Mac app froze under the VR — the GPU
was reset — and nothing of the app's state was left after the forced quit).
The watchdog writes every thread's Python stack to crash_logs/hang_*.txt
once the GUI thread has not answered for a while, again when still stuck,
notes when it answers again; a short pause writes nothing. The Mac app
starts it. Fake HOME, no dialogs.

    python tools/test_hang_watch.py
"""
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import crash_log, settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def pump(sec):
    t_end = time.monotonic() + sec
    while time.monotonic() < t_end:
        app.processEvents()
        time.sleep(0.02)


def hangs():
    d = crash_log.log_dir()
    if not os.path.isdir(d):
        return []
    return sorted(n for n in os.listdir(d) if n.startswith("hang_"))


# a thread standing for wgpu's poll thread (blocked waiting)
gate = threading.Event()
threading.Thread(target=lambda: gate.wait(30), name="gpu-poll-stand-in",
                 daemon=True).start()

check("started", crash_log.install_hang_watch(app, limit=0.6, again=1.6,
                                              beat_ms=100, poll=0.1))
check("… once only", not crash_log.install_hang_watch(app))
pump(0.5)
time.sleep(0.3)                                 # a short pause
pump(0.4)
check("a short pause (< the limit) writes nothing", hangs() == [], hangs())


def gui_stuck_in_here():
    time.sleep(2.2)                             # the GUI thread blocked


gui_stuck_in_here()
pump(0.6)                                       # answering again
h = hangs()
check("a block past the limit → one hang record", len(h) == 1, h)
txt = ""
if h:
    with open(os.path.join(crash_log.log_dir(), h[0]), encoding="utf-8") as f:
        txt = f.read()
check("… the GUI thread's stack, where it was stuck",
      "[GUI thread]" in txt and "gui_stuck_in_here" in txt, txt[:400])
check("… the other threads too (the waiting one)",
      "gpu-poll-stand-in" in txt and "gate.wait" in txt)
check("… the versions, no watchdog stack of its own",
      "Python " in txt and "mdv-hang-watch" not in txt)
check("… still stuck later → the stacks again",
      "still not answering after" in txt)
check("… answering again noted", "answering again after about" in txt)
pump(1.0)
check("running normally afterwards: nothing more", len(hangs()) == 1,
      hangs())
crash_log.stop_hang_watch()
gate.set()

src = (ROOT / "multi_dicomviewer" / "app.py").read_text(encoding="utf-8")
check("the Mac app starts it (after the error records)",
      'sys.platform == "darwin"' in src
      and "crash_log.install_hang_watch(app)" in src
      and src.index("crash_log.install()")
      < src.index("crash_log.install_hang_watch(app)"))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
