"""Load-time measurement mode (user 2026-12-05: a .territory.json drop is slow
on Windows; measured on the main PC with MDV_PROFILE=1, the report pasted).

Checks:
  * off (no MDV_PROFILE): nothing recorded, no file
  * on: steps + cProfile written to <settings>/logs/territory_profile_*.txt
  * the home folder in code paths is written as ~ (no user name)
  * finish_later finishes from the event loop; the safety timeout too
  * the Territory open path (_ct_territory_open) records its steps
  * only the newest KEEP reports are kept

    python tools/test_perf_trace.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.pop("MDV_PROFILE", None)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import perf_trace as pt  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


def reports():
    d = pt.log_dir()
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, p) for p in os.listdir(d)
                  if p.startswith("territory_profile_"))


def busy_work():
    import numpy as np
    a = np.random.rand(200, 200)
    for _ in range(5):
        a = a @ a.T / 200.0
    return float(a.sum())


# ---- off ----------------------------------------------------------------
check("off: begin does nothing", pt.begin("x") is False and not pt.active())
pt.mark("m")
check("off: finish writes nothing", pt.finish() == "" and reports() == [])

# ---- on -----------------------------------------------------------------
os.environ["MDV_PROFILE"] = "1"
check("log folder is under the settings folder",
      pt.log_dir().startswith(str(settings.SETTINGS_DIR)), pt.log_dir())
check("on: begin starts a session", pt.begin("unit") and pt.active())
check("a second begin is ignored", pt.begin("again") is False)
pt.info("CT dims (512, 512, 300)")
busy_work()
pt.mark("step A")
time.sleep(0.05)
pt.mark("step B")
path = pt.finish("unit done")
check("finish writes the report", bool(path) and os.path.isfile(path), path)
txt = open(path, encoding="utf-8").read() if path else ""
check("report has the steps in order",
      txt.find("start") < txt.find("step A") < txt.find("step B")
      < txt.find("finish (unit done)"))
check("report has the info line", "CT dims (512, 512, 300)" in txt)
check("report has both cProfile tables",
      "cProfile by cumulative" in txt and "cProfile by tottime" in txt)
check("cProfile saw the work", "busy_work" in txt)
check("session closed", not pt.active())
home = os.path.expanduser("~")
check("home folder → ~", pt._clean(home + "\\a\\b.py") == "~\\a\\b.py"
      and pt._clean(home.replace("\\", "/") + "/a.py") == "~/a.py")
check("report holds no home folder path", home not in txt)
check("report holds no Python / app folder path",
      sys.base_prefix not in txt and str(ROOT) not in txt
      and "<python>" in txt and "<app>" in txt)
user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
check("report holds no login name", len(user) < 3 or user not in txt, user)

# ---- finish_later from the event loop ------------------------------------
pt.begin("later")
pt.finish_later(50, "later done")
t0 = time.time()
while pt.active() and time.time() - t0 < 5:
    app.processEvents()
    time.sleep(0.01)
check("finish_later finishes from the event loop", not pt.active())
check("its report says so", "finish (later done)"
      in open(reports()[-1], encoding="utf-8").read())

# ---- safety timeout ------------------------------------------------------
pt._SAFETY_MS = 50
pt.begin("stuck")
t0 = time.time()
while pt.active() and time.time() - t0 < 5:
    app.processEvents()
    time.sleep(0.01)
check("a session left open is written on the timeout", not pt.active()
      and "finish (timeout)" in open(reports()[-1], encoding="utf-8").read())
pt._SAFETY_MS = 300_000

# ---- the Territory open path records its steps -----------------------------
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402


class W:
    _full_lv_path = ""
    _last_path = ""

    def set_territory_color(self, on):
        busy_work()


class V:
    def _ct_territory_enter(self, full):
        return True


class Shell:
    _corotree_win = W()

    def ct_tree_show(self, v, on):
        pass


pt.begin("open path")
ok = MainWindow._ct_territory_open(Shell(), V(), {})
names = [n for _t, n in pt._state["marks"]]
pt.finish()
check("_ct_territory_open ok", ok)
check("its steps are recorded",
      names[1:4] == ["ct_tree_show", "_ct_territory_enter (LV + axis views)",
                     "set_territory_color (territory colour)"], names)

# ---- keep the newest KEEP ------------------------------------------------
for _ in range(pt.KEEP + 2):
    pt.begin("k")
    pt.finish()
    time.sleep(1.05)                         # a new file name per second
check(f"only the newest {pt.KEEP} reports kept", len(reports()) == pt.KEEP,
      str(len(reports())))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
