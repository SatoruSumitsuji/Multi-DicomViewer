"""Draw Line/Point: after its lines are registered, 接続 runs at once
(user 2026-12-16) — its message added to the result, no warning window
(no roots yet → the reason told in the result instead).

    python tools/test_draw_line_point_connect.py
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
warned = []
QMessageBox.warning = staticmethod(lambda *a, **k: warned.append(a))
QMessageBox.information = staticmethod(lambda *a, **k: warned.append(a))
QMessageBox.exec = lambda self: warned.append("exec") or 0
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import autotrack_progress  # noqa: E402
from multi_dicomviewer.ui.coronary_tree_window import (  # noqa: E402
    CoronaryTreeWindow)
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


# ---- _connect(quiet=True): the message returned, no window ---------------
w = CoronaryTreeWindow(None)
w._use_uid("conn-ct")
W = []
w._warn = lambda msg: W.append(msg)
msg = w._connect(quiet=True)
check("no vessels, quiet: the reason returned, no warning",
      msg == t("先に CPR を読み込んでください。") and not W, (msg, W))
w._connect()
check("… the 接続 button (not quiet) still warns", len(W) == 1, W)
W.clear()
from multi_dicomviewer.core.coronary_territory import Vessel  # noqa: E402

w._tree.vessels["a"] = Vessel(vid="a", name="01", role="branch",
                              points=np.c_[np.linspace(0, 20, 5),
                                           np.zeros(5), np.zeros(5)])
msg = w._connect(quiet=True)
check("no root, quiet: the reason returned, no warning",
      msg == t("ルート (LM / LAD / LCX / RCA) を1本以上設定して"
               "ください。血管を右クリック →「役割」で設定できます。")
      and not W, (msg, W))

# ---- the Draw Line/Point finish: install → 接続 → the result told ---------
CALLS = []
TOLD = []
fw = SimpleNamespace(
    install_seed_lines=lambda *a, **k: CALLS.append("install") or {"n": 1},
    _connect=lambda quiet=False: CALLS.append(("connect", quiet))
    or "1 本を接続しました。",
    seed_lines_text=lambda out, skipped=0: "線 1 本を登録しました。",
    show=lambda: None, raise_=lambda: None)
fself = SimpleNamespace(
    _drawpoint_log_rec=lambda *a: {}, _drawpoint_log_write=lambda *a: None,
    _drawpoint_skip_text=lambda *a: "",
    coronary_overlay_refresh=lambda: CALLS.append("overlay"),
    refresh_ct_mode_bars=lambda: None,
    _seed_lines_install=lambda *a, **k: MainWindow._seed_lines_install(
        fself, *a, **k))                 # (12-17: shared with Make Line)
autotrack_progress.show_result = lambda parent, txt, ok=True: TOLD.append(txt)
res = SimpleNamespace(stop="done", lines=[object()], skipped=[])
viewer = SimpleNamespace(_coro_lm_get=lambda: {"ostia": {}})
out = MainWindow._seed_trace_finish(fself, viewer, res, [], [], fw, None, [],
                                    os.path.join(HOME, "dp"), {}, "")
check("finish: the lines installed, then 接続 (quiet), then the overlay",
      CALLS[:3] == ["install", ("connect", True), "overlay"], CALLS)
check("… the result tells the 接続 too",
      TOLD and (t("接続：") + "1 本を接続しました。") in TOLD[-1], TOLD)
check("… no warning window", not warned, warned)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
