# -*- coding: utf-8 -*-
"""スプライン補正 result message (user 2026-12-05): OK / OK（今後このメッセージ
は表示しない） / キャンセル. キャンセル undoes the correction; 「今後表示しない」
is remembered and the message is not shown again. Fake HOME, no real dialogs.

    python tools/test_lv_spline_msg.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui import lv_spline_msg as msg  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


shown = []
choice = {"text": ""}


def fake_exec(self):                              # click a button, no window
    labels = [b.text() for b in self.buttons()]
    shown.append(labels)
    for b in self.buttons():
        if b.text() == choice["text"]:
            b.click()
            break
    return 0


QMessageBox.exec = fake_exec
OK, NEVER, CANCEL = t("OK"), t("OK（今後このメッセージは表示しない）"), t("キャンセル")

choice["text"] = OK
check("OK: keep", msg.ask_keep(None, "T", "done") is True)
check("… three buttons: OK / OK（今後表示しない） / キャンセル",
      shown and shown[-1] == [OK, NEVER, CANCEL], shown[-1:])
choice["text"] = CANCEL
check("キャンセル: undo", msg.ask_keep(None, "T", "done") is False)
check("… still shown next time (nothing remembered)", not msg.hidden())
choice["text"] = NEVER
check("OK（今後表示しない）: keep", msg.ask_keep(None, "T", "done") is True)
check("… remembered (ui_state)", msg.hidden()
      and settings.load_ui_state(msg.HIDE_KEY) is True)
n = len(shown)
check("… then not shown again, kept",
      msg.ask_keep(None, "T", "done") is True and len(shown) == n)


class FakeModel:                                  # the fields the spline changes
    def __init__(self):
        self.epi_planes = {0.0: np.zeros((5, 3)), 60.0: np.ones((5, 3))}
        self.epi_contours = {0.0: np.zeros((4, 2))}
        self.epi_sax_levels = None
        self.epi_sax_extra = []
        self.built = 0

    def build(self):
        self.built += 1


m = FakeModel()
snap = msg.epi_snapshot(m)
m.epi_planes[0.0][:] = 7.0                         # the spline: in place …
m.epi_planes[120.0] = np.full((3, 3), 2.0)         # … and a new plane
m.epi_contours[0.0] = np.full((4, 2), 9.0)
m.epi_sax_levels, m.epi_sax_extra = [1.0, 2.0], [2.0]
msg.epi_restore(m, snap)
check("undo: the Epi planes as before (in-place changes too)",
      sorted(m.epi_planes) == [0.0, 60.0]
      and np.all(m.epi_planes[0.0] == 0) and np.all(m.epi_planes[60.0] == 1))
check("… contours, SAX levels, extra rings as before; rebuilt",
      np.all(m.epi_contours[0.0] == 0) and m.epi_sax_levels is None
      and m.epi_sax_extra == [] and m.built == 1)

for name in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    src = (ROOT / "multi_dicomviewer/viewers" / name).read_text("utf-8")
    seg = src.split("def _lv_sax_spline", 1)[1].split("\n    def ", 1)[0]
    check(f"{name}: snapshot before, ask after, undo on キャンセル",
          "lv_spline_msg.epi_snapshot(model)" in seg
          and "lv_spline_msg.ask_keep(" in seg
          and "lv_spline_msg.epi_restore(model, before)" in seg
          and "QMessageBox.information(\n            self.window(), title,\n"
              "            t(\"短軸スプライン補正：{L}" not in seg)

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
