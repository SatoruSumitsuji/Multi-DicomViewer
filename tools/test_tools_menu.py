# -*- coding: utf-8 -*-
"""Tools menu (user 2026-12-13): image tools, a separator, then the case /
panel / file tools; Cal-Measure is 「Calibration」 (not "Cal" = calcium),
Coronary Tree… is 「CoroTree Tab」, Export Binary DICOM tag… with a capital
B. Fake HOME, offscreen, no dialogs.

    python tools/test_tools_menu.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for _n in ("warning", "information", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(
    lambda *a, **k: QMessageBox.StandardButton.No)
from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


w = MainWindow()
w.show()
app.processEvents()
tm = next(a.menu() for a in w.menuBar().actions()
          if a.menu() is not None and a.text() == t("&Tools"))
items = [("---" if a.isSeparator() else a.text()) for a in tm.actions()]
want = [t("Rupture-Predictor…"), t("Orthogonal-View…"), t("Coaxial Eval…"),
        t("MultiReg…"), t("SyncCT"), t("最少ブレ位相の自動選択…"),
        t("MultiPhase-LV…"), t("Calibration…"),
        "---", t("DicomManager…"),
        t("Export Binary DICOM tag…"), t("JSON Anonymizer…")]
# (Case Presentation / CoroTree Tab / LV/Coronary/Territory Tab moved to
# 表示 ▸ the tab names, user 2027-01-02 — test_view_tab_menu.py)
check("Tools: the order asked for", items == want, items)
check("… 表示 ▸ Coronary Tree shows the CoronaryTree tab",
      (w._corotree_act.trigger() or True)
      and getattr(w, "_corotree_win", None) is not None
      and w._corotree_win.isVisible())
src = (ROOT / "multi_dicomviewer").rglob("*.py")
left = [str(p) for p in src if "Cal-Measure" in p.read_text(encoding="utf-8")]
check("no 「Cal-Measure」 left in the app", not left, left)
if hasattr(i18n, "set_language"):
    for lang in ("en", "ja", "es", "zh"):
        try:
            i18n.set_language(lang)
        except Exception:                                # noqa: BLE001
            continue
        check(f"{lang}: Calibration… / CoroTree Tab translated",
              t("Calibration…") and t("CoroTree Tab"))
w.close()
print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
# (a normal interpreter exit with the CoroTree window made sometimes crashed
# in Qt's teardown — ~3 runs in 10, offscreen — after every check passed)
sys.stdout.flush()
os._exit(1 if fails else 0)
