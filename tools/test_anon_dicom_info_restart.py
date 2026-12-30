# -*- coding: utf-8 -*-
"""Anonymize and DICOM Info (shown / hidden) at start-up — Settings ▸
起動時匿名化DICOMタグ表示設定 (user 2026-12-30): Anonymize オン / オフ /
前回終了時状況を保持, DICOM tags 表示 / 非表示 / 前回終了時状況を保持;
the default オン + 表示 (no patient information shown by mistake). With
「前回終了時状況を保持」 the app opens as it was closed (user 2026-12-19) —
the View menu, the top-row buttons and the Studies panel's buttons all in
that state, and a CT opened then anonymized / without its tag text. A new
MainWindow stands in for each restart. Fake HOME; no real dialogs.

    python tools/test_anon_dicom_info_restart.py
"""
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="mdv_anonrs_")
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QFileDialog, QMenu,  # noqa: E402
                             QMessageBox)

app = QApplication.instance() or QApplication([])
for nm in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, nm, staticmethod(
        lambda *a, **k: QMessageBox.StandardButton.Ok))
QMessageBox.exec = lambda self: 0
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QMenu.exec = lambda *a, **k: None
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
import make_test_data as mk  # noqa: E402
from multi_dicomviewer.ui import main_window as mwmod  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

if os.environ.get("MDV_PYGFX"):          # the Mac viewer (no VTK there)
    import multi_dicomviewer.viewers.ct_viewer_pygfx as cvp  # noqa: E402
    mwmod._CTViewer = cvp.CTViewer

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


def wait(cond, ms=30000):
    for _ in range(ms // 50):
        if cond():
            return True
        QTest.qWait(50)
    return cond()


def controls(m):
    return {"anon_act": m._anon_act.isChecked(),
            "anon_btn": m._anon_btn.isChecked(),
            "browser_anon": m.browser.btn_anon.isChecked(),
            "hide_act": m._hide_overlay_act.isChecked(),
            "tags_btn": m._tags_btn.isChecked(),
            "browser_dicom": m.browser.btn_dicom.isChecked()}


def restart():
    m = MainWindow()
    m.show()
    app.processEvents()
    return m


def close(m):
    m.close()
    m.deleteLater()
    app.processEvents()


ANON_ON = {"anon_act": True, "anon_btn": True, "browser_anon": True}
TAGS_SHOWN = {"hide_act": False, "tags_btn": True, "browser_dicom": True}

# ---- the default: オン + 表示, whatever was last ----------------------------
check("default setting: Anonymize オン, DICOM tags 表示",
      settings.load_startup_display() == {"anon": "on", "tags": "show"})
m1 = restart()
check("first start: anonymized, DICOM Info shown",
      m1._anon and not m1._overlay_hidden
      and controls(m1) == {**ANON_ON, **TAGS_SHOWN}, controls(m1))
m1._anon_btn.click()                     # Anonymous off (top row)
m1._tags_btn.click()                     # DICOM Info off (top row)
app.processEvents()
check("switched: the last state still kept in ui_state.json",
      settings.load_ui_state("anonymize_on") is False
      and settings.load_ui_state("dicom_overlay_hidden") is True)
close(m1)
m1 = restart()
check("restart with オン + 表示: anonymized and shown again (not as closed)",
      m1._anon and not m1._overlay_hidden
      and controls(m1) == {**ANON_ON, **TAGS_SHOWN}, controls(m1))
close(m1)

# ---- オフ + 非表示 -------------------------------------------------------------
settings.save_startup_display({"anon": "off", "tags": "hide"})
m1 = restart()
check("restart with オフ + 非表示: not anonymized, DICOM Info off",
      not m1._anon and m1._overlay_hidden
      and controls(m1) == {"anon_act": False, "anon_btn": False,
                           "browser_anon": False, "hide_act": True,
                           "tags_btn": False, "browser_dicom": False},
      controls(m1))
m1._anon_btn.click()                     # on, and DICOM Info on, then closed
m1._tags_btn.click()
app.processEvents()
close(m1)

# ---- 前回終了時状況を保持: as it was closed (user 2026-12-19) ------------------
settings.save_startup_display({"anon": "keep", "tags": "keep"})
m1 = restart()
check("前回終了時状況を保持: as closed (anonymized, shown)",
      m1._anon and not m1._overlay_hidden, controls(m1))
m1._tags_btn.click()                     # DICOM Info off, Anonymize stays on
app.processEvents()
close(m1)
m2 = MainWindow()
m2.show()
app.processEvents()
check("restart: anonymized and DICOM Info off",
      m2._anon and m2._overlay_hidden)
check("… every control shows it (View menu, top row, Studies panel)",
      controls(m2) == {"anon_act": True, "anon_btn": True,
                       "browser_anon": True, "hide_act": True,
                       "tags_btn": False, "browser_dicom": False},
      controls(m2))
D = os.path.join(HOME, "data")
mk.make_ct(D, slices=20, size=64)
pane = m2._panes[0]
m2._load_paths([os.path.join(D, "ct")], pane)
ok = wait(lambda: pane.shown_series_uid() is not None)
QTest.qWait(300)
v = pane.current_viewer()
check("a CT opened: anonymized, no tag text",
      ok and v is not None and getattr(v, "_anon", None) is True
      and not m2._effective_kw(v), (ok, getattr(v, "_anon", None)))
m2.browser.btn_anon.click()              # Studies panel: Anonymous off
m2.browser.btn_dicom.click()             # Studies panel: DICOM Info on
app.processEvents()
check("switched back from the Studies panel: kept too",
      settings.load_ui_state("anonymize_on") is False
      and settings.load_ui_state("dicom_overlay_hidden") is False
      and not v._anon and m2._effective_kw(v))
m2.close()
m2.deleteLater()
app.processEvents()
m3 = MainWindow()
app.processEvents()
check("the next start: as switched back",
      not m3._anon and not m3._overlay_hidden
      and controls(m3)["tags_btn"] and not controls(m3)["anon_btn"],
      controls(m3))

close(m3)

# ---- the Settings dialog: the section first, saved on OK, in the bundle ------
from PyQt6.QtWidgets import QGroupBox  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.ui.settings_dialog import SettingsDialog  # noqa: E402

dlg = SettingsDialog({"CT": 1}, settings.load_display_quality(),
                     lambda *a: None,
                     startup_display=settings.load_startup_display())
boxes = dlg.findChildren(QGroupBox)
check("Settings: 起動時匿名化DICOMタグ表示設定 is the first section",
      boxes and boxes[0].title() == t("起動時匿名化DICOMタグ表示設定"),
      [b.title() for b in boxes[:2]])
items_a = [dlg._sd_anon_combo.itemText(i)
           for i in range(dlg._sd_anon_combo.count())]
items_t = [dlg._sd_tags_combo.itemText(i)
           for i in range(dlg._sd_tags_combo.count())]
check("… 匿名化: オン / オフ / 前回終了時状況を保持",
      items_a == [t("オン"), t("オフ"), t("前回終了時状況を保持")], items_a)
check("… DICOMタグ表示: 表示 / 非表示 / 前回終了時状況を保持",
      items_t == [t("表示"), t("非表示"), t("前回終了時状況を保持")], items_t)
check("… shows the saved choice (前回終了時状況を保持 both)",
      dlg.startup_display() == {"anon": "keep", "tags": "keep"},
      dlg.startup_display())
dlg._sd_anon_combo.setCurrentIndex(0)
dlg._sd_tags_combo.setCurrentIndex(1)
MainWindow._save_settings_dialog(dlg)
check("… OK saves it (オン + 非表示)",
      settings.load_startup_display() == {"anon": "on", "tags": "hide"})
check("… carried by Settings Export / Import",
      settings.STARTUP_DISPLAY_PATH in settings.SETTINGS_BUNDLE_FILES)
dlg.deleteLater()

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
