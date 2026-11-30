# -*- coding: utf-8 -*-
"""Every export starts at the PARENT of the source files' folder
(user 2026-11-30): a CT study's chest X-ray 「エクスポート：PNG」 offered an
unrelated folder — the still-image export started at the last folder used
(or home). Now image_export asks the main window which series the clicked
pane shows. Temp folders only, the save dialog patched.

    python tools/test_export_start_dir.py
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

from PyQt6.QtGui import QImage  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QWidget  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import image_export, settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.ui import main_window as mwmod  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


def norm(p):
    return os.path.normcase(os.path.normpath(p))


CASE = os.path.join(HOME, "case")
XR = os.path.join(CASE, "CT_study", "chest_xray")
OTHER = os.path.join(HOME, "unrelated", "elsewhere")
for d in (XR, OTHER):
    os.makedirs(d)
F0 = os.path.join(XR, "IM0001.dcm")
open(F0, "wb").close()

check("parent_of_source: the folder above the data folder",
      norm(image_export.parent_of_source(XR))
      == norm(os.path.join(CASE, "CT_study")))
check("parent_of_source: unknown → ''", image_export.parent_of_source("") == "")

# a real pane showing the X-ray series; the viewer widget lives inside it
pane = mwmod.ViewerPane(0)
viewer = QWidget()
pane._stack.addWidget(viewer)
pane._shown_uid = "xr-uid"


class Se:
    files = [F0]


class Shell:
    _export_source_dir = mwmod.MainWindow._export_source_dir
    _series_by_uid = {"xr-uid": Se()}

    def case_image_dir(self):
        return OTHER


shell = Shell()
image_export.set_source_dir_resolver(shell._export_source_dir)
image_export._last_dir = OTHER                   # used before → must not win
starts = []
QFileDialog.getSaveFileName = staticmethod(
    lambda *a, **k: starts.append(a[2]) or ("", ""))
image_export.export_image_as(viewer, QImage(4, 4, QImage.Format.Format_RGB32),
                             "png", "xr")
check("PNG export from the pane: starts at the parent of the X-ray's folder",
      starts and norm(os.path.dirname(starts[0]))
      == norm(os.path.join(CASE, "CT_study")), starts)

# a '#'-suffixed shown UID still resolves (base UID)
pane._shown_uid = "xr-uid#2"
check("'#'-suffixed UID resolves to the same series",
      norm(image_export.default_export_dir(viewer))
      == norm(os.path.join(CASE, "CT_study")))

# a widget outside any pane: the active pane's data folder
lone = QWidget()
check("outside a pane: the active pane's source folder's parent",
      norm(image_export.default_export_dir(lone))
      == norm(os.path.dirname(OTHER)))

# no source known at all: the last folder used
image_export.set_source_dir_resolver(lambda w: "")
check("no source: the last folder used",
      image_export.default_export_dir(lone) == OTHER)

src = {f: (ROOT / "multi_dicomviewer" / f).read_text(encoding="utf-8")
       for f in ("ui/main_window.py", "ui/coaxial_dialog.py",
                 "ui/multisync_window.py")}
check("the shell registers the resolver",
      "set_source_dir_resolver(self._export_source_dir)"
      in src["ui/main_window.py"])
check("Angle Set / DICOM-MP4-CSV use parent_of_source",
      src["ui/main_window.py"].count("parent_of_source(") >= 2)
check("Coaxial / MultiSync MP4 exports start there too",
      "default_export_dir(self.parentWidget())" in src["ui/coaxial_dialog.py"]
      and "self._export_start_dir()" in src["ui/multisync_window.py"])

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
