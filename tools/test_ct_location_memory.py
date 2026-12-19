"""A source CT found by hand is found again next time (user 2026-12-06, Mac:
"3DCTデータが見当たりません" → picked the folder by hand → saved the
.territory.json → reopened it → "not found" AGAIN).

Causes: a .territory.json finds its CT through the linked corotree's saved
folder (not rewritten — the territory checks its SHA-1), and the territory
save recorded the stale folder, not the live CT's.

Checks (synthetic DICOM, fake HOME — the real settings are not touched):
  * settings.save/load_ct_location: by base UID ('#…' ignored), no write
    when unchanged, the oldest dropped beyond the cap
  * dicom_io.folder_has_series: True / False / missing folder
  * coronary_show_ct: the CT shown (found by hand / already open) → its
    real folder remembered; next time the remembered folder is scanned
    FIRST — even when the saved folder exists but no longer holds the CT;
    a remembered folder that no longer holds it is skipped
  * the territory save records the live CT's folder

    python tools/test_ct_location_memory.py
"""
import inspect
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pydicom  # noqa: E402
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import dicom_io, settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
for _n in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("unexpected dialog"))))
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


CT = generate_uid()
OTHER = generate_uid()


def write(path, series, n):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientID = "TEST"
    ds.PatientName = "Test^Synthetic"
    ds.StudyInstanceUID = generate_uid()
    ds.Modality = "CT"
    ds.SeriesInstanceUID = series
    ds.InstanceNumber = n
    ds.Rows = ds.Columns = 4
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = np.zeros((4, 4), np.int16).tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


# ---- settings ---------------------------------------------------------------
check("nothing remembered → ''", settings.load_ct_location(CT) == "")
settings.save_ct_location(CT + "#2", "/some/ct")
check("saved by base UID, read with or without '#…'",
      settings.load_ct_location(CT) == "/some/ct"
      and settings.load_ct_location(CT + "#5") == "/some/ct")
m0 = settings.CT_LOCATIONS_PATH.stat().st_mtime_ns
os.utime(settings.CT_LOCATIONS_PATH, ns=(m0 - 10**9, m0 - 10**9))
settings.save_ct_location(CT, "/some/ct")
check("unchanged → not rewritten",
      settings.CT_LOCATIONS_PATH.stat().st_mtime_ns == m0 - 10**9)
_cap = settings._CT_LOCATIONS_MAX
settings._CT_LOCATIONS_MAX = 3
for k in range(4):
    settings.save_ct_location(f"1.2.{k}", f"/d{k}")
check("beyond the cap the oldest is dropped",
      settings.load_ct_location(CT) == ""
      and settings.load_ct_location("1.2.0") == ""
      and settings.load_ct_location("1.2.1") == "/d1"
      and settings.load_ct_location("1.2.3") == "/d3")
settings._CT_LOCATIONS_MAX = _cap

# ---- folder_has_series --------------------------------------------------------
CTDIR = tempfile.mkdtemp(dir=HOME)              # where the CT really is
for i in range(3):
    write(os.path.join(CTDIR, f"IM{i}"), CT, i + 1)
STALE = tempfile.mkdtemp(dir=HOME)              # the saved folder: exists, no CT
for i in range(3):
    write(os.path.join(STALE, f"OT{i}"), OTHER, i + 1)
check("folder_has_series: the CT's folder → True",
      dicom_io.folder_has_series(CTDIR, CT + "#1"))
check("… another series' folder → False",
      not dicom_io.folder_has_series(STALE, CT))
check("… a missing folder → False",
      not dicom_io.folder_has_series(os.path.join(HOME, "nope"), CT))


# ---- coronary_show_ct ---------------------------------------------------------
def shell(loaded=False, live_dir=""):
    mw = type("FakeShell", (), {
        "coronary_show_ct": MainWindow.coronary_show_ct,
        "_coro_ct_missing_ask": lambda self: False,
        "_coro_drop_cancel_forget": MainWindow._coro_drop_cancel_forget,
        "_coro_drop_cancel_run": MainWindow._coro_drop_cancel_run})()
    mw._scans = {}
    mw.scanned = []
    mw.case_open_folders = lambda folders, dicom_only=False, series_uid="": \
        mw.scanned.append(list(folders))
    mw.case_series_loaded = lambda uid: loaded
    mw._coronary_display_uid = lambda uid: loaded
    mw.coronary_overlay_refresh = lambda: None
    mw.coronary_series_meta = lambda uid: {"src_dir": live_dir}
    return mw


settings.CT_LOCATIONS_PATH.unlink()
mw = shell(loaded=True, live_dir=CTDIR)          # opened by hand, then a drop
mw.coronary_show_ct(CT, STALE, "", prompt=True)
check("the CT already open (by hand) → its real folder remembered",
      settings.load_ct_location(CT) == CTDIR, settings.load_ct_location(CT))
mw = shell()
mw.coronary_show_ct(CT, STALE, "", prompt=True)
check("next drop: the remembered folder scanned first (the saved one "
      "exists but no longer holds the CT)", mw.scanned == [[CTDIR]],
      str(mw.scanned))
mw = shell()
mw.coronary_show_ct(CT, STALE, "", prompt=False)
check("… also on the automatic (no-prompt) path, like the saved folder",
      mw.scanned == [[CTDIR]], str(mw.scanned))
settings.save_ct_location(CT, STALE)            # remembered, but wrong now
mw = shell()
mw.coronary_show_ct(CT, STALE, "", prompt=True)
check("a remembered folder that no longer holds the CT is skipped "
      "(the saved folder as before)", mw.scanned == [[STALE]], str(mw.scanned))
SRC = inspect.getsource(MainWindow.coronary_show_ct)
# (12-19: and again once its files are indexed — QTimer 1600 ms)
check("found after a scan (by hand / moved) → remembered too",
      "_remember()\n" in SRC.replace("\r\n", "\n")
      and "QTimer.singleShot(1600, _remember)\n"
          "                located.discard(latch_key)"
      in SRC.replace("\r\n", "\n"))
check("order: remembered before the saved folder",
      SRC.index("load_ct_location(series_uid)")
      < SRC.index("if src_dir and os.path.isdir(src_dir):"))

# ---- the territory save: the live CT's folder ---------------------------------
from multi_dicomviewer.ui import coronary_tree_window as ctw  # noqa: E402
ts = None
for name, fn in inspect.getmembers(ctw.CoronaryTreeWindow, inspect.isfunction):
    s = inspect.getsource(fn)
    if "src_meta = {" in s:
        ts = s
check("territory save: the live CT's folder recorded before src_meta",
      ts is not None and ts.index('get("src_dir", "")')
      < ts.index("src_meta = {"))

# ---- A: the .territory.json's own CT folder ---------------------------------
import json  # noqa: E402
import stat  # noqa: E402
from multi_dicomviewer.core import territory_file  # noqa: E402


def terr(src_dir):
    data, _err = territory_file.build(
        {"series_uid": CT, "src_dir": src_dir, "patient": "",
         "date": "", "series_number": ""},
        corotree_path="a.corotree.json", full_lv_path="a.FullLv.json",
        targets=[{"vid": "v1", "idx": 3}], params={"k": 1},
        result={"systems": ["LAD 40%"]}, saved_at="2026-12-06T00:00:00")
    return data


settings.CT_LOCATIONS_PATH.unlink()
MainWindow._territory_hint_ct(terr(CTDIR), os.path.join(HOME, "x.territory.json"))
check("A: the territory's own CT folder remembered (nothing known yet)",
      settings.load_ct_location(CT) == CTDIR)
settings.CT_LOCATIONS_PATH.unlink()
CASE = tempfile.mkdtemp(dir=HOME)                    # copied case, other PC
MOVED = os.path.join(CASE, "data", "ctfolder")
os.makedirs(MOVED)
for i in range(2):
    write(os.path.join(MOVED, f"M{i}"), CT, i + 1)
MainWindow._territory_hint_ct(terr("Z:/elsewhere/ctfolder"),
                              os.path.join(CASE, "x.territory.json"))
check("A: recorded folder gone → its same-named folder below the territory",
      os.path.normcase(settings.load_ct_location(CT))
      == os.path.normcase(MOVED), settings.load_ct_location(CT))
settings.save_ct_location(CT, CTDIR)
MainWindow._territory_hint_ct(terr(MOVED), os.path.join(CASE, "x.territory.json"))
check("A: a valid folder already known on this PC is kept",
      settings.load_ct_location(CT) == CTDIR)
settings.CT_LOCATIONS_PATH.unlink()
MainWindow._territory_hint_ct(terr(STALE), os.path.join(HOME, "x.territory.json"))
check("A: a recorded folder without the CT is not remembered",
      settings.load_ct_location(CT) == "")
src_open = inspect.getsource(MainWindow._open_territory_file)
check("A: done before the corotree (and its CT find) is opened",
      src_open.index("_territory_hint_ct(data, path)")
      < src_open.index("_open_coronary_tree_file(coro_path"))

# ---- B: the .territory.json updated with the folder the CT came from ---------
TP = os.path.join(CASE, "case.territory.json")


def save_terr(src_dir):
    with open(TP, "w", encoding="utf-8") as f:
        json.dump(terr(src_dir), f, ensure_ascii=False, indent=2)


fake = type("F", (), {"coronary_series_meta":
                      lambda self, uid: {"src_dir": MOVED}})()
save_terr("Z:/elsewhere/ctfolder")
before = json.load(open(TP, encoding="utf-8"))
ok = MainWindow._territory_record_ct(fake, CT, TP)
after = json.load(open(TP, encoding="utf-8"))
rest_b = dict(before, src=dict(before["src"], src_dir=None))
rest_a = dict(after, src=dict(after["src"], src_dir=None))
check("B: a useless recorded folder → the real one written into the file",
      ok and after["src"]["src_dir"] == MOVED, after["src"]["src_dir"])
check("B: nothing else in the file changed (same layout, no temp file left)",
      rest_a == rest_b and open(TP, encoding="utf-8").read()
      == json.dumps(after, ensure_ascii=False, indent=2)
      and not os.path.exists(TP + ".tmp"))
m1 = os.stat(TP).st_mtime_ns
check("B: a recorded folder that holds the CT here → file untouched",
      MainWindow._territory_record_ct(fake, CT, TP) is False
      and os.stat(TP).st_mtime_ns == m1)
save_terr(STALE)
os.chmod(TP, stat.S_IREAD)
try:
    r = MainWindow._territory_record_ct(fake, CT, TP)
finally:
    os.chmod(TP, stat.S_IREAD | stat.S_IWRITE)
check("B: a read-only file → silently left as it was",
      r is False and json.load(open(TP, encoding="utf-8"))["src"]["src_dir"]
      == STALE and not os.path.exists(TP + ".tmp"))
check("B: run when the dropped territory's CT is shown",
      "_territory_record_ct(uid, path)"
      in inspect.getsource(MainWindow._poll_territory_load))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
