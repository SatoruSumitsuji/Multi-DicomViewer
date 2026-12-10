"""Background scan / load workers are matched by a TOKEN, never sender()
(user 2026-12-10: a Windows access violation in _scan_entry_for_sender —
sender() hands back a dangling pointer once the worker is gone). A signal from
an already cleaned-up worker is ignored; the worker is deleted in its own
thread as it finishes. Synthetic data only, fake HOME, no dialogs."""
import os
import sys
import tempfile
import time

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from pydicom.dataset import FileDataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402
from PyQt6 import sip  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n, staticmethod(lambda *a, **k: 0))

from multi_dicomviewer.core import dicom_io, settings  # noqa: E402
from multi_dicomviewer.ui import main_window as mw  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        FAILS.append(name)


src = open(mw.__file__, encoding="utf-8").read()
check("main_window never calls self.sender()", "self.sender()" not in src)


def pump(cond, limit=30.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


m = mw.MainWindow()

# ---- scan: many progress signals, then done; stale signals afterwards
seen = {}


def scan_fn(progress):
    for i in range(300):
        progress(i, 300)
    return {}


m._load_index("scan", scan_fn)
tok = max(m._scans)
worker = m._scans[tok][4]
seen["prog"] = 0
pump(lambda: not m._scans)
check("scan finished and its entry is gone", not m._scans)
pump(lambda: sip.isdeleted(worker), 5.0)
check("the scan worker was deleted (in its thread, as it finished)",
      sip.isdeleted(worker))
try:
    m._on_scan_progress(tok, 5, 10)
    m._on_scan_failed(tok, "late")
    m._on_scan_done(tok, {})
    ok = True
except Exception as exc:                                  # noqa: BLE001
    ok = False
    seen["err"] = repr(exc)
check("late signals from a cleaned-up scan are ignored (no crash)", ok,
      seen.get("err"))

# a failing scan cleans up too
m._load_index("scan", lambda progress: (_ for _ in ()).throw(OSError("x")))
pump(lambda: not m._scans)
check("a failed scan is cleaned up", not m._scans)

# ---- load: a real IVUS opened into a pane
N, S = 6, 32
d = tempfile.mkdtemp(dir=HOME)
p = os.path.join(d, "iv.dcm")
meta = FileMetaDataset()
meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
meta.MediaStorageSOPInstanceUID = generate_uid()
meta.TransferSyntaxUID = ExplicitVRLittleEndian
ds = FileDataset(p, {}, file_meta=meta, preamble=b"\0" * 128)
ds.SOPClassUID = meta.MediaStorageSOPClassUID
ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
ds.StudyInstanceUID = generate_uid()
ds.SeriesInstanceUID = generate_uid()
ds.PatientID = "TEST"
ds.PatientName = "Test^Synthetic"
ds.Modality = "IVUS"
ds.NumberOfFrames = N
ds.Rows = ds.Columns = S
ds.SamplesPerPixel = 1
ds.PhotometricInterpretation = "MONOCHROME2"
ds.BitsAllocated = ds.BitsStored = 8
ds.HighBit = 7
ds.PixelRepresentation = 0
ds.PixelData = np.full((N, S, S), 60, np.uint8).tobytes()
ds.save_as(p, enforce_file_format=True)
m._patients = dicom_io.index_files([p])
m._reindex_series_maps()
pane = m._panes[0]
se = list(m._series_by_uid.values())[0]
m._open_series(se, pane)
ltok = m._loads[pane][1].token
lworker = m._loads[pane][1]
pump(lambda: pane not in m._loads)
check("the IVUS opened in the pane",
      pane not in m._loads and pane.current_viewer() is not None
      and pane.shown_series_uid() == se.series_uid)
pump(lambda: sip.isdeleted(lworker), 5.0)
check("the load worker was deleted", sip.isdeleted(lworker))
try:
    m._on_load_progress(ltok, "x", 1, 2)
    m._on_load_done(ltok, None)
    m._on_load_failed(ltok, "late")
    ok = True
except Exception as exc:                                  # noqa: BLE001
    ok = False
    seen["lerr"] = repr(exc)
check("late signals from a cleaned-up load are ignored (no crash)", ok,
      seen.get("lerr"))

# a load that fails (file gone) is cleaned up and the app goes on
os.remove(p)
m._open_series(se, m._panes[1])
pump(lambda: m._panes[1] not in m._loads)
check("a failed load (file missing) is cleaned up",
      m._panes[1] not in m._loads)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
os._exit(0 if not FAILS else 1)
