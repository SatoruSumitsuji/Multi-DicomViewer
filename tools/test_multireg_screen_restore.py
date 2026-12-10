""".multireg.json drop → the main window as it was too (user 2026-12-10):
MultiReg opens, AND the main window gets its layout back with each IVUS in
its pane and the 3-D CT (found by its UID — its saved folder moved, the
folder of the same name below the JSON) in its pane with the CPR line handed
to the CPR apply (as a .cpr.json drop: editable). The record survives a
re-save. A file without the screen record → the sources go to empty panes.
Synthetic data only, fake HOME, no dialogs."""
import json
import os
import sys
import tempfile
import time

os.environ["QT_QPA_PLATFORM"] = "windows"      # VTK needs a real GL window
HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pydicom  # noqa: E402
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
MSGS = []
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n,
            staticmethod(lambda *a, **k: MSGS.append(a[2] if len(a) > 2
                                                     else "") or 0))
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")

from multi_dicomviewer.core import dicom_io, settings  # noqa: E402
from multi_dicomviewer.ui import coreg_window as cwm  # noqa: E402
from multi_dicomviewer.ui import main_window as mwm  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
FAILS = []
G = mwm._MAX_GRID_COLS


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        FAILS.append(name)


def pump(cond, limit=60.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < limit:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def write_ivus(path, n, seed):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.PatientID = "TEST"
    ds.PatientName = "Test^Synthetic"
    ds.Modality = "IVUS"
    ds.SeriesNumber = seed
    ds.NumberOfFrames = n
    ds.Rows = ds.Columns = 24
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = np.full((n, 24, 24), seed * 40, np.uint8).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return ds.SeriesInstanceUID


CT_UID = generate_uid()
CT_STUDY = generate_uid()


def write_ct(path, k):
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
    ds.StudyInstanceUID = CT_STUDY
    ds.Modality = "CT"
    ds.SeriesInstanceUID = CT_UID
    ds.SeriesNumber = 7
    ds.InstanceNumber = k + 1
    ds.ImagePositionPatient = [0, 0, float(k)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 1.0
    ds.Rows = ds.Columns = 32
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleIntercept = 0
    ds.RescaleSlope = 1
    ds.PixelData = np.full((32, 32), 50 + k, np.int16).tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


CASE = os.path.join(HOME, "case")
os.makedirs(os.path.join(CASE, "IVUS"))
os.makedirs(os.path.join(CASE, "data", "CT"))
p1 = os.path.join(CASE, "IVUS", "iv1.dcm")
p2 = os.path.join(CASE, "IVUS", "iv2.dcm")
u1 = write_ivus(p1, 30, 1)
u2 = write_ivus(p2, 26, 2)
for k in range(24):
    write_ct(os.path.join(CASE, "data", "CT", f"ct{k:03d}.dcm"), k)
pats = dicom_io.index_files([p1, p2])
S = {se.series_uid: se for pt in pats.values() for st in pt.studies.values()
     for se in st.series.values()}

CPR = {"format": "MDV-CPR", "version": 1, "type": "cpr",
       "series": {"series_uid": CT_UID}, "src_dir": "",
       "ctrl": [[2.0, 3.0, 4.0], [6.0, 7.0, 9.0]]}
ct_short = {"frames": np.random.default_rng(0).normal(
                100, 50, (12, 16, 16)).astype(np.float32),
            "window": 800.0, "level": 200.0, "spacing_mm": 0.3,
            "rotation": 0.0, "start": 0, "label": "CT short",
            "reversed": False, "link_id": 5,
            # made on another PC: its CT folder path is gone; a folder of the
            # same name sits below the JSON
            "ct_source": {"series_uid": CT_UID,
                          "src_dir": os.path.join(HOME, "elsewhere", "CT"),
                          "cpr": CPR, "cpr_path": ""}}
W0 = cwm.CoregWindow([(S[u1], 0, 0, 0.0, False), (S[u2], 0, 0, 0.0, False),
                      ct_short],
                     grid_cells=[(0, 0), (0, 1), (1, 0)])
W0._main_screen = {"layout": "2x2", "cells": [0, 1, G, G + 1], "active": 0,
                   "items": [{"kind": "series", "uid": u1, "cell": 0},
                             {"kind": "series", "uid": u2, "cell": 1},
                             {"kind": "ct", "uid": CT_UID, "cell": G}]}
W0._landmarks = [{"frames": {0: 3, 1: 4, 2: 5}, "rots": {}, "fracs": {},
                  "name": "A"}]
MR = os.path.join(CASE, "case.multireg.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (MR, ""))
W0._save_coreg()
W0.close()
data = json.load(open(MR, encoding="utf-8"))
check("main screen recorded in the file", data.get("main_screen")
      == W0._main_screen)

FRONT = []                                # MultiReg brought to the front
_act = cwm.CoregWindow.activateWindow
cwm.CoregWindow.activateWindow = lambda self: (FRONT.append(
    (time.time(), self)), _act(self))[-1]
m = mwm.MainWindow()
m.resize(1400, 900)
m.show()
applied = []
m._poll_cpr_apply = lambda uid, d, attempt=0: applied.append((uid, d))
m._load_paths([MR])
pump(lambda: bool(applied), 180)
W1 = getattr(m, "_coreg_win", None)
check("MultiReg opened from the drop", W1 is not None
      and len(W1.panes) == 3)
check("the main window's layout as saved",
      m._layout_key == "2x2" and m._layout_cells == [0, 1, G, G + 1],
      (m._layout_key, m._layout_cells))


def uid_at(c):
    return (m._order[c].shown_series_uid() or "").split("#", 1)[0]


check("each IVUS back in its pane", uid_at(0) == u1 and uid_at(1) == u2,
      (uid_at(0)[-6:], uid_at(1)[-6:]))
check("the CT found in the moved folder (same name) and shown in its pane",
      uid_at(G) == CT_UID and m._active is m._order[G], uid_at(G)[-6:])
check("its CPR line handed to the CPR apply (→ CPR shown, editable)",
      len(applied) == 1 and applied[0][0] == CT_UID
      and applied[0][1].get("ctrl") == CPR["ctrl"]
      and "_drop_path" not in applied[0][1], applied)
v = m._order[G].current_viewer()
check("the CT is up in its viewer", v is not None
      and getattr(v, "handles_modality", "") == "CT"
      and (getattr(v, "_vol", None) is not None
           or getattr(v, "_image", None) is not None))

t_apply = time.time()
pump(lambda: any(ts > t_apply for ts, _w in FRONT), 10)
pump(lambda: False, 0.8)
check("the last thing shown is MultiReg: brought to the front after the "
      "main window's loads / CPR apply", W1 is not None and FRONT
      and FRONT[-1][1] is W1 and FRONT[-1][0] > t_apply
      and not m._loads, len(FRONT))

# the record survives a re-save from the restored MultiReg
MR2 = os.path.join(CASE, "again.multireg.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (MR2, ""))
if W1 is not None:
    W1._save_coreg()
    d2 = json.load(open(MR2, encoding="utf-8"))
    check("re-saved: main screen + CT/CPR record kept",
          d2.get("main_screen") == W0._main_screen
          and d2["panes"][2].get("ct_source", {}).get("cpr") == CPR)
    W1.close()

# ---- with its .cpr.json still there → the line opens for editing (tree)
cp = os.path.join(CASE, "LAD.cpr.json")
json.dump(CPR, open(cp, "w", encoding="utf-8"))
d3 = dict(data)
d3["panes"] = [dict(pd) for pd in data["panes"]]
d3["panes"][2]["ct_source"] = dict(ct_short["ct_source"], cpr_path=cp)
d3.pop("main_screen")                    # (no screen record: empty panes)
MR3 = os.path.join(CASE, "nomain.multireg.json")
json.dump(d3, open(MR3, "w", encoding="utf-8"))
m2 = mwm.MainWindow()
m2.resize(1400, 900)
m2.show()
m2._apply_layout("1x2")
applied2 = []
m2._poll_cpr_apply = lambda uid, d, attempt=0: applied2.append((uid, d))
m2._load_paths([MR3])
pump(lambda: bool(applied2), 180)
shown = {(p.shown_series_uid() or "").split("#", 1)[0]
         for p in m2._order if p.shown_series_uid()}
check("no screen record → IVUS ×2 + CT go to empty panes, none replaced",
      {u1, u2, CT_UID} <= shown, [s[-6:] for s in shown])
vis = {(p.shown_series_uid() or "").split("#", 1)[0]
       for p in m2._shown_panes()}
check("…and the layout widens to show all three",
      {u1, u2, CT_UID} <= vis, (m2._layout_key, [s[-6:] for s in vis]))
check("its .cpr.json exists → handed on for editing (as a .cpr.json drop)",
      len(applied2) == 1 and applied2[0][1].get("_drop_path") == cp,
      applied2)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
os._exit(0 if not FAILS else 1)
