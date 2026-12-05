"""Source-CT scan reads only that series' files (user 2026-12-05: a
.territory.json drop read the CT's whole folder — 7015 DICOM files, 36 s on
Windows — although the CT is known by its SeriesInstanceUID).

Checks (synthetic DICOM, no patient data):
  * _head_has_series: True for the series, False for another series / a
    non-DICOM file, True when the UID sits after a > 16 KB private block
  * index_paths(series_uid=...) indexes exactly that series (same tree
    content for it as the full scan), other series skipped; '#'-split UID ok
  * an unknown UID → the old full scan (nothing lost)
  * the source-CT find (coronary_show_ct) passes the UID to the scan

    python tools/test_scan_series_filter.py
"""
import inspect
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pydicom  # noqa: E402
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

from multi_dicomviewer.core import dicom_io  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


D = tempfile.mkdtemp(dir=HOME)
STUDY = generate_uid()
CT = generate_uid()
OTHER = generate_uid()
SCOUT = CT + "9"                 # a UID that starts with the CT's (prefix)


def write(path, series, n, big_private=False):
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
    ds.StudyInstanceUID = STUDY
    ds.Modality = "CT"
    if big_private:              # a > 16 KB block BEFORE (0020,000E)
        ds.add_new(0x00191010, "OB", b"\x01" * 40000)
    ds.SeriesInstanceUID = series
    ds.SeriesNumber = 2
    ds.InstanceNumber = n
    ds.ImagePositionPatient = [0, 0, float(n)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 1.0
    ds.Rows = ds.Columns = 8
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = np.full((8, 8), n * 10, np.int16).tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


ct_files = []
for i in range(6):
    p = os.path.join(D, f"IM{i:04d}")
    write(p, CT, i + 1, big_private=(i == 0))
    ct_files.append(p)
for i in range(20):
    write(os.path.join(D, f"IM{100 + i:04d}"), OTHER, i + 1)
write(os.path.join(D, "IM0900"), SCOUT, 1)
sub = os.path.join(D, "sub")
os.makedirs(sub)
write(os.path.join(sub, "IM0950"), OTHER, 50)
with open(os.path.join(D, "notes.txt"), "w") as f:
    f.write("not dicom " * 5000)

nd = CT.encode()
check("head: a CT file → True", dicom_io._head_has_series(ct_files[1], nd) is True)
check("head: the UID after a 40 KB private block → True",
      dicom_io._head_has_series(ct_files[0], nd) is True)
check("head: another series → False", dicom_io._head_has_series(
    os.path.join(D, "IM0100"), nd) is False)
check("head: a text file → False", dicom_io._head_has_series(
    os.path.join(D, "notes.txt"), nd) is False)
check("head: missing file → None (read fully as before)",
      dicom_io._head_has_series(os.path.join(D, "nope"), nd) is None)


def series_of(tree):
    out = {}
    for pa in tree.values():
        for st in pa.studies.values():
            for se in st.series.values():
                out[se.series_uid] = sorted(os.path.basename(f) for f in se.files)
    return out


seen = []
full = series_of(dicom_io.index_paths([D]))
only = series_of(dicom_io.index_paths(
    [D], lambda d, t: seen.append((d, t)), series_uid=CT))
check("full scan sees all three series", set(full) == {CT, OTHER, SCOUT},
      str({k[-6:]: len(v) for k, v in full.items()}))
check("filtered scan: the CT exactly as the full scan has it",
      only.get(CT) == full.get(CT), str(only.get(CT)))
check("filtered scan: the other series skipped", OTHER not in only)
check("progress reported", bool(seen) and seen[-1][0] == seen[-1][1])
hash_uid = series_of(dicom_io.index_paths([D], series_uid=CT + "#2"))
check("a '#'-split UID filters by its base", hash_uid.get(CT) == full.get(CT)
      and OTHER not in hash_uid)
unk = series_of(dicom_io.index_paths([D], series_uid="1.2.3.999"))
check("unknown UID → the full scan (nothing lost)", unk == full)
files_only = dicom_io._filter_series_files(
    [os.path.join(D, n) for n in sorted(os.listdir(D))
     if os.path.isfile(os.path.join(D, n))], CT)
check("filter keeps the CT only — not a sibling whose UID starts with "
      "the CT's (…1.5 vs …1.59; main PC: 1409 kept for 343, 2026-12-05)",
      sorted(os.path.basename(p) for p in files_only)
      == sorted(os.path.basename(p) for p in ct_files))
check("head: the sibling UID-prefix series → False",
      dicom_io._head_has_series(os.path.join(D, "IM0900"), nd) is False)
check("whole-UID match: end of buffer / NUL pad / next tag ok, digit or '.' "
      "not", dicom_io._has_whole_uid(b"xx1.2.3", b"1.2.3")
      and dicom_io._has_whole_uid(b"1.2.3\x00 \x00", b"1.2.3")
      and dicom_io._has_whole_uid(b"1.2.34 1.2.3\x20\x00", b"1.2.3")
      and not dicom_io._has_whole_uid(b"1.2.34\x00", b"1.2.3")
      and not dicom_io._has_whole_uid(b"1.2.3.4\x00", b"1.2.3"))

# ---- load_ct reads the slices on threads: the same volume ---------------
import concurrent.futures as _cf  # noqa: E402
tree = dicom_io.index_paths([D], series_uid=CT)
se = next(s for pa in tree.values() for st in pa.studies.values()
          for s in st.series.values() if s.series_uid == CT)
se.files = list(reversed(se.files))                  # any file order
got = dicom_io.load_ct(se)


class _Seq:
    """A sequential stand-in for ThreadPoolExecutor (the old loop)."""
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, it, **k):
        return map(fn, it)


_real_pool = _cf.ThreadPoolExecutor
_cf.ThreadPoolExecutor = _Seq
try:
    ref = dicom_io.load_ct(se)
finally:
    _cf.ThreadPoolExecutor = _real_pool
gv, rv = np.asarray(got.volume), np.asarray(ref.volume)
check("load_ct == the one-by-one reference (volume, spacing)",
      gv.shape == rv.shape and np.array_equal(gv, rv)
      and tuple(got.spacing_mm) == tuple(ref.spacing_mm), str(gv.shape))
means = [float(gv[i].mean()) for i in range(gv.shape[0])]
check("… slices stacked in position order", means == sorted(means)
      or means == sorted(means, reverse=True), str(means))

# ---- the scan progress dialog is not repainted for every step -----------
from PyQt6.QtWidgets import QApplication, QProgressDialog  # noqa: E402
_app = QApplication.instance() or QApplication([])
from multi_dicomviewer.ui import main_window as _mw  # noqa: E402
dlg = QProgressDialog()
sets = []
dlg.setValue = lambda v: sets.append(v)
fake = type("F", (), {"_scan_entry_for_sender": lambda self: (None, (None, dlg))})()
for d in range(0, 1401):
    _mw.MainWindow._on_scan_progress(fake, d, 1400)
check("scan progress: a burst of 1400 steps repaints only a few times "
      "(first + last kept)", len(sets) <= 20 and sets[0] == 0
      and sets[-1] == 1400, f"{len(sets)} repaints")

# ---- the source-CT find passes the UID ------------------------------------
from multi_dicomviewer.ui import main_window as mw  # noqa: E402
src = inspect.getsource(mw.MainWindow.coronary_show_ct)
check("coronary_show_ct: every folder scan carries series_uid",
      src.count("case_open_folders(") == 4
      and src.count("series_uid=series_uid") == 4)
lp = inspect.getsource(mw.MainWindow._load_paths)
check("_load_paths hands series_uid to index_paths",
      "series_uid=series_uid" in lp)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
