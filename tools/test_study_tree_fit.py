"""Study tab (tree): after a drop every column of a series row — Date/Time,
Series No, Instance No, Images, File Size, Description, File Path — is wide
enough to show its whole text, so the bottom scrollbar reaches the END of a
long file path (user 2026-12-10). Only widens. Synthetic data, fake HOME."""
import os
import sys
import tempfile

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from pydicom.dataset import FileDataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from multi_dicomviewer.core import dicom_io, settings  # noqa: E402
from multi_dicomviewer.ui.study_browser import StudyBrowser  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        FAILS.append(name)


def write(path, desc, n_frames=3):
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
    ds.SeriesNumber = 123456
    ds.InstanceNumber = 98765
    ds.SeriesDescription = desc
    ds.NumberOfFrames = n_frames
    ds.Rows = ds.Columns = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = np.zeros((n_frames, 16, 16), np.uint8).tobytes()
    ds.save_as(path, enforce_file_format=True)


# a long folder path (kept under the Windows 260-char limit)
d = os.path.join(HOME, "a_very_long_case_folder_name_for_the_tree_test_" * 2,
                 "another_quite_long_sub_folder_name_here_xyz")
os.makedirs(d, exist_ok=True)
p = os.path.join(d, "IVUS_000001_with_a_long_file_name.dcm")
write(p, "A rather long series description to fit " * 3)
pats = dicom_io.index_files([p])

b = StudyBrowser()
b.resize(700, 400)
b.show()
b.populate(pats)
app.processEvents()
fm = b.fontMetrics()
item = next(iter(b._items.values()))
path_txt = item.text(7)
check("the path cell holds the long path", len(path_txt) > 180, len(path_txt))
check("File Path column wide enough for the whole path",
      b.columnWidth(7) >= fm.horizontalAdvance(path_txt),
      (b.columnWidth(7), fm.horizontalAdvance(path_txt)))
check("Description column wide enough",
      b.columnWidth(6) >= fm.horizontalAdvance(item.text(6)))
ok = all(b.columnWidth(c) >= fm.horizontalAdvance(item.text(c))
         for c in (0, 1, 2, 4, 5) if item.text(c))
check("Date/Time, Series No, Instance No, Images, File Size wide enough", ok)

# collapsed study: still counted (the default leaves studies collapsed)
check("study collapsed by default, yet fitted", not item.parent().isExpanded())

# scrollbar at the far right shows the END of the path column
item.parent().setExpanded(True)
app.processEvents()
sb = b.horizontalScrollBar()
sb.setValue(sb.maximum())
app.processEvents()
right = b.header().sectionViewportPosition(7) + b.columnWidth(7)
check("scrolled fully right: the path column's end is on screen",
      right <= b.viewport().width() + 1, (right, b.viewport().width()))

# only widens: a wider user width is kept on the next populate
b.setColumnWidth(6, b.columnWidth(6) + 300)
w6 = b.columnWidth(6)
b.populate(pats)
check("a user-widened column stays as wide", b.columnWidth(6) == w6)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
os._exit(0 if not FAILS else 1)
