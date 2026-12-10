"""IVUS (user 2026-12-10):
(1) NIRS-IVUS (InfraReDx — chemogram ring) is ALWAYS shown in colour; other
    RGB-stored IVUS stays grayscale by default.
(2) With the long axis shown, the cross-section can still be drag-rotated; the
    cut line turns with the image, so the long-axis strip does not change.
Synthetic data only, fake HOME."""
import math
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
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from multi_dicomviewer.core import dicom_io, settings  # noqa: E402
from multi_dicomviewer.viewers.ivus_viewer import IVUSViewer  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        FAILS.append(name)


N, S = 24, 64


def write_ivus(path, rgb, manufacturer, model=""):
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
    ds.Manufacturer = manufacturer
    if model:
        ds.ManufacturerModelName = model
    ds.NumberOfFrames = N
    ds.Rows = ds.Columns = S
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    if rgb:
        vol = np.full((N, S, S, 3), 30, np.uint8)
        vol[:, 30:34, 50:56] = 250                       # grey blob, raw +x
        vol[:, 2:6, :, 0] = 220                          # a red/yellow ring band
        vol[:, 2:6, :, 1] = 180
        ds.SamplesPerPixel = 3
        ds.PlanarConfiguration = 0
        ds.PhotometricInterpretation = "RGB"
    else:
        vol = np.full((N, S, S), 20, np.uint8)
        vol[:, 30:34, 50:56] = 250
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = vol.tobytes()
    ds.save_as(path, enforce_file_format=True)
    pats = dicom_io.index_files([path])
    return [s for pt in pats.values() for st in pt.studies.values()
            for s in st.series.values()][0]


D = tempfile.mkdtemp(dir=HOME)

# ---------------------------------------------------------------- (1) NIRS
se_nirs = write_ivus(os.path.join(D, "nirs.dcm"), True, "InfraReDx, Inc.",
                     "TVC-MC10")
se_rgb = write_ivus(os.path.join(D, "rgb.dcm"), True, "OtherVendor")
check("is_nirs_ivus: InfraReDx / Makoto / TVC yes, others no",
      dicom_io.is_nirs_ivus(type("d", (), {"Manufacturer": "InfraReDx, Inc."}))
      and dicom_io.is_nirs_ivus(type("d", (), {"Manufacturer": "Nipro",
                                               "ManufacturerModelName": "Makoto"}))
      and not dicom_io.is_nirs_ivus(type("d", (), {"Manufacturer": "Boston"})))
ln = dicom_io.load_xa(se_nirs, None)
lr = dicom_io.load_xa(se_rgb, None)
check("NIRS-IVUS loads in colour", bool(ln.is_color)
      and ln.xa_planes[0].volume[0].ndim == 3, (ln.is_color,))
check("another RGB-stored IVUS stays grayscale by default",
      not lr.is_color and lr.xa_planes[0].volume[0].ndim == 2, (lr.is_color,))

vn = IVUSViewer()
vn.resize(900, 700)
vn.show()
vn.load_series(ln, "nirs")
app.processEvents()
check("IVUS viewer: NIRS shown in colour with the Color button ON",
      vn._color_btn.isChecked() and vn._planes[0].is_color)
vn._color_btn.click()
app.processEvents()
check("the Color button still switches it to gray",
      not vn._color_btn.isChecked() and not vn._planes[0].is_color)
vn.close()

# ------------------------------------------- (2) rotate with the long axis
se_g = write_ivus(os.path.join(D, "gray.dcm"), False, "OtherVendor")
v = IVUSViewer()
v.resize(1000, 800)
v.show()
v.load_series(dicom_io.load_xa(se_g, None), "t")
app.processEvents()
for _i in range(N):
    v._planes[0].frame(_i)
v.toggle_long_axis()
for _ in range(5):
    app.processEvents()
v._rebuild_long_axis(draft=False)
app.processEvents()
check("long view on", v._la_visible and v._la_img is not None)

c = v.canvas


def mouse(kind, x, y, buttons):
    ev = QMouseEvent(kind, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.LeftButton, buttons,
                     Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(c, ev)
    app.processEvents()


dirs0 = v._la_raw_dirs(N).copy()
img0 = v._la_img.copy()
ang0 = v._la_angle
rot0 = c.free_rotation()
cx, cy = c.width() / 2.0, c.height() / 2.0
r = min(c.width(), c.height()) * 0.3
# start well away from the centre marker and the (horizontal) cut line,
# then sweep ~60° around the centre
pts = [(cx + r * math.cos(math.radians(a)), cy - r * math.sin(math.radians(a)))
       for a in range(60, 121, 6)]
mouse(QEvent.Type.MouseButtonPress, *pts[0], Qt.MouseButton.LeftButton)
for p_ in pts[1:]:
    mouse(QEvent.Type.MouseMove, *p_, Qt.MouseButton.LeftButton)
mouse(QEvent.Type.MouseButtonRelease, *pts[-1], Qt.MouseButton.NoButton)
for _ in range(5):
    app.processEvents()
turned = (c.free_rotation() - rot0 + 180) % 360 - 180
check("long axis shown: the cross-section drag-rotates", abs(turned) > 30,
      (turned,))
d_line = math.degrees((v._la_angle - ang0 + math.pi) % (2 * math.pi) - math.pi)
check("the cut line turned with the image (same angle)",
      abs(d_line - turned) < 1e-6, (d_line, turned))
dirs1 = v._la_raw_dirs(N)
check("its RAW section is unchanged", np.allclose(dirs0, dirs1, atol=1e-9),
      (dirs0[0], dirs1[0]))
check("the strip was not rebuilt and is unchanged",
      v._la_img.shape == img0.shape and np.array_equal(v._la_img, img0))
v._rebuild_long_axis(draft=False)
app.processEvents()
check("a full rebuild gives the same strip", np.array_equal(v._la_img, img0))
check("canvas cut line drawn at the new angle", abs(
    (c.ivus_la_angle - v._la_angle)) < 1e-9)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
os._exit(0 if not FAILS else 1)
