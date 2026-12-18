"""IVUS long-axis (Long View) measure (user 2026-12-18): the Line / Polyline
tool measures on the long-axis strip too.

- mm along the pull-back from the DICOM header: IVUS Pullback Rate × Frame
  Time (or 1 / Cine Rate), or an IVOCT's per-frame Intravascular
  Longitudinal Distance; not for a gated pull-back; mm across from the pixel
  spacing;
- a Line (2 clicks) / Polyline (clicks + right-click) on the strip: its
  length in mm; the strip's own gestures (frame jump) do not run meanwhile;
- the speed unknown → the length along in frames, and a right-click sets
  the pull-back speed (mm/s with the frame rate) → mm;
- a right-click on a measure → 削除; Clear All Result / Hide All Result /
  Measure off / a new series act on the strip's measures too.

Synthetic data, fake HOME, no real dialogs.
"""
import math
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_ivus_lam_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402
from PyQt6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PyQt6.QtGui import QMouseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication, QInputDialog, QMenu  # noqa: E402

app = QApplication.instance() or QApplication([])

from multi_dicomviewer.core import dicom_io, settings  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.viewers.ivus_viewer import IVUSViewer  # noqa: E402
from multi_dicomviewer.viewers.long_axis_canvas import (  # noqa: E402
    measure_length, pullback_mm_per_frame)

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
FAILS = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        FAILS.append(name)


# ---- core: mm per frame from the header ------------------------------------
ds = Dataset()
check("no header / nothing in it → None",
      pullback_mm_per_frame(None) is None
      and pullback_mm_per_frame(ds) is None)
ds.IVUSPullbackRate = 0.5
ds.FrameTime = 1000.0 / 30.0
check("pull-back 0.5 mm/s × frame time 33.3 ms → 0.0167 mm/frame",
      abs(pullback_mm_per_frame(ds) - 0.5 / 30.0) < 1e-9)
del ds.FrameTime
ds.CineRate = 30
check("… or with the Cine Rate", abs(pullback_mm_per_frame(ds) - 0.5 / 30.0)
      < 1e-9)
del ds.CineRate
check("… or with the frame rate the viewer knows",
      abs(pullback_mm_per_frame(ds, 30.0) - 0.5 / 30.0) < 1e-9
      and pullback_mm_per_frame(ds) is None)
ds.IVUSGatedRate = 1
check("a gated pull-back (one frame per beat): not by the frame time",
      pullback_mm_per_frame(ds, 30.0) is None)
oct_ = Dataset()
pf = []
for i in range(5):
    it = Dataset()
    c = Dataset()
    c.IntravascularLongitudinalDistance = 0.2 * i
    it.IntravascularFrameContentSequence = [c]
    pf.append(it)
oct_.PerFrameFunctionalGroupsSequence = pf
check("IVOCT: the per-frame longitudinal distance → 0.2 mm/frame",
      abs(pullback_mm_per_frame(oct_) - 0.2) < 1e-9)
L, fr, acr = measure_length([(0, 0), (30, 40)], 0.1, 0.05)
check("length: √((30×0.1)² + (40×0.05)²)",
      abs(L - math.hypot(3.0, 2.0)) < 1e-9 and fr == 30 and abs(acr - 2.0)
      < 1e-9)
L, fr, acr = measure_length([(0, 0), (10, 0), (10, 20)], None, 0.05)
check("speed unknown: no mm length; frames along + mm across",
      L is None and fr == 10 and abs(acr - 1.0) < 1e-9)

# ---- a synthetic IVUS pull-back --------------------------------------------
NF = 60


def make(rate=0.5, name="ivus.dcm"):
    d = tempfile.mkdtemp(dir=HOME)
    p = os.path.join(d, name)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    f = FileDataset(p, {}, file_meta=meta, preamble=b"\0" * 128)
    f.SOPClassUID = meta.MediaStorageSOPClassUID
    f.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    f.StudyInstanceUID = generate_uid()
    f.SeriesInstanceUID = generate_uid()
    f.PatientID = "TEST"
    f.PatientName = "Test^Synthetic"
    f.Modality = "IVUS"
    f.NumberOfFrames = NF
    f.Rows = f.Columns = 64
    f.SamplesPerPixel = 1
    f.PhotometricInterpretation = "MONOCHROME2"
    f.BitsAllocated = f.BitsStored = 8
    f.HighBit = 7
    f.PixelRepresentation = 0
    f.PixelSpacing = [0.02, 0.02]
    f.FrameTime = 1000.0 / 30.0
    if rate:
        f.IVUSPullbackRate = rate
    f.PixelData = np.random.default_rng(0).integers(
        0, 255, (NF, 64, 64), dtype=np.uint8).tobytes()
    f.save_as(p, enforce_file_format=True)
    pats = dicom_io.index_files([p])
    return [s for pt in pats.values() for st in pt.studies.values()
            for s in st.series.values()][0]


v = IVUSViewer()
v.resize(1200, 900)
v.show()
v.load_series(dicom_io.load_xa(make(), None), "t")
app.processEvents()
v.toggle_long_axis()
app.processEvents()
la = v.long_axis
for _ in range(20):
    app.processEvents()
check("Long View shown with its strip", la._qimg is not None
      and la._n_frames == NF, la._n_frames)
check("… its scales: 0.5/30 mm per frame, 0.02 mm per row",
      abs((la._mm_per_frame or 0) - 0.5 / 30.0) < 1e-9
      and abs((la._mm_per_row or 0) - 0.02) < 1e-9,
      (la._mm_per_frame, la._mm_per_row))


def mev(tp, x, y, btn):
    btns = btn if tp != QEvent.Type.MouseButtonRelease \
        else Qt.MouseButton.NoButton
    return QMouseEvent(tp, QPointF(x, y), QPointF(x, y), btn, btns,
                       Qt.KeyboardModifier.NoModifier)


L_ = Qt.MouseButton.LeftButton
R_ = Qt.MouseButton.RightButton
JUMPS = []
la.frame_picked.connect(lambda i: JUMPS.append(i))


def click(fx, row, btn=L_):
    x, y = la._src_to_w(fx, row)
    la.mousePressEvent(mev(QEvent.Type.MouseButtonPress, x, y, btn))
    la.mouseReleaseEvent(mev(QEvent.Type.MouseButtonRelease, x, y, btn))
    app.processEvents()


# Measure on → Line
v._meas_btn.setChecked(True)
v._toggle_measure()
v._set_measure_type("line")
check("Line tool → the strip measures too", la.meas_type == "line")
H = la._qimg.height()
click(10, H * 0.25)
click(40, H * 0.75)
check("two clicks → one Line on the strip; no frame jump",
      len(la.measures) == 1 and JUMPS == [], (la.measures, JUMPS))
m = la.measures[0]
(fx0, ly0), (fx1, ly1) = m["pts"]
exp = math.hypot((fx1 - fx0) * 0.5 / 30.0, (ly1 - ly0) * 0.02)
check("… its length in mm (along × 0.0167, across × 0.02)",
      la.measure_text(m) == f"{exp:.2f} mm"
      and abs(fx1 - fx0 - 30) < 0.5, (la.measure_text(m), exp, fx1 - fx0))
check("… Hide All Result enabled", v._hideall_btn.isEnabled())
grab = la.grab()                                   # paints without error
check("… painted", not grab.isNull())

# Polyline: clicks + right-click finishes
v._set_measure_type("polyline")
click(5, H * 0.5)
click(15, H * 0.5)
click(15, H * 0.6)
click(15, H * 0.6, R_)
check("Polyline: 3 clicks + right-click → a second measure (3 points)",
      len(la.measures) == 2 and len(la.measures[1]["pts"]) == 3,
      la.measures)

# a right-click on the first measure → 削除
PICK = {"text": None}


def fake_exec(menu, *a, **k):
    for act in menu.actions():
        if act.text() == PICK["text"]:
            return act
    return None


QMenu.exec = fake_exec
PICK["text"] = t("削除")
mx = la._src_to_w(*m["pts"][0])
mx2 = la._src_to_w(*m["pts"][1])
cx, cy = (mx[0] + mx2[0]) / 2, (mx[1] + mx2[1]) / 2
la.mousePressEvent(mev(QEvent.Type.MouseButtonPress, cx, cy, R_))
app.processEvents()
check("right-click on the Line → 削除: gone, the Polyline kept",
      len(la.measures) == 1 and la.measures[0]["type"] == "polyline",
      la.measures)

# Hide All / Show All
v._toggle_hide_all()
check("Hide All Result hides the strip's measures", la._meas_hidden)
v._toggle_hide_all()
check("… Show All shows them again", not la._meas_hidden)

# speed unknown → frames; the right-click sets it
v.load_series(dicom_io.load_xa(make(rate=0, name="b.dcm"), None), "t2")
for _ in range(20):
    app.processEvents()
check("a new series: no measures carried over", la.measures == [])
check("… no pull-back rate in it: mm per frame unknown",
      la._mm_per_frame is None)
v._set_measure_type("line")
click(10, H * 0.5)
click(40, H * 0.5)
txt = la.measure_text(la.measures[0])
check("speed unknown: the length along in frames",
      txt.startswith("30 fr"), txt)
QInputDialog.getDouble = staticmethod(lambda *a, **k: (1.0, True))
PICK["text"] = t("引き抜き速度を設定…")
la.mousePressEvent(mev(QEvent.Type.MouseButtonPress, 3, 3, R_))
app.processEvents()
check("right-click 「引き抜き速度を設定…」 1.0 mm/s at 30 fps → 1/30 mm/frame",
      abs((la._mm_per_frame or 0) - 1.0 / 30.0) < 1e-9, la._mm_per_frame)
check("… the length now in mm", la.measure_text(la.measures[0])
      == f"{30 / 30.0:.2f} mm", la.measure_text(la.measures[0]))

# Clear All Result / Measure off
v._clear_measurements()
check("Clear All Result clears the strip's measures", la.measures == [])
v._meas_btn.setChecked(False)
v._toggle_measure()
check("Measure off → the strip's own gestures again", la.meas_type == "")
click(20.5, H * 0.5)                 # (the middle of frame 20)
check("… a click jumps to the frame again", JUMPS == [20], JUMPS)

i18n_ok = True
from multi_dicomviewer import i18n  # noqa: E402

i18n.set_language("en")
for k in ("引き抜き速度を設定…", "長軸の計測をすべて削除", "引き抜き速度を設定"):
    i18n_ok &= t(k) != k
i18n.set_language("ja")
check("the new words translated", i18n_ok)
v.close()
print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
sys.stdout.flush()
os._exit(1 if FAILS else 0)
