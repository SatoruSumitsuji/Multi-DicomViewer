"""Territory load, round 4 (user 2026-12-05, main PC 32 s → faster):

  * source-CT scan: the CT's OWN folder first (files directly in it; the
    subfolders only when the series is not there) — 3 phase folders of ONE
    series UID: only the saved phase folder is read (343 of 1029)
  * the saved CT folder gone (another PC / moved) → the folder of the same
    name below the JSON's folder (names only, no file opened)
  * the Epi border mask comes from the loaded Epi file's stored "region"
    (no rasterising) — only for THAT surface and volume; a converted old
    Epi drops its stale region
  * the threading that measured slower is gone again (inside_mask_bbox,
    load_ct)
  * the CT viewer module is imported in the background after start-up

Synthetic DICOM only (no patient data).

    python tools/test_territory_round4.py
"""
import base64
import inspect
import os
import sys
import tempfile
import types
import zlib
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

from multi_dicomviewer.core import dicom_io  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        fails.append(name)


STUDY = generate_uid()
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
    ds.StudyInstanceUID = STUDY
    ds.Modality = "CT"
    ds.SeriesInstanceUID = series
    ds.SeriesNumber = 3
    ds.InstanceNumber = n
    ds.ImagePositionPatient = [0, 0, float(n)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [0.5, 0.5]
    ds.SliceThickness = 1.0
    ds.Rows = ds.Columns = 8
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = np.full((8, 8), n, np.int16).tobytes()
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


def series_files(tree, uid):
    for pa in tree.values():
        for st in pa.studies.values():
            for se in st.series.values():
                if se.series_uid == uid:
                    return sorted(os.path.basename(f) for f in se.files)
    return None


def all_uids(tree):
    return {se.series_uid for pa in tree.values() for st in pa.studies.values()
            for se in st.series.values()}


# ---- A: one series UID in 3 phase folders (+ another series) -------------
CASE = tempfile.mkdtemp(dir=HOME)
PH = {}
for k, ph in enumerate(("phase40", "phase75", "phase95")):
    d = os.path.join(CASE, "CT", ph)
    os.makedirs(d)
    for i in range(5):
        write(os.path.join(d, f"{ph}_{i:03d}"), CT, 100 * k + i + 1)
    PH[ph] = d
os.makedirs(os.path.join(CASE, "other"))
for i in range(4):
    write(os.path.join(CASE, "other", f"OT{i:03d}"), OTHER, i + 1)
P75 = PH["phase75"]
tree = dicom_io.index_paths([P75], series_uid=CT)
check("index: the saved phase folder only (not the 2 other phases)",
      series_files(tree, CT) == [f"phase75_{i:03d}" for i in range(5)],
      str(series_files(tree, CT)))
PHD = os.path.join(P75, "derived")              # a subfolder inside the phase
os.makedirs(PHD)
write(os.path.join(PHD, "D0"), CT, 999)
tree = dicom_io.index_paths([P75], series_uid=CT)
check("… its subfolders skipped once the CT is found directly in it",
      series_files(tree, CT) == [f"phase75_{i:03d}" for i in range(5)])
full = dicom_io.index_paths([CASE])
check("without a UID: the whole tree as before", all_uids(full) >= {CT, OTHER})

# ---- the saved folder moved (another PC): the same-named folder ------------
old = os.path.join("Z:/old_pc", "cases", "CT", "phase75")
check("moved: the same-named folder below the JSON's folder",
      os.path.normcase(dicom_io.find_moved_folder(old, CASE))
      == os.path.normcase(P75), dicom_io.find_moved_folder(old, CASE))
check("… case-insensitive", os.path.normcase(dicom_io.find_moved_folder(
    os.path.join("Z:/x", "PHASE75"), CASE)) == os.path.normcase(P75))
os.makedirs(os.path.join(CASE, "other", "phase75"))   # a decoy, wrong parent
check("… several → the one whose parent name matches too",
      os.path.normcase(dicom_io.find_moved_folder(old, CASE))
      == os.path.normcase(P75))
check("… none of that name → ''", dicom_io.find_moved_folder(
    os.path.join("Z:/x", "phase60"), CASE) == "")
check("… no saved folder / no root → ''",
      dicom_io.find_moved_folder("", CASE) == ""
      and dicom_io.find_moved_folder(old, "") == "")
from multi_dicomviewer.ui import main_window as mw  # noqa: E402
SCT = inspect.getsource(mw.MainWindow.coronary_show_ct)
check("coronary_show_ct: saved folder first, then the moved one, then the "
      "JSON's folder", SCT.index("os.path.isdir(src_dir)")
      < SCT.index("find_moved_folder(src_dir, cpr_dir)")
      < SCT.index("self.case_open_folders([cpr_dir]"))

# ---- B: the CT only in a subfolder → the tree below is searched ------------
E = tempfile.mkdtemp(dir=HOME)
write(os.path.join(E, "OT_TOP"), OTHER, 1)
sub2 = os.path.join(E, "ct")
os.makedirs(sub2)
for i in range(4):
    write(os.path.join(sub2, f"C{i}"), CT, i + 1)
t2 = dicom_io.index_paths([E], series_uid=CT)
check("CT not directly in the folder → found below (recursive fallback)",
      series_files(t2, CT) == ["C0", "C1", "C2", "C3"], str(series_files(t2, CT)))

# ---- the Epi border mask from the stored region ----------------------------
from multi_dicomviewer.viewers import ct_viewer as cv  # noqa: E402
comp = np.zeros((4, 5, 6), bool)
comp[1:3, 1:4, 2:5] = True
reg = {"bbox": [10, 14, 20, 25, 30, 36], "shape": [4, 5, 6],
       "vol_shape": [40, 50, 60],
       "packed": base64.b64encode(zlib.compress(
           np.packbits(comp).tobytes(), 6)).decode("ascii")}


class _Surf:
    def inside_mask_bbox(self, *a, **k):
        raise AssertionError("rasterised although the region was there")


surf = _Surf()
fake = types.SimpleNamespace(
    _vol=np.zeros((40, 50, 60), np.int16), _lvv_epi_surf=surf,
    _lvv_epi_file_dict={"region": reg}, _lvv_epi_file_surf_id=id(surf),
    _lvv_epi_disp_comp=None, _lvv_epi_disp_bbox=None, _lvv_epi_disp_id=None)
fake._lvv_epi_region_comp = types.MethodType(
    cv.CTViewer._lvv_epi_region_comp, fake)
ok = cv.CTViewer._lvv_build_epi_disp_mask(fake)
check("Epi border mask taken from the stored region (no rasterising)",
      ok and np.array_equal(fake._lvv_epi_disp_comp, comp)
      and tuple(fake._lvv_epi_disp_bbox) == (10, 14, 20, 25, 30, 36)
      and fake._lvv_epi_disp_id == id(surf))
fake._lvv_epi_file_surf_id = 12345
check("… not when the file's Epi is not the surface shown",
      cv.CTViewer._lvv_epi_region_comp(fake) is None)
fake._lvv_epi_file_surf_id = id(surf)
fake._vol = np.zeros((41, 50, 60), np.int16)
check("… not for another volume", cv.CTViewer._lvv_epi_region_comp(fake) is None)
fake._vol = np.zeros((40, 50, 60), np.int16)
fake._lvv_epi_file_dict = {}
check("… none stored → None (rasterised as before)",
      cv.CTViewer._lvv_epi_region_comp(fake) is None)
SRC = inspect.getsource(cv.CTViewer.apply_lv_analysis)
check("a CONVERTED old Epi drops its stale region",
      'if k != "region"' in SRC and "res[1]" in SRC)
check("the file's Epi bound to its surface on load",
      "_lvv_epi_file_surf_id = id(model.epi)"
      in inspect.getsource(cv.CTViewer._lvv_apply_epi_data))

# ---- the slower threading is gone; the CT module preloaded ------------------
from multi_dicomviewer.core import lv_surface  # noqa: E402
check("inside_mask_bbox: one pass (no slab threads)", "ThreadPoolExecutor"
      not in inspect.getsource(lv_surface.LVSurface.inside_mask_bbox))
check("load_ct: slices read one by one (no threads)", "ThreadPoolExecutor"
      not in inspect.getsource(dicom_io.load_ct))
APP = (ROOT / "multi_dicomviewer/app.py").read_text("utf-8")
check("app: the CT viewer module imported in the background (not Mac)",
      "mdv-preload-ct" in APP and 'sys.platform != "darwin"' in APP)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
