""".multireg.json v2 (user 2026-12-10): the file records each pane's source
(series UID / plane / files, or the CT short / long-axis image itself), its
play-order (reverse at load + the 逆順 button), rotation, zoom, W/L and grid
cell, so DROPPING the file alone finds the source images (saved paths, else the
JSON's folder and below) and rebuilds MultiReg; loading it into an open window
matches panes by series, not by position. Also: a dropped .ivangle.json /
.CalMeas.json finds + shows its image and applies itself. Synthetic data only,
fake HOME, no dialogs."""
import json
import os
import shutil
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
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
MSGS = []
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n,
            staticmethod(lambda *a, **k: MSGS.append(a[2] if len(a) > 2
                                                     else "") or 0))

from multi_dicomviewer.core import dicom_io, settings  # noqa: E402
from multi_dicomviewer.ui import coreg_window as cwm  # noqa: E402
from multi_dicomviewer.ui import main_window as mwm  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
FAILS = []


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


def write(path, modality, n, seed):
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
    ds.Modality = modality
    ds.SeriesNumber = seed
    ds.NumberOfFrames = n
    ds.Rows = ds.Columns = 24
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    vol = np.zeros((n, 24, 24), np.uint8)
    for f in range(n):                    # every frame tells its index
        vol[f] = (f * 9 + seed * 31) % 250
        vol[f, :f % 24, 0] = 255
    ds.PixelData = vol.tobytes()
    ds.save_as(path, enforce_file_format=True)
    return ds.SeriesInstanceUID


CASE = os.path.join(HOME, "case")
os.makedirs(os.path.join(CASE, "IVUS"))
p1 = os.path.join(CASE, "IVUS", "iv1.dcm")
p2 = os.path.join(CASE, "IVUS", "iv2.dcm")
u1 = write(p1, "IVUS", 30, 1)
u2 = write(p2, "IVUS", 26, 2)
pats = dicom_io.index_files([p1, p2])
S = {se.series_uid: se for pt in pats.values() for st in pt.studies.values()
     for se in st.series.values()}
s1, s2 = S[u1], S[u2]

rng = np.random.default_rng(0)
ct_frames = (rng.normal(100, 300, (20, 32, 32))).astype(np.float32)
ct_short = {"frames": ct_frames, "window": 800.0, "level": 200.0,
            "spacing_mm": 0.3, "rotation": 20.0, "start": 3,
            "label": "CT short", "reversed": True, "link_id": 777,
            "ct_source": {"series_uid": "1.2.3.4", "src_dir": "C:/ct",
                          "cpr": {"format": "MDV-CPR", "type": "cpr",
                                  "ctrl": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]},
                          "cpr_path": "C:/ct/LAD.cpr.json"}}
curve = [(5.0 + i, 10.0 + 0.5 * i) for i in range(20)]
ct_long = {"kind": "ct_guide", "image": rng.normal(0, 200, (40, 50))
           .astype(np.float32), "curve": curve, "window": 700.0,
           "level": 100.0, "spacing_mm": 0.5, "link_id": 777,
           "label": "CT long"}

W0 = cwm.CoregWindow([(s1, 0, 4, 15.0, False), (s2, 0, 6, 0.0, True),
                      ct_short, ct_long],
                     grid_cells=[(0, 0), (0, 1), (1, 0), (1, 1)])
W0.resize(1200, 900)
W0.show()
app.processEvents()
W0.panes[0]._toggle_reverse()              # the 逆順 button on IVUS 1
W0.panes[2]._toggle_reverse()              # … and on the CT short axis
W0.panes[0].window, W0.panes[0].level = 123.0, 77.0
W0.panes[1].canvas._apply_zoom(1.8, 100.0, 100.0)
W0._landmarks = [
    {"frames": {0: 3, 1: 8, 2: 5}, "rots": {0: 10.0, 2: 30.0}, "fracs": {},
     "name": "A"},
    {"frames": {0: 20, 1: 15, 2: 12}, "rots": {0: 40.0}, "fracs": {},
     "name": "B"},
]
W0._refresh_list()
check("CT long axis linked to its short axis", W0.panes[3].link_ct == 2)


def raw(p):
    return (np.array(p._stack[p.cur]) if p._stack is not None
            else np.array(p.plane.frame(p.cur)))


def shown_at(w, k, order):
    w._goto_landmark(k)
    app.processEvents()
    return [raw(w.panes[i]) for i in order]


ref = [shown_at(W0, k, [0, 1, 2]) for k in range(2)]

MR = os.path.join(CASE, "case.multireg.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (MR, ""))
W0._save_coreg()
data = json.load(open(MR, encoding="utf-8"))
kinds = [pd.get("kind") for pd in data["panes"]]
check("saved v2 with every pane's kind", data.get("version") == 2
      and kinds == ["series", "series", "ct_short", "ct_long"], kinds)
pd0, pd1, pd2 = data["panes"][0], data["panes"][1], data["panes"][2]
check("series UID / plane / files recorded",
      pd0["series_uid"] == u1 and pd0["plane"] == 0
      and pd0["files"] == [os.path.abspath(p1)])
check("逆順 recorded: load reverse and the button, per pane",
      (pd0["load_rev"], pd0["win_rev"], pd1["load_rev"], pd1["win_rev"],
       pd2["base_rev"], pd2["win_rev"]) == (False, True, True, False,
                                             True, True))
check("cell / W/L / zoom recorded", pd0["cell"] == [0, 0]
      and pd0["window"] == 123.0 and data["panes"][1]["zoom"] > 1.5)
check("the CT + CPR line (UID, folder, .cpr.json payload + path) recorded",
      pd2.get("ct_source") == ct_short["ct_source"])
check("the file stays small (CT kept compressed)",
      os.path.getsize(MR) < 400_000, os.path.getsize(MR))

# ---- drop the JSON alone: IVUS 2 moved deeper (its saved path is gone)
os.makedirs(os.path.join(CASE, "moved", "deeper"))
shutil.move(p2, os.path.join(CASE, "moved", "deeper", "iv2.dcm"))
m = mwm.MainWindow()
check("dropped .multireg.json recognised", m._is_multireg_json(MR))
m._load_paths([MR])
pump(lambda: getattr(m, "_coreg_win", None) is not None, 60)
W1 = getattr(m, "_coreg_win", None)
check("drop alone opened MultiReg", W1 is not None)
if W1 is not None:
    app.processEvents()
    check("both IVUS found (one by its path, one in a subfolder) + CT panes",
          len(W1.panes) == 4
          and [W1._pane_kind(p) for p in W1.panes] == kinds,
          [W1._pane_kind(p) for p in W1.panes])
    check("arrangement as saved", W1._grid_pos == W0._grid_pos,
          (W1._grid_pos, W0._grid_pos))
    check("逆順 restored (buttons too)",
          W1.panes[0]._reversed and not W1.panes[1]._reversed
          and W1.panes[2]._reversed and W1.panes[0].reverse_btn.isChecked())
    check("CT long axis linked again", W1.panes[3].link_ct == 2)
    check("the CT + CPR line record comes back with the CT short axis",
          W1.panes[2]._ct_source == ct_short["ct_source"])
    check("W/L restored", (W1.panes[0].window, W1.panes[0].level)
          == (123.0, 77.0))
    pump(lambda: False, 0.3)
    check("zoom restored", abs(W1.panes[1].canvas._zoom
                               - W0.panes[1].canvas._zoom) < 1e-6)
    got = [shown_at(W1, k, [0, 1, 2]) for k in range(2)]
    ok = True
    for k in range(2):
        for i in range(2):
            ok &= np.array_equal(got[k][i], ref[k][i])
        ok &= np.allclose(got[k][2], np.round(ref[k][2]), atol=0.5)
    check("every MultiReg point shows the same sections as when saved", ok)
    W1.close()

# ---- load into an OPEN window arranged differently, nothing reversed
s2m = m._series_lookup_uid(u2)          # its new place (moved above)
W2 = cwm.CoregWindow([(s2m, 0, 0, 0.0, True), (s1, 0, 0, 0.0, False)])
W2.show()
app.processEvents()
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (MR, ""))
W2._load_coreg()
app.processEvents()
ok = len(W2._landmarks) == 2
for k in range(2):
    g = shown_at(W2, k, [1, 0])            # iv1 is now pane 1, iv2 pane 0
    ok &= np.array_equal(g[0], ref[k][0]) and np.array_equal(g[1], ref[k][1])
check("loaded into a re-arranged window: points matched by series and "
      "play-order", ok)
W2.close()

# ---- an old (v1) file: a clear message, no window
OLD = os.path.join(CASE, "old.multireg.json")
json.dump({"format": "MDV-MultiReg", "version": 1,
           "panes": [{"index": 0, "ivus": True, "label": "x", "frame": 0}],
           "guides": {}, "landmarks": []}, open(OLD, "w", encoding="utf-8"))
m._coreg_win = None
MSGS.clear()
m._load_paths([OLD])
pump(lambda: bool(MSGS), 5)
check("old file → explained, nothing opened",
      m._coreg_win is None and MSGS and "MultiReg" in "".join(MSGS)
      or (m._coreg_win is None and bool(MSGS)), MSGS)

# ---- .ivangle.json → its IVUS shown, keyframes applied
AG = os.path.join(CASE, "iv1.ivangle.json")
json.dump({"format": "MDV-IVUS-Angles", "version": 1, "series_uid": u1,
           "keyframes": {"2": 30.0, "10": 90.0}},
          open(AG, "w", encoding="utf-8"))
m2 = mwm.MainWindow()
m2._load_paths([AG])
hit = {}


def angle_done():
    for p in m2._shown_panes():
        v = p.current_viewer()
        if getattr(v, "_angle_kf", None):
            hit["kf"] = dict(v._angle_kf)
            return True
    return False


pump(angle_done, 60)
check(".ivangle.json drop → IVUS shown with its angle keyframes",
      hit.get("kf") == {2: 30.0, 10: 90.0}, hit)

# ---- .CalMeas.json → its XA shown, Cal-Measure opened with it
px = os.path.join(CASE, "xa.dcm")
ux = write(px, "XA", 5, 3)
CM = os.path.join(CASE, "xa.CalMeas.json")
json.dump({"format": "MDV-CalMeas", "version": 1,
           "series": {"series_uid": ux, "title": "", "modality": "XA"},
           "planes": [{"index": 0, "name": "", "path": px,
                       "calibration": None, "measurements": []}]},
          open(CM, "w", encoding="utf-8"))
m3 = mwm.MainWindow()
m3._load_paths([CM])
pump(lambda: bool(getattr(m3, "_calmeas_wins", None)), 60)
wins = getattr(m3, "_calmeas_wins", None) or []
check(".CalMeas.json drop → XA shown + Cal-Measure opened for it",
      bool(wins) and getattr(wins[-1], "_uid", "") == ux)

print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
os._exit(0 if not FAILS else 1)
