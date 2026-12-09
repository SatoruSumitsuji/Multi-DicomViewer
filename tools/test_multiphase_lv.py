# -*- coding: utf-8 -*-
"""Tools ▸ MultiPhase-LV (user 2026-12-09).

Synthetic FullLv.json phases only (ellipsoid Epi / Endo / blood, Apex and
MV-AoV points; no patient data):
- core: natural order, the grid check, the common box, label volumes,
  volumes, re-ordering;
- the window on the real CT viewers (VTK; pygfx where installed): results
  only (labels as the overlay on an air box), the short axis keeps its 按分
  level across phases and the long axis follows each phase's Apex→MV-AoV
  line, the ▼ bands (mouse drag re-orders, click selects) and the table
  window (drag / click) stay in sync, 「CT画像表示」 shows the CT with the
  results and the slider turns it off, 「LV結果修正」 asks first;
- 補強: (a) the FullLv save defaults to the phase's own file and saves there
  without a dialog when told to; (b) 戻る with unsaved edits asks 上書き /
  上書きせずに戻る / キャンセル; (c) 戻る re-reads every FullLv.

    python tools/test_multiphase_lv.py
"""
import base64
import json
import os
import sys
import tempfile
import zlib
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtCore import QPoint, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QFileDialog,  # noqa: E402
                             QMessageBox, QWidget, QVBoxLayout)

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import lv_level  # noqa: E402
from multi_dicomviewer.i18n import t  # noqa: E402
from multi_dicomviewer.core import multiphase_lv as mp  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

# no real dialog may pop
for _n in ("information", "warning", "critical"):
    setattr(QMessageBox, _n,
            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))
ASKED = []
WANT = {"btn": None, "std": QMessageBox.StandardButton.Yes}


def _exec(self):
    ASKED.append((self.text(), self.informativeText(),
                  [b.text() for b in self.buttons()]))
    return WANT["std"]


def _clicked(self):
    for b in self.buttons():
        if b.text() == WANT["btn"]:
            return b
    return None


QMessageBox.exec = _exec
QMessageBox.clickedButton = _clicked
QFileDialog.getSaveFileName = staticmethod(
    lambda *a, **k: (_ for _ in ()).throw(AssertionError("save dialog")))

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


SHAPE = (80, 96, 96)                  # z, y, x
SP = (0.8, 0.8, 1.0)                  # sx, sy, sz


def pack(mask):
    zz, yy, xx = np.nonzero(mask)
    bb = [int(zz.min()), int(zz.max()) + 1, int(yy.min()), int(yy.max()) + 1,
          int(xx.min()), int(xx.max()) + 1]
    comp = mask[bb[0]:bb[1], bb[2]:bb[3], bb[4]:bb[5]]
    return {"bbox": bb, "shape": list(comp.shape), "vol_shape": list(SHAPE),
            "packed": base64.b64encode(zlib.compress(
                np.packbits(comp).tobytes(), 6)).decode("ascii")}


def ellipsoid(c, r):
    z, y, x = np.ogrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]]
    return (((z - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2
            + ((x - c[2]) / r[2]) ** 2) <= 1.0


def phase_file(path, k, spacing=SP):
    """Phase *k*: the LV shortens / narrows with k (a beating heart)."""
    rz = 28 - 2 * k                       # long axis half-length (voxels)
    rr = 22 - k
    c = (40, 48, 48)
    epi = ellipsoid(c, (rz, rr, rr))
    endo = ellipsoid(c, (rz - 5, rr - 6, rr - 6))
    blood = endo & ellipsoid(c, (rz - 7, rr - 8, rr - 8))
    sx, sy, sz = spacing
    apex = [c[2] * sx, c[1] * sy, (c[0] - rz) * sz]
    mv = [c[2] * sx, c[1] * sy, (c[0] + rz - 3) * sz]
    data = {"format": "MDV-FullLV", "version": 1,
            "src": {"series_uid": "1.2.3.%d" % k, "src_dir": "",
                    "spacing": list(spacing), "patient": "TEST",
                    "date": "20261209", "series_number": str(k + 1)},
            "epi": {"region": pack(epi)},
            "bld": {"endo": pack(endo), "blood": pack(blood),
                    "spacing": list(spacing), "apex": apex,
                    "mitral": {"c": mv, "n": [0.0, 0.0, 1.0], "r": 15.0}}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return epi, endo, blood


D = tempfile.mkdtemp()
names = ["case_p10.FullLv.json", "case_p2.FullLv.json", "case_p1.FullLv.json"]
truth = {}
for k, nm in enumerate((names[2], names[1], names[0])):    # p1, p2, p10
    truth[nm] = phase_file(os.path.join(D, nm), k)
bad_sp = os.path.join(D, "case_p3.FullLv.json")
phase_file(bad_sp, 1, spacing=(0.5, 0.5, 1.0))

# ---- core -------------------------------------------------------------------
paths = [os.path.join(D, n) for n in names]
phases, bad = mp.load_phases(paths)
check("natural order p1 < p2 < p10",
      [p.name for p in phases] == [names[2], names[1], names[0]],
      str([p.name for p in phases]))
keep, rej = mp.grid_check(phases + [mp.load_phase(bad_sp)])
check("grid check rejects a different spacing",
      len(keep) == 3 and len(rej) == 1 and rej[0][0].name.endswith("p3.FullLv.json"))
box = mp.common_box(phases)
ok_box = all(ph.bbox()[0] >= box[0] and ph.bbox()[1] <= box[1]
             and ph.bbox()[4] >= box[4] and ph.bbox()[5] <= box[5]
             for ph in phases)
check("common box holds every phase", ok_box, str(box))
ph0 = phases[0]
epi, endo, blood = truth[ph0.name]
lab = mp.full_label_volume(ph0)
check("labels: myocardium = Epi∧¬Endo",
      int((lab == 1).sum()) == int((epi & ~endo).sum()))
check("labels: blood inside the Endo",
      int((lab == 3).sum()) == int((blood & endo).sum()))
check("labels: Endo without blood",
      int((lab == 2).sum()) == int((endo & ~blood).sum()))
cl = mp.label_volume(ph0, box)
check("cropped labels = the full ones in the box",
      np.array_equal(cl, lab[box[0]:box[1], box[2]:box[3], box[4]:box[5]]))
vml = SP[0] * SP[1] * SP[2] / 1000.0
check("Epi / Endo volumes (mL)",
      abs(ph0.epi_ml - epi.sum() * vml) < 1e-6
      and abs(ph0.endo_ml - endo.sum() * vml) < 1e-6)
check("move()", mp.move([0, 1, 2, 3], 0, 2) == [1, 2, 0, 3]
      and mp.move([0, 1, 2, 3], 3, 0) == [3, 0, 1, 2])
_, bad20 = mp.load_phases([paths[0]] * 1 + [os.path.join(D, "x%d.json" % i)
                                             for i in range(3)])
check("unreadable files are reported, not fatal", len(bad20) == 3)

# ---- the window -------------------------------------------------------------
from multi_dicomviewer.ui.multiphase_lv_window import (  # noqa: E402
    MultiPhaseLVWindow)

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
except Exception:                                        # noqa: BLE001
    VtkViewer = None
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxViewer
except Exception:                                        # noqa: BLE001
    GfxViewer = None


def overlay(v):
    a = getattr(v, "_terr_label_np", None)
    if a is None:
        a = getattr(v, "_terr_mask_vol", None)
    return None if a is None else np.asarray(a)


class FakeMain:
    def __init__(self):
        self.edits = []

    def mp_lv_begin_edit(self, win, path):
        self.edits.append(path)


def axis_of(ph):
    d = ph.mv - ph.apex
    return d / np.linalg.norm(d)


def run(cls, tag):
    fm = FakeMain()
    w = MultiPhaseLVWindow(fm, cls)
    w.resize(1200, 760)
    w.show()
    app.processEvents()
    n = w.add_files(paths + [bad_sp])
    for _ in range(5):
        app.processEvents()
    check(f"{tag}: 3 phases loaded (the odd spacing refused)", n == 3)
    v = w.viewer()
    check(f"{tag}: results-only volume (air box, common grid)",
          v is not None and tuple(v._vol.shape) == tuple(
              b - a for a, b in zip(w._box[0::2], w._box[1::2]))
          and float(np.max(v._vol)) <= -989.0)
    ov = overlay(v)
    check(f"{tag}: the phase's labels are the overlay",
          ov is not None and np.array_equal(
              np.asarray(ov, np.uint8), mp.label_volume(w.phases()[0], w._box)))
    check(f"{tag}: 3-D, both panes", v._mode == "3D")
    # 按分: put the short axis at 30 %, then change phase
    lv_level.set_landmark_fraction(v, 0.3)
    app.processEvents()
    f0 = lv_level.landmark_fraction(v)
    w.slider.setValue(2)
    app.processEvents()
    f2 = lv_level.landmark_fraction(v)
    ph = w.current_phase()
    check(f"{tag}: phase 3 shown (p10)", ph.name == names[0], ph.name)
    check(f"{tag}: the short axis keeps its 按分 level",
          f0 is not None and f2 is not None and abs(f2 - 0.3) < 0.02
          and abs(f0 - 0.3) < 0.02, f"{f0} → {f2}")
    up = np.asarray(v._frame["B"][1], float)
    check(f"{tag}: the long axis follows the phase's Apex→MV-AoV line",
          abs(float(up @ axis_of(ph))) > 0.999)
    mid = 0.5 * (ph.apex + ph.mv) - w._off
    check(f"{tag}: the long axis is centred on the LV (Apex–MV-AoV middle)",
          np.linalg.norm(np.asarray(v._pc["B"], float) - mid) < 0.5,
          str(np.asarray(v._pc["B"]) - mid))
    # apex of p10 is nearer the centre than p1's: the plane mm differs
    ov = overlay(v)
    check(f"{tag}: the overlay switched with the phase",
          np.array_equal(np.asarray(ov, np.uint8),
                         mp.label_volume(ph, w._box)))

    # ▼ bands: hover shows them, a drag re-orders, a click selects
    bands = w.bands
    QTest.mouseMove(bands, QPoint(5, 5))
    bands.show_bands(True)
    app.processEvents()
    r0 = bands.band_rect(0).center()
    r2 = bands.band_rect(2).center()
    check(f"{tag}: one band per file, aligned to the slider stops",
          all(bands.band_at(bands.stop_x(i)) == i for i in range(3)))
    QTest.mousePress(bands, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, r0)
    QTest.mouseMove(bands, r2)
    QTest.mouseRelease(bands, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier, r2)
    app.processEvents()
    order = [p.name for p in w.phases()]
    check(f"{tag}: band drag re-orders (p1 → last)",
          order == [names[1], names[0], names[2]], str(order))
    check(f"{tag}: the shown phase stays shown after re-ordering",
          w.current_phase().name == names[0] and w.slider.value() == 1)
    QTest.mouseClick(bands, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, bands.band_rect(0).center())
    app.processEvents()
    check(f"{tag}: band click selects", w.current_index() == 0
          and w.slider.value() == 0)

    # the table window
    w.show_table()
    app.processEvents()
    tb = w._table.table
    rows = [tb.item(r, 1).text() for r in range(tb.rowCount())]
    check(f"{tag}: table rows = the order", rows == order, str(rows))
    check(f"{tag}: table shows No. / volumes",
          tb.item(0, 0).text() == "1"
          and abs(float(tb.item(0, 5).text()) - w.phases()[0].epi_ml) < 0.06)
    cur_bg = tb.item(0, 1).background().color().name()
    oth_bg = tb.item(1, 1).background().color().name()
    check(f"{tag}: current phase highlighted", cur_bg != oth_bg)
    tb.row_moved.emit(2, 0)
    app.processEvents()
    order2 = [p.name for p in w.phases()]
    rows2 = [tb.item(r, 1).text() for r in range(tb.rowCount())]
    check(f"{tag}: table drag re-orders, bands follow",
          order2 == [names[2], names[1], names[0]] and rows2 == order2
          and bands._names == order2, str(order2))
    tb.cellClicked.emit(2, 1)
    app.processEvents()
    check(f"{tag}: table click selects the phase",
          w.current_index() == 2 and w.slider.value() == 2
          and tb.item(2, 1).background().color().name() == cur_bg)

    # CT画像表示 (the source CT stand-in: same grid, a bright LV)
    ct = np.full(SHAPE, -50.0, np.float32)
    ct[mp.full_label_volume(w.current_phase()) > 0] = 300.0
    loaded = LoadedSeries(modality=Modality.CT, volume=ct,
                          spacing_mm=(SP[1], SP[0]), cine_fps=None,
                          window=800.0, level=200.0, slice_mm=SP[2],
                          patient_basis=None, series_uid="ct")
    w._load_ct = lambda ph: loaded
    lv_level.set_landmark_fraction(v, 0.6)
    w.ct_btn.click()
    app.processEvents()
    check(f"{tag}: CT画像表示 shows the CT + the results",
          w.ct_shown() and tuple(v._vol.shape) == SHAPE
          and overlay(v) is not None and overlay(v).shape == SHAPE
          and w.ct_btn.isChecked())
    fct = lv_level.landmark_fraction(v)
    check(f"{tag}: …at the same 按分 level", fct is not None
          and abs(fct - 0.6) < 0.02, str(fct))
    w.slider.setValue(1)
    app.processEvents()
    check(f"{tag}: moving the slider turns the CT off",
          not w.ct_shown() and not w.ct_btn.isChecked()
          and float(np.max(v._vol)) <= -989.0 and w.current_index() == 1)
    f1 = lv_level.landmark_fraction(v)
    check(f"{tag}: …and keeps the level", f1 is not None
          and abs(f1 - 0.6) < 0.02, str(f1))

    # LV結果修正: asks first (both texts), No = nothing
    ASKED.clear()
    WANT["std"] = QMessageBox.StandardButton.No
    w.edit_btn.click()
    check(f"{tag}: LV結果修正 asks with the overwrite note",
          ASKED and ASKED[0][0] == t(w.EDIT_MSG)
          and ASKED[0][1] == t(w.EDIT_NOTE) and not fm.edits)
    WANT["std"] = QMessageBox.StandardButton.Yes
    w.edit_btn.click()
    check(f"{tag}: Yes → the main window opens that phase",
          fm.edits == [w.current_phase().path])

    # 補強c: reload_all re-reads from disk (the file changed meanwhile)
    p_edit = w.current_phase().path
    k = int(Path(p_edit).name.split("_p")[1].split(".")[0])
    phase_file(p_edit, 4)                      # a smaller "edited" LV
    before = w.current_phase().endo_ml
    w.reload_all()
    app.processEvents()
    after = w.current_phase().endo_ml
    check(f"{tag}: 戻る re-reads every FullLv (the edit shows)",
          w.current_phase().path == p_edit and after < before
          and np.array_equal(np.asarray(overlay(v), np.uint8),
                             mp.label_volume(w.current_phase(), w._box)),
          f"{before:.1f} → {after:.1f}")
    phase_file(p_edit, {1: 0, 2: 1, 10: 2}[k])  # restore
    w.close()
    if w._table is not None:
        w._table.close()
    v.close()
    app.processEvents()


ran = 0
for cls, tag in ((VtkViewer, "VTK"), (GfxViewer, "pygfx")):
    if cls is None:
        print(f"SKIP {tag} (not installed)")
        continue
    run(cls, tag)
    ran += 1
check("at least one viewer ran", ran >= 1)

# ---- 補強a: the save defaults to / writes the phase's own file ---------------
VC = VtkViewer or GfxViewer
target = os.path.join(D, "case_p2.FullLv.json")


class Host(QWidget):
    def __init__(self):
        super().__init__()
        self.v = VC()
        QVBoxLayout(self).addWidget(self.v)

    def mp_lv_save_default(self, viewer):
        return target if viewer is self.v else None


h = Host()
v = h.v
check("(a) the FullLv save default = the phase file",
      v._full_lv_default_path("elsewhere.FullLv.json") == target)
from multi_dicomviewer.core import full_lv  # noqa: E402
v._full_lv_missing = lambda: []
v._full_lv_bld_for_save = lambda: {}
v._full_lv_bld_current = lambda b: {"x": 1}
v._full_lv_epi_dict = lambda: {"y": 2}
_orig_build = full_lv.build
full_lv.build = lambda e, b: ({"format": "MDV-FullLV", "saved": True}, "")
v.refresh_ct_mode_bar = lambda: None
INFO = []
QMessageBox.information = staticmethod(lambda *a, **k: INFO.append(a))
v._full_lv_save(path=target, quiet=True)
full_lv.build = _orig_build
with open(target, encoding="utf-8") as f:
    check("(a) 上書き saves to the phase file with no dialog / no notice",
          json.load(f).get("saved") is True and not INFO)
check("(a) …the LV now reads as saved", not v._full_lv_modified()
      and v._full_lv_saved_path == target)
h.close()

# ---- 補強b: 戻る with unsaved edits (a real MainWindow) ----------------------
from multi_dicomviewer.ui import main_window as _mw  # noqa: E402
from multi_dicomviewer.ui.main_window import MainWindow  # noqa: E402

if VtkViewer is None:                 # the Mac venv here: pygfx only
    _mw._CTViewer = GfxViewer

m = MainWindow()
m.show()
app.processEvents()
check("Tools ▸ MultiPhase-LV… present",
      any(a.text() == "MultiPhase-LV…" for a in m.findChildren(type(m._mplv_act))))
m._open_multiphase_lv()
app.processEvents()
win = m._mp_win
phase_file(target, 1)                 # (a) above wrote a stand-in there
win.add_files(paths)
app.processEvents()
opened = []
m._open_full_lv_files = lambda ps, drop=False, tree_dropped=False: \
    opened.append((ps, drop))
win.select_path(target)
m.mp_lv_begin_edit(win, target)
app.processEvents()
check("LV結果修正: the phase opens like a FullLv drop; MP-LV hidden",
      opened == [([target], True)] and not win.isVisible()
      and m._mp_return_btn.isVisible())


class FakeV:
    def __init__(self):
        self.mod = True
        self._full_lv_saved_path = None
        self.saved = []

    def _full_lv_modified(self):
        return self.mod

    def _full_lv_save(self, *_a, path=None, quiet=False):
        self.saved.append((path, quiet))
        phase_file(path, 3)                    # the edit lands on disk
        self.mod = False
        self._full_lv_saved_path = path


fv = FakeV()
m._mp_edit_viewers = lambda: [fv]
check("(a) main window: the save default for the edited viewer",
      m.mp_lv_save_default(fv) == os.path.abspath(target)
      and m.mp_lv_save_default(object()) is None)
ASKED.clear()
WANT["btn"] = t("キャンセル")
check("(b) unsaved → asks; キャンセル stays in the LV mode",
      m.mp_lv_return() is False and ASKED
      and ASKED[0][0] == t("修正が FullLv.json に保存されていません。上書きしますか？")
      and sorted(ASKED[0][2]) == sorted(
          [t("上書き"), t("上書きせずに戻る"), t("キャンセル")])
      and not win.isVisible() and bool(m._mp_edit), str(ASKED) + str([p.name for p in win.phases()]))
WANT["btn"] = t("上書き")
endo_before = [p for p in win.phases() if p.path == target][0].endo_ml
check("(b) 上書き saves to the phase file, then returns",
      m.mp_lv_return() is True
      and fv.saved == [(os.path.abspath(target), True)]
      and win.isVisible() and not m._mp_edit
      and not m._mp_return_btn.isVisible())
cur = win.current_phase()
check("(c) …every FullLv re-read; the edited phase shown with the edit",
      os.path.abspath(cur.path) == os.path.abspath(target)
      and cur.endo_ml < endo_before, f"{endo_before:.1f} → {cur.endo_ml:.1f}")
# 上書きせずに戻る
phase_file(target, 1)
m.mp_lv_begin_edit(win, target)
fv2 = FakeV()
m._mp_edit_viewers = lambda: [fv2]
WANT["btn"] = t("上書きせずに戻る")
check("(b) 上書きせずに戻る returns without saving",
      m.mp_lv_return() is True and not fv2.saved and win.isVisible())
# nothing changed → no question
m.mp_lv_begin_edit(win, target)
fv3 = FakeV()
fv3.mod = False
m._mp_edit_viewers = lambda: [fv3]
ASKED.clear()
check("(b) no edits → back with no question",
      m.mp_lv_return() is True and not ASKED)
# saved to ANOTHER file during the edit → still unsaved for MP-LV
m.mp_lv_begin_edit(win, target)
fv4 = FakeV()
fv4.mod = False
other = os.path.join(D, "other.FullLv.json")
phase_file(other, 0)
fv4._full_lv_saved_path = other
check("(b) a save to another file counts as not overwritten",
      m.mp_lv_unsaved(fv4))
m._mp_edit = None
win.close()

src = (ROOT / "multi_dicomviewer" / "ui" / "main_window.py").read_text(
    encoding="utf-8")
check("lv_save_active_full also defaults to the phase file",
      "default = self.mp_lv_save_default(v) or default" in src)
for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(encoding="utf-8")
    check(f"{f}: the FullLV button's save takes the phase-file default",
          "default = self._full_lv_default_path(default)" in s)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
