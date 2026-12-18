# -*- coding: utf-8 -*-
"""Copy Ref Epi Data in the LV mode (user 2026-12-08) — real CT viewers.

The new phase is a synthetic heart (fat / myocardium / blood) whose LV is the
reference phase's LV carried onto another apex + tilted axis by 按分, with the
epicardium 2 mm wider (so HU補正 has something to correct). The reference
EpiLv.json (another phase, elliptic section, 8 planes) is copied onto it:

- the Epi is a tent on THIS phase's axis (Apex → MV-AoV point) on the
  Settings plane count, both ends at the MV-AoV point;
- it stops BEFORE HU＋スプライン補正 (user 2026-12-11): not HU-corrected, not
  in SAX, the long-axis Epi trace shows the HU補正 band; the button then pulls
  the walls onto this phase's epicardium (mean radius error 2 mm → < 1 mm);
- the long-axis Epi line on screen has its editable points on the white
  dotted guide levels only: 7 per wall (user 2026-12-11);
- the Epi inside a FullLv.json of the reference phase works the same;
- the Epi is unsaved (Exit warns), the reference file is untouched, Save
  records the volume grid ("vol_geom");
- refused without the MV-AoV / Apex points; a different volume grid asks and
  "No" keeps the session unchanged; no real dialog pops.

VTK viewer; the pygfx viewer too where pygfx is installed (the Mac venv).

    python tools/test_lv_copy_ref_epi_ui.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core import lv_epi_convert as cv  # noqa: E402
from multi_dicomviewer.core import lv_epi_transfer as tr  # noqa: E402
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.lv_measure import LVModel  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


# ---- no real dialog: record + answer ---------------------------------------
ASK = {"answer": QMessageBox.StandardButton.Yes, "log": []}


def _q(*a, **k):
    ASK["log"].append(("question", str(a[2] if len(a) > 2 else "")))
    return ASK["answer"]


def _i(*a, **k):
    ASK["log"].append(("info", str(a[2] if len(a) > 2 else "")))
    return QMessageBox.StandardButton.Ok


QMessageBox.question = staticmethod(_q)
QMessageBox.information = staticmethod(_i)
QMessageBox.warning = staticmethod(_i)
QMessageBox.critical = staticmethod(_i)
QMessageBox.exec = lambda self: 0
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
SAVE_PATH = os.path.join(HOME, "saved.EpiLv.json")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (SAVE_PATH, ""))

try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
except Exception:                                        # noqa: BLE001
    VtkViewer = None
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxViewer
except Exception:                                        # noqa: BLE001
    GfxViewer = None

# ---- reference phase: elliptic half-ellipsoid on z, tent at 38 mm ------------
A_LONG, BX, BY = 45.0, 25.0, 20.0
Z = np.array([0.0, 0.0, 1.0])
apex_r = np.array([60.0, 60.0, 25.0])


def ell_r(a_long, bx, by, along, c, s):
    u = (along - a_long) / a_long
    f = np.sqrt(max(0.0, 1.0 - u * u))
    if f <= 0:
        return 0.0
    return 1.0 / np.sqrt((c / (bx * f)) ** 2 + (s / (by * f)) ** 2)


old = LVModel(n_planes=8)
old.set_axis_from_frame(apex_r, Z, np.array([1.0, 0.0, 0.0]), which="epi")
old.set_apex_point("epi", apex_r)
for phi in old.plane_angles():
    e_s = old.epi_axis.meridian_dir(phi)
    pts = []
    for sgn in (1.0, -1.0):
        lvs = np.linspace(42.0, 2.0, 14) if sgn > 0 else np.linspace(2.0, 42.0, 14)
        for lv in lvs:
            d = sgn * e_s
            pts.append(apex_r + lv * Z
                       + ell_r(A_LONG, BX, BY, lv, d[0], d[1]) * d)
        if sgn > 0:
            pts.append(apex_r)
    old.set_long_axis_contour(phi, np.array(pts), which="epi")
REF, err = cv.convert(old.to_dict(), apex_r, Z, np.array([1.0, 0.0, 0.0]),
                      apex_r + 38.0 * Z, 8)
assert REF is not None, err
REF["epi_hu_done"] = True
REF["series"] = {"series_uid": "1.2.3.ref", "series_number": "5"}
REF["saved_at"] = "2026-12-01 10:00"
REF_PATH = os.path.join(HOME, "phase_ref.EpiLv.json")
with open(REF_PATH, "w", encoding="utf-8") as f:
    json.dump(REF, f)
REF_TEXT = Path(REF_PATH).read_text(encoding="utf-8")

# ---- new phase: another apex, axis tilted 12°, L 33 mm, epicardium +2 mm ----
SHAPE, PX = (110, 100, 100), 1.0                   # (z, y, x), 1 mm voxels
tilt = np.radians(12.0)
DIR = np.array([0.0, -np.sin(tilt), np.cos(tilt)])
APEX = apex_r + np.array([-4.0, 3.0, 2.0])
L_NEW = 33.0
POINT = APEX + L_NEW * DIR
S = L_NEW / 38.0
ROT = tr.rotation_between(Z, DIR)
EX, EY = ROT @ np.array([1.0, 0.0, 0.0]), ROT @ np.array([0.0, 1.0, 0.0])
A_NEW, WIDE, WALL = A_LONG * S, 2.0, 9.0


def phase_volume():
    zz, yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]].astype(np.float32)
    d = np.stack([xx * PX, yy * PX, zz * PX], -1) - APEX
    a = d @ DIR
    x = d @ EX
    y = d @ EY

    def inside(da, db, dc):
        return (((a - A_NEW) / (A_NEW - da)) ** 2 + (x / (BX + WIDE - db)) ** 2
                + (y / (BY + WIDE - dc)) ** 2) < 1.0
    vol = np.full(SHAPE, -100.0, np.float32)          # fat
    vol[inside(0.0, 0.0, 0.0)] = 100.0                # myocardium
    vol[inside(WALL, WALL, WALL)] = 350.0             # blood
    return vol


VOL = phase_volume()


def true_radius(q):
    """(along, radius error) of an Epi point against the new phase's
    epicardium (the reference LV carried by 按分, +2 mm)."""
    d = q - APEX
    a = float(d @ DIR)
    rv = d - a * DIR
    r = float(np.linalg.norm(rv))
    if r < 1e-6:
        return a, 0.0
    c, s = float(rv @ EX) / r, float(rv @ EY) / r
    return a, r - ell_r(A_NEW, BX + WIDE, BY + WIDE, a, c, s)


def wall_error(model, lo=8.0, hi=L_NEW - 6.0):
    errs = []
    for P in model.epi_planes.values():
        for q in np.asarray(P, float)[1:-1]:
            a, e = true_radius(q)
            if lo <= a <= hi:
                errs.append(e)
    return np.asarray(errs)


def mk(cls):
    s = LoadedSeries(modality=Modality.CT, volume=VOL.copy(),
                     spacing_mm=(PX, PX), cine_fps=None, window=800.0,
                     level=200.0, slice_mm=PX, patient_basis=None,
                     series_uid="1.2.3.new")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.new")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()
    return v


def run(cls, tag):
    v = mk(cls)
    # refused without the points
    ASK["log"].clear()
    ok = v._lv_copy_ref_epi(path=REF_PATH)
    check(f"{tag}: no MV-AoV / Apex point → refused with a message",
          ok is False and v._lv is None and ASK["log"]
          and "MV-AoV Set" in ASK["log"][-1][1])
    v._lv_set_mvaov(POINT.copy(), apex=APEX.copy(), extra={"manual": True})
    check(f"{tag}: MV-AoV mode on", v._lv_mvaov_on())

    # a different grid asks; No → nothing changes
    bad = dict(REF, vol_geom={"shape": [99, 99, 99], "spacing": [1, 1, 1]})
    bad_path = os.path.join(HOME, "bad.EpiLv.json")
    with open(bad_path, "w", encoding="utf-8") as f:
        json.dump(bad, f)
    ASK["log"].clear()
    ASK["answer"] = QMessageBox.StandardButton.No
    ok = v._lv_copy_ref_epi(path=bad_path)
    ASK["answer"] = QMessageBox.StandardButton.Yes
    check(f"{tag}: other volume grid → asked, No keeps the session",
          ok is False and v._lv is None
          and any(k == "question" for k, _ in ASK["log"]))

    # what a plain copy (no HU) would give: the reference shape, radii -2 mm
    ax_dir, r0 = v._lv_long_axis_from_apex(APEX)
    raw, _e = tr.transfer(REF, APEX, ax_dir, r0, POINT, 8)
    e_raw = wall_error(LVModel.from_dict(raw))

    ASK["log"].clear()
    ok = v._lv_copy_ref_epi(path=REF_PATH)
    app.processEvents()
    check(f"{tag}: copied", ok is True and v._lv is not None,
          str(ASK["log"][-2:]))
    if not ok or v._lv is None:
        v.close()
        return
    m = v._lv["model"]
    ax = m.epi_axis
    check(f"{tag}: tent on THIS phase's axis, Settings plane count (8)",
          m.epi_tent and m.n_planes == 8 and len(m.epi_planes) == 8
          and np.allclose(ax.apex, APEX, atol=1e-6)
          and np.allclose(ax.axis, DIR, atol=1e-6))
    ends = all(np.allclose(np.asarray(P)[0], POINT, atol=1e-6)
               and np.allclose(np.asarray(P)[-1], POINT, atol=1e-6)
               for P in m.epi_planes.values())
    check(f"{tag}: both ends at this phase's MV-AoV point", ends)
    check(f"{tag}: stopped BEFORE HU＋スプライン補正 (not in SAX)",
          not m.epi_hu_done and not v._lv_sax_btn.isChecked()
          and v._lv.get("phase") == "contour")
    e_cp = wall_error(m)
    check(f"{tag}: the copy is left as copied (≈ −2 mm)",
          abs(float(np.mean(e_cp)) + WIDE) < 0.6, f"mean {np.mean(e_cp):+.2f} mm")
    check(f"{tag}: the long-axis Epi trace shows the HU補正 band",
          v._lv.get("target") == "epi"
          and len(v._lv_epi_band_2d(v._lv.get("pane"))) >= 2)
    check(f"{tag}: ONE notice (no SAX-entry popup before it), length ratio",
          len(ASK["log"]) == 1 and ASK["log"][-1][0] == "info"
          and f"{S:.2f}" in ASK["log"][-1][1]
          and "NOT run yet" in ASK["log"][-1][1])
    shown = [m_ for m_ in v._measures.get(v._lv.get("pane"), [])
             if (m_.get("_lv") or (None, None))[1] == "epi"
             and m_["_lv"][0] == v._lv.get("plane_idx")]
    lv_pts = sorted(round(float((np.asarray(q) - APEX) @ DIR), 3)
                    for s_ in shown for q in s_.get("pts3d", []))
    want = sorted(round(f * L_NEW, 3) for f in tr.GUIDE_FRACS)
    inner = [a for a in lv_pts if 0.01 < a < L_NEW - 0.01]
    check(f"{tag}: on screen 7 points per wall, on the white dotted levels",
          bool(shown) and len(inner) == 14
          and np.allclose(sorted(set(inner)), want, atol=0.02),
          f"{len(shown)} line(s), along {lv_pts}")
    v._lv_hu_snap_epi()                  # the user presses HU＋スプライン補正
    app.processEvents()
    check(f"{tag}: the button then corrects", bool(m.epi_hu_done))
    e_hu = wall_error(m)
    check(f"{tag}: plain copy is the reference shape (≈ −2 mm)",
          abs(float(np.mean(e_raw)) + WIDE) < 0.6,
          f"mean {np.mean(e_raw):+.2f} mm")
    check(f"{tag}: HU補正 pulled the walls onto this phase (|mean| < 0.8 mm)",
          len(e_hu) > 20 and abs(float(np.mean(e_hu))) < 0.8
          and float(np.mean(np.abs(e_hu))) < float(np.mean(np.abs(e_raw))) - 0.8,
          f"raw {np.mean(e_raw):+.2f} → {np.mean(e_hu):+.2f} mm "
          f"(|e| {np.mean(np.abs(e_hu)):.2f}, n={len(e_hu)})")
    check(f"{tag}: unsaved (Exit warns)", v._lv_dirty is True
          and v._lv_saved_sig.get("epi") is None)
    check(f"{tag}: the muted prompt is restored afterwards",
          "_lvv_prompt" not in v.__dict__)
    check(f"{tag}: reference file untouched",
          Path(REF_PATH).read_text(encoding="utf-8") == REF_TEXT)

    # the Epi inside a FullLv.json of the reference phase
    full = {"format": "MDV-FullLV", "version": 1,
            "src": {"series_uid": "1.2.3.ref"},
            "epi": REF, "bld": {"endo": {}, "series": {"series_uid": "1.2.3.ref"}}}
    full_path = os.path.join(HOME, "phase_ref.FullLv.json")
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(full, f)
    ASK["log"].clear()
    ok = v._lv_copy_ref_epi(path=full_path)       # (the Epi there → Yes)
    app.processEvents()
    m2 = v._lv["model"] if v._lv else None
    check(f"{tag}: FullLv.json → same copy, stopped before HU補正",
          ok is True and m2 is not None and m2 is not m and m2.epi_tent
          and not m2.epi_hu_done and len(m2.epi_planes) == 8
          and abs(float(np.mean(wall_error(m2))) - float(np.mean(e_cp))) < 1e-6,
          str(ASK["log"][-2:]))
    v._lv_hu_snap_epi()
    m = v._lv["model"]

    # replacing an Epi asks first
    ASK["log"].clear()
    ASK["answer"] = QMessageBox.StandardButton.No
    ok = v._lv_copy_ref_epi(path=REF_PATH)
    ASK["answer"] = QMessageBox.StandardButton.Yes
    check(f"{tag}: an Epi already there → asked, No keeps it",
          ok is False and v._lv["model"] is m
          and any(k == "question" for k, _ in ASK["log"]))

    # Save records the grid
    if os.path.exists(SAVE_PATH):
        os.remove(SAVE_PATH)
    v._lv["vol_done"] = True             # skip the "save without volume?" box
    v._lv["vol_epi_ml"] = 100.0
    v._lv_save()
    saved = (json.loads(Path(SAVE_PATH).read_text(encoding="utf-8"))
             if os.path.exists(SAVE_PATH) else {})
    check(f"{tag}: Save records vol_geom",
          saved.get("vol_geom", {}).get("shape") == list(SHAPE)
          and np.allclose(saved["vol_geom"]["spacing"], [PX, PX, PX]),
          str(saved.get("vol_geom")))
    check(f"{tag}: saved as this phase (series), still a tent",
          ((saved.get("series") or {}).get("series_uid") or "") != "1.2.3.ref"
          and "5" != (saved.get("series") or {}).get("series_number")
          and saved.get("epi_tent") is True)

    # Save with no volume yet (user 2026-12-18): no 「Volなし / Volあり」
    # question — Calc Vol runs (the volume + the red region shown), then the
    # Save dialog: one click
    if os.path.exists(SAVE_PATH):
        os.remove(SAVE_PATH)
    v._lv["vol_done"] = False
    v._lv.pop("vol_epi_ml", None)
    boxes, calls = [], []
    _exec0 = QMessageBox.exec
    QMessageBox.exec = lambda self: boxes.append(self.text()) or 0
    _real = v._lv_compute_volume
    v._lv_compute_volume = (lambda *a, **k:
                            (calls.append(1), _real(*a, **k))[1])
    try:
        v._lv_save()
        app.processEvents()
    finally:
        QMessageBox.exec = _exec0
        del v._lv_compute_volume
    saved = (json.loads(Path(SAVE_PATH).read_text(encoding="utf-8"))
             if os.path.exists(SAVE_PATH) else {})
    check(f"{tag}: Save, no volume yet → no question asked",
          not any("Vol" in (b or "") or "volume" in (b or "")
                  for b in boxes), boxes)
    check(f"{tag}: … Calc Vol ran once, its result shown",
          len(calls) == 1 and v._lv.get("vol_done")
          and v._lv.get("vol_epi_ml") is not None, (calls, v._lv.get("vol_done")))
    check(f"{tag}: … then saved, with the volume",
          (saved.get("volume") or {}).get("epi_ml") is not None
          and abs(float(saved["volume"]["epi_ml"])
                  - float(v._lv["vol_epi_ml"])) < 1e-6,
          str(saved.get("volume")))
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

src = {f: (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(encoding="utf-8")
       for f in ("ct_viewer.py", "ct_viewer_pygfx.py")}
for f, s in src.items():
    check(f"{f}: Copy Ref button next to Load",
          'FitButton(t("Copy Ref Epi Data"))' in s
          and "self._lv_copyref_btn.clicked.connect(self._lv_copy_ref_epi)" in s
          and "self._lv_load_btn,\n                  self._lv_copyref_btn,"
          in s.replace("\r\n", "\n"))

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
