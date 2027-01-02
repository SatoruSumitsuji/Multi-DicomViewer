"""The crosshair's yellow ○ (section-direction marker) sits at the SAME 3-D
end of the two panes' shared section line in both panes (user 2027-01-02:
in LV the left showed it at the RV end, the right at the other — a fixed flip
of pane A put them at opposite ends). Checked for the plain views and for
angles set on either pane (the 角度 dialog's path), both viewers.
"""
import math
import os
import sys
import tempfile

HOME = tempfile.mkdtemp(prefix="mdv_ring_home_")
os.environ["HOME"] = HOME
os.environ["USERPROFILE"] = HOME
os.environ["QT_QPA_PLATFORM"] = ("windows" if sys.platform == "win32"
                                 else os.environ.get("QT_QPA_PLATFORM",
                                                     "offscreen"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, "" if ok else info)
    if not ok:
        fails.append(name)


VIEWERS = []
try:
    from multi_dicomviewer.viewers.ct_viewer import CTViewer as VtkViewer
    VIEWERS.append((VtkViewer, "VTK"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP VTK viewer:", ex)
try:
    import pygfx  # noqa: F401
    from multi_dicomviewer.viewers.ct_viewer_pygfx import CTViewer as GfxV
    VIEWERS.append((GfxV, "pygfx"))
except Exception as ex:                                  # noqa: BLE001
    print("SKIP pygfx viewer:", ex)

zz, yy, xx = np.mgrid[0:100, 0:100, 0:100].astype(np.float32)
vol = (100.0 * np.hypot(xx - 50, yy - 50) / 50.0 + zz).astype(np.float32)


def run(cls, tag):
    s = LoadedSeries(modality=Modality.CT, volume=vol.copy(),
                     spacing_mm=(1.0, 1.0), cine_fps=None, window=800.0,
                     level=200.0, slice_mm=1.0, patient_basis=None,
                     series_uid="1.2.3.ring")
    v = cls()
    v.resize(1200, 700)
    v.show()
    v.load_series(s, "1.2.3.ring")
    app.processEvents()
    v._set_mode("3D")
    app.processEvents()

    def ring_dir(k):
        """3-D direction from the crosshair centre to pane k's ○."""
        cx, cy = v._cc(k)
        P0 = np.asarray(v._out_to_world3d(k, cx, cy), float)
        if hasattr(v.pane[k], "dir_ring_mapper"):           # VTK: drawn
            v._update_cross(k)
            pd = v.pane[k].dir_ring_mapper.GetInput()
            pts = np.array([pd.GetPoint(i)
                            for i in range(pd.GetNumberOfPoints())])
            x, y = pts[:, 0].mean(), pts[:, 1].mean()
        else:                                                # pygfx: painted
            a = math.radians(v._cross_ang[k])
            g = v._dir_ring_sgn(k)
            x, y = cx + 50 * g * math.cos(a), cy + 50 * g * math.sin(a)
        return np.asarray(v._out_to_world3d(k, x, y), float) - P0

    def same(what):
        nA = np.cross(*[np.asarray(q, float) for q in v._frame["A"][:2]])
        nB = np.cross(*[np.asarray(q, float) for q in v._frame["B"][:2]])
        d = np.cross(nA, nB)
        d /= np.linalg.norm(d)
        a, b = float(ring_dir("A") @ d), float(ring_dir("B") @ d)
        check(f"{tag}: {what} → the ○ at the same end in both panes",
              a * b > 0 and abs(a) > 5 and abs(b) > 5, (round(a, 1),
                                                         round(b, 1)))
    same("plain views")
    for w, pr, se in (("A", 58, -31), ("B", 3, 45), ("A", -30, 20),
                      ("B", 90, 0), ("A", 120, -40)):
        v._set_angio_angle(w, pr, se)
        app.processEvents()
        same(f"pane {w} at {pr}, {se}")
    v.close()


for cls, tag in VIEWERS:
    run(cls, tag)

print("ALL PASS" if not fails else f"{len(fails)} FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
