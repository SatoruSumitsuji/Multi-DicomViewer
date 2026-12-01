# -*- coding: utf-8 -*-
"""The cyan plane line on the short axis (the right pane's cutting plane;
dragging it turns the right pane round the course) shows the centreline's
short rotate arcs when the cursor is ON it (user 2026-12-01: it did not
look turnable). Off the line: gone; Measure on (橙): only with Alt, as the
grab itself; the arcs turn with the line while it is dragged; gone on
leaving the short axis. Both viewers in source; the VTK viewer for real.
Synthetic, no patient data, fake HOME.

    python tools/test_cpr_mapline_rot_hint.py [grab.png]
"""
import math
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
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from multi_dicomviewer.core import settings  # noqa: E402

assert str(settings.SETTINGS_DIR).startswith(HOME), settings.SETTINGS_DIR
from multi_dicomviewer.core.dicom_io import LoadedSeries  # noqa: E402
from multi_dicomviewer.core.study_model import Modality  # noqa: E402
from multi_dicomviewer.viewers import ct_viewer as ctv  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info if not ok else "")
    if not ok:
        fails.append(name)


for f in ("ct_viewer.py", "ct_viewer_pygfx.py"):
    s = (ROOT / "multi_dicomviewer" / "viewers" / f).read_text(
        encoding="utf-8")
    check(f"{f}: hover on the short axis asks for the hint; it is drawn",
          "_cpr_mapline_hover(" in s and "def _cpr_mapline_hint_draw" in s
          and "def _cpr_a_half_mm" in s)

vol = np.full((120, 140, 140), -80, np.int16)
vol[:, 68:72, 30:110] = 380
ser = LoadedSeries(modality=Modality.CT, volume=vol, spacing_mm=(0.4, 0.4),
                   cine_fps=None, window=800.0, level=200.0, slice_mm=0.5,
                   patient_basis=None, series_uid="mapline-uid")
v = ctv.CTViewer()
v.resize(1400, 800)
v.load_series(ser, "mapline")
v._set_mode("3D")
v.show()
for _ in range(5):
    app.processEvents()
v._coronary_mode = True
p3 = [[14.0, 28, 30], [40.0, 28, 30]]
pts = [tuple(map(float, v._world3d_to_out("B", np.array(q)))) for q in p3]
v._measures["B"].append({"id": 5, "type": "polyline", "pts": pts,
                         "pts3d": [list(q) for q in p3], "color": "#ffff00"})
v._enter_cpr("B", len(v._measures["B"]) - 1)
v._coronary_sync_ui()
for _ in range(5):
    app.processEvents()
segs = v._cpr_map_plane_section_2d()
check("a cyan plane line on the short axis", bool(segs), segs)
(ax, ay), (bx, by) = segs[0]
# a point on the line, a third of the way out, and one well off it
on_mm = (ax + (bx - ax) * 0.35, ay + (by - ay) * 0.35)
nx_, ny_ = -(by - ay), (bx - ax)
nn = math.hypot(nx_, ny_)
off_mm = (on_mm[0] + 4.0 * nx_ / nn, on_mm[1] + 4.0 * ny_ / nn)
on = v._cpr_screen_xy("A", on_mm)
off = v._cpr_screen_xy("A", off_mm)
check("(the probe point is on the line)", v._cpr_mapline_hit(*on), on)
rot = v.pane["A"].rot_arrow


def shown():
    return bool(rot.GetVisibility())


v._meas_on = False
v._cpr_mapline_hover(*off)
check("off the line: no arcs", not shown())
v._cpr_mapline_hover(*on)
check("on the line: the rotate arcs shown", shown())
arcs = v._cpr_mapline_arcs()
check("… two arcs with their arrow heads (as the centreline's)",
      len(arcs) == 2 + 8 and len(arcs[0]) == 11, len(arcs))
cx, cy = (ax + bx) / 2.0, (ay + by) / 2.0
mid = arcs[0][5]
ang_line = math.atan2(by - ay, bx - ax)
ang_arc = math.atan2(mid[1] - cy, mid[0] - cx)
dd = abs((ang_arc - ang_line + math.pi) % math.pi)
check("… beside the line's outer ends (along the line)",
      min(dd, math.pi - dd) < 0.05, (ang_line, ang_arc))
if len(sys.argv) > 1:
    v.pane["A"].render()
    v.pane["A"].canvas.grab().save(sys.argv[1])
v._cpr_mapline_hover(*off)
check("moved off: gone", not shown())

# Measure on (橙): only with Alt, as the grab
v._meas_on = True
v._cpr_mapline_hover(*on)
check("Measure on, no Alt: no arcs (a press would not turn it)",
      not shown())
v._cpr_mapline_hover(*on, alt=True)
check("… with Alt: shown", shown())
v._meas_on = False

# arcs ⇔ it turns (user 2026-12-01): where a press does something else,
# no arcs
v._cpr_mapline_hover(*off)
v._cpr_branch_start()                        # 側枝候補 armed
v._cpr_mapline_hover(*on)
check("側枝候補, no Alt (a press sets a candidate): no arcs", not shown())
v._cpr_mapline_hover(*on, alt=True)
check("… with Alt (a press turns the line): shown", shown())
v._cpr_branch = None
v._cpr_mapline_hover(*off)
v._cpr_exclude_seeding = True
v._cpr_mapline_hover(*on)
check("除外 seeding (a press seeds): no arcs", not shown())
v._cpr_exclude_seeding = False
centre = v._cpr_screen_xy("A", (cx, cy))
check("(the line runs through the section centre)",
      v._cpr_mapline_hit(*centre))
v._cpr_marker_pts = [(0, (cx, cy))]          # an edit point there
v._cpr_mapline_hover(*centre)
check("near an edit point (a press grabs the point): no arcs",
      not shown() and v._cpr_marker_near(*centre))
v._cpr_mapline_hover(*on)
check("… farther along the line: shown", shown()
      and not v._cpr_marker_near(*on))

# dragging: the arcs turn with the line
v._cpr_mapline_hover(*on)
a0 = v._cpr_mapline_arcs()[0][5]
check("grabbed", v._cpr_mapline_grab(*on))
v._cpr_mapline_move(on[0] + (off[0] - on[0]) * 3, on[1] + (off[1] - on[1]) * 3)   # across the line
a1 = v._cpr_mapline_arcs()[0][5]
check("turning: the arcs follow the line", shown()
      and math.hypot(a1[0] - a0[0], a1[1] - a0[1]) > 0.05, (a0, a1))
v._cpr_mapline_end()

# leaving the short axis: gone
v._cpr_mapline_hover(*v._cpr_screen_xy("A", v._cpr_map_plane_section_2d()[0][0]))
v._cpr_mapline_hov = True
v._exit_cpr()
check("short axis closed: arcs gone", not shown()
      and not v._cpr_mapline_hov)

print("ALL PASS" if not fails else f"{len(fails)} FAILED")
sys.stdout.flush()
os._exit(1 if fails else 0)
