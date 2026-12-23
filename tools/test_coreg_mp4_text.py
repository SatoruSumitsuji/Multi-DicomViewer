"""MultiReg: file dialogs start in the PARENT of the source DICOM folder, and
Export MP4 can add the pane title (above) and/or the frame info (below) each
image — or neither (images only, as before); the last choice is the default.
User 2026-12-23: each text on the image (overlay, the default) or outside it,
at 78 % of the old size; a tile is the canvas 1 : 1 in device pixels (the
old ≤ 1024 px cell resampled the IVUS speckle soft).
Synthetic data only; a fake HOME keeps ui_state.json away from the real one.
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_home = tempfile.mkdtemp(prefix="mdv_home_")
os.environ["HOME"] = os.environ["USERPROFILE"] = _home
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QLabel  # noqa: E402

app = QApplication.instance() or QApplication([])

from multi_dicomviewer import i18n  # noqa: E402
from multi_dicomviewer.core import settings  # noqa: E402
from multi_dicomviewer.ui import coreg_window as cw  # noqa: E402
from multi_dicomviewer.ui.export_dialog import ExportDialog  # noqa: E402
from multi_dicomviewer.viewers.image_canvas import ImageCanvas  # noqa: E402

i18n.set_language("ja")
settings.UI_STATE_PATH = Path(_home) / "ui_state.json"
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info)
    if not ok:
        fails.append(name)


W = cw.CoregWindow

# --- default folder = parent of the series folder ---------------------------
root = tempfile.mkdtemp(prefix="mdv_cr_")
s1 = os.path.join(root, "study", "ser1")
s2 = os.path.join(root, "study", "ser2")
for d in (s1, s2):
    os.makedirs(d)
fake = SimpleNamespace(
    panes=[SimpleNamespace(series=None),
           SimpleNamespace(series=SimpleNamespace(files=[os.path.join(s1, "a.dcm")])),
           SimpleNamespace(series=SimpleNamespace(files=[os.path.join(s2, "b.dcm")]))],
    _active_ivus=2)
study = os.path.normcase(os.path.join(root, "study"))
check("default dir = parent of the master's DICOM folder",
      os.path.normcase(W._default_dir(fake)) == study, W._default_dir(fake))
fake._active_ivus = -1
check("no master → first pane with files", os.path.normcase(
    W._default_dir(fake)) == study)
empty = SimpleNamespace(panes=[SimpleNamespace(series=None)], _active_ivus=-1)
check("no files anywhere → '' (or the last folder)", W._default_dir(empty) == "")
W._remember_dir(empty, os.path.join(s1, "x.multireg.json"))
check("…then the last folder a dialog used", W._default_dir(empty) == s1)
src = (ROOT / "multi_dicomviewer/ui/coreg_window.py").read_text(encoding="utf-8")
check("save / load / MP4 dialogs all start at _default_dir()",
      src.count("self._default_dir(),") == 3)

# --- the dialog: two remembered checkboxes ---------------------------------
dlg = ExportDialog("mp4", 1, show_filename_fields=False,
                   extra_checks=[("title", "T", True), ("frame", "F", False)],
                   extra_title="X")
check("ExportDialog extra checkboxes", dlg.extra_checked()
      == {"title": True, "frame": False})
dlg.close()
plain = ExportDialog("mp4", 1, show_filename_fields=False)
check("no extra_checks → no extra boxes", plain.extra_checked() == {})
plain.close()
check("i18n ja labels", i18n.t("Frame info below each image") == "画像下のフレーム情報")
ch = ExportDialog("mp4", 1, show_filename_fields=False,
                  extra_choices=[("title", "T", [("none", "a"), ("overlay", "b"),
                                                 ("outside", "c")], "outside"),
                                 ("frame", "F", [("none", "a"), ("overlay", "b"),
                                                 ("outside", "c")], "zzz")],
                  extra_title="X")
check("ExportDialog extra choices (an unknown value → the first)",
      ch.extra_chosen() == {"title": "outside", "frame": "none"}
      and ch.extra_checked() == {}, ch.extra_chosen())
ch.close()
check("text modes: an old saved True → on the image, False → none",
      W._mp4_text_mode(True) == "overlay" and W._mp4_text_mode(False) == "none"
      and W._mp4_text_mode("outside") == "outside"
      and W._mp4_text_mode(None) == "none")


# --- composition: bands only when asked ------------------------------------
class Pane:
    def __init__(self, title, lbl):
        self.canvas = ImageCanvas()
        self.canvas.resize(300, 300)
        self.canvas.set_frame(np.full((64, 64), 128, np.uint8))
        self.title, self.lbl = QLabel(title), QLabel(lbl)


host = SimpleNamespace(panes=[Pane("IVUS L — Ser 3", "F 5 / 900"),
                              Pane("XA — Ser 7", "F 1 / 60")],
                       _qimage_to_rgb=W._qimage_to_rgb,
                       _draw_band_text=W._draw_band_text)
for p in host.panes:
    p.canvas.show()
app.processEvents()
cell = 480
plain_img = W._compose_coreg_frame(host, cell, 2)
both = W._compose_coreg_frame(host, cell, 2, title=True, frame_info=True)
top_only = W._compose_coreg_frame(host, cell, 2, title=True)
band = int(round(max(18, cell // 22) * 0.624)) & ~1
check("text band 78 % × 80 % of the old height (user 2026-12-23)",
      band == int(round(max(18, cell // 22) * W._MP4_TEXT_SCALE)) & ~1
      and W._MP4_TEXT_SCALE == 0.624 and band < max(18, cell // 22))
check("images only: unchanged size", plain_img.shape[0] == cell)
check("title + frame: one band above and one below",
      both.shape[0] == cell + 2 * band and top_only.shape[0] == cell + band,
      str((plain_img.shape, both.shape, top_only.shape)))
check("even dimensions (yuv420p)", both.shape[0] % 2 == 0
      and both.shape[1] % 2 == 0 and top_only.shape[0] % 2 == 0)
check("title band has (light grey) text", both[:band].max() > 170
      and top_only[:band].max() > 170)
check("… grey, not white (user 2026-12-23: less loud)",
      W._MP4_TEXT_COLOR.lower() == "#c4c4c4"
      and both[:band].max() <= 0xc4 + 2, both[:band].max())
check("frame band has text", both[-band:].max() > 170)
check("no text when not asked (band area absent)", plain_img[:4].max() < 170)

# --- as seen on the monitor (user 2026-12-10): a WIDE pane with a zoomed-in
# image (a CT short axis) is the canvas as shown, not its cut-out image rect
from PyQt6.QtCore import Qt  # noqa: E402
wide = Pane("CT", "F 1 / 76")
wide.canvas.resize(600, 300)
yy, xx = np.mgrid[0:96, 0:96]
wide.canvas.set_frame(((xx * 2 + yy) % 256).astype(np.uint8))
wide.canvas.show()
app.processEvents()
wide.canvas._apply_zoom(2.5, 300.0, 150.0)
app.processEvents()
hw = SimpleNamespace(panes=[wide], _grid_pos=[(0, 0)],
                     _qimage_to_rgb=W._qimage_to_rgb,
                     _draw_band_text=W._draw_band_text)
out = W._compose_coreg_frame(hw, cell, 1)
check("a wide pane keeps its on-screen aspect (2:1)",
      out.shape[:2] == (cell // 2, cell), str(out.shape))
ref = wide.canvas.grab().toImage().scaled(
    cell, cell // 2, Qt.AspectRatioMode.IgnoreAspectRatio,
    Qt.TransformationMode.SmoothTransformation)
ref = W._qimage_to_rgb(ref).astype(int)
diff = float(np.abs(out.astype(int) - ref).mean())
check("the tile = the canvas exactly as seen (zoom kept)", diff < 6.0, diff)


# --- on the image (overlay): no band, the text on the image's corners -------
ov = W._compose_coreg_frame(host, cell, 2, title="overlay",
                            frame_info="overlay")
check("overlay: the image keeps the whole cell (no band)",
      ov.shape == plain_img.shape, (ov.shape, plain_img.shape))
check("overlay: white title text at the image's top, frame text at its "
      "bottom (left part)", ov[:band, :cell // 2].max() > 170
      and ov[-band:, :cell // 2].max() > 170
      and plain_img[:band, :cell // 2].max() < 170, None)
check("overlay text outlined (dark rim pixels next to the white)",
      (ov[:band, :cell // 2].min() < 60), ov[:band, :cell // 2].min())
mix = W._compose_coreg_frame(host, cell, 2, title="outside",
                             frame_info="overlay")
check("title outside + frame on the image: one band (above)",
      mix.shape[0] == cell + band and mix[:band].max() > 170
      and mix[-band:, :cell // 2].max() > 170, mix.shape)
none_ = W._compose_coreg_frame(host, cell, 2, title="none", frame_info="none")
check("'none' both: = images only", np.array_equal(none_, plain_img))

# --- 1 : 1 (user 2026-12-23): a tile = the canvas' own pixels ---------------
sp = Pane("IVUS", "F 1 / 9")
sp.canvas.resize(320, 200)
rng = np.random.default_rng(3)
sp.canvas.set_frame(rng.integers(0, 256, (200, 320)).astype(np.uint8))
sp.canvas.show()
app.processEvents()
h1 = SimpleNamespace(panes=[sp], _grid_pos=[(0, 0)],
                     _qimage_to_rgb=W._qimage_to_rgb,
                     _draw_band_text=W._draw_band_text)
c1 = W._mp4_cell(h1.panes, 1)
g = W._qimage_to_rgb(sp.canvas.grab().toImage())
check("_mp4_cell = the canvas width in device pixels (even)",
      c1 == g.shape[1] - g.shape[1] % 2 and c1 % 2 == 0, (c1, g.shape))
one = W._compose_coreg_frame(h1, c1, 1)
gh, gw = min(one.shape[0], g.shape[0]), min(one.shape[1], g.shape[1])
check("the tile is the canvas pixel for pixel (no resampling)",
      np.array_equal(one[:gh, :gw], g[:gh, :gw]),
      float(np.abs(one[:gh, :gw].astype(int) - g[:gh, :gw]).mean()))
old = W._compose_coreg_frame(h1, 300, 1)          # a smaller cell: resampled
check("(a smaller cell still scales the canvas down)",
      old.shape[1] == 300)
big = [SimpleNamespace(canvas=SimpleNamespace(
    width=lambda: 2400, devicePixelRatioF=lambda: 1.0))] * 2
cb = W._mp4_cell(big, 2)
check("_mp4_cell: a video wider than 3840 px is made smaller",
      2 * cb + ((cb // 12) & ~1) * 3 <= 3840 and cb % 2 == 0, cb)
src2 = (ROOT / "multi_dicomviewer/ui/coreg_window.py").read_text("utf-8")
check("Export: the master's frame rate is the default",
      'default_fps=(m_fps if m_fps > 0 else 15.0)' in src2
      and "self.fps = float(getattr(loaded, \"cine_fps\"" in src2)

print("ALL PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
