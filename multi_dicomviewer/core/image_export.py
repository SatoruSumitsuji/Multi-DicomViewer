"""Single-frame still-image export (JPEG / PNG / TIFF).

Used by the right-click export action in every viewer (non-CT ImageCanvas,
IVUS long-axis, Windows VTK CT, Mac pygfx CT). Each viewer captures its own
on-screen view as a QImage (WYSIWYG — measurements, crosshair, tag text
included) and hands it here; this module owns the format menu, the save
dialog, the remembered output folder, filename sanitising, and the
per-format quality.

The right-click menu lists each format explicitly so the choice is made up
front (no second format dropdown in the dialog):
  * Export PNG (lossless)  — DEFAULT. Lossless, so the burned-in "Frame N"
        text and the thin measurement/crosshair lines stay crisp.
  * Export JPEG (95%)      — near-lossless; lower values mosquito-ring lines.
  * Export TIFF (lossless) — lossless; for publication / print use.
"""
from __future__ import annotations

import os
import re
from typing import Optional

from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QFileDialog, QMenu, QWidget

#: The last folder the user chose — only used when the source data's folder
#: is unknown (process-lifetime only).
_last_dir: str = ""

#: widget -> the folder the shown image's SOURCE files live in ("" unknown).
#: Registered by the main window (it knows which series each pane shows).
_source_dir_resolver = None


def set_source_dir_resolver(fn) -> None:
    """Register ``fn(widget) -> str``: the source data folder of the image
    *widget* shows (or the active pane's when *widget* is outside a pane)."""
    global _source_dir_resolver
    _source_dir_resolver = fn


def parent_of_source(folder: str) -> str:
    """The PARENT of the folder the source files live in — every export's
    initial folder (user 2026-11-30); the folder itself when it has no
    parent on disk, "" when unknown."""
    if not folder:
        return ""
    src = os.path.normpath(os.path.abspath(folder))
    parent = os.path.dirname(src.rstrip("\\/"))
    if parent and parent != src and os.path.isdir(parent):
        return parent
    return src if os.path.isdir(src) else ""


def default_export_dir(widget=None) -> str:
    """Initial folder of an export dialog: the parent of the shown image's
    source folder, else the last folder chosen, else home."""
    src = ""
    if _source_dir_resolver is not None:
        try:
            src = _source_dir_resolver(widget) or ""
        except Exception:                                # noqa: BLE001
            src = ""
    return parent_of_source(src) or _last_dir or os.path.expanduser("~")

#: JPEG quality on Qt's 0-100 scale. 95 = near-lossless; keeps thin lines
#: and small text clean while staying far smaller than PNG/TIFF.
_JPEG_QUALITY = 95

_ILLEGAL = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')

#: Still-image formats, always offered (these save the clicked canvas).
_STILL_FORMATS = [
    ("Export PNG (lossless)", "png"),
    ("Export JPEG (95%)", "jpeg"),
    ("Export TIFF (lossless)", "tiff"),
]

# key -> (Qt format, default extension, save-quality, accepted extensions,
#         dialog filter)
_FORMATS = {
    "png": ("PNG", ".png", -1, (".png",), "PNG (*.png)"),
    "jpeg": ("JPEG", ".jpg", _JPEG_QUALITY, (".jpg", ".jpeg"),
             "JPEG (*.jpg *.jpeg)"),
    "tiff": ("TIFF", ".tif", -1, (".tif", ".tiff"), "TIFF (*.tif *.tiff)"),
}


def safe_basename(*parts: object) -> str:
    """Join non-empty parts with '_' into a Windows-safe filename stem."""
    chunks = []
    for p in parts:
        s = _ILLEGAL.sub("_", str(p or "")).strip()
        s = re.sub(r"\s+", "_", s).strip("._")
        if s:
            chunks.append(s)
    stem = "_".join(chunks)
    return stem or "image"


def pick_export_format(
    parent: Optional[QWidget],
    global_point: QPoint,
    include_dicom: bool = False,
    include_mp4: bool = False,
    include_anon: bool = False,
    include_wl: bool = False,
    wl_enabled: bool = True,
    include_screen: bool = False,
    extra: Optional[list] = None,
    proj: Optional[tuple] = None,
) -> Optional[str]:
    """Show the right-click export menu at *global_point*; return the chosen
    format key, or None if dismissed.

    Order: PNG, JPEG, TIFF, [DICOM], [Anon DICOM], [MP4], CSV. PNG/JPEG/TIFF
    save the clicked canvas. DICOM (lossless original copy), Anon DICOM
    (de-identified copy), MP4 (rendered cine) and CSV (DICOM-tag dump) are
    series/plane exports the host routes through the shell. They are only
    listed when the caller opts in — CT has no MP4, and the IVUS long-axis
    strip offers neither DICOM/Anon/MP4 (still + CSV only).

    When *include_wl* is set, a separator and a "Change W/L…" item are added
    below the export list; choosing it returns the key ``"wl"`` so the host
    can open its Window/Level popup. The item is greyed out when
    *wl_enabled* is False (e.g. a colour series has no W/L).

    *proj* = (copy enabled, paste enabled) adds 「Copy Proj.Angle」 /
    「Paste Proj.Angle」 below a separator (keys ``"proj-copy"`` /
    ``"proj-paste"``, greyed when not enabled — see ui.proj_angle)."""
    items = list(_STILL_FORMATS)
    if include_dicom:
        items.append(("Export DICOM (lossless)", "dicom"))
    if include_anon:
        items.append(("Export (Anon DICOM)", "anon-dicom"))
    if include_mp4:
        items.append(("Export MP4", "mp4"))
    items.append(("Export CSV (DICOM tags)", "csv"))
    if include_screen:
        # Whole displayed screen (all panes + overlays) → one Secondary Capture
        # DICOM image. Distinct from "Export DICOM (lossless)" (the source copy).
        items.append(("Export DICOM (Screen)", "screen-dicom"))
    menu = QMenu(parent)
    acts = [(menu.addAction(label), key) for label, key in items]
    if include_wl:
        menu.addSeparator()
        wl_act = menu.addAction("Change W/L…")
        wl_act.setEnabled(bool(wl_enabled))
        acts.append((wl_act, "wl"))
    if extra:                       # [(label, key)] below a separator
        menu.addSeparator()
        for label, key in extra:
            acts.append((menu.addAction(label), key))
    if proj is not None:            # the projection angle (user 2027-01-02)
        from multi_dicomviewer.ui import proj_angle as _pa
        menu.addSeparator()
        ca = menu.addAction(_pa.COPY_LABEL)
        ca.setEnabled(bool(proj[0]))
        pa = menu.addAction(_pa.paste_label())
        pa.setEnabled(bool(proj[1]))
        acts += [(ca, "proj-copy"), (pa, "proj-paste")]
    chosen = menu.exec(global_point)
    for act, key in acts:
        if act is chosen:
            return key
    return None


def export_image_as(
    parent: Optional[QWidget],
    image: "QImage | QPixmap",
    fmt_key: str,
    default_basename: str = "image",
) -> Optional[str]:
    """Save *image* in the format named by *fmt_key* via a Save-As dialog
    pre-filtered to that one format. Returns the saved path, or None if the
    user cancelled or the write failed. *image* may be a QImage or QPixmap.
    """
    global _last_dir
    if isinstance(image, QPixmap):
        image = image.toImage()
    if image is None or image.isNull():
        return None
    fmt, ext, quality, accepted, filt = _FORMATS[fmt_key]

    # the parent of the source data's folder — not whatever was used last
    # (a CT study's chest X-ray offered an unrelated folder, user 2026-11-30)
    start_dir = default_export_dir(parent)
    start = os.path.join(start_dir, f"{safe_basename(default_basename)}{ext}")

    path, _ = QFileDialog.getSaveFileName(
        parent, f"Export {fmt}", start, filt
    )
    if not path:
        return None
    if os.path.splitext(path)[1].lower() not in accepted:
        path += ext

    _last_dir = os.path.dirname(path) or _last_dir
    return path if image.save(path, fmt, quality) else None
