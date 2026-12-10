"""DICOM folder scanning, study-tree building, and pixel access.

Indexing reads metadata only (stop_before_pixels) so a large folder loads
fast; pixel data is pulled lazily when a series is actually opened.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pydicom
from pydicom.encaps import get_frame
from pydicom.errors import InvalidDicomError
from pydicom.pixels import apply_color_lut, convert_color_space, pixel_array

from .study_model import Modality, Patient, Series, Study

# Japanese modalities often declare a malformed SpecificCharacterSet — "ISO 2022
# IR87" (missing the space), "ISO_IR 13 " (trailing space), a bare " ", or an
# escape sequence pydicom doesn't know. pydicom warns about each from inside
# dcmread, BEFORE we get a chance to repair it (see _normalize_charset /
# decode_text below), ONCE PER FILE. On a big folder scan that console flood is
# itself a real slowdown (synchronous stderr writes, worse from the scan thread),
# on top of being pure noise — we handle the charset ourselves, so silence them.
for _msg in (r"Unknown encoding", r"Found unknown escape sequence",
             r"Invalid value for VR", r"Empty value for"):
    warnings.filterwarnings(
        "ignore", message=_msg, category=UserWarning, module=r"pydicom\..*")
# Vendor UIDs with leading-zero components (e.g. root 1.2.392.200069…) are
# non-conformant but read/display/export fine; stop pydicom warning per element.
try:
    pydicom.config.settings.reading_validation_mode = pydicom.config.IGNORE
except Exception:                                    # noqa: BLE001
    pass


def _warn(msg: str) -> None:
    """Best-effort stderr log. Under pythonw / PyInstaller --windowed
    the process has no console attached and ``sys.stderr`` is None, so
    a direct ``sys.stderr.write(...)`` raises ``'NoneType' has no
    attribute 'write'``. Guard against that and swallow any I/O error
    — diagnostics must never break a load."""
    s = sys.stderr
    if s is None:
        return
    try:
        s.write(msg)
        if not msg.endswith("\n"):
            s.write("\n")
    except Exception:
        pass


def _safe(ds, tag, default=""):
    return getattr(ds, tag, default) or default


# --- Japanese character-set repair -------------------------------------------
# Many Japanese XA / US / CT units write patient names and descriptions as raw
# Shift-JIS (cp932) bytes while declaring an ISO-2022 character set in (0008,0005)
# SpecificCharacterSet — sometimes even the mistyped defined term "ISO 2022 IR87"
# (missing the space). Those bytes carry NO ISO-2022 ESC (0x1B) shifts, so
# pydicom keeps the 7-bit ASCII G0 set and mangles every kanji byte ("文字化け").
# Repair is three-fold: normalise the defined term so genuinely escape-coded
# fields still decode (and pydicom stops warning); decode the original element
# bytes ourselves with a self-validating codec chain (so UTF-8 / EUC-JP files are
# also covered, not just Shift-JIS); and apply that to the WHOLE dataset on read
# so every consumer (study tree, tag viewer, overlay, export filenames) sees
# clean text, not just the patient tree.

_IR_TERM_RE = re.compile(r"^ISO 2022 IR\s*(\d+)$")

#: DICOM string VRs that can carry free-text / person-name Japanese. Numeric,
#: date/time, UID and binary VRs are never re-decoded.
_JP_TEXT_VRS = frozenset({"PN", "LO", "LT", "SH", "ST", "UT", "UC"})


def _decode_jp_bytes(raw: bytes) -> str:
    """Decode mis-encoded Japanese DICOM bytes with a self-validating codec
    chain: UTF-8, then Shift-JIS (cp932), then EUC-JP — returning the first that
    decodes WITHOUT error.

    Order matters and makes this safe: UTF-8 is self-validating, so a Shift-JIS
    byte stream (0x80–0x9F lead bytes appear where UTF-8 expects 0xC0+ leads)
    almost never decodes cleanly as UTF-8 and falls through to cp932; conversely
    genuine UTF-8 is accepted up front. Only when every strict decode fails
    (truncated / corrupt source bytes) do we fall back to a lossy cp932 decode so
    a partial name is still shown rather than nothing."""
    for enc in ("utf-8", "cp932", "euc_jp"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("cp932", errors="replace")


def _normalize_charset(ds) -> None:
    """Fix a malformed (0008,0005) defined term in place — e.g.
    'ISO 2022 IR87' -> 'ISO 2022 IR 87'. Must run before any text element is
    decoded so pydicom uses the corrected term (no-op for valid datasets)."""
    try:
        scs = ds.get("SpecificCharacterSet")
    except Exception:
        return
    if not scs:
        return
    items = [scs] if isinstance(scs, str) else list(scs)
    fixed, changed = [], False
    for term in items:
        s = str(term).strip()
        m = _IR_TERM_RE.match(s)
        ns = f"ISO 2022 IR {m.group(1)}" if m else s
        changed = changed or (ns != s)
        fixed.append(ns)
    if changed:
        ds.SpecificCharacterSet = fixed if len(fixed) > 1 else fixed[0]


def _is_raw_sjis(raw: bytes) -> bool:
    """True when *raw* carries 8-bit (kanji) bytes but none of the ISO-2022 ESC
    (0x1B) shifts a real 'ISO 2022 IR 87/159' value must use — the fingerprint
    of raw Shift-JIS mislabelled as an ISO-2022 character set."""
    return 0x1B not in raw and any(b >= 0x80 for b in raw)


def _best_pn_part(text: str) -> str:
    """A PN value is alphabetic=ideographic=phonetic. Show the group richest in
    CJK characters (the kanji/kana name a clinician reads), else the first
    non-empty group."""
    groups = [g for g in text.split("=") if g.strip()]
    if len(groups) <= 1:
        return text.replace("=", " ").strip()
    cjk = lambda s: sum(ord(ch) >= 0x3000 for ch in s)  # noqa: E731
    best = max(groups, key=cjk) if any(cjk(g) for g in groups) else groups[0]
    return best.strip()


def decode_text(ds, tag, default="") -> str:
    """Read a DICOM text/PN element for DISPLAY, repairing mis-encoded Japanese
    on the original element bytes and, for PN, showing the most readable name
    component. Correctly-encoded Western names and genuinely escape-coded
    Japanese names fall through to pydicom's own decode unchanged."""
    try:
        item = ds.get_item(tag)
    except Exception:
        item = None
    raw = getattr(item, "value", None) if item is not None else None
    if isinstance(raw, (bytes, bytearray)) and _is_raw_sjis(bytes(raw)):
        txt = _decode_jp_bytes(bytes(raw)).rstrip("\x00 ").strip()
        if getattr(item, "VR", "") == "PN":
            txt = _best_pn_part(txt)
        return txt or default
    return str(_safe(ds, tag, default)) or default


def repair_dataset_text(ds) -> None:
    """Repair mis-encoded Japanese text across the WHOLE dataset, in place.

    Normalises the (0008,0005) defined term, then rewrites every text/PN element
    whose original bytes are raw Shift-JIS / UTF-8 / EUC-JP mislabelled as
    ISO-2022 (the :func:`_is_raw_sjis` fingerprint) with its correctly-decoded
    value, recursing into sequences. Applied once at read time so the tag viewer,
    overlay, export filenames and anything else reading the dataset all show
    clean text — pure-ASCII and genuinely escape-coded values are left untouched.

    Unlike :func:`decode_text` this keeps the full faithful PN value (all
    alphabetic=ideographic=phonetic groups) rather than picking one component,
    because a tag inspector should show the element verbatim."""
    _normalize_charset(ds)
    for tag in list(ds._dict):  # raw items only; get_item never converts/caches
        try:
            item = ds.get_item(tag)
        except Exception:
            continue
        vr = getattr(item, "VR", "")
        if vr == "SQ":
            try:
                for sub in ds[tag].value:
                    repair_dataset_text(sub)
            except Exception:
                pass
            continue
        if vr not in _JP_TEXT_VRS:
            continue
        raw = getattr(item, "value", None)
        if isinstance(raw, (bytes, bytearray)) and _is_raw_sjis(bytes(raw)):
            txt = _decode_jp_bytes(bytes(raw)).rstrip("\x00 ")
            try:
                ds[tag] = pydicom.DataElement(item.tag, vr, txt)
            except Exception:
                pass


def _acq_key(ds) -> str:
    """A lexically-sortable acquisition timestamp for a series. DICOM TM
    is zero-padded HHMMSS[.ffffff], so string compare is chronological."""
    dt = str(_safe(ds, "AcquisitionDateTime")).strip()
    if dt:
        return dt
    d = str(_safe(ds, "AcquisitionDate") or _safe(ds, "ContentDate")).strip()
    t = str(_safe(ds, "AcquisitionTime") or _safe(ds, "ContentTime")).strip()
    return d + t


def _to_float(value, default=None):
    """float(value) but tolerant: empty/None/garbage DICOM elements (a
    common cause of 'float() argument must be ... not NoneType') yield
    *default* instead of raising."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _first_num(value, default=None):
    """First numeric value of a DICOM element that may be single OR multi-
    valued (WindowCenter/WindowWidth are often a MultiValue like [40, 400])."""
    if value is None:
        return default
    if not isinstance(value, (str, bytes)) and hasattr(value, "__iter__"):
        try:
            value = next(iter(value))
        except StopIteration:
            return default
    return _to_float(value, default)


#: SOP Class UID prefix shared by all Secondary Capture variants (single- and
#: multi-frame, grayscale and colour). GE et al. store dose-report sheets,
#: "electronic film" screen captures and 3-D render snapshots as Secondary
#: Capture but tag them Modality=CT, so they would otherwise land in the CT
#: viewer. They are NOT Hounsfield data (and are often RGB), so load_series
#: routes them to the image viewer with auto W/L + colour (see
#: load_secondary_capture); load_ct keeps a defensive auto-window fallback too.
_SECONDARY_CAPTURE_PREFIX = "1.2.840.10008.5.1.4.1.1.7"


def _series_is_secondary_capture(series) -> bool:
    """True if *series*'s first instance is a Secondary Capture object (read
    from the header only — cheap)."""
    files = getattr(series, "files", None) or []
    if not files:
        return False
    ds = _read_header(files[0])
    return ds is not None and str(
        getattr(ds, "SOPClassUID", "")).startswith(_SECONDARY_CAPTURE_PREFIX)


def _is_broken_pseudo_color(rgb: np.ndarray) -> bool:
    """True if an RGB frame is a BROKEN pseudo-colour capture: some vendors
    (e.g. GE) store YBR / degenerate chroma under PI=RGB, so every decoder
    renders the image with a saturated green/magenta cast — those should be
    shown as grayscale. A GENUINE colour render (e.g. Fujifilm Synapse 3-D VR)
    has a near-neutral background, so it stays in colour.

    Discriminator: the border ring is almost always background. A real render's
    border is black/neutral (low saturation); a broken capture's border is
    highly saturated (the green cast). Colour-agnostic (catches green & magenta)."""
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        return False
    a = rgb[..., :3].astype(np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], axis=0)
    mx = border.max(1)
    mn = border.min(1)
    sat = np.where(mx > 1.0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    return float(np.median(sat)) > 0.4


def _to_gray2d(arr: np.ndarray) -> np.ndarray:
    """Reduce a decoded frame to a 2-D grayscale array. RGB/RGBA screen
    captures (e.g. an XA radiation-dose summary page) collapse to
    luminance so the grayscale canvas can still show them."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):  # (H, W, C)
        return arr[..., :3].mean(axis=-1)
    if arr.ndim == 3:                               # unexpected (1, H, W)
        return arr.reshape(arr.shape[-2], arr.shape[-1])
    if arr.ndim == 4:                               # (frames, H, W, C)
        return arr[0, ..., :3].mean(axis=-1)
    return arr


def _read_header(path: str):
    """Metadata-only dataset of *path* (no pixel data), or None on failure.

    Japanese text is repaired dataset-wide here so every consumer of the header
    (viewer overlay, tag dialog, export) sees clean text, not just the tree."""
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
        repair_dataset_text(ds)
        return ds
    except Exception:
        return None


def scan_folder(
    root: str, progress: Optional[Callable[[int, int], None]] = None
) -> dict[str, Patient]:
    """Walk *root* recursively and build a Patient/Study/Series tree.

    *progress*, if given, is called as progress(done, total) while the
    files are read (total known up-front from a fast directory walk).
    """
    all_files = [
        os.path.join(dp, fn)
        for dp, _d, files in os.walk(root)
        for fn in files
    ]
    return _build_tree(all_files, progress)


def index_files(
    paths: list[str], progress: Optional[Callable[[int, int], None]] = None
) -> dict[str, Patient]:
    """Build a Patient/Study/Series tree from EXACTLY the given files.

    Unlike :func:`scan_folder`, a file's parent directory is NOT expanded —
    only the listed files are indexed. Used when the user drags individual
    DICOM file(s) onto the app (vs dropping a folder, which loads everything
    in it). Directories in *paths* are ignored (a folder drop takes the
    scan_folder path instead).
    """
    all_files = [p for p in paths if os.path.isfile(p)]
    return _build_tree(all_files, progress)


def folder_has_dicom(folder: str, limit: int = 1000) -> bool:
    """True if *folder* DIRECTLY (non-recursively) holds at least one readable DICOM
    file. Shallow and cheap — stops at the FIRST hit (dcmread with force=False rejects
    a non-DICOM at the DICM magic, without reading the body). Used as a gate so the
    CT-find scan for a .corotree/.FullLv drop stays in the JSON's OWN folder and does
    NOT broaden to a possibly-huge parent when the CT is right there beside the JSON."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return False
    checked = 0
    for name in names:
        p = os.path.join(folder, name)
        if not os.path.isfile(p):
            continue
        checked += 1
        if checked > limit:
            break
        try:
            pydicom.dcmread(p, stop_before_pixels=True,
                            specific_tags=["SOPInstanceUID"], force=False)
            return True
        except Exception:                            # noqa: BLE001
            continue
    return False


def folder_has_series(folder: str, series_uid: str, limit: int = 40) -> bool:
    """True if one of the first *limit* files DIRECTLY in *folder* belongs to
    *series_uid* (head bytes only). For a remembered CT folder: still there
    and still holding that CT?"""
    base = (series_uid or "").split("#", 1)[0].strip()
    if not base:
        return False
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return False
    nd = base.encode("ascii", "ignore")
    checked = 0
    for name in names:
        p = os.path.join(folder, name)
        if not os.path.isfile(p):
            continue
        checked += 1
        if checked > limit:
            break
        if _head_has_series(p, nd) is True:
            return True
    return False


#: (0020,000E) SeriesInstanceUID / (7FE0,0010) PixelData tag bytes (LE, BE)
_SERIES_TAGS = (b"\x20\x00\x0e\x00", b"\x00\x20\x00\x0e")
_PIXEL_TAGS = (b"\xe0\x7f\x10\x00", b"\x7f\xe0\x00\x10")
_HEAD_CHUNK = 16384
_HEAD_MAX = 2 * 1024 * 1024


def _has_whole_uid(buf: bytes, needle: bytes) -> bool:
    """*needle* occurs in *buf* as a WHOLE UID — not the head of a longer one
    (vendors number sibling series …1.5, …1.51, …1.52: the main-PC scan
    kept 1409 files for a 343-slice CT, user 2026-12-05). A UID value ends
    in a NUL pad or the next element's tag, never in a digit or '.'."""
    i = buf.find(needle)
    while i >= 0:
        j = i + len(needle)
        if j >= len(buf) or buf[j] not in b"0123456789.":
            return True
        i = buf.find(needle, i + 1)
    return False


def _head_has_series(path: str, needle: bytes):
    """Does file *path* belong to the series whose UID bytes are *needle*?
    Reads only the head of the file. True: the UID is there (a reference to
    it in another series' header is a harmless extra — the full read sorts
    it out). False: certainly not (the whole file read without it, or a
    SeriesInstanceUID tag and then the pixel data passed without it). None:
    undecided → the caller reads the file fully, as before."""
    try:
        with open(path, "rb") as f:
            buf = b""
            while True:
                chunk = f.read(_HEAD_CHUNK)
                if not chunk:
                    return False                 # whole file, no such UID
                buf += chunk
                if _has_whole_uid(buf, needle):
                    return True
                s = min((i for i in (buf.find(t) for t in _SERIES_TAGS)
                         if i >= 0), default=-1)
                if s >= 0 and any(buf.find(t, s) > s for t in _PIXEL_TAGS):
                    return False                 # another series' header
                if len(buf) >= _HEAD_MAX:
                    return None
    except OSError:
        return None


def _filter_series_files(files: list[str], series_uid: str,
                         progress=None) -> list[str]:
    """The files of *files* that may belong to *series_uid* (user 2026-12-05:
    the source CT of a .territory.json / corotree is known by UID, yet its
    whole folder — 7015 files, 36 s on Windows — was read fully). Only each
    file's head is read, in parallel (opening files is the slow part on
    Windows). No file matched → *files* unchanged (the old full scan)."""
    base = (series_uid or "").split("#", 1)[0].strip()
    if not base or not files:
        return files
    needle = base.encode("ascii", "ignore")
    total = len(files)
    out: list = [None] * total
    from concurrent.futures import ThreadPoolExecutor
    done = 0
    with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as ex:
        for i, r in enumerate(ex.map(lambda p: _head_has_series(p, needle),
                                     files, chunksize=32)):
            out[i] = r
            done += 1
            if progress is not None and (done % 200 == 0 or done == total):
                progress(done, total)
    if not any(r is True for r in out):
        return files
    return [p for p, r in zip(files, out) if r is not False]


def find_moved_folder(src_dir: str, root: str, max_depth: int = 5) -> str:
    """*src_dir* (the CT folder saved in a corotree / territory) no longer
    exists — e.g. made on another PC, or the case folder moved. Find the
    folder of the SAME NAME below *root* (directory names only, no file is
    opened). Several → the one whose parent name matches too, else the
    first. "" when there is none (user 2026-12-05: phase folders of one
    series UID; read only the CT's own folder)."""
    name = os.path.basename(os.path.normpath(src_dir or "")).lower()
    if not name or not root or not os.path.isdir(root):
        return ""
    parent = os.path.basename(
        os.path.dirname(os.path.normpath(src_dir))).lower()
    root = os.path.normpath(root)
    base_depth = root.count(os.sep)
    hits = []
    if os.path.basename(root).lower() == name:
        hits.append(root)
    for dp, dirs, _f in os.walk(root):
        if dp.count(os.sep) - base_depth >= max_depth:
            dirs[:] = []
            continue
        dirs.sort()
        for d in dirs:
            if d.lower() == name:
                hits.append(os.path.join(dp, d))
    if not hits:
        return ""
    for h in hits:
        if os.path.basename(os.path.dirname(h)).lower() == parent:
            return h
    return hits[0]


def index_paths(
    paths: list[str], progress: Optional[Callable[[int, int], None]] = None,
    series_uid: str = "",
) -> dict[str, Patient]:
    """Index a MIXED drop of folders and/or files in ONE pass.

    Each directory is expanded recursively (as :func:`scan_folder` does) and
    each plain file is taken as-is (as :func:`index_files` does), so dropping
    several folders at once imports all of them together.

    Doing it as a single :func:`_build_tree` — rather than one scan per folder
    — matters: the tree is keyed by UID, so a study split across two of the
    dropped folders fuses into one node, and the cross-folder duplicate/biplane
    repair passes see the whole set. It also gives one honest progress total.

    The same file reached twice (e.g. a parent folder AND its child were both
    dropped) is indexed once.

    *series_uid* (a known source series, e.g. the CT of a .territory.json):
    only the files that may belong to it are read fully — the rest of the
    folder is skipped after a look at each file's head.
    """
    all_files: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            all_files.append(p)

    if series_uid:
        # The CT's OWN folder first (user 2026-12-05: its place is known;
        # don't open every file below it): the files directly in each
        # folder; only if the series is not there, the whole tree below.
        top: list[str] = []
        for p in paths:
            if os.path.isdir(p):
                try:
                    names = sorted(os.listdir(p))
                except OSError:
                    names = []
                top += [os.path.join(p, n) for n in names
                        if os.path.isfile(os.path.join(p, n))]
            elif os.path.isfile(p):
                top.append(p)
        hit = _filter_series_files(top, series_uid, progress)
        if hit is not top:                       # the series is right there
            _perf_info(f"source-CT scan: {len(top)} files in its folder → "
                       f"{len(hit)} read (subfolders skipped)")
            return _build_tree(hit, progress)
    for p in paths:
        if os.path.isdir(p):
            for dp, _d, files in os.walk(p):
                for fn in files:
                    _add(os.path.join(dp, fn))
        elif os.path.isfile(p):
            _add(p)
    if series_uid:
        n_all = len(all_files)
        all_files = _filter_series_files(all_files, series_uid, progress)
        _perf_info(f"source-CT scan: {n_all} files (with subfolders) → "
                   f"{len(all_files)} read")
    return _build_tree(all_files, progress)


def _perf_info(text: str) -> None:
    try:
        from . import perf_trace
        perf_trace.info(text)
    except Exception:                                    # noqa: BLE001
        pass


def _build_tree(
    all_files: list[str],
    progress: Optional[Callable[[int, int], None]] = None,
) -> dict[str, Patient]:
    """Read *all_files* and assemble the Patient/Study/Series tree. Shared by
    scan_folder (recursive walk) and index_files (explicit file list)."""
    patients: dict[str, Patient] = {}
    frames_by_path: dict[str, int] = {}   # NumberOfFrames per file, for counts
    try:                                  # user's "Open as Intravascular Image"
        from . import settings as _settings
        iv_uids = _settings.load_intravascular_series()
    except Exception:                                    # noqa: BLE001
        iv_uids = set()

    total = len(all_files)
    if progress is not None:
        progress(0, total)

    for idx, path in enumerate(all_files, 1):
        if progress is not None and (idx % 25 == 0 or idx == total):
            progress(idx, total)
        if True:
            try:
                ds = pydicom.dcmread(
                    path, stop_before_pixels=True, force=False
                )
            except (InvalidDicomError, IsADirectoryError, PermissionError):
                continue
            except Exception:
                # Not a DICOM file — skip silently during a folder scan.
                continue

            if not hasattr(ds, "SOPInstanceUID"):
                continue

            _normalize_charset(ds)
            pid = str(_safe(ds, "PatientID", "UNKNOWN"))
            pname = decode_text(ds, "PatientName", "Anonymous")
            patient = patients.setdefault(pid, Patient(pid, pname))

            st_uid = str(_safe(ds, "StudyInstanceUID", "NO_STUDY"))
            study = patient.studies.setdefault(
                st_uid,
                Study(
                    study_uid=st_uid,
                    description=decode_text(ds, "StudyDescription"),
                    date=str(_safe(ds, "StudyDate")),
                ),
            )

            se_uid = str(_safe(ds, "SeriesInstanceUID", "NO_SERIES"))
            series = study.series.get(se_uid)
            if series is None:
                num = _safe(ds, "SeriesNumber", None)
                anum = _safe(ds, "AcquisitionNumber", None)
                ino = _safe(ds, "InstanceNumber", None)
                raw_mod = str(_safe(ds, "Modality")).strip().upper()
                series = Series(
                    series_uid=se_uid,
                    modality=Modality.from_dicom(
                        raw_mod, getattr(ds, "ImageType", None)),
                    description=decode_text(ds, "SeriesDescription"),
                    number=int(num) if str(num).strip().isdigit() else None,
                    acq_number=(
                        int(anum) if str(anum).strip().lstrip("-").isdigit()
                        else None
                    ),
                    instance_number=(
                        int(ino) if str(ino).strip().lstrip("-").isdigit()
                        else None
                    ),
                    dicom_modality=raw_mod,
                    acq_time=_acq_key(ds),
                )
                if series.modality is Modality.OTHER and se_uid in iv_uids:
                    series.modality = Modality.IVUS
                    series.iv_forced = True
                study.series[se_uid] = series
            series.files.append(path)
            frames_by_path[path] = int(
                _to_float(getattr(ds, "NumberOfFrames", 1), 1) or 1
            )

    _merge_studyuid_duplicate_patients(patients)
    _split_packed_xa_series(patients)
    _merge_cross_uid_biplane(patients)
    # Tree "N img" = total frames, so a single-file multi-frame series (NM/US/XA
    # cine) reports its frame count instead of "1 img". Done after split/merge
    # so each restructured series sums the frames of the files it ended up with;
    # the per-file frame counts were captured during the scan above (no extra
    # header reads).
    for patient in patients.values():
        for study in patient.studies.values():
            for se in study.series.values():
                se.n_images = sum(frames_by_path.get(f, 1) for f in se.files)
    return patients


def _patient_file_count(pat: Patient) -> int:
    return sum(len(se.files) for st in pat.studies.values()
               for se in st.series.values())


def _merge_studyuid_duplicate_patients(patients: dict[str, Patient]) -> None:
    """Fuse patient nodes that share a StudyInstanceUID into one.

    A DICOM StudyInstanceUID is globally unique to one study of one patient, so
    two Patient nodes carrying the SAME study UID are the same person — the
    split is a data error. The usual cause is a single file in a series whose
    PatientID / PatientName bytes were truncated or mangled by the modality
    (e.g. an Iwaki XA unit that wrote a 9-digit PatientID and a cut-off cp932
    name on its first cine while the rest of the study has the correct 10-digit
    ID). Without this, that one clip would hang off a separate, garbled patient
    node even though it is a real acquisition of the same study.

    The merge is loss-free: every series/file is moved onto the surviving node;
    nothing is dropped. The surviving identity is the one with the cleanest name
    (fewest U+FFFD decode-failure marks), then the most files, then the longest
    PatientID — i.e. the intact header wins over the truncated one.
    """
    # Union pids that are connected through any shared study UID.
    parent = {pid: pid for pid in patients}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    study_pids: dict[str, list[str]] = {}
    for pid, pat in patients.items():
        for su in pat.studies:
            study_pids.setdefault(su, []).append(pid)
    for pids in study_pids.values():
        for other in pids[1:]:
            parent[find(other)] = find(pids[0])

    groups: dict[str, list[str]] = {}
    for pid in list(patients):
        groups.setdefault(find(pid), []).append(pid)

    for members in groups.values():
        if len(members) < 2:
            continue
        canon = max(
            members,
            key=lambda p: (
                -patients[p].name.count("�"),   # cleanest name first
                _patient_file_count(patients[p]),    # then most complete
                len(p),                              # then longest PatientID
            ),
        )
        target = patients[canon]
        for pid in members:
            if pid == canon:
                continue
            src = patients.pop(pid)
            for su, study in src.studies.items():
                tgt_study = target.studies.get(su)
                if tgt_study is None:
                    target.studies[su] = study
                    continue
                for se_uid, se in study.series.items():
                    existing = tgt_study.series.get(se_uid)
                    if existing is None:
                        tgt_study.series[se_uid] = se
                    else:  # same series split across the two nodes — merge files
                        for f in se.files:
                            if f not in existing.files:
                                existing.files.append(f)


def _split_packed_xa_series(patients: dict[str, Patient]) -> None:
    """Some vendors (notably Philips Allura/Azurion) store every cine of a
    study under a single SeriesInstanceUID and only distinguish them via
    InstanceNumber — and ultrasound routinely packs ALL its clips (often
    dozens) into one US series the same way. Other DICOM viewers show one row
    per instance, so do we, by splitting such series into one row per file.

    Threshold differs by modality: XA keeps 1-file (single) and 2-file
    (biplane) series intact and only splits ≥ 3 files (packed); US / OTHER /
    IVUS have no biplane concept (each file is an independent cine), so they
    split as soon as there are ≥ 2 files. Without this, load_xa would treat
    the N files as N "planes" of one acquisition — the viewer then shows only
    one and sticks on "Buffering…".

    Each split row gets the file's own ``InstanceNumber`` promoted to
    ``Series.number`` (so the tree column shows distinct numbers) and
    its own AcquisitionDateTime/SeriesDescription read fresh from that
    file. The synthesized SeriesInstanceUID is ``"<orig>#<n>"`` so
    downstream code (multisync state, remove_node, dedup) keeps working
    with a single string key.
    """
    for patient in patients.values():
        for study in patient.studies.values():
            new_series: dict[str, Series] = {}
            for uid, se in study.series.items():
                # XA: 2 files = biplane (keep), ≥3 = packed (split). US/OTHER/
                # IVUS have no biplane concept, so split at ≥2 files. CT and
                # anything else are left intact. MR/NM are EXCLUDED from the
                # split: their multi-file series are a single cine / stack (one
                # frame per file) and must stay together so they play as a 2-D
                # cine (load_series routes them to load_secondary_capture), not
                # as N separate single-image rows.
                _kind = (se.dicom_modality or "").upper()
                # SR stays splittable: each report file is its own row (it
                # was in the OTHER bucket before Modality.SR existed).
                _splittable = (
                    se.modality in (Modality.XA, Modality.IVUS,
                                    Modality.SR, Modality.OTHER)
                    and _kind not in ("MR", "NM")
                )
                _min_files = 3 if se.modality == Modality.XA else 2
                if not _splittable or len(se.files) < _min_files:
                    new_series[uid] = se
                    continue
                # Read each packed file's header ONCE to split into per-file
                # rows. Costly only for these unusual series; common
                # (biplane / single) series skip this entirely.
                headers = [(path, _read_header(path)) for path in se.files]
                # Tree "Series No" for a split row = the file's OWN real
                # SeriesNumber (0020,0011), so it matches the number burned into
                # the image overlay. Vendors that pack a whole acquisition (cine +
                # stills) under ONE SeriesUID give every file the SAME SeriesNumber
                # and tell them apart by InstanceNumber — so those split rows share
                # a Series No and are distinguished by the Instance No column
                # (below) / time / frame count. (Older builds promoted
                # InstanceNumber into Series No, which HID the real SeriesNumber.)
                def _ino_of(ds):
                    if ds is None:
                        return None
                    v = getattr(ds, "InstanceNumber", None)
                    try:
                        return int(v)
                    except (TypeError, ValueError):
                        return None

                def _sn_of(ds):
                    if ds is None:
                        return None
                    v = getattr(ds, "SeriesNumber", None)
                    try:
                        return int(v)
                    except (TypeError, ValueError):
                        return None
                for idx, (path, ds) in enumerate(headers):
                    if ds is None:
                        # Unreadable: keep the original group key so the
                        # file isn't silently dropped from the tree.
                        new_series[uid] = se
                        continue
                    ino_int: Optional[int] = _ino_of(ds)
                    anum = getattr(ds, "AcquisitionNumber", None)
                    try:
                        anum_int: Optional[int] = (
                            int(anum) if anum is not None else None
                        )
                    except (TypeError, ValueError):
                        anum_int = None
                    sub_key = ino_int if ino_int is not None else (idx + 1)
                    new_uid = f"{uid}#{sub_key}"
                    # Collision guard (two files with the same
                    # InstanceNumber under the same series): append the
                    # path so neither is lost.
                    if new_uid in new_series:
                        new_uid = f"{new_uid}@{idx}"
                    desc = decode_text(ds, "SeriesDescription", "") or se.description
                    new_series[new_uid] = Series(
                        series_uid=new_uid,
                        modality=se.modality,
                        description=desc,
                        files=[path],
                        # Series No = the file's real SeriesNumber (matches the
                        # image overlay); InstanceNumber stays in the Instance No
                        # column (instance_number=) to tell split rows apart.
                        number=(_sn_of(ds) if _sn_of(ds) is not None
                                else se.number),
                        acq_number=anum_int,
                        instance_number=ino_int,
                        dicom_modality=se.dicom_modality,
                        acq_time=_acq_key(ds),
                    )
            study.series = new_series


def _merge_cross_uid_biplane(patients: dict[str, Patient]) -> None:
    """Fuse XA biplane pairs that the vendor split across **different**
    SeriesInstanceUIDs.

    Standard biplane (e.g. the 20260513 dataset) shares one SeriesUID
    between the two planes, so the existing per-SeriesUID grouping
    already produces ``len(files) == 2`` → the viewer treats it as
    biplane. Some other vendors (e.g. the 20260401 dataset) instead
    give EACH plane its own SeriesUID; index_folder ends up with two
    single-file XA series that the viewer would show as singles.

    This pass detects those split pairs by:
      * same StudyInstanceUID (per-study scoping below)
      * both series are XA modality with exactly 1 file each
      * same AcquisitionDateTime (millisecond precision)
      * same InstanceNumber
      * resulting group is exactly 2 series (never 3+)
      * PositionerPrimaryAngle differs between the two files
        (true biplane = two genuinely different views)
      * Rows × Columns match exactly (biplane records both planes at
        the same detector geometry; this catches and rejects the
        "cine + stitched panorama" pseudo-pairs vendors sometimes
        emit, where the stitch's image dimensions differ wildly)

    NOTE: a NumberOfFrames-equality check was tried first but real
    biplane often has small differences (one plane stopping a frame
    or two earlier), so size-equality is used instead — it is just
    as discriminating against false pairs and never rejects a true
    biplane.

    When all checks pass the second file is appended to the first
    Series' file list and the second Series entry is dropped — the
    surviving Series now has 2 files and load_xa renders it as biplane
    (Front / Lateral) automatically.

    Conservative by design: any check that fails leaves the two
    series untouched, so the worst case is "still shown as singles"
    (the pre-fix behaviour), not "wrong files glued together".
    """
    for patient in patients.values():
        for study in patient.studies.values():
            # Bucket XA single-file series by their identity key. Skip
            # any series that lacks the discriminator fields.
            buckets: dict[tuple, list[tuple[str, Series]]] = {}
            for uid, se in study.series.items():
                if (se.modality != Modality.XA
                        or len(se.files) != 1
                        or not se.acq_time
                        or se.instance_number is None):
                    continue
                key = (se.acq_time, int(se.instance_number))
                buckets.setdefault(key, []).append((uid, se))

            for _key, members in buckets.items():
                if len(members) != 2:
                    # Singletons stay singles; ≥3 with the same key are
                    # suspicious data, never auto-merged.
                    continue
                (uid_a, se_a), (uid_b, se_b) = members
                ds_a = _read_header(se_a.files[0])
                ds_b = _read_header(se_b.files[0])
                if ds_a is None or ds_b is None:
                    continue
                pa_a = _to_float(
                    getattr(ds_a, "PositionerPrimaryAngle", None)
                )
                pa_b = _to_float(
                    getattr(ds_b, "PositionerPrimaryAngle", None)
                )
                if pa_a is None or pa_b is None:
                    continue
                # 1° is well above noise yet small enough not to reject
                # genuine narrow-separation biplanes.
                if abs(pa_a - pa_b) < 1.0:
                    continue
                # Image-size equality is the strongest signal we have
                # that the two files were shot on the same biplane
                # gantry rather than being a cine + a vendor-built
                # stitched panorama (which differs by a factor of ~10
                # in both rows and columns).
                rows_a = int(_to_float(getattr(ds_a, "Rows", 0), 0))
                cols_a = int(_to_float(getattr(ds_a, "Columns", 0), 0))
                rows_b = int(_to_float(getattr(ds_b, "Rows", 0), 0))
                cols_b = int(_to_float(getattr(ds_b, "Columns", 0), 0))
                if rows_a == 0 or rows_b == 0 or cols_a == 0 or cols_b == 0:
                    continue
                if rows_a != rows_b or cols_a != cols_b:
                    continue

                # All guards passed — merge B's file into A's series.
                # load_xa re-sorts by |PositionerPrimaryAngle| so the
                # order at this point doesn't decide Front vs Lateral.
                se_a.files.append(se_b.files[0])
                del study.series[uid_b]


def merge_patients(
    dst: dict[str, Patient], src: dict[str, Patient]
) -> None:
    """Merge a freshly scanned tree *src* into the accumulated tree *dst*
    in place, so opening another folder adds its studies instead of
    discarding the ones already loaded.

    Identity is by UID at each level (PatientID / StudyInstanceUID /
    SeriesInstanceUID). Existing Patient/Study/Series objects are kept
    (the browser holds references to them); only missing nodes are added.
    A series already present is left untouched, so re-dropping the same
    folder does not duplicate its files.
    """
    for pid, sp in src.items():
        dp = dst.get(pid)
        if dp is None:
            dst[pid] = sp
            continue
        for suid, sst in sp.studies.items():
            dst_st = dp.studies.get(suid)
            if dst_st is None:
                dp.studies[suid] = sst
                continue
            for seuid, sse in sst.series.items():
                if seuid not in dst_st.series:
                    dst_st.series[seuid] = sse


def remove_node(
    patients: dict[str, Patient], kind: str, key: str
) -> set[str]:
    """Drop a patient / study / series from the accumulated tree so it is
    no longer listed or viewable. *kind* is "patient"|"study"|"series";
    *key* is the PatientID / StudyInstanceUID / SeriesInstanceUID.

    Returns the set of SeriesInstanceUIDs removed (so the shell can blank
    any pane currently showing one). Studies/patients left empty by the
    removal are pruned too.
    """
    removed: set[str] = set()
    if kind == "patient":
        p = patients.pop(key, None)
        if p:
            for st in p.studies.values():
                removed.update(st.series.keys())
    elif kind == "study":
        # key is "StudyInstanceUID" or "StudyInstanceUID\x1fKIND".
        # The browser splits a study per modality kind, so a delete is
        # scoped to that kind; an unscoped key drops the whole study.
        suid, _, mod = key.partition("\x1f")
        for p in patients.values():
            st = p.studies.get(suid)
            if st is None:
                continue
            if mod:
                drop = [
                    u for u, s in st.series.items() if s.kind == mod
                ]
                for u in drop:
                    del st.series[u]
                    removed.add(u)
            else:
                removed.update(st.series.keys())
                del p.studies[suid]
            break
    elif kind == "series":
        for p in patients.values():
            for st in p.studies.values():
                if st.series.pop(key, None) is not None:
                    removed.add(key)
                    break
            if removed:
                break

    for pid in list(patients):
        p = patients[pid]
        for suid in [s for s, st in p.studies.items() if not st.series]:
            del p.studies[suid]
        if not p.studies:
            del patients[pid]
    return removed


class XAPlane:
    """One projection of an XA acquisition (a biplane series has two).

    Frames decode lazily: frame 0 is filled at load time so the still
    appears immediately; any other frame is decoded on first access and
    cached into ``volume``. A background prefetch (prefetch_planes) warms
    the rest so continuous cine playback is smooth.
    """

    def __init__(self, name: str, path: str, ds, total_frames: int,
                 volume: np.ndarray, is_color: bool = False,
                 frame_files: Optional[list[str]] = None,
                 force_color: bool = False):
        self.name = name
        self.path = path
        self._ds = ds                 # shared by UI seek + background prefetch
        #: When True, decode this plane in colour even if the default
        #: decision (e.g. Modality=IVUS) would force grayscale. Toggled by
        #: the IVUS viewer's manual "colour display" button via
        #: :func:`apply_color_mode_to_planes`. Read by :func:`_plane_decode`.
        self.force_color = force_color
        #: When True, decode in GRAYSCALE even where the default is colour
        #: (NIRS-IVUS, always colour) — the カラー表示 toggle turned off.
        self.force_gray = False
        #: For a multi-FILE stack (Secondary Capture: one DICOM file per frame)
        #: this is the per-frame file list — frame i is decoded from
        #: frame_files[i] lazily/in the background, so the first image shows
        #: immediately instead of waiting for the whole stack. None for a normal
        #: single-dataset multi-frame cine (decoded from _ds).
        self.frame_files = frame_files
        #: serialises decodes off the one shared dataset so a (rare) manual
        #: seek on the UI thread and the prefetch thread never decode from
        #: it concurrently. Lets the prefetch reuse the dataset load_xa
        #: already read instead of re-opening the file (a second full read
        #: of a large biplane clip was the bulk of "biplane is slow to
        #: first show").
        self._lock = threading.Lock()
        self.total_frames = total_frames
        #: (F, H, W) float32 grayscale, or (F, H, W, 3) uint8 RGB
        self.volume = volume
        self.is_color = is_color
        self._ready = np.zeros(total_frames, dtype=bool)
        self._ready[0] = True
        #: True after reverse(): for a single-dataset cine (frame_files is None)
        #: the LAZY decode must read frame (total-1-i), not i, or an as-yet
        #: undecoded frame would come back in the original order and undo the
        #: reversal (only the already-decoded frames get physically swapped by
        #: reverse()). frame_files stacks reverse the file list instead.
        self._reversed = False

    def reverse(self) -> None:
        """Reverse the frame order in place (distal↔proximal). The caller MUST
        have stopped the background prefetch first — this swaps the shared
        volume / ready / lazy-file arrays under the plane lock so any late
        decode stays consistent."""
        with self._lock:
            self.volume = self.volume[::-1].copy()
            if self.frame_files is not None:
                self.frame_files = list(reversed(self.frame_files))
            self._ready = self._ready[::-1].copy()
            # Flip the lazy-decode direction too (single-dataset cines): the
            # frame-order swap above only moves ALREADY-decoded frames, so
            # undecoded ones must decode from the mirrored index to stay in
            # sync. (No-op for frame_files stacks, whose list was reversed.)
            self._reversed = not self._reversed

    def frame(self, i: int) -> np.ndarray:
        """Return frame *i* (float32 gray or uint8 RGB), decoding it on
        first access and caching into the shared volume."""
        i = max(0, min(int(i), self.total_frames - 1))
        if not self._ready[i]:
            with self._lock:
                if not self._ready[i]:          # prefetch may have won the race
                    self.volume[i] = _plane_decode(self, i)
                    self._ready[i] = True
        return self.volume[i]

    def is_ready(self, i: int) -> bool:
        """True if frame *i* is already decoded/cached. Lets the cine loop
        decide to *hold* rather than decode on the UI thread (a compressed
        frame is ~10-15 ms and the JPEG codec holds the GIL, so a synchronous
        decode there stalls timer + repaint = the 'first-loop stutter')."""
        i = max(0, min(int(i), self.total_frames - 1))
        return bool(self._ready[i])


@dataclass
class LoadedSeries:
    """Pixel data for one opened series.

    XA: volume shape is (frames, H, W), spacing_mm is in-plane pixel size.
        xa_planes lists every projection; for a single-plane cine it has one
        entry, for a biplane acquisition two (Front then Lateral). volume
        mirrors xa_planes[0].volume for callers that ignore biplane.
    CT: volume shape is (slices, H, W) in Hounsfield units, spacing_mm is
        (row, col) in-plane; slice_thickness handled by the viewer.
    """
    modality: Modality
    volume: np.ndarray
    spacing_mm: Optional[tuple[float, float]]
    cine_fps: Optional[float]
    window: Optional[float]
    level: Optional[float]
    xa_planes: Optional[list[XAPlane]] = None
    #: True when frames are RGB (volume is (F,H,W,3) uint8, no window/level).
    is_color: bool = False
    #: CT inter-slice spacing in mm (z), for undistorted oblique MPR/MIP.
    slice_mm: Optional[float] = None
    #: Metadata-only dataset of the first instance, kept so the viewer can
    #: list/overlay DICOM tags without re-reading pixel data.
    header: Optional[pydicom.Dataset] = None
    #: CT only: 3x3 rotation whose columns are the patient-LPS unit
    #: directions of the volume's voxel axes (x=cols, y=rows, z=slices),
    #: from ImageOrientationPatient + the slice progression. Lets the CT
    #: viewer report the oblique view's C-arm angle (LAO/RAO·CRA/CAU).
    #: None -> assume standard axial supine head-first (identity LPS).
    patient_basis: Optional[np.ndarray] = None
    #: The SHELL's series UID for this loaded data — the same value the
    #: tree shows. This is normally identical to the DICOM file's
    #: SeriesInstanceUID, but differs for series the scanner split out
    #: of a packed XA SeriesUID (where every file would otherwise share
    #: the same DICOM UID). Viewers MUST use this, not the header's
    #: UID, as the cache/dedup key, or different split rows collapse to
    #: a single "same series, skip reload" decision.
    series_uid: str = ""
    #: Folder the series' files were read from (dirname of files[0]), so
    #: viewers can default Save/Load/Export dialogs to where the data lives.
    source_dir: str = ""
    #: The series was opened as an intravascular image by the user (see
    #: Series.iv_forced) — the IVUS viewer then offers "Open as Original Image".
    iv_forced: bool = False


def _imager_spacing(ds) -> Optional[tuple[float, float]]:
    # XA calibration: ImagerPixelSpacing is at the detector; PixelSpacing
    # is preferred when present (already corrected).
    for tag in ("PixelSpacing", "ImagerPixelSpacing"):
        val = getattr(ds, tag, None)
        if val:
            r, c = _to_float(val[0]), _to_float(val[1])
            if r is not None and c is not None:
                return r, c
    return None


def series_spacing_mm(series: Series) -> Optional[tuple[float, float]]:
    """(row_mm, col_mm) pixel spacing of *series* read from its first
    file's PixelSpacing / ImagerPixelSpacing, or None when uncalibrated.
    Used to hand a DICOM calibration to external tools."""
    files = list(getattr(series, "files", []) or [])
    if not files:
        return None
    try:
        ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
    except Exception:
        return None
    return _imager_spacing(ds)


def _cine_fps(ds) -> Optional[float]:
    cr = _to_float(getattr(ds, "CineRate", None))
    if cr:
        return cr
    rd = _to_float(getattr(ds, "RecommendedDisplayFrameRate", None))
    if rd:
        return rd
    ft = _to_float(getattr(ds, "FrameTime", None))
    if ft and ft > 0:
        return 1000.0 / ft
    return None


_COLOR_PI = {
    "RGB", "YBR_FULL", "YBR_FULL_422", "YBR_PARTIAL_420",
    "YBR_PARTIAL_422", "YBR_ICT", "YBR_RCT", "PALETTE COLOR",
}


def _is_color_capable(ds) -> bool:
    """Header-only: COULD this dataset carry genuine colour? True when it is
    stored multi-sample (SamplesPerPixel>=3) or with a colour Photometric-
    Interpretation. Unlike :func:`_is_color_ds` this does NOT force IVUS to
    grayscale — it answers "is there any colour to recover if the user asks
    for it?", which gates the IVUS viewer's manual colour toggle."""
    if int(getattr(ds, "SamplesPerPixel", 1) or 1) >= 3:
        return True
    return str(getattr(ds, "PhotometricInterpretation", "")) in _COLOR_PI


def is_nirs_ivus(ds) -> bool:
    """NIRS-IVUS (InfraReDx / Nipro Makoto, TVC catheters): the frame carries
    the colour chemogram ring, so it is ALWAYS shown in colour (user
    2026-12-10). Header-only."""
    man = str(getattr(ds, "Manufacturer", "") or "").upper()
    mod = str(getattr(ds, "ManufacturerModelName", "") or "").upper()
    return ("INFRAREDX" in man or "MAKOTO" in mod or "MAKOTO" in man
            or mod.startswith("TVC"))


def _is_color_ds(ds) -> bool:
    # IVUS is fundamentally a grayscale modality. Some scanners export
    # it as YBR_FULL_422 / SamplesPerPixel=3 for JPEG-baseline storage
    # efficiency — the chroma channels are near-neutral noise and the Y
    # channel carries the real signal. Treating those as colour gives
    # the image a faint tint, which the user sees as a bug. So: force
    # IVUS to the grayscale path regardless of PhotometricInterpretation.
    # The IVUS viewer can override this per-series via a manual "colour
    # display" toggle (force_color → apply_color_mode_to_planes) for the
    # rare genuinely-colour IVUS (e.g. NIRS chemogram, VH tissue maps).
    # NIRS-IVUS is the exception: genuinely colour, always shown so.
    if str(getattr(ds, "Modality", "")).upper() == "IVUS":
        return is_nirs_ivus(ds) and _is_color_capable(ds)
    return _is_color_capable(ds)


_IMAGECODECS = None  # module: lazy-imported once; False if unavailable

#: encapsulated transfer syntax -> (imagecodecs decoder, max |Δ| vs the
#: reference decoder we will tolerate). Decoding a JPEG-LS / JPEG2000 /
#: lossless-JPEG codestream is deterministic, so those must be bit-exact
#: (tol 0). Only DCT JPEG (Baseline/Extended) has standard-permitted IDCT
#: rounding, so ±1 LSB is allowed there (user-approved, clinically nil).
_FAST_TS = {
    "1.2.840.10008.1.2.4.50": ("jpeg8_decode", 1),    # JPEG Baseline
    "1.2.840.10008.1.2.4.51": ("jpeg_decode", 1),     # JPEG Extended
    "1.2.840.10008.1.2.4.57": ("jpegsof3_decode", 0),  # JPEG Lossless
    "1.2.840.10008.1.2.4.70": ("jpegsof3_decode", 0),  # JPEG Lossless SV1
    "1.2.840.10008.1.2.4.80": ("jpegls_decode", 0),    # JPEG-LS lossless
    "1.2.840.10008.1.2.4.81": ("jpegls_decode", 0),    # JPEG-LS near-loss.
    "1.2.840.10008.1.2.4.90": ("jpeg2k_decode", 0),    # JPEG2000 lossless
    "1.2.840.10008.1.2.4.91": ("jpeg2k_decode", 0),    # JPEG2000
}


# Transfer syntaxes whose decoder performs the colour-space transform ITSELF,
# so pixel_array() already returns RGB even though the file's
# PhotometricInterpretation still advertises the stored YBR space. Converting
# YBR->RGB again double-applies the transform and turns black (0,0,0) into
# green (0,135,0) — the classic "green ultrasound" bug. (JPEG baseline/extended
# apply the JFIF/APP14 YCbCr<->RGB transform; JPEG 2000 reverses its ICT/RCT
# multi-component transform on decode.) For everything else (uncompressed, RLE,
# lossless JPEG, JPEG-LS) the YBR is preserved and DOES need converting.
_DECODES_TO_RGB = frozenset({
    "1.2.840.10008.1.2.4.50",   # JPEG Baseline (Process 1)
    "1.2.840.10008.1.2.4.51",   # JPEG Extended (Process 2 & 4)
    "1.2.840.10008.1.2.4.90",   # JPEG 2000 Lossless (RCT)
    "1.2.840.10008.1.2.4.91",   # JPEG 2000 (ICT)
})

#: Fast-path self-check tolerance (max |Δ| vs the reference decoder) for COLOUR
#: lossy JPEG. Two valid JPEG decoders round YCbCr->RGB + 4:2:2 chroma
#: upsampling differently, so colour differs more than grayscale's ≤1 LSB — yet
#: a genuinely wrong decode (channel swap / wrong colour space) still differs by
#: ~255 and is caught. User-approved for the ~13× colour-cine decode speed-up.
_COLOR_FAST_TOL = 32


def _imagecodecs():
    global _IMAGECODECS
    if _IMAGECODECS is None:
        try:
            import imagecodecs as _m
            _IMAGECODECS = _m
        except Exception:
            _IMAGECODECS = False
    return _IMAGECODECS or None


def _fast_raw_frame(ds, index: int):
    """imagecodecs (libjpeg-turbo / SIMD) decode of ONE grayscale OR colour
    encapsulated frame — several times faster than pydicom's reference handler
    (~13× on colour JPEG ultrasound cines). Returns the ndarray, or None
    meaning 'use pydicom'.

    Safety: the first decoded frame of each dataset is self-checked against the
    reference decoder (exact for lossless transfer syntaxes, ≤1 LSB for lossy
    grayscale DCT JPEG, ≤_COLOR_FAST_TOL for lossy colour where two valid
    decoders round YCbCr->RGB / chroma upsampling differently). Any mismatch
    beyond tolerance, unsupported syntax, or error permanently disables the
    fast path for that dataset, so a wrong pixel is never shown. Calls are
    serialised per plane (plane._lock), so the per-dataset flag writes are
    race-free.
    """
    if getattr(ds, "_mdv_nofast", False):
        return None
    ic = _imagecodecs()
    if ic is None:
        ds._mdv_nofast = True
        return None
    try:
        fn = getattr(ds, "_mdv_fast_fn", None)
        if fn is None:
            ts = str(getattr(ds.file_meta, "TransferSyntaxUID", ""))
            spec = _FAST_TS.get(ts)
            if spec is None:
                ds._mdv_nofast = True
                return None
            fn = getattr(ic, spec[0], None)
            if fn is None:
                ds._mdv_nofast = True
                return None
            ds._mdv_fast_fn = fn
            # Colour lossy JPEG (e.g. YBR_FULL_422 ultrasound) decodes ~13×
            # faster here too; allow the larger colour decoder variation (vs
            # the ≤1 LSB grayscale bound) while still catching a wrong decode.
            tol = spec[1]
            if int(getattr(ds, "SamplesPerPixel", 1) or 1) >= 3 and tol > 0:
                tol = _COLOR_FAST_TOL
            ds._mdv_fast_tol = tol
        nf = int(_to_float(getattr(ds, "NumberOfFrames", 1), 1)) or 1
        fb = get_frame(ds.PixelData, index, number_of_frames=nf)
        arr = np.squeeze(np.asarray(fn(fb)))
        if not getattr(ds, "_mdv_fast_ok", False):
            ref = np.squeeze(np.asarray(pixel_array(ds, index=index)))
            bad = ref.shape != arr.shape or int(
                np.abs(arr.astype(np.int64) - ref.astype(np.int64)).max()
            ) > ds._mdv_fast_tol
            if bad:
                ds._mdv_nofast = True
                return ref            # already have the correct frame
            ds._mdv_fast_ok = True
        return arr
    except Exception:
        ds._mdv_nofast = True
        return None


def _jfif_rgb_override(ds, index: int):
    """Correct a JPEG colour frame that is MIS-TAGGED PhotometricInterpretation
    = RGB while its codestream is actually JFIF-YCbCr (seen on GE volume-render
    "Processed Images" — field report: CT Series #302/#303, a green cast over a
    pink heart on black). The lossless-JPEG / pydicom decoders return the raw
    YCbCr samples un-converted, and because the tag says RGB no YBR->RGB step
    runs, so the image shows a green/teal cast. imagecodecs.jpeg_decode honours
    the JPEG's own JFIF marker and returns the true display RGB. Returns that
    ndarray, or None when this case doesn't apply (caller keeps the normal
    decode)."""
    if str(getattr(ds, "PhotometricInterpretation", "")) != "RGB":
        return None
    ts = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", ""))
    if ts not in _FAST_TS:                       # encapsulated JPEG-family only
        return None
    ic = _imagecodecs()
    if ic is None or not hasattr(ic, "jpeg_decode"):
        return None
    try:
        nf = int(_to_float(getattr(ds, "NumberOfFrames", 1), 1)) or 1
        fb = get_frame(ds.PixelData, index, number_of_frames=nf)
        if b"JFIF" not in fb[:64]:               # codestream isn't JFIF-YCbCr
            return None
        rgb = np.asarray(ic.jpeg_decode(fb))
        if rgb.ndim == 3 and rgb.shape[-1] >= 3:
            return np.ascontiguousarray(rgb[..., :3])
    except Exception:
        return None
    return None


_RLE_LOSSLESS = "1.2.840.10008.1.2.5"


def _rle_tolerant_frame(ds, index: int):
    """RLE Lossless frame decoded LENIENTLY: each segment is padded / cut to
    Rows x Columns bytes. Some ultrasound devices write every RLE segment one
    byte short (147455 vs 147456) and pydicom then refuses the whole file
    ("Unable to decode as exceptions were raised by all available plugins").
    Returns None when this is not an RLE dataset or it cannot be parsed."""
    try:
        ts = str(getattr(getattr(ds, "file_meta", None),
                         "TransferSyntaxUID", ""))
        if ts != _RLE_LOSSLESS:
            return None
        from pydicom.encaps import generate_frames
        from pydicom.pixels.decoders.rle import (_rle_decode_segment,
                                                 _rle_parse_header)
        frames = getattr(ds, "_mdv_rle_frames", None)
        if frames is None:
            n = int(getattr(ds, "NumberOfFrames", 1) or 1)
            frames = list(generate_frames(ds.PixelData, number_of_frames=n))
            ds._mdv_rle_frames = frames
        fr = frames[min(max(int(index), 0), len(frames) - 1)]
        rows, cols = int(ds.Rows), int(ds.Columns)
        npx = rows * cols
        spp = int(getattr(ds, "SamplesPerPixel", 1) or 1)
        bps = max(1, int(getattr(ds, "BitsAllocated", 8) or 8) // 8)
        offs = [o for o in _rle_parse_header(fr[:64])]
        if len(offs) < spp * bps:
            return None
        ends = offs[1:] + [len(fr)]
        planes = []
        for o, e in zip(offs, ends):
            seg = _rle_decode_segment(fr[o:e])
            if len(seg) < npx:
                seg = bytes(seg) + bytes(npx - len(seg))
            planes.append(np.frombuffer(bytes(seg[:npx]), np.uint8))
        out = []
        for s_ in range(spp):
            pl = planes[s_ * bps:(s_ + 1) * bps]       # MSB byte first
            if bps == 1:
                v = pl[0]
            else:
                v = np.zeros(npx, np.uint64)
                for b, p_ in enumerate(pl):
                    v |= p_.astype(np.uint64) << np.uint64(8 * (bps - 1 - b))
                dt = {2: np.uint16, 4: np.uint32}.get(bps, np.uint64)
                v = v.astype(dt)
                if int(getattr(ds, "PixelRepresentation", 0) or 0) == 1:
                    v = v.view({2: np.int16, 4: np.int32}.get(bps, np.int64))
            out.append(v.reshape(rows, cols))
        return out[0] if spp == 1 else np.stack(out, axis=-1)
    except Exception:                                    # noqa: BLE001
        return None


def _raw_frame(ds, index: int) -> np.ndarray:
    """Decoded pixels for one frame, color space untouched.

    Fastest path: imagecodecs (see _fast_raw_frame) for grayscale
    encapsulated frames — several x quicker than pydicom's handler.

    Fast path: ``pixel_array(ds, index=index)`` decodes just that frame
    (works for uncompressed and codecs with a usable per-frame offset).

    Fallback: some encapsulated multiframe codecs can't seek to one frame
    (no Basic Offset Table, or a handler that ignores ``index=``). The old
    code re-decoded the WHOLE clip on every frame access -> O(N) per frame
    -> O(N^2) for a cine, and the background prefetch did it too, so long
    or compressed angio crawled. Now we decode the whole stack ONCE, cache
    it on the dataset, and index that thereafter (O(N) total). The slow
    indexed attempt is also disabled after its first failure so we don't
    keep paying the exception per frame.
    """
    cached = getattr(ds, "_mdv_full", None)
    if cached is not None:
        if getattr(ds, "_mdv_is_stack", False):
            return cached[min(index, len(cached) - 1)]
        return cached
    if getattr(ds, "_mdv_rle_tol", False):          # a short-segment RLE file
        arr = _rle_tolerant_frame(ds, index)
        if arr is not None:
            return arr
    fast = _fast_raw_frame(ds, index)
    if fast is not None:
        return fast
    if not getattr(ds, "_mdv_no_index", False):
        try:
            return np.asarray(pixel_array(ds, index=index))
        except Exception:
            ds._mdv_no_index = True
            # RLE written slightly short by the device: decode leniently
            arr = _rle_tolerant_frame(ds, index)
            if arr is not None:
                ds._mdv_rle_tol = True
                return arr
    try:
        arr = np.asarray(ds.pixel_array)
    except Exception:
        arr = _rle_tolerant_frame(ds, index)
        if arr is None:
            raise
        ds._mdv_rle_tol = True
        return arr
    is_stack = arr.ndim == 4 or (arr.ndim == 3 and arr.shape[-1] not in (3, 4))
    ds._mdv_full = arr
    ds._mdv_is_stack = is_stack
    return arr[min(index, len(arr) - 1)] if is_stack else arr


def _to_u8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    hi = float(a.max()) if a.size else 0.0
    if hi > 0:
        a = a / hi * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def _palette_gray_lut(ds, first_arr) -> np.ndarray | None:
    """Index → grey-level (0..255 float) table for a PALETTE COLOR dataset
    that is effectively grayscale, else None. Decided ONCE per dataset (cached
    on it) from the first decoded frame: every index that frame uses must be a
    grey palette entry (R = G = B within 2/255). Unused colour entries do not
    matter; should a later frame use one, it maps to that colour's luminance."""
    cached = getattr(ds, "_mdv_palette_gray", "unset")
    if not isinstance(cached, str):
        return cached
    lut = None
    try:
        a = np.asarray(first_arr)
        if a.ndim == 2 and a.dtype == np.uint8:
            idx = np.arange(256, dtype=np.uint8).reshape(1, 256)
            rgb = np.asarray(apply_color_lut(idx, ds)).reshape(256, 3)
            rgb = rgb.astype(np.float32)
            if float(rgb.max()) > 255.0:                 # 16-bit palette
                rgb = rgb / 257.0
            grey = (rgb.max(axis=1) - rgb.min(axis=1)) <= 2.0
            used = np.unique(a)
            if bool(grey[used].all()):
                lut = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1]
                       + 0.114 * rgb[:, 2]).astype(np.float32)
    except Exception:                                    # noqa: BLE001
        lut = None
    try:
        object.__setattr__(ds, "_mdv_palette_gray", lut)
    except Exception:                                    # noqa: BLE001
        pass
    return lut


def _decode_frame(ds, index: int, force_color: bool = False,
                  force_gray: bool = False) -> np.ndarray:
    """One frame ready for display: grayscale -> 2-D float (window/level
    applied later by the viewer); color -> (H, W, 3) uint8 RGB, already
    in display color space (YBR converted, palette LUT applied).

    *force_color* overrides the default grayscale decision for a colour-
    capable dataset (used by the IVUS viewer's manual colour toggle, which
    recovers the rare genuinely-colour IVUS that :func:`_is_color_ds`
    otherwise forces to grayscale). It has no effect on a dataset that is
    not colour-capable — that still decodes to 2-D grayscale.
    *force_gray* is the opposite (the toggle turned off on an IVUS whose
    default is colour, i.e. NIRS-IVUS)."""
    arr = _raw_frame(ds, index)
    # A PALETTE COLOR image whose pixels only ever use the palette's GREY
    # entries (e.g. Volcano IVUS exported as US with a Windows-style palette:
    # a grey ramp + a few unused system colours) is really grayscale. Decode
    # it as grey levels so W/L works (user 2026-11-22). The IVUS colour toggle
    # (force_color) still gets the palette colours.
    if not force_color and str(getattr(ds, "PhotometricInterpretation",
                                       "")) == "PALETTE COLOR":
        glut = _palette_gray_lut(ds, arr)
        if glut is not None:
            return glut[np.asarray(arr)].astype(np.float32)
    color = (not force_gray) and (
        _is_color_ds(ds) or (force_color and _is_color_capable(ds)))
    if not color:
        # IVUS encoded as YBR has the luminance in channel 0; pull THAT
        # rather than averaging Y+Cb+Cr (which would mix in the
        # near-neutral chroma and produce a faint tint after windowing).
        # All other grayscale paths fall through to _to_gray2d.
        pi = str(getattr(ds, "PhotometricInterpretation", ""))
        if (str(getattr(ds, "Modality", "")).upper() == "IVUS"
                and pi.startswith("YBR")
                and arr.ndim == 3 and arr.shape[-1] >= 3):
            return np.ascontiguousarray(arr[..., 0])
        return _to_gray2d(arr)

    pi = str(getattr(ds, "PhotometricInterpretation", "RGB"))
    if pi == "PALETTE COLOR":
        rgb = np.asarray(apply_color_lut(arr, ds))
    elif pi.startswith("YBR"):
        ts = str(getattr(getattr(ds, "file_meta", None),
                         "TransferSyntaxUID", ""))
        if ts in _DECODES_TO_RGB:
            # The JPEG/JPEG2000 decoder already returned RGB; the YBR tag
            # describes the STORED space, not the decoded array. Converting
            # again double-applies YBR->RGB and greens the image.
            rgb = arr
        else:
            try:
                rgb = np.asarray(convert_color_space(arr, pi, "RGB"))
            except Exception:
                rgb = arr
    else:  # RGB
        # Some encapsulated JPEG colour frames are mis-tagged PI=RGB but carry a
        # JFIF-YCbCr codestream; decode those honouring the JFIF marker so they
        # don't show a green cast (see _jfif_rgb_override). Everything else keeps
        # the already-decoded array.
        override = _jfif_rgb_override(ds, index)
        rgb = override if override is not None else arr
    if rgb.ndim == 2:                       # safety: not actually color
        return rgb.astype(np.float32)
    rgb = rgb[..., :3]
    return np.ascontiguousarray(_to_u8(rgb))


def _fit_frame(fr: np.ndarray, target: tuple) -> np.ndarray:
    """Crop/pad *fr* to *target* (the volume's per-frame shape) — defensive for
    a multi-file stack whose pages aren't all the same size."""
    target = tuple(int(t) for t in target)
    if fr.shape == target:
        return fr
    out = np.zeros(target, dtype=fr.dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(fr.shape, target))
    out[sl] = fr[sl]
    return out


def _plane_decode(plane: "XAPlane", i: int) -> np.ndarray:
    """Decode frame *i* of a plane. For a normal cine (frame_files is None) this
    is the single-dataset path. For a multi-FILE Secondary-Capture stack it
    reads frame i's own file and matches the volume's colour/grayscale format
    (so the whole stack doesn't have to be decoded up-front)."""
    fc = bool(getattr(plane, "force_color", False))
    fg = bool(getattr(plane, "force_gray", False))
    ff = getattr(plane, "frame_files", None)
    if ff is None:
        # A reversed single-dataset cine decodes the mirrored frame so lazy /
        # prefetch decodes match the swapped volume (see XAPlane._reversed).
        if getattr(plane, "_reversed", False):
            i = plane.total_frames - 1 - i
        return _decode_frame(plane._ds, i, force_color=fc, force_gray=fg)
    ds = pydicom.dcmread(ff[i], force=True)
    fr = _decode_frame(ds, 0, force_color=fc, force_gray=fg)
    if plane.volume.ndim == 4:                 # (N,H,W,3) colour volume
        if fr.ndim == 2:
            g = np.clip(fr, 0, 255).astype(np.uint8)
            fr = np.repeat(g[..., None], 3, axis=2)
        else:
            fr = np.ascontiguousarray(fr[..., :3]).astype(np.uint8)
    else:                                      # (N,H,W) grayscale volume
        if fr.ndim == 3:
            fr = (0.299 * fr[..., 0] + 0.587 * fr[..., 1]
                  + 0.114 * fr[..., 2])
        fr = np.asarray(fr, np.float32)
    return _fit_frame(fr, plane.volume.shape[1:])


def apply_color_mode_to_planes(planes: list["XAPlane"], color: bool) -> bool:
    """Re-decode every plane in *planes* into grayscale or colour and reshape
    its volume so the lazy frame decode / background prefetch fill in the same
    format. This is how the IVUS viewer's manual "colour display" toggle
    overrides the default decision (IVUS always grayscale).

    Frame 0 is decoded eagerly to learn the new shape; the rest reset to
    not-ready so they decode on demand / via prefetch in the new mode. The
    caller MUST stop any running prefetch BEFORE calling this (the volume
    arrays are replaced, so a concurrent prefetch write would target a stale
    buffer) and restart it afterwards.

    Returns the ACHIEVED colour flag: False when no plane could produce colour
    (not colour-capable, or frame 0 still decodes to 2-D even when forced) — the
    caller should then leave the toggle off and tell the user there is no colour
    to show. True when at least one plane became colour."""
    achieved = False
    for plane in planes:
        plane.force_color = bool(color)
        plane.force_gray = not color
        # Decode frame 0 in the requested mode to learn its new shape/dtype.
        # force_color is read inside _plane_decode, so this honours the toggle.
        f0 = _plane_decode(plane, 0)
        is_col = f0.ndim == 3
        if is_col:
            f0 = np.ascontiguousarray(f0[..., :3]).astype(np.uint8)
            dt = np.uint8
        elif np.issubdtype(f0.dtype, np.floating):
            f0 = np.asarray(f0, np.float32)
            dt = np.float32
        else:
            dt = f0.dtype
        # Swap the volume/_ready arrays under the plane lock so a (mis-stopped)
        # background prefetch can't write a frame into the half-replaced state.
        # The caller is still expected to stop the prefetch first; this is
        # defence-in-depth against the 80 ms-wait race.
        with plane._lock:
            plane.volume = np.zeros(
                (plane.total_frames,) + f0.shape, dtype=dt)
            plane.volume[0] = f0
            plane.is_color = is_col
            plane._ready = np.zeros(plane.total_frames, dtype=bool)
            plane._ready[0] = True
        achieved = achieved or is_col
    return achieved


def _planes_parallel_safe(planes: list["XAPlane"]) -> bool:
    """True only when EVERY plane can be decoded from several threads at once:
    a per-file stack (each frame is its own dcmread), or a single-dataset cine
    whose imagecodecs fast path is validated (_mdv_fast_ok) and enabled — then
    the concurrent decodes only READ per-dataset flags. The pydicom shared-ds
    fallback is not proven thread-safe, so it stays serial."""
    for p in planes:
        if getattr(p, "frame_files", None) is not None:
            continue                                 # per-file → independent
        ds = getattr(p, "_ds", None)
        if ds is None or getattr(ds, "_mdv_nofast", False):
            return False
        if not getattr(ds, "_mdv_fast_ok", False):
            return False
    return True


def _prefetch_parallel(
    planes: list["XAPlane"],
    should_stop: Callable[[], bool],
) -> None:
    """Warm all planes' frames CONCURRENTLY (imagecodecs releases the GIL, so a
    few workers scale ~linearly). Frame-major task order keeps a biplane's two
    planes in lockstep; the decode runs lock-free and only the volume write is
    serialised per plane. Joins its pool before returning, so _stop_prefetch's
    wait on the prefetch thread still cleanly ends all decoding."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    maxf = max(p.total_frames for p in planes)
    tasks = [(p, i) for i in range(maxf) for p in planes
             if i < p.total_frames and not p._ready[i]]
    if not tasks:
        return
    workers = max(1, min(4, (os.cpu_count() or 2)))

    def _do(task) -> None:
        p, i = task
        if should_stop() or p._ready[i]:
            return
        try:
            arr = _plane_decode(p, i)                 # slow decode, lock-free
        except Exception:                            # noqa: BLE001
            return
        with p._lock:                                # fast store only
            if not p._ready[i]:
                p.volume[i] = arr
                p._ready[i] = True

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_do, tk) for tk in tasks]
        for f in futs:
            if should_stop():
                for g in futs:
                    g.cancel()
                break
            try:
                f.result()
            except Exception:                        # noqa: BLE001
                pass


def prefetch_planes(
    planes: list["XAPlane"],
    should_stop: Callable[[], bool],
    is_playing: Callable[[], bool] = lambda: True,
) -> None:
    """Warm the cine in the background, FRAME-MAJOR across all planes.

    Reuses the dataset load_xa already read (plane._ds) instead of
    re-opening each file — a second full read of a large biplane clip on
    startup was the bulk of "biplane is slow to first show". plane._lock
    serialises this against the (rare) UI-thread manual-seek decode so the
    one shared dataset is never decoded from two threads at once; during
    cine the UI never decodes (it holds on un-ready frames), so there is
    no contention on the hot path.

    Order matters for biplane: the dual view shows frame *i* of BOTH
    planes together, so it can't advance to *i* until *i* is ready on
    every plane. Warming plane 0 fully then plane 1 (plane-major) froze
    playback at frame 0 for the whole of plane 0's decode = "biplane is
    super slow". Frame-major (frame *i* of every plane, then *i+1*) keeps
    the planes in lockstep so the play head advances exactly like the
    single-plane case.

    Pacing is *adaptive* because the codec holds the GIL ~10-15 ms/frame
    and does NOT release it (threading can't parallelise this), so any
    decode in flight delays the cine timer by up to one frame's worth:

    * NOT playing (still frame 0 / the "Buffering..." gate): decode
      flat-out. GIL starvation of a non-animated UI is invisible, and
      this is exactly when we want the clip warmed so playback — started
      only once a lead is buffered — then runs straight from cache.
    * Playing: yield the GIL generously between frames so the timer keeps
      time. The viewer only starts the timer once a lead exists, so the
      prefetch is finishing the tail far ahead and never catches up.
    """
    planes = [p for p in planes if p.total_frames >= 1]
    if not planes or all(p.total_frames <= 1 for p in planes):
        return
    # FAST PATH: when every plane decodes via imagecodecs (which RELEASES the GIL
    # during the C decode — measured ~3-4× on a real IVUS pull-back) or is a
    # per-file stack (independent dcmread), warm frames CONCURRENTLY. Frame 0 was
    # decoded at load time, so the per-dataset fast-path flags are already set →
    # the parallel decodes only READ them (race-free); the write into the shared
    # volume is serialised by plane._lock. Anything else (pydicom's shared-ds
    # fallback) is NOT proven thread-safe → keep the serial warmer below.
    if _planes_parallel_safe(planes):
        _prefetch_parallel(planes, should_stop)
        return
    maxf = max(p.total_frames for p in planes)
    # Inter-frame yield when NOT playing. The JPEG codec holds the GIL for the
    # whole ~10-15 ms decode and does not release it, so warming "flat out"
    # (a sleep(0)) lets this thread re-grab the GIL immediately after each
    # frame — starving the UI thread. On a short clip the starvation is
    # invisible, but a long pull-back (e.g. a 4000-frame colour IVUS) warms for
    # tens of seconds and the app looks frozen right after a heavy 2x3 loads.
    # A small real sleep hands the event loop a reliable slice every frame: the
    # UI stays responsive while warming continues (only marginally slower).
    idle_sleep = 0.003
    for i in range(maxf):
        for plane in planes:
            if should_stop():
                return
            if i >= plane.total_frames or plane._ready[i]:
                continue
            with plane._lock:
                if plane._ready[i]:             # UI seek decoded it first
                    continue
                plane.volume[i] = _plane_decode(plane, i)
                plane._ready[i] = True
            # 4 ms hands the cine timer a slice on every frame while playing;
            # idle_sleep keeps the UI responsive while warming a long clip.
            time.sleep(0.004 if is_playing() else idle_sleep)


def load_xa(
    series: Series,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> LoadedSeries:
    """Open an XA series and decode only frame 0 of each plane.

    One file -> a single-plane multiframe cine. More than one file -> a
    biplane acquisition: each instance is one projection. Planes are ordered
    by |PositionerPrimaryAngle| (the near-AP plane first = Front, the steep
    plane = Lateral); an explicit ViewName overrides the heuristic.

    *progress* — optional ``(phase, done, total)`` callback. Fires per-
    file so the shell can keep a real progress bar visible during the
    biggest delay: pydicom.dcmread of a large compressed cine clip
    (100-300 MB encapsulated for a long IVUS pull-back is normal) and
    the first-frame decode.

    The full cine is NOT read here — remaining frames decode lazily/in the
    background (see XAPlane.frame / prefetch_planes), so the viewer can show
    and start playing immediately regardless of clip length or compression.
    """
    raw: list[tuple[float, Optional[str], str, object, int, np.ndarray]] = []
    fps: Optional[float] = None
    spacing: Optional[tuple[float, float]] = None

    n_files = max(1, len(series.files))
    if progress is not None:
        progress("Reading DICOM file…", 0, n_files * 2)

    for idx, path in enumerate(series.files):
        if progress is not None:
            progress(
                f"Reading file {idx + 1}/{n_files}…",
                idx * 2, n_files * 2,
            )
        ds = pydicom.dcmread(path, force=True)
        # Repair mis-encoded Japanese text HERE too: this per-plane ds is stored
        # on the XAPlane and is what the viewer's on-image overlay reads
        # (XAViewer._refresh_overlay uses plane._ds, not the repaired
        # LoadedSeries.header), so without this the overlay PatientName/text stays
        # mojibake even though the tree and header are clean.
        repair_dataset_text(ds)
        nf = max(1, int(_to_float(getattr(ds, "NumberOfFrames", 1), 1)))
        if progress is not None:
            progress(
                f"Decoding first frame ({idx + 1}/{n_files})…",
                idx * 2 + 1, n_files * 2,
            )
        f0 = _decode_frame(ds, 0)  # (H,W) float gray or (H,W,3) uint8 RGB

        pa = _to_float(getattr(ds, "PositionerPrimaryAngle", None))
        sort_key = abs(pa) if pa is not None else float(idx)
        vn = getattr(ds, "ViewName", None)
        raw.append((sort_key, str(vn) if vn else None, path, ds, nf, f0))

        if fps is None:
            fps = _cine_fps(ds)
        if spacing is None:
            spacing = _imager_spacing(ds)
    if progress is not None:
        progress("Finalising…", n_files * 2, n_files * 2)

    raw.sort(key=lambda t: t[0])  # frontal (small angle) first
    n = len(raw)
    planes: list[XAPlane] = []
    for i, (_key, view_name, path, ds, nf, f0) in enumerate(raw):
        if view_name:
            name = view_name
        elif n == 1:
            name = "Single"
        elif n == 2:
            name = "Front" if i == 0 else "Lateral"
        else:
            name = f"Plane {i + 1}"
        color = f0.ndim == 3
        # Keep the cine in its compact native dtype (XA/IVUS are 8- or
        # 16-bit). Pre-allocating the whole clip as float32 quadrupled
        # memory and could fail to allocate; window/level math upcasts a
        # single frame at a time, so int storage is fine.
        if color:
            dt = np.uint8
        elif np.issubdtype(f0.dtype, np.floating):
            dt = np.float32
        else:
            dt = f0.dtype
        vol = np.zeros((nf,) + f0.shape, dtype=dt)
        vol[0] = f0
        planes.append(XAPlane(name, path, ds, nf, vol, is_color=color))

    is_color = any(p.is_color for p in planes)
    if is_color:
        window, level = 255.0, 127.0  # unused for color, kept non-None
    else:
        f0s = np.concatenate([p.volume[0].ravel() for p in planes])
        lo, hi = float(f0s.min()), float(f0s.max())
        window = max(hi - lo, 1.0)
        level = (hi + lo) / 2.0

    return LoadedSeries(
        # Generic multi-frame cine loader: XA and IVUS share this path.
        # Keep the series' own modality so the shell routes it to the
        # matching viewer (XA → XAViewer, IVUS → IVUSViewer).
        modality=series.modality,
        volume=planes[0].volume,
        spacing_mm=spacing,
        cine_fps=fps,
        window=window,
        level=level,
        xa_planes=planes,
        is_color=is_color,
        header=_read_header(planes[0].path),
        series_uid=series.series_uid,
        iv_forced=bool(getattr(series, "iv_forced", False)),
    )


def _xa_plane_tile(ds, max_px: int) -> np.ndarray:
    """Normalised + downsampled frame-0 preview of one XA projection.
    Returns a 2-D uint8 gray array, or (H, W, 3) uint8 for a colour plane."""
    px = _decode_frame(ds, 0)
    if px.ndim == 3:        # colour (keep as-is, downsample)
        step = max(1, -(-max(px.shape[:2]) // max_px))
        return np.ascontiguousarray(px[::step, ::step, :3].astype(np.uint8))
    px = px.astype(np.float32)
    lo, hi = float(px.min()), float(px.max())
    g = np.clip((px - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0
    step = max(1, -(-max(g.shape) // max_px))
    return g[::step, ::step].astype(np.uint8)


def _xa_biplane_thumbnail(series: Series, max_px: int) -> np.ndarray:
    """Side-by-side preview of a biplane XA series so the thumbnail matches
    the viewer's Bi view instead of only the frontal plane. Planes are ordered
    frontal-first by |PositionerPrimaryAngle|, the same rule as load_xa."""
    entries = []
    for idx, path in enumerate(series.files):
        ds = pydicom.dcmread(path, force=True)
        pa = _to_float(getattr(ds, "PositionerPrimaryAngle", None))
        sort_key = abs(pa) if pa is not None else float(idx)
        entries.append((sort_key, idx, ds))
    entries.sort(key=lambda t: (t[0], t[1]))  # frontal (small angle) first

    tiles = [_xa_plane_tile(ds, max_px) for _k, _i, ds in entries]
    any_color = any(t.ndim == 3 for t in tiles)
    if any_color:   # promote gray planes to 3-channel so layouts match
        tiles = [t if t.ndim == 3 else np.repeat(t[..., None], 3, axis=2)
                 for t in tiles]

    sep = 2  # thin black separator between planes, like XAViewer.snapshot()
    h = max(t.shape[0] for t in tiles)
    total_w = sum(t.shape[1] for t in tiles) + sep * (len(tiles) - 1)
    shape = (h, total_w, 3) if any_color else (h, total_w)
    out = np.zeros(shape, dtype=np.uint8)
    x = 0
    for t in tiles:          # top-aligned, matching snapshot() (drawn at y=0)
        th, tw = t.shape[:2]
        out[0:th, x:x + tw] = t
        x += tw + sep
    return np.ascontiguousarray(out)


def thumbnail(series: Series, max_px: int = 144) -> np.ndarray:
    """Small uint8 preview of *series* (one frame / mid slice). Returns a
    2-D grayscale array, or (H, W, 3) uint8 for color series."""
    # Secondary Capture (reports / film / snapshots) take the auto-window path
    # below, not the HU window — they are not Hounsfield data — and their
    # PI=RGB pseudo-colour is degenerate, so they're shown as grayscale.
    is_sc = _series_is_secondary_capture(series)
    # Biplane XA (≥2 projection files): preview both planes side by side so the
    # thumbnail shows the full acquisition, not just the frontal plane.
    if (series.modality == Modality.XA and not is_sc
            and len(series.files) >= 2):
        try:
            return _xa_biplane_thumbnail(series, max_px)
        except Exception:
            pass  # any decode trouble → fall through to single-file preview
    if series.modality == Modality.CT and not is_sc:
        files = sorted(series.files)
        ds = pydicom.dcmread(files[len(files) // 2], force=True)
        px = _to_gray2d(ds.pixel_array).astype(np.float32)
        px = px * _to_float(getattr(ds, "RescaleSlope", 1.0), 1.0) + (
            _to_float(getattr(ds, "RescaleIntercept", 0.0), 0.0)
        )
        lo, hi = -100.0, 700.0  # generic soft-tissue/contrast window
    else:
        ds = pydicom.dcmread(series.files[0], force=True)
        px = _decode_frame(ds, 0)
        if px.ndim == 3:
            # Genuine colour (XA / IVUS, or a real colour SC render) stays
            # colour; a BROKEN pseudo-RGB SC capture → ITU-601 luminance.
            if is_sc and _is_broken_pseudo_color(px):
                px = (0.299 * px[..., 0] + 0.587 * px[..., 1]
                      + 0.114 * px[..., 2]).astype(np.float32)
            else:       # downsample as-is
                step = max(1, -(-max(px.shape[:2]) // max_px))
                return np.ascontiguousarray(
                    px[::step, ::step, :3].astype(np.uint8)
                )
        px = px.astype(np.float32)
        lo, hi = float(px.min()), float(px.max())

    out = np.clip((px - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0
    step = max(1, -(-max(out.shape) // max_px))  # ceil division
    return out[::step, ::step].astype(np.uint8)


def load_ct(
    series: Series,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> LoadedSeries:
    """Load and stack a CT series into a HU volume sorted along the patient
    axis.

    *progress*, if given, is called as progress(phase, done, total) during
    the two slow O(slices) loops (file read, then HU build) so the caller
    can keep a real progress bar visible — this is what the user sees as
    "the wait after the scan bar hits 100%".
    """
    files = list(series.files)
    n_files = len(files)
    slices = []
    # (read one by one: threads measured slower on the main PC, 2026-12-05)
    for i, path in enumerate(files):
        ds = pydicom.dcmread(path, force=True)
        if "PixelData" in ds:
            slices.append(ds)
        if progress is not None and (i % 8 == 0 or i + 1 == n_files):
            progress("Reading CT slices…", i + 1, n_files)

    if not slices:
        raise ValueError("CT series has no pixel data")

    # ---- drop duplicate instances -----------------------------------------
    # Some exports write the WHOLE study twice (seen: a 560-slice cardiac CT
    # stored as 1120 files — every SOPInstanceUID present twice, byte-for-
    # byte identical). Stacking both copies doubles each z position, so the
    # volume packs 2× the slices at the true spacing and the coronal/sagittal
    # MPR comes out stretched ~2× along the body axis.
    #
    # Key on SOPInstanceUID, which DICOM guarantees is unique per image
    # object: a repeated UID is, by definition, the same image copied — so
    # this can only remove genuine duplicates. Two REAL cardiac phases
    # (diastole / systole) are different reconstructions with DIFFERENT
    # SOPInstanceUIDs (and usually different SeriesInstanceUIDs → separate
    # series here), so they are never touched. Slices with no UID are kept
    # as-is (nothing to match on).
    seen_uid: set[str] = set()
    deduped = []
    for d in slices:
        uid = str(getattr(d, "SOPInstanceUID", "") or "")
        if uid:
            if uid in seen_uid:
                continue
            seen_uid.add(uid)
        deduped.append(d)
    n_dup = len(slices) - len(deduped)
    if n_dup:
        _warn(
            f"[load_ct] '{series.description or series.series_uid}': "
            f"dropped {n_dup} duplicate slice(s) with a repeated "
            f"SOPInstanceUID (kept {len(deduped)} unique of {len(slices)})\n"
        )
        slices = deduped

    # ---- order the stack ---------------------------------------------------
    # Sort along the slice axis: IPP projected onto the canonical stack
    # direction, NOT raw IPP z. A z-only key (the old behaviour) works for
    # axial stacks but coronal/sagittal slices all share one z, so those fell
    # back to folder order — scrambled for Windows-copy names like
    # "x (10).dcm" (string-sorts before "x (2).dcm").
    # The direction is canonicalised per dominant patient axis so the 2-D
    # scrubber (Frame 1 = LAST volume slice) starts at the conventional end:
    #   axial    +z → Frame 1 = most cranial   (paging head → feet)
    #   coronal  -y → Frame 1 = most anterior  (paging A → P)
    #   sagittal -x → Frame 1 = patient right  (paging R → L)
    # Axial series order exactly as before (ascending z, whatever the IOP
    # sign). The dominant axis is a MAJORITY vote across slices so a stray
    # scout/localizer with a different IOP can't hijack the sort axis.
    axes = []
    for d in slices:
        iop = getattr(d, "ImageOrientationPatient", None)
        if iop is None or len(iop) < 6:
            continue
        cc = [_to_float(v) for v in iop[:6]]
        if None in cc:
            continue
        n = np.cross(np.asarray(cc[0:3], np.float64),
                     np.asarray(cc[3:6], np.float64))
        if np.linalg.norm(n) > 1e-6:
            axes.append(int(np.argmax(np.abs(n))))
    stack_dir = None
    if axes:
        ax = max(set(axes), key=axes.count)
        stack_dir = np.zeros(3)
        stack_dir[ax] = 1.0 if ax == 2 else -1.0

    def _stack_pos(d):
        ipp = getattr(d, "ImagePositionPatient", None)
        if stack_dir is None or ipp is None or len(ipp) < 3:
            return None
        v = [_to_float(ipp[k]) for k in range(3)]
        if None in v:
            return None
        return float(np.dot(np.asarray(v, np.float64), stack_dir))

    pos = [_stack_pos(d) for d in slices]
    ino = [_to_float(getattr(d, "InstanceNumber", None)) for d in slices]
    if all(p is not None for p in pos):
        # Ties (non-spatial stacks — e.g. rotation/MIP frames all stored at
        # one position) fall back to REVERSE InstanceNumber so Frame 1 (= the
        # last volume slice in the 2-D scrubber) is the device's first image.
        order = sorted(range(len(slices)),
                       key=lambda i: (pos[i], -(ino[i] or 0.0)))
        slices = [slices[i] for i in order]
    elif all(i is not None for i in ino):
        # No usable geometry: device order (reversed for the same Frame-1
        # reason as above).
        slices.sort(key=lambda d: _to_float(d.InstanceNumber, 0.0) or 0.0,
                    reverse=True)
    else:
        # Last resort: natural filename order ("x (2)" before "x (10)").
        def _natural(d):
            name = os.path.basename(getattr(d, "filename", "") or "")
            return [int(s) if s.isdigit() else s.lower()
                    for s in re.split(r"(\d+)", name)]
        slices.sort(key=_natural, reverse=True)

    # Defensive: a CT series occasionally contains a scout/localizer
    # slice (or an accidentally-packed second acquisition) with a
    # different (Rows, Columns) — typically the same image rotated
    # 90° so e.g. (334, 552) and (552, 334) end up under one series
    # UID. The 3-D volume needs a uniform shape, so we keep only the
    # DOMINANT shape and drop the rest. Other viewers handle this
    # silently; we mirror that and log a stderr note for traceability.
    shape_counts: dict[tuple[int, int], int] = {}
    for d in slices:
        key = (int(d.Rows), int(d.Columns))
        shape_counts[key] = shape_counts.get(key, 0) + 1
    dom_shape = max(shape_counts.items(), key=lambda kv: kv[1])[0]
    rows, cols = dom_shape
    n_pre = len(slices)
    slices = [d for d in slices
              if (int(d.Rows), int(d.Columns)) == dom_shape]
    # Re-establish ``first`` (was previously ``slices[0]`` before this
    # filter existed) — downstream PixelSpacing / SliceThickness /
    # ImageOrientationPatient reads all use ``first.<tag>``.
    first = slices[0]
    n_dropped = n_pre - len(slices)
    if n_dropped:
        _warn(
            f"[load_ct] '{series.description or series.series_uid}': "
            f"dropped {n_dropped}/{n_pre} slice(s) with non-dominant "
            f"shape (kept shape={rows}x{cols}, "
            f"other shapes={[s for s in shape_counts if s != dom_shape]})\n"
        )

    vol = np.empty((len(slices), rows, cols), dtype=np.float32)

    n_sl = len(slices)
    for i, d in enumerate(slices):
        px = _to_gray2d(d.pixel_array).astype(np.float32)
        # Last-resort guard: if pydicom returns the array transposed
        # versus the header's (Rows, Columns) — rare, vendor-specific —
        # transpose it back so the assignment doesn't blow up.
        if px.shape != (rows, cols) and px.shape == (cols, rows):
            px = px.T
        if px.shape != (rows, cols):
            # Still mismatched (truly anomalous slice) — skip with note;
            # the corresponding vol[i] stays uninitialised, so blank it.
            _warn(
                f"[load_ct] slice {i}: shape mismatch "
                f"{px.shape} vs {(rows, cols)}; filling with zeros\n"
            )
            vol[i] = 0.0
            continue
        slope = _to_float(getattr(d, "RescaleSlope", 1.0), 1.0)
        intercept = _to_float(getattr(d, "RescaleIntercept", 0.0), 0.0)
        vol[i] = px * slope + intercept  # -> Hounsfield units
        if progress is not None and (i % 8 == 0 or i + 1 == n_sl):
            progress("Building CT volume…", i + 1, n_sl)

    spacing = None
    ps = getattr(first, "PixelSpacing", None)
    if ps:
        r, c = _to_float(ps[0]), _to_float(ps[1])
        if r is not None and c is not None:
            spacing = (r, c)

    # Inter-slice spacing: median |Δ position along the stack axis| (the same
    # IPP projection the sort used — raw IPP z would read 0 for coronal /
    # sagittal stacks), else SliceThickness, else 1.0. Needed so oblique
    # MPR/MIP is not distorted.
    def _zpos(d):
        ipp = getattr(d, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) >= 3:
            return _to_float(ipp[2])
        return None

    # (recomputed here from the post-filter slices, not reused from `pos`,
    # which still included any dropped non-dominant-shape slices)
    pvals = [p for p in (_stack_pos(d) for d in slices) if p is not None]
    if len(pvals) == len(slices):
        zvals = pvals
    else:
        zvals = [z for z in (_zpos(d) for d in slices) if z is not None]
    slice_mm = None
    if len(zvals) >= 2:
        diffs = np.diff(np.sort(np.asarray(zvals, dtype=np.float64)))
        # Ignore sub-micron gaps: floating-point noise in the z positions of a
        # NON-spatial stack (e.g. 20 reformat/MIP frames stored at one location)
        # would otherwise yield a microscopic spacing (~1e-5 mm), collapsing the
        # volume to near-zero depth — its slices then can't be paged/resliced
        # (they read as air = black). No real CT slice spacing is < 1 micron.
        diffs = diffs[diffs > 1e-3]
        if diffs.size:
            slice_mm = float(np.median(diffs))
        else:
            # ≥2 frames but all at (nearly) the same position — a NON-spatial
            # stack (rotation/MIP frames stored at one location). There is no
            # real inter-frame spacing; use a small compact value so they page
            # like a stack. (SliceThickness here is the slab thickness, often
            # tens of mm, which would inflate the pseudo-volume and break the
            # reslice FOV — see #305-type series.)
            slice_mm = 1.0
    if not slice_mm:                     # a single slice
        slice_mm = _to_float(
            getattr(first, "SliceThickness", None), 1.0
        ) or 1.0

    # Voxel-axis -> patient-LPS directions so the viewer can report the
    # oblique view's C-arm angle. Volume x=columns, y=rows, z=slices.
    # ImageOrientationPatient = (row-cosine | column-cosine).
    pbasis = None
    iop = getattr(first, "ImageOrientationPatient", None)
    if iop is not None and len(iop) >= 6:
        cc = [_to_float(iop[k]) for k in range(6)]
        if None not in cc:
            rx = np.asarray(cc[0:3], dtype=np.float64)   # +x (columns)
            cy = np.asarray(cc[3:6], dtype=np.float64)   # +y (rows)
            nrx, ncy = np.linalg.norm(rx), np.linalg.norm(cy)
            if nrx > 1e-6 and ncy > 1e-6:
                rx, cy = rx / nrx, cy / ncy
                sdir = None
                ip0 = getattr(slices[0], "ImagePositionPatient", None)
                ip1 = getattr(slices[-1], "ImagePositionPatient", None)
                if ip0 is not None and ip1 is not None and len(slices) >= 2:
                    dd = [_to_float(ip1[k]) - _to_float(ip0[k])
                          if _to_float(ip1[k]) is not None
                          and _to_float(ip0[k]) is not None else None
                          for k in range(3)]
                    if None not in dd:
                        d = np.asarray(dd, dtype=np.float64)
                        if np.linalg.norm(d) > 1e-6:
                            sdir = d / np.linalg.norm(d)
                if sdir is None:                          # +z (slices)
                    sdir = np.cross(rx, cy)
                pbasis = np.column_stack([rx, cy, sdir])

    # Default W/L. True CT keeps the coronary/angio default (800/200); a
    # Secondary-Capture series (dose report, electronic film, 3-D snapshot —
    # tagged Modality=CT but NOT Hounsfield data) is instead windowed from its
    # OWN embedded Window Center/Width, or, lacking that, from the actual value
    # range — so it shows up by default instead of being blacked out by the HU
    # window. WC/WW are in the rescaled output domain, matching `vol`.
    window, level = 800.0, 200.0
    if str(getattr(first, "SOPClassUID", "")).startswith(
            _SECONDARY_CAPTURE_PREFIX):
        wc = _first_num(getattr(first, "WindowCenter", None))
        ww = _first_num(getattr(first, "WindowWidth", None))
        if wc is not None and ww is not None and ww > 0:
            level, window = float(wc), float(ww)
        else:
            lo, hi = float(np.nanmin(vol)), float(np.nanmax(vol))
            window = max(hi - lo, 1.0)
            level = (hi + lo) / 2.0

    return LoadedSeries(
        modality=Modality.CT,
        volume=vol,
        spacing_mm=spacing,
        cine_fps=None,
        window=window,
        level=level,
        slice_mm=slice_mm,
        header=_read_header(getattr(first, "filename", "") or ""),
        patient_basis=pbasis,
        series_uid=series.series_uid,
    )


def load_secondary_capture(
    series: Series,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> LoadedSeries:
    """Load a Secondary-Capture series (dose report, "electronic film" screen
    capture, 3-D render snapshot — tagged Modality=CT but NOT Hounsfield data)
    as an image stack for the generic image viewer:

    * colour is preserved (RGB stays RGB — the CT MPR viewer is grayscale-only),
    * the pages/frames scroll like a cine,
    * the window is auto-fit (embedded Window Center/Width, else value range) so
      a CT preset can't black it out.

    Returns ``modality=OTHER`` so the shell routes it to the XA/image viewer,
    while the Study tree still groups it under CT (the Series keeps its CT
    modality, so it isn't re-grouped or split per-file)."""
    # Order pages by InstanceNumber (header-only reads — no pixel decode, so
    # this stays fast even for a big stack).
    order: list[tuple[float, str]] = []
    for idx, path in enumerate(series.files):
        ds = _read_header(path)
        ino = (_to_float(getattr(ds, "InstanceNumber", None))
               if ds is not None else None)
        order.append((ino if ino is not None else float(idx), path))
    order.sort(key=lambda t: t[0])
    sorted_files = [p for _, p in order]
    n = max(1, len(sorted_files))

    # Decode ONLY frame 0 so the first image appears immediately; the remaining
    # pages decode lazily on access / in the XA viewer's background prefetch
    # (XAPlane.frame_files → _plane_decode). This is the big win for a 40+ page
    # 1024² colour 3-D-VR stack that used to block on decoding every page.
    if progress is not None:
        progress("Reading first image…", 0, n)
    ds0 = None
    f0 = None
    start = 0
    for k, path in enumerate(sorted_files):
        try:
            ds0 = pydicom.dcmread(path, force=True)
            # Same as load_xa: this ds0 is stored on the XAPlane and read by the
            # viewer's on-image overlay (plane._ds), so repair mis-encoded
            # Japanese text or the overlay PatientName stays mojibake.
            repair_dataset_text(ds0)
            f0 = _decode_frame(ds0, 0)   # (H,W) float gray | (H,W,3) uint8 RGB
            start = k
            break
        except Exception:
            ds0 = None
    if ds0 is None or f0 is None:
        raise ValueError("Secondary-Capture series has no decodable image")
    sorted_files = sorted_files[start:]        # drop any unreadable leading pages

    # GENUINE colour (e.g. Fujifilm Synapse 3-D VR) is kept in colour; BROKEN
    # pseudo-colour (GE "electronic film" — PI=RGB with degenerate chroma that
    # every decoder renders green/magenta) falls back to ITU-601 grayscale (what
    # it actually is). Decided from frame 0's border (background) saturation.
    color = (f0.ndim == 3) and not _is_broken_pseudo_color(f0)
    if color:
        if f0.ndim == 2:
            g = np.clip(f0, 0, 255).astype(np.uint8)
            frame0 = np.repeat(g[..., None], 3, axis=2)
        else:
            frame0 = np.ascontiguousarray(f0[..., :3]).astype(np.uint8)
        window = level = None
    else:
        if f0.ndim == 3:
            f0 = (0.299 * f0[..., 0] + 0.587 * f0[..., 1]
                  + 0.114 * f0[..., 2])
        frame0 = np.asarray(f0, np.float32)
        lo, hi = float(np.nanmin(frame0)), float(np.nanmax(frame0))
        window = max(hi - lo, 1.0)            # W/L from frame 0 (good enough)
        level = (hi + lo) / 2.0

    nframes = len(sorted_files)
    vol = np.zeros((nframes,) + frame0.shape, dtype=frame0.dtype)
    vol[0] = frame0
    plane = XAPlane(series.description or "Secondary Capture",
                    sorted_files[0], ds0, nframes, vol,
                    is_color=color, frame_files=sorted_files)
    # only frame 0 is decoded; the rest fill in via _plane_decode (lazy/prefetch)
    return LoadedSeries(
        modality=Modality.OTHER,
        volume=vol,
        spacing_mm=_imager_spacing(ds0),
        cine_fps=_cine_fps(ds0),
        window=window,
        level=level,
        xa_planes=[plane],
        is_color=color,
        header=_read_header(sorted_files[0]),
        series_uid=series.series_uid,
    )


def load_sr(
    series: Series,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> LoadedSeries:
    """Open a Structured Report series (dose report etc.). SR files carry no
    pixel data, so this reads the FULL dataset (the content tree is all
    header) and hands it to the SR viewer via LoadedSeries.header; volume is
    a dummy 1-voxel array no consumer reads."""
    if progress:
        progress("Reading DICOM file…", 0, 1)
    ds = pydicom.dcmread(series.files[0], force=True)
    repair_dataset_text(ds)
    if progress:
        progress("", 1, 1)
    return LoadedSeries(
        modality=Modality.SR,
        volume=np.zeros((1, 1, 1), dtype=np.float32),
        spacing_mm=None,
        cine_fps=None,
        window=None,
        level=None,
        header=ds,
        series_uid=series.series_uid,
    )


def load_series(
    series: Series,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> LoadedSeries:
    if series.modality == Modality.SR:
        loaded = load_sr(series, progress)
    elif series.modality == Modality.CT:
        # Secondary Capture (reports / electronic film / 3-D snapshots) are
        # tagged CT but are not HU data — show them in the image viewer with
        # colour + auto window instead of the grayscale CT MPR.
        if _series_is_secondary_capture(series):
            loaded = load_secondary_capture(series, progress)
        else:
            loaded = load_ct(series, progress)
    # MR / NM multi-image series are stored one single-frame file per frame, so
    # stack them into a 2-D cine (one page per file, like a Secondary-Capture
    # stack) instead of treating each file as an independent "plane" — load_xa
    # would otherwise show only one file and stall on "Buffering…".
    elif (series.dicom_modality or "").upper() in ("MR", "NM") \
            and len(series.files) > 1:
        loaded = load_secondary_capture(series, progress)
    else:
        loaded = load_xa(series, progress)
    # Record where the data lives so viewers can default their Save/Load/Export
    # dialogs to that folder, whatever the modality.
    try:
        files = list(getattr(series, "files", []) or [])
        if files:
            loaded.source_dir = os.path.dirname(os.path.abspath(files[0]))
    except Exception:                                     # noqa: BLE001
        pass
    return loaded
