"""User-persisted settings (the DICOM-tag display conditions).

The overlay tag selection survives app restarts by being written to a
small JSON file in the user's home dir on every change, and read back at
startup. The same on-disk shape is used for the manual Export/Import so a
condition set can be shared between machines.

This is intentionally separate from :mod:`config` (static, code-owned
constants) — this module owns mutable per-user state.
"""
from __future__ import annotations

import json
from pathlib import Path

SETTINGS_DIR = Path.home() / ".multi-dicomviewer"
TAG_CONDITIONS_PATH = SETTINGS_DIR / "tag_conditions.json"
EXPORT_FIELDS_PATH = SETTINGS_DIR / "export_fields.json"
ANON_PROFILE_PATH = SETTINGS_DIR / "anon_profile.json"
IVUS_COLOR_PATH = SETTINGS_DIR / "ivus_color.json"
#: Series the user opened as an intravascular image (right-click ▸ "Open
#: as Intravascular Image") — kept across restarts; the DICOM files
#: themselves are never written to.
INTRAVASCULAR_PATH = SETTINGS_DIR / "intravascular_series.json"
DISPLAY_QUALITY_PATH = SETTINGS_DIR / "display_quality.json"
LANGUAGE_PATH = SETTINGS_DIR / "language.json"
DICOMFOLDER_SORT_PATH = SETTINGS_DIR / "dicomfolder_sort.json"
DICOMFOLDER_OPTIONS_PATH = SETTINGS_DIR / "dicomfolder_options.json"
LIVE_CAPS_PATH = SETTINGS_DIR / "live_caps.json"
CORONARY_PARAMS_PATH = SETTINGS_DIR / "coronary_params.json"
MOUSE_GRID_PATH = SETTINGS_DIR / "mouse_grid.json"
_SCHEMA_VERSION = 2

#: Mouse-only operation grid for the cine (XA / IVUS) panes: a 3×3 overlay whose
#: cells each run one cine/view action, so the whole viewer can be driven with the
#: mouse. Persisted so the toggle survives a restart. `on` = the toggle state;
#: `layout` = the 9 cell actions, row-major (index 0 = top-left … 8 = bottom-right).
#: The 9 cell actions. `playseek` is the combined play/stop (click) + seek (drag)
#: cell; `rotate` is a drag that spins the displayed image. A layout is 9 cells,
#: each one of these; duplicates are allowed.
MOUSE_GRID_ACTIONS = (
    "prev_series", "next_series", "prev_frame", "next_frame",
    "playseek", "rotate", "pan", "zoom", "wl",
)
#: Map a legacy action key (pre-merge saved layout) to the current one.
_MOUSE_GRID_ACTION_MIGRATE = {"play": "playseek", "seek": "playseek"}
#: 起動時間 (reveal delay): the grid stays interactive whenever enabled, but its
#: menu/cells only APPEAR after the pointer rests this long on the image.
#: 100–2000 ms in 100 ms steps.
MOUSE_GRID_REVEAL_MS_DEFAULT = 200
MOUSE_GRID_REVEAL_MS_MIN = 100
MOUSE_GRID_REVEAL_MS_MAX = 2000
#: 表示時間 (display duration): once shown, the menu auto-hides after this long.
#: 100–2000 ms in 100 ms steps, OR the sentinel 0 = 継続 (stay shown, no auto-hide).
MOUSE_GRID_DISPLAY_MS_DEFAULT = 1000
MOUSE_GRID_DISPLAY_CONTINUOUS = 0
#: グリッド線 (the 3×3 divider lines) — show by default. Cell labels/tints are
#: unaffected; only the lines toggle.
MOUSE_GRID_LINES_DEFAULT = True
MOUSE_GRID_DEFAULT = {
    "on": False,
    "layout": ["prev_frame", "rotate", "next_frame",
               "prev_series", "playseek", "next_series",
               "pan", "zoom", "wl"],
    "reveal_ms": MOUSE_GRID_REVEAL_MS_DEFAULT,
    "display_ms": MOUSE_GRID_DISPLAY_MS_DEFAULT,
    "lines": MOUSE_GRID_LINES_DEFAULT,
}
#: The previous shipped default (playseek in both the top-middle and centre). A
#: saved file still carrying it (a user who never customised the layout) is
#: bumped to the current default so the new 回転 cell appears top-middle.
_MOUSE_GRID_PREV_DEFAULT = ["prev_frame", "playseek", "next_frame",
                           "prev_series", "playseek", "next_series",
                           "pan", "zoom", "wl"]


def _clamp_reveal_ms(v) -> int:
    """Clamp a reveal-delay value to the valid 100–2000 ms range, snapped to the
    nearest 100 ms step; falls back to the default on anything non-numeric."""
    try:
        ms = int(round(float(v) / 100.0)) * 100
    except (TypeError, ValueError):
        return MOUSE_GRID_REVEAL_MS_DEFAULT
    return max(MOUSE_GRID_REVEAL_MS_MIN, min(MOUSE_GRID_REVEAL_MS_MAX, ms))


def _clamp_display_ms(v) -> int:
    """Display duration: a value ≤ 0 means 継続 (stay shown); any positive value is
    snapped to the nearest 100 ms and clamped to 100–2000 ms. Non-numeric →
    default."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return MOUSE_GRID_DISPLAY_MS_DEFAULT
    if f <= 0:
        return MOUSE_GRID_DISPLAY_CONTINUOUS
    ms = int(round(f / 100.0)) * 100
    return max(MOUSE_GRID_REVEAL_MS_MIN, min(MOUSE_GRID_REVEAL_MS_MAX, ms))


def _migrate_grid_layout(lay):
    """Map any legacy action keys (play/seek → playseek) in a loaded layout."""
    return [_MOUSE_GRID_ACTION_MIGRATE.get(str(k), str(k)) for k in lay]


def _valid_grid_layout(lay) -> bool:
    """9 cells, each one of the current actions (duplicates allowed)."""
    return (isinstance(lay, (list, tuple)) and len(lay) == 9
            and all(k in MOUSE_GRID_ACTIONS for k in lay))

#: Coronary Tree / Territory appearance — user-editable in Settings so the look
#: can change without a code edit. Defaults reproduce the shipped appearance.
#:  - tube_diameter_mm : VR coronary tube DIAMETER (0.5–4.0, 0.5 steps)
#:  - lm_ratio         : LM-trunk thickness vs other branches (1.0–2.0, 0.1)
#:  - halo_color / halo_opacity : VR tube silhouette rim (opacity 0.1–0.9)
#:  - line_colors      : vessel line / tube colour per root system (also the
#:                       LAD/LCX/RCA territory wash hue)
#:  - target_colors    : Target 1..6 territory/marker colours (by target number)
CORONARY_PARAMS_DEFAULT = {
    "version": 1,
    "tube_diameter_mm": 1.0,
    #: VR tubes as thick as the vessel (its lumen radius measured from the
    #: CT along the line; user 2026-12-04); off → tube_diameter_mm for all
    "tube_real_size": True,
    "lm_ratio": 1.5,
    "halo_color": "#000000",
    "halo_opacity": 0.5,
    #: Perfusion-territory fill opacity (領域色透過度), 0.1–0.9. Adjustable from the
    #: Coronary Tree panel; drives the MPR tint + the Mac/Windows VR territory.
    "territory_opacity": 0.45,
    "line_colors": {
        "LM": "#e53935", "LAD": "#6fa8dc", "LCX": "#bf9000", "RCA": "#93c47d",
    },
    "target_colors": ["#e06666", "#f6b26b", "#e78ac3",
                      "#9b59b6", "#3d85c6", "#6aa84f"],
    #: 自動CPR編集点距離: the Auto-Trace edit points are thinned to about this
    #: spacing (mm) along the vessel; the hand-clicked points always stay.
    #: Also Auto-Track's / 中心点補正's new points (user 2026-11-30: 5 mm).
    "cpr_ctrl_mm": 5,
}
#: The pre-6.0 LM line default (pale purple); saved settings holding it are
#: read as the new red default.
_OLD_LM_DEFAULT = "#b4a7d6"
CORONARY_TUBE_MIN, CORONARY_TUBE_MAX, CORONARY_TUBE_STEP = 0.5, 4.0, 0.5
CORONARY_LM_MIN, CORONARY_LM_MAX, CORONARY_LM_STEP = 1.0, 2.0, 0.1
CPR_CTRL_MM_CHOICES = (1, 2, 3, 4, 5)


def _clean_cpr_ctrl_mm(v) -> int:
    """自動CPR編集点距離 → one of CPR_CTRL_MM_CHOICES (default when invalid)."""
    try:
        i = int(round(float(v)))
    except (TypeError, ValueError):
        return int(CORONARY_PARAMS_DEFAULT["cpr_ctrl_mm"])
    return i if i in CPR_CTRL_MM_CHOICES else int(CORONARY_PARAMS_DEFAULT["cpr_ctrl_mm"])

#: How many panes of a modality may hold their full data (volume / clip) live
#: at once before the least-recently-used one is frozen to a memory-light still.
#: Kept low by default (a 600-slice cardiac CT is ~0.7 GB) and user-raisable in
#: the Display-count settings dialog up to the max.
LIVE_CAPS_DEFAULT = {"CT": 1, "XA": 3}
LIVE_CAPS_MIN = {"CT": 1, "XA": 1}
LIVE_CAPS_MAX = {"CT": 4, "XA": 8}


def load_dicomfolder_sort(default=(0, 0)) -> tuple[int, int]:
    """The persisted DicomFolder file-list sort as ``(column, order)`` — order
    is a ``Qt.SortOrder`` int (0 = ascending, 1 = descending). Falls back to
    *default* (Group column, ascending)."""
    try:
        data = json.loads(DICOMFOLDER_SORT_PATH.read_text(encoding="utf-8"))
        col = int(data.get("column"))
        order = int(data.get("order"))
        if col >= 0 and order in (0, 1):
            return col, order
    except (OSError, ValueError, TypeError):
        pass
    return default


def save_dicomfolder_sort(column: int, order: int) -> None:
    """Best-effort persist of the DicomFolder sort column + order."""
    try:
        DICOMFOLDER_SORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        DICOMFOLDER_SORT_PATH.write_text(
            json.dumps({"column": int(column), "order": int(order),
                        "version": 1}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    except OSError:
        pass


#: DicomFolder output-option checkboxes. Defaults match the pre-persistence
#: behaviour (no DICOMDIR, XA@STILL split on) so a fresh install is unchanged.
_DICOMFOLDER_OPTION_DEFAULTS = {
    "with_dicomdir": False,
    "separate_xa_still": True,
}


def load_dicomfolder_options() -> dict:
    """The persisted DicomFolder option checkboxes ("With DICOMDIR",
    "Separate XA single-frame"), falling back to the defaults for any
    missing/unreadable key."""
    out = dict(_DICOMFOLDER_OPTION_DEFAULTS)
    try:
        data = json.loads(DICOMFOLDER_OPTIONS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k in _DICOMFOLDER_OPTION_DEFAULTS:
                if isinstance(data.get(k), bool):
                    out[k] = data[k]
    except (OSError, ValueError):
        pass
    return out


def save_dicomfolder_options(options: dict) -> None:
    """Best-effort persist of the DicomFolder option checkboxes."""
    try:
        out = {k: bool(options.get(k, _DICOMFOLDER_OPTION_DEFAULTS[k]))
               for k in _DICOMFOLDER_OPTION_DEFAULTS}
        out["version"] = 1
        DICOMFOLDER_OPTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        DICOMFOLDER_OPTIONS_PATH.write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


UI_STATE_PATH = SETTINGS_DIR / "ui_state.json"

# ------------------------------- start-up Anonymize / DICOM tags (12-30)
#: Settings ▸ 起動時匿名化DICOMタグ表示設定 (user 2026-12-30: no patient
#: information shown by mistake): what Anonymize / the DICOM tag display are
#: at start-up — "on" / "off" / "keep" (as when the app was last closed) and
#: "show" / "hide" / "keep"
STARTUP_DISPLAY_PATH = SETTINGS_DIR / "startup_display.json"
STARTUP_ANON_CHOICES = ("on", "off", "keep")
STARTUP_TAGS_CHOICES = ("show", "hide", "keep")
STARTUP_DISPLAY_DEFAULTS = {"anon": "on", "tags": "show"}


def load_startup_display() -> dict:
    """{'anon': on/off/keep, 'tags': show/hide/keep}; the defaults (on /
    show) for anything missing or unknown."""
    out = dict(STARTUP_DISPLAY_DEFAULTS)
    try:
        data = json.loads(STARTUP_DISPLAY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        if data.get("anon") in STARTUP_ANON_CHOICES:
            out["anon"] = data["anon"]
        if data.get("tags") in STARTUP_TAGS_CHOICES:
            out["tags"] = data["tags"]
    return out


def save_startup_display(d: dict) -> None:
    """Best-effort persist of the start-up Anonymize / DICOM tag choices."""
    cur = load_startup_display()
    if (d or {}).get("anon") in STARTUP_ANON_CHOICES:
        cur["anon"] = d["anon"]
    if (d or {}).get("tags") in STARTUP_TAGS_CHOICES:
        cur["tags"] = d["tags"]
    try:
        STARTUP_DISPLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
        STARTUP_DISPLAY_PATH.write_text(
            json.dumps(dict(cur, version=1), ensure_ascii=False, indent=2),
            encoding="utf-8")
    except OSError:
        pass


def startup_anon_on(last: bool) -> bool:
    """Anonymize at start-up: the setting, or *last* (as last closed)."""
    a = load_startup_display()["anon"]
    return bool(last) if a == "keep" else a == "on"


def startup_tags_hidden(last_hidden: bool) -> bool:
    """DICOM tags hidden at start-up: the setting, or *last_hidden*."""
    s = load_startup_display()["tags"]
    return bool(last_hidden) if s == "keep" else s == "hide"
#: series UID (base, no '#…') → the folder its 3-D CT was last opened from
#: (user 2026-12-06: a CT found by hand must be found again next time)
CT_LOCATIONS_PATH = SETTINGS_DIR / "ct_locations.json"
_CT_LOCATIONS_MAX = 300


def _ct_loc_key(uid: str) -> str:
    return (uid or "").split("#", 1)[0].strip()


def load_ct_location(uid: str) -> str:
    """The folder *uid*'s CT was last opened from on this PC, or ''."""
    key = _ct_loc_key(uid)
    if not key:
        return ""
    try:
        data = json.loads(CT_LOCATIONS_PATH.read_text(encoding="utf-8"))
        v = data.get(key) if isinstance(data, dict) else None
        return v if isinstance(v, str) else ""
    except (OSError, ValueError):
        return ""


def save_ct_location(uid: str, folder: str) -> None:
    """Remember *folder* for *uid* (best effort; newest kept last, the
    oldest dropped beyond _CT_LOCATIONS_MAX). No write when unchanged."""
    key = _ct_loc_key(uid)
    if not key or not folder:
        return
    try:
        try:
            data = json.loads(CT_LOCATIONS_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        if data.get(key) == folder:
            return
        data.pop(key, None)
        data[key] = folder
        while len(data) > _CT_LOCATIONS_MAX:
            data.pop(next(iter(data)))
        CT_LOCATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        CT_LOCATIONS_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


#: series UID → the user's 「ペイン名」 for that data (user 2027-01-02: shown
#: in the pane band instead of name / date / numbers, in the Info list and
#: as the Orthogonal-View subtitle; the same data opened again shows it).
#: Kept on this PC only — not in the settings bundle, never in DICOM.
PANE_NAMES_PATH = SETTINGS_DIR / "pane_names.json"
_PANE_NAMES_MAX = 3000
PANE_NAME_MAX_CHARS = 120


def clean_pane_name(name) -> str:
    """One line, trimmed, at most PANE_NAME_MAX_CHARS characters."""
    s = " ".join(str(name or "").split())
    return s[:PANE_NAME_MAX_CHARS]


def load_pane_names() -> dict:
    """Every saved pane name {series UID: name} (best effort, {} on error)."""
    try:
        data = json.loads(PANE_NAMES_PATH.read_text(encoding="utf-8"))
        names = data.get("series") if isinstance(data, dict) else None
        if not isinstance(names, dict):
            return {}
        return {str(k): v for k, v in names.items()
                if isinstance(v, str) and v}
    except (OSError, ValueError):
        return {}


def load_pane_name(series_uid: str) -> str:
    """The pane name saved for *series_uid*, or ''."""
    if not series_uid:
        return ""
    return load_pane_names().get(str(series_uid), "")


def save_pane_name(series_uid: str, name: str) -> None:
    """Remember *name* for *series_uid*; an empty name removes it. Newest
    kept last, the oldest dropped beyond _PANE_NAMES_MAX. Best effort."""
    if not series_uid:
        return
    key = str(series_uid)
    name = clean_pane_name(name)
    names = load_pane_names()
    if names.get(key, "") == name:
        return
    names.pop(key, None)
    if name:
        names[key] = name
    while len(names) > _PANE_NAMES_MAX:
        names.pop(next(iter(names)))
    try:
        PANE_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        PANE_NAMES_PATH.write_text(
            json.dumps({"series": names, "version": 1},
                       ensure_ascii=False, indent=1), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


def load_ui_state(key: str, default=None):
    """A small remembered UI choice (e.g. Coronary Tree collapsed columns, the
    CPR VR 回転連動 toggle) from ui_state.json, or *default*."""
    try:
        data = json.loads(UI_STATE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and key in data:
            return data[key]
    except (OSError, ValueError):
        pass
    return default


def save_ui_state(key: str, value) -> None:
    """Best-effort persist of one UI choice (JSON-serialisable *value*)."""
    try:
        try:
            data = json.loads(UI_STATE_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[key] = value
        UI_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        UI_STATE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


def load_language(default: str = "en") -> str:
    """The persisted UI language code (e.g. "en"/"ja"), or *default*."""
    try:
        data = json.loads(LANGUAGE_PATH.read_text(encoding="utf-8"))
        code = data.get("language")
        if isinstance(code, str) and code:
            return code
    except (OSError, ValueError):
        pass
    return default


def save_language(code: str) -> None:
    """Best-effort persist of the chosen UI language code."""
    try:
        LANGUAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LANGUAGE_PATH.write_text(
            json.dumps({"language": str(code), "version": 1},
                       ensure_ascii=False, indent=2),
            encoding="utf-8")
    except OSError:
        pass

#: Modalities (検査種別) that get their own persisted tag list. Anything else
#: falls into "OTHER" so the auto-recall still works for NM/US/etc. OCT / OFDI
#: are shown by the IVUS viewer but keep a list of their own.
TAG_MODALITIES = ("XA", "IVUS", "OCT", "CT", "OTHER")

#: Raw DICOM Modality codes bucketed as "OCT" (intravascular OCT / OFDI).
OCT_LIKE_MODALITIES = frozenset({"OCT", "IVOCT", "OFDI"})


def tag_bucket(kind: str, raw_modality: str = "") -> str:
    """The TAG_MODALITIES bucket for a viewer/series of *kind* ("XA"/"IVUS"/
    "CT"/…) whose DICOM Modality is *raw_modality* (splits OCT off IVUS)."""
    kind = str(kind or "").upper()
    if kind == "IVUS" and str(raw_modality or "").upper() in OCT_LIKE_MODALITIES:
        return "OCT"
    return kind if kind in TAG_MODALITIES else "OTHER"


def _per_modality(by_mod: dict) -> dict:
    """Clean a stored ``{modality: [str]}`` dict. A file written before OCT had
    its own bucket (no "OCT" key) seeds OCT from IVUS, which it used to share."""
    out = {mod: [k for k in (by_mod.get(mod) or []) if isinstance(k, str) and k]
           for mod in TAG_MODALITIES}
    if "OCT" not in by_mod:
        out["OCT"] = list(out["IVUS"])
    return out


def _parse(text: str):
    """Extract a clean keyword list (legacy v1) or per-modality dict
    (v2) from a conditions-file body.

    Returns either a ``list[str]`` (legacy) or a ``dict[str, list[str]]``
    keyed by modality. Raises ValueError/JSONDecodeError on malformed
    content so explicit Import can report it; auto-load wraps this and
    falls back instead.
    """
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("malformed settings file")
    by_mod = data.get("tag_keywords_by_modality")
    if isinstance(by_mod, dict):
        return _per_modality(by_mod)
    kws = data.get("tag_keywords")
    if isinstance(kws, list):
        return [k for k in kws if isinstance(k, str) and k]
    raise ValueError("no 'tag_keywords' or 'tag_keywords_by_modality' found")


def _write_keywords(path: Path, by_mod: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _SCHEMA_VERSION,
        "tag_keywords_by_modality": {
            mod: list(by_mod.get(mod, [])) for mod in TAG_MODALITIES
        },
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_tag_keywords_by_modality() -> dict:
    """Persisted per-modality conditions, or empty lists per modality if
    absent. Legacy single-list files are silently widened so the same
    list applies to every modality (no behaviour change on upgrade)."""
    empty = {mod: [] for mod in TAG_MODALITIES}
    try:
        parsed = _parse(TAG_CONDITIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty
    if isinstance(parsed, list):
        return {mod: list(parsed) for mod in TAG_MODALITIES}
    out = dict(empty)
    out.update(parsed)
    return out


def save_tag_keywords_by_modality(by_mod: dict) -> None:
    """Best-effort persist; a failed write must not break the session."""
    try:
        _write_keywords(TAG_CONDITIONS_PATH, by_mod)
    except OSError:
        pass


# ---- legacy single-list helpers (kept for the Export/Import menu) ----
def load_tag_keywords() -> list[str]:
    """Back-compat helper: the XA modality's persisted list (which used
    to be the global one in v1) — used as a reasonable default when a
    legacy importer wants a single list."""
    return load_tag_keywords_by_modality().get("XA", [])


def save_tag_keywords(keywords) -> None:
    """Back-compat helper: write the same list to all modalities."""
    save_tag_keywords_by_modality(
        {mod: list(keywords) for mod in TAG_MODALITIES}
    )


def export_tag_keywords(path: str, keywords) -> None:
    """Write conditions to *path*; errors propagate for the UI to report.
    Accepts either a list (legacy) or a per-modality dict."""
    if isinstance(keywords, dict):
        _write_keywords(Path(path), keywords)
    else:
        _write_keywords(
            Path(path),
            {mod: list(keywords) for mod in TAG_MODALITIES},
        )


def import_tag_keywords(path: str):
    """Read conditions from *path*; raises on missing/invalid file.
    Returns a list (legacy file) or per-modality dict (v2 file)."""
    return _parse(Path(path).read_text(encoding="utf-8"))


# ---- per-modality export-fields memory ------------------------------
def _migrate_export_field(f: str) -> list[str]:
    """Map legacy field keys to the current set. ``date_time`` was
    split into ``date`` + ``time`` so the per-modality memory keeps
    working after the upgrade."""
    if f == "date_time":
        return ["date", "time"]
    return [f]


def load_export_fields_by_modality() -> dict:
    """Persisted Export-dialog field selection per modality, or empty."""
    empty = {mod: [] for mod in TAG_MODALITIES}
    try:
        data = json.loads(EXPORT_FIELDS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty
    if not isinstance(data, dict):
        return empty
    by_mod = data.get("export_fields_by_modality")
    if not isinstance(by_mod, dict):
        return empty
    out = {}
    for mod, raw in _per_modality(by_mod).items():
        flat: list[str] = []
        seen: set[str] = set()
        for f in raw:
            for migrated in _migrate_export_field(f):
                if migrated not in seen:
                    seen.add(migrated)
                    flat.append(migrated)
        out[mod] = flat
    return out


def save_export_fields_by_modality(by_mod: dict) -> None:
    """Best-effort persist of the per-modality Export-dialog selection."""
    try:
        EXPORT_FIELDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _SCHEMA_VERSION,
            "export_fields_by_modality": {
                mod: list(by_mod.get(mod, [])) for mod in TAG_MODALITIES
            },
        }
        EXPORT_FIELDS_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


# ----------------------------------------------------- IVUS colour display
# IVUS is decoded grayscale by default (see core.dicom_io._is_color_ds); the
# rare genuinely-colour IVUS (NIRS chemogram, VH tissue map) is opted into
# per-series by the user via the viewer's "colour display" toggle. We remember
# that choice keyed by SeriesInstanceUID so re-opening the same series restores
# colour automatically. Grayscale (the default) is NOT stored — absence means
# grayscale — so the file only ever lists series the user explicitly coloured.
def load_intravascular_series() -> set:
    """SeriesInstanceUIDs the user chose to open as an intravascular image
    (IVUS viewer: rotation, long axis, …). Best-effort; empty when unset."""
    try:
        data = json.loads(INTRAVASCULAR_PATH.read_text(encoding="utf-8"))
        uids = data.get("series") if isinstance(data, dict) else None
        return {str(u) for u in uids} if isinstance(uids, list) else set()
    except (OSError, ValueError):
        return set()


def save_intravascular_series(series_uid: str, on: bool) -> None:
    """Add (*on*) or remove one series from the intravascular list."""
    if not series_uid:
        return
    uids = load_intravascular_series()
    if on:
        uids.add(str(series_uid))
    else:
        uids.discard(str(series_uid))
    try:
        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
        INTRAVASCULAR_PATH.write_text(
            json.dumps({"series": sorted(uids), "version": 1},
                       ensure_ascii=False, indent=2),
            encoding="utf-8")
    except OSError:
        pass


def load_ivus_color(series_uid: str) -> bool:
    """True if the user previously chose colour display for this IVUS series.
    Best-effort; defaults to False (grayscale) when unset or unreadable."""
    if not series_uid:
        return False
    try:
        data = json.loads(IVUS_COLOR_PATH.read_text(encoding="utf-8"))
        series = data.get("series") if isinstance(data, dict) else None
        return bool(isinstance(series, dict) and series.get(series_uid, False))
    except (OSError, ValueError):
        return False


def save_ivus_color(series_uid: str, color: bool) -> None:
    """Best-effort persist of the IVUS colour-display choice for one series.
    A failed write must not break the session. Turning colour OFF removes the
    entry (grayscale is the unstored default)."""
    if not series_uid:
        return
    try:
        try:
            data = json.loads(IVUS_COLOR_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        series = data.get("series")
        if not isinstance(series, dict):
            series = {}
        if color:
            series[series_uid] = True
        else:
            series.pop(series_uid, None)
        data["series"] = series
        data["version"] = 1
        IVUS_COLOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        IVUS_COLOR_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


# --------------------------------------------------- display-quality prefs
#: App-wide image-quality toggles (default OFF / current behaviour, so a fresh
#: install renders exactly as before). Persisted so the user sets them once.
#: Mac 3DCT quality modes: high = always full; adaptive = crisp when still,
#: coarse while moving (default); low = always coarse.
CT_QUALITY_MODES = ("high", "adaptive", "low")

_DQ_DEFAULTS = {
    "xa_hq_cine": False,      # Angio/IVUS: smooth (bilinear) frames during cine
    "xa_smooth": False,       # Angio/IVUS: high-quality (Lanczos) upscaling
    "xa_denoise": False,      # Angio/IVUS: edge-preserving noise reduction
    "ct_quality_mode": "adaptive",   # Mac 3DCT: high | adaptive | low
    "tool_toast_ms": 500,     # CT 計測モード変更表示時間 (0 = off … 1000)
}
#: 計測モード変更表示時間 choices (ms): 0 (表示なし) … 1.0 s in 0.1 s steps.
TOOL_TOAST_MS_CHOICES = tuple(range(0, 1001, 100))


def _clean_tool_toast_ms(v) -> int:
    try:
        ms = int(round(float(v) / 100.0)) * 100
    except (TypeError, ValueError):
        return _DQ_DEFAULTS["tool_toast_ms"]
    return max(0, min(1000, ms))


def load_display_quality() -> dict:
    """Return the persisted image-quality prefs, falling back to defaults for
    any missing/unreadable key."""
    out = dict(_DQ_DEFAULTS)
    try:
        data = json.loads(DISPLAY_QUALITY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, dv in _DQ_DEFAULTS.items():
                v = data.get(k)
                if isinstance(dv, bool):
                    if isinstance(v, bool):
                        out[k] = v
                elif k == "ct_quality_mode":
                    if v in CT_QUALITY_MODES:
                        out[k] = v
                elif k == "tool_toast_ms":
                    if v is not None and not isinstance(v, bool):
                        out[k] = _clean_tool_toast_ms(v)
            # Migrate the legacy boolean (ct_full_quality=True → always high).
            if data.get("ct_quality_mode") not in CT_QUALITY_MODES \
                    and data.get("ct_full_quality") is True:
                out["ct_quality_mode"] = "high"
    except (OSError, ValueError):
        pass
    return out


def save_display_quality(prefs: dict) -> None:
    """Best-effort persist of the image-quality toggles. A failed write must
    not break the session."""
    try:
        out = {}
        for k, dv in _DQ_DEFAULTS.items():
            v = prefs.get(k, dv)
            if k == "ct_quality_mode":
                out[k] = v if v in CT_QUALITY_MODES else dv
            elif k == "tool_toast_ms":
                out[k] = _clean_tool_toast_ms(v)
            else:
                out[k] = bool(v)
        out["version"] = 1
        DISPLAY_QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
        DISPLAY_QUALITY_PATH.write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# ------------------------------------- LV Auto-Endo advanced (shape/resolution)
LV_ENDO_PATH = SETTINGS_DIR / "lv_endo_params.json"

#: Auto-Endo build methods (方式) — what the Settings selector offers. The first
#: is the default. Order matches the Settings combo.
LV_ENDO_METHODS = ("hull_smooth", "hull", "hull_round", "polar", "convex3d")

#: Auto-Endo params exposed in Settings → LV Auto-Endo. The build METHOD (方式)
#: and the rarely touched per-method shape/resolution values live here (moved off
#: the Blood/Endo bar). Defaults are good for almost everyone.
_LV_ENDO_DEFAULTS = {
    "method": "hull_smooth",  # 方式: Auto-Endo build method (default 凸包滑)
    "close_mm": 5,         # 膨らみ/肉柱: per-method shape knob (bulge / round / bridge)
    "min_chord_mm": 5.0,   # 凸包滑: hull edge longer than this = a concavity to bulge
    "n_meridians": 240,    # 放射: number of radial directions
    "grid_mm": 0.7,        # mask sampling pitch (smaller = finer/slower)
    "step_mm": 0.45,       # display outline sampling pitch
    # LV Epi HU補正範囲: ± band (mm) around the Epi spline where the HU snap may
    # move the border (1.0–10.0, 0.5 steps; snapped on load/save). Also drawn as
    # the band on the long-axis pane while tracing.
    "epi_hu_range_mm": 5.0,           # (4.0 before 2026-12-23)
    # Epi境界設定断面数: long-axis planes traced for the Epi (one of
    # LV_EPI_PLANE_COUNTS; each plane gives 2 border lines).
    "epi_n_planes": 8,
}
LV_EPI_PLANE_COUNTS = (4, 6, 8, 10, 12, 16)
_LV_ENDO_RANGES = {       # (min, max) sanity clamps — numeric keys only
    "epi_n_planes": (4, 16),
    "epi_hu_range_mm": (1.0, 10.0),
    "close_mm": (1, 20),
    "min_chord_mm": (1.0, 30.0),
    "n_meridians": (60, 720),
    "grid_mm": (0.3, 2.0),
    "step_mm": (0.3, 1.5),
}


def load_lv_endo_params() -> dict:
    """Persisted Auto-Endo params, defaults for any missing/bad key."""
    out = dict(_LV_ENDO_DEFAULTS)
    try:
        data = json.loads(LV_ENDO_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            m = data.get("method")
            if isinstance(m, str) and m in LV_ENDO_METHODS:
                out["method"] = m
            for k, dv in _LV_ENDO_DEFAULTS.items():
                if k == "method":
                    continue
                v = data.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    lo, hi = _LV_ENDO_RANGES[k]
                    vv = max(lo, min(hi, v))
                    if k == "epi_hu_range_mm":
                        vv = round(vv * 2.0) / 2.0      # 0.5 mm steps
                    if k == "epi_n_planes" and int(vv) not in LV_EPI_PLANE_COUNTS:
                        vv = dv
                    out[k] = int(vv) if isinstance(dv, int) else float(vv)
    except (OSError, ValueError):
        pass
    return out


def lv_epi_n_planes() -> int:
    """Settings → 「Epi境界設定断面数」 (4/6/8/10/12/16, default 8)."""
    v = int(load_lv_endo_params().get("epi_n_planes", 8))
    return v if v in LV_EPI_PLANE_COUNTS else 8


_EPI_HU_RANGE_CACHE: list = [None, None]   # [mtime_ns, value]


def lv_epi_hu_range_mm() -> float:
    """Settings → 「LV Epi HU補正範囲」 (± mm). Cached on the settings file's
    mtime — the long-axis band is redrawn on every mouse move, so this must not
    re-parse the JSON each time; a Settings OK (file rewrite) is picked up."""
    try:
        mt = LV_ENDO_PATH.stat().st_mtime_ns
    except OSError:
        mt = -1
    if _EPI_HU_RANGE_CACHE[0] != mt or _EPI_HU_RANGE_CACHE[1] is None:
        _EPI_HU_RANGE_CACHE[0] = mt
        _EPI_HU_RANGE_CACHE[1] = float(
            load_lv_endo_params().get("epi_hu_range_mm",
                                      _LV_ENDO_DEFAULTS["epi_hu_range_mm"]))
    return _EPI_HU_RANGE_CACHE[1]


def save_lv_endo_params(params: dict) -> None:
    """Best-effort persist of the Auto-Endo params."""
    try:
        out = {}
        m = params.get("method", _LV_ENDO_DEFAULTS["method"])
        out["method"] = m if (isinstance(m, str) and m in LV_ENDO_METHODS) \
            else _LV_ENDO_DEFAULTS["method"]
        for k, dv in _LV_ENDO_DEFAULTS.items():
            if k == "method":
                continue
            v = params.get(k, dv)
            lo, hi = _LV_ENDO_RANGES[k]
            try:
                vv = max(lo, min(hi, float(v)))
            except (TypeError, ValueError):
                vv = dv
            if k == "epi_hu_range_mm":
                vv = round(vv * 2.0) / 2.0              # 0.5 mm steps
            if k == "epi_n_planes" and int(vv) not in LV_EPI_PLANE_COUNTS:
                vv = dv
            out[k] = int(vv) if isinstance(dv, int) else float(vv)
        out["version"] = 1
        LV_ENDO_PATH.parent.mkdir(parents=True, exist_ok=True)
        LV_ENDO_PATH.write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------- LV wall-thickness colour bands (壁厚)
LV_WALL_BANDS_PATH = SETTINGS_DIR / "lv_wall_bands.json"

#: Ascending thresholds (mm) that split the clinical wall-thickness colour map.
#: N thresholds → N+1 colour bands (thin→thick = red→green, auto-ramped in the
#: viewer). Any number of thresholds is allowed (more or fewer bands). Defaults
#: match the Measure-Compare gap bands (5 / 7 / 9 mm → red/orange/yellow/green).
_LV_WALL_DEFAULT_THRESHOLDS = [5.0, 7.0, 9.0]
_LV_WALL_RANGE = (0.5, 60.0)
_LV_WALL_MAX_THRESHOLDS = 11        # ≤ 12 bands — plenty, keeps the LUT sane


def _clean_thresholds(vals) -> list:
    """Sanitise a threshold list: numeric, in range, sorted, de-duplicated
    (min 0.1 mm apart), capped in count. Empty → the defaults."""
    out = []
    for v in (vals or []):
        try:
            if isinstance(v, bool):
                continue
            fv = max(_LV_WALL_RANGE[0], min(_LV_WALL_RANGE[1], float(v)))
        except (TypeError, ValueError):
            continue
        out.append(fv)
    out = sorted(out)
    dedup = []
    for v in out:
        if not dedup or v - dedup[-1] >= 0.1:
            dedup.append(round(v, 2))
    dedup = dedup[:_LV_WALL_MAX_THRESHOLDS]
    return dedup or list(_LV_WALL_DEFAULT_THRESHOLDS)


def load_lv_wall_bands() -> dict:
    """Persisted wall-thickness thresholds {'thresholds': [mm, …]} (ascending),
    defaults if missing/bad. N thresholds = N+1 colour bands."""
    thr = None
    try:
        data = json.loads(LV_WALL_BANDS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            thr = data.get("thresholds")
    except (OSError, ValueError):
        thr = None
    return {"thresholds": _clean_thresholds(thr)}


def save_lv_wall_bands(bands: dict) -> None:
    """Best-effort persist of the wall-thickness thresholds (any count)."""
    try:
        thr = _clean_thresholds((bands or {}).get("thresholds"))
        LV_WALL_BANDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        LV_WALL_BANDS_PATH.write_text(
            json.dumps({"thresholds": thr, "version": 1},
                       ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# ----------------------------------------------- live pane count (memory cap)
def _clamp_cap(mod: str, val) -> int:
    lo, hi = LIVE_CAPS_MIN[mod], LIVE_CAPS_MAX[mod]
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return LIVE_CAPS_DEFAULT[mod]


def load_live_caps() -> dict:
    """Return the per-modality 'live at once' caps {"CT": n, "XA": m},
    clamped to the allowed range, falling back to the defaults."""
    out = dict(LIVE_CAPS_DEFAULT)
    try:
        data = json.loads(LIVE_CAPS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k in LIVE_CAPS_DEFAULT:
                if k in data:
                    out[k] = _clamp_cap(k, data[k])
    except (OSError, ValueError):
        pass
    return out


def _read_live_caps_file() -> dict:
    try:
        data = json.loads(LIVE_CAPS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_live_caps_file(data: dict) -> None:
    try:
        LIVE_CAPS_PATH.parent.mkdir(parents=True, exist_ok=True)
        LIVE_CAPS_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def save_live_caps(caps: dict) -> None:
    """Best-effort persist of the live-pane caps (the memory budget in the
    same file is kept). A failed write must not break the session."""
    out = _read_live_caps_file()
    out.update({k: _clamp_cap(k, caps.get(k, out.get(k, LIVE_CAPS_DEFAULT[k])))
                for k in LIVE_CAPS_DEFAULT})
    out["version"] = 2
    _write_live_caps_file(out)


def load_mem_budget() -> tuple[bool, float]:
    """(auto, GB) of the live-image memory budget (core.mem_budget). Auto (the
    default) follows the PC's RAM; otherwise the user's GB, clamped."""
    from . import mem_budget as mb
    v = _read_live_caps_file().get("mem_budget_gb", "auto")
    if v in (None, "auto"):
        return True, mb.auto_budget_gb()
    return False, mb.clamp_budget_gb(v)


def save_mem_budget(auto: bool, gb: float) -> None:
    """Persist the memory budget: "auto" or the GB (clamped)."""
    from . import mem_budget as mb
    out = _read_live_caps_file()
    for k in LIVE_CAPS_DEFAULT:
        out.setdefault(k, LIVE_CAPS_DEFAULT[k])
    out["mem_budget_gb"] = "auto" if auto else mb.clamp_budget_gb(gb)
    out["version"] = 2
    _write_live_caps_file(out)


def mem_budget_bytes() -> int:
    """The live-image memory budget in bytes."""
    from . import mem_budget as mb
    return int(load_mem_budget()[1] * mb.GB)


# --------------------------------------- advanced angio/IVUS image quality
ADVANCED_QUALITY_PATH = SETTINGS_DIR / "advanced_quality.json"

#: Fine-grained enhancement parameters for the 2-D (XA / IVUS) viewer, tuned in
#: the "Advanced" quality dialog. Defaults reproduce the classic single-step
#: Denoise: denoise sigma 50, no sharpen, no CLAHE. CT is NOT affected.
_ADV_QUALITY_DEFAULTS = {"denoise": 50.0, "sharpen": 0.0, "clahe": 0.0}
_ADV_QUALITY_RANGE = {
    "denoise": (0.0, 150.0),     # bilateral colour sigma
    "sharpen": (0.0, 200.0),     # unsharp amount, %
    "clahe": (0.0, 4.0),         # CLAHE clip limit
}


def load_advanced_quality() -> dict:
    """Return the advanced XA/IVUS enhancement params, clamped, with defaults
    for any missing/unreadable key."""
    out = dict(_ADV_QUALITY_DEFAULTS)
    try:
        data = json.loads(ADVANCED_QUALITY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, (lo, hi) in _ADV_QUALITY_RANGE.items():
                if k in data:
                    try:
                        out[k] = max(lo, min(hi, float(data[k])))
                    except (TypeError, ValueError):
                        pass
    except (OSError, ValueError):
        pass
    return out


def save_advanced_quality(params: dict) -> None:
    """Best-effort persist of the advanced XA/IVUS enhancement params."""
    try:
        out = {}
        for k, (lo, hi) in _ADV_QUALITY_RANGE.items():
            try:
                out[k] = max(lo, min(hi, float(
                    params.get(k, _ADV_QUALITY_DEFAULTS[k]))))
            except (TypeError, ValueError):
                out[k] = _ADV_QUALITY_DEFAULTS[k]
        out["version"] = 1
        ADVANCED_QUALITY_PATH.parent.mkdir(parents=True, exist_ok=True)
        ADVANCED_QUALITY_PATH.write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


# ------------------------------------------------- CT HU colour map (global)
CT_COLORMAP_PATH = SETTINGS_DIR / "ct_colormap.json"

#: Factory-default HU colour bands (must match the viewers' _DEFAULT_BANDS).
#: Each band colours HU range [lo, hi]; "on" toggles it. Shared by every CT
#: pane and persisted, so a colour edit in one pane applies everywhere and
#: survives a restart.
CT_COLORMAP_DEFAULT_BANDS = [
    {"rgb": (1.0, 0.0, 0.0), "lo": -1000, "hi": 0,    "on": True},
    {"rgb": (1.0, 1.0, 0.0), "lo": 0,     "hi": 50,   "on": True},
    {"rgb": (0.0, 1.0, 0.0), "lo": 50,    "hi": 250,  "on": True},
    {"rgb": (0.0, 0.0, 1.0), "lo": 250,   "hi": 350,  "on": False},
    {"rgb": (1.0, 1.0, 1.0), "lo": 350,   "hi": 700,  "on": True},
    {"rgb": (1.0, 0.0, 1.0), "lo": 850,   "hi": 2000, "on": True},
]
CT_COLORMAP_DEFAULT_OPACITY = 0.25


def _sanitize_band(b):
    """Coerce one persisted band dict into the canonical shape, or None."""
    try:
        rgb = tuple(float(c) for c in b["rgb"])
        if len(rgb) != 3:
            return None
        return {"rgb": rgb, "lo": int(b["lo"]), "hi": int(b["hi"]),
                "on": bool(b["on"])}
    except (KeyError, TypeError, ValueError):
        return None


#: Default spatial colour-smoothing strength (mm) — a weak Gaussian on the
#: reslice before colour mapping so the band boundaries read as smooth curves
#: (like SSMView) instead of the voxel-grid staircase. 0 = off (crisp/blocky).
CT_COLOR_SMOOTH_MM_DEFAULT = 0.4
CT_COLOR_SMOOTH_MM_MAX = 2.0


def load_ct_colormap() -> dict:
    """Return the global CT colour map as {"bands": [...], "opacity": float,
    "smooth_mm": float}, falling back to the factory default when absent/
    unreadable. *smooth_mm* is the spatial Gaussian strength in mm applied to
    the colour reslice (0 = crisp; ~0.4 = a gentle default that de-jaggs the
    band boundaries)."""
    default = {"bands": [dict(b) for b in CT_COLORMAP_DEFAULT_BANDS],
               "opacity": CT_COLORMAP_DEFAULT_OPACITY,
               "smooth_mm": CT_COLOR_SMOOTH_MM_DEFAULT}
    try:
        data = json.loads(CT_COLORMAP_PATH.read_text(encoding="utf-8"))
        bands = [sb for sb in (_sanitize_band(b)
                               for b in data.get("bands", [])) if sb]
        if not bands:
            return default
        op = float(data.get("opacity", CT_COLORMAP_DEFAULT_OPACITY))
        try:
            sm = float(data.get("smooth_mm", CT_COLOR_SMOOTH_MM_DEFAULT))
        except (TypeError, ValueError):
            sm = CT_COLOR_SMOOTH_MM_DEFAULT
        return {"bands": bands, "opacity": max(0.0, min(1.0, op)),
                "smooth_mm": max(0.0, min(CT_COLOR_SMOOTH_MM_MAX, sm))}
    except (OSError, ValueError, TypeError):
        return default


def save_ct_colormap(bands, opacity, smooth_mm=CT_COLOR_SMOOTH_MM_DEFAULT) -> None:
    """Best-effort persist of the global CT colour map. A failed write must
    not break the session."""
    try:
        try:
            sm = max(0.0, min(CT_COLOR_SMOOTH_MM_MAX, float(smooth_mm)))
        except (TypeError, ValueError):
            sm = CT_COLOR_SMOOTH_MM_DEFAULT
        out = {"bands": [sb for sb in (_sanitize_band(b) for b in bands) if sb],
               "opacity": max(0.0, min(1.0, float(opacity))),
               "smooth_mm": sm,
               "version": 1}
        # store rgb as a list (JSON has no tuple)
        for b in out["bands"]:
            b["rgb"] = list(b["rgb"])
        CT_COLORMAP_PATH.parent.mkdir(parents=True, exist_ok=True)
        CT_COLORMAP_PATH.write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


# ----------------------------------------------------- anonymization profile
def load_anon_profile():
    """Return ``(tags, emptify_private)`` where *tags* is a list of
    ``(group, element)`` int pairs, or ``None`` when no profile is saved yet
    (caller then uses the built-in default)."""
    try:
        data = json.loads(ANON_PROFILE_PATH.read_text(encoding="utf-8"))
        tags = [(int(g), int(e)) for g, e in data.get("tags", [])]
        return tags, bool(data.get("emptify_private", True))
    except Exception:
        return None


def _clean_hex(v, fallback: str) -> str:
    """A '#rrggbb' string (lower-cased) or *fallback* when *v* is not one."""
    s = str(v or "").strip()
    if len(s) == 7 and s[0] == "#":
        try:
            int(s[1:], 16)
            return s.lower()
        except ValueError:
            pass
    return fallback


def load_coronary_params() -> dict:
    """Coronary Tree / Territory appearance params, merged over the defaults so a
    missing / partial / corrupt file still yields a complete, valid dict."""
    out = {
        "version": 1,
        "tube_diameter_mm": CORONARY_PARAMS_DEFAULT["tube_diameter_mm"],
        "tube_real_size": CORONARY_PARAMS_DEFAULT["tube_real_size"],
        "lm_ratio": CORONARY_PARAMS_DEFAULT["lm_ratio"],
        "halo_color": CORONARY_PARAMS_DEFAULT["halo_color"],
        "halo_opacity": CORONARY_PARAMS_DEFAULT["halo_opacity"],
        "territory_opacity": CORONARY_PARAMS_DEFAULT["territory_opacity"],
        "line_colors": dict(CORONARY_PARAMS_DEFAULT["line_colors"]),
        "target_colors": list(CORONARY_PARAMS_DEFAULT["target_colors"]),
        "cpr_ctrl_mm": CORONARY_PARAMS_DEFAULT["cpr_ctrl_mm"],
    }
    try:
        data = json.loads(CORONARY_PARAMS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if isinstance(data, dict):
        try:
            d = float(data.get("tube_diameter_mm", out["tube_diameter_mm"]))
            out["tube_diameter_mm"] = max(CORONARY_TUBE_MIN,
                                          min(CORONARY_TUBE_MAX, d))
        except (TypeError, ValueError):
            pass
        if isinstance(data.get("tube_real_size"), bool):
            out["tube_real_size"] = data["tube_real_size"]
        try:
            r = float(data.get("lm_ratio", out["lm_ratio"]))
            out["lm_ratio"] = max(CORONARY_LM_MIN, min(CORONARY_LM_MAX, r))
        except (TypeError, ValueError):
            pass
        out["halo_color"] = _clean_hex(data.get("halo_color"), out["halo_color"])
        try:
            o = float(data.get("halo_opacity", out["halo_opacity"]))
            out["halo_opacity"] = max(0.1, min(0.9, o))
        except (TypeError, ValueError):
            pass
        try:
            to = float(data.get("territory_opacity", out["territory_opacity"]))
            # 0.0 = fully transparent … 1.0 = opaque (the panel's 0–100% list).
            out["territory_opacity"] = max(0.0, min(1.0, to))
        except (TypeError, ValueError):
            pass
        lc = data.get("line_colors")
        if isinstance(lc, dict):
            for k in out["line_colors"]:
                v = lc.get(k)
                # The OLD shipped LM default (pale purple, read as grey) is
                # migrated to the new red default; a user-chosen colour stays.
                if k == "LM" and isinstance(v, str) \
                        and v.strip().lower() == _OLD_LM_DEFAULT:
                    v = None
                out["line_colors"][k] = _clean_hex(v, out["line_colors"][k])
        tc = data.get("target_colors")
        if isinstance(tc, list):
            for i in range(6):
                if i < len(tc):
                    out["target_colors"][i] = _clean_hex(
                        tc[i], out["target_colors"][i])
        if "cpr_ctrl_mm" in data:
            out["cpr_ctrl_mm"] = _clean_cpr_ctrl_mm(data.get("cpr_ctrl_mm"))
    return out


def save_coronary_params(params: dict) -> None:
    """Best-effort persist of the coronary appearance params (sanitised)."""
    try:
        p = params or {}
        merged = load_coronary_params()          # start from a clean/clamped base
        for k in ("tube_diameter_mm", "tube_real_size", "lm_ratio",
                  "halo_color",
                  "halo_opacity", "territory_opacity", "line_colors",
                  "target_colors", "cpr_ctrl_mm"):
            if k in p:
                merged[k] = p[k]
        # Re-sanitise through load-shaped clamping by round-tripping the fields.
        clean = {
            "version": 1,
            "tube_diameter_mm": max(CORONARY_TUBE_MIN, min(
                CORONARY_TUBE_MAX, float(merged["tube_diameter_mm"]))),
            "tube_real_size": bool(merged.get("tube_real_size", True)),
            "lm_ratio": max(CORONARY_LM_MIN, min(
                CORONARY_LM_MAX, float(merged["lm_ratio"]))),
            "halo_color": _clean_hex(merged["halo_color"],
                                     CORONARY_PARAMS_DEFAULT["halo_color"]),
            "halo_opacity": max(0.1, min(0.9, float(merged["halo_opacity"]))),
            "territory_opacity": max(0.0, min(1.0,
                                             float(merged["territory_opacity"]))),
            "line_colors": {
                k: _clean_hex((merged.get("line_colors") or {}).get(k),
                              CORONARY_PARAMS_DEFAULT["line_colors"][k])
                for k in CORONARY_PARAMS_DEFAULT["line_colors"]},
            "target_colors": [
                _clean_hex((merged.get("target_colors") or [None] * 6)[i]
                           if i < len(merged.get("target_colors") or []) else None,
                           CORONARY_PARAMS_DEFAULT["target_colors"][i])
                for i in range(6)],
            "cpr_ctrl_mm": _clean_cpr_ctrl_mm(merged.get("cpr_ctrl_mm")),
        }
        CORONARY_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        CORONARY_PARAMS_PATH.write_text(
            json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


def load_mouse_grid() -> dict:
    """Mouse-operation grid prefs {'on', 'layout'[9], 'reveal_ms', 'display_ms'},
    merged over the defaults so a missing / partial / corrupt file is still valid.
    Legacy play/seek layouts are migrated to playseek; an invalid layout falls
    back to the default."""
    out = {"on": bool(MOUSE_GRID_DEFAULT["on"]),
           "layout": list(MOUSE_GRID_DEFAULT["layout"]),
           "reveal_ms": MOUSE_GRID_REVEAL_MS_DEFAULT,
           "display_ms": MOUSE_GRID_DISPLAY_MS_DEFAULT,
           "lines": MOUSE_GRID_LINES_DEFAULT}
    try:
        data = json.loads(MOUSE_GRID_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if isinstance(data, dict):
        out["on"] = bool(data.get("on", out["on"]))
        lay = data.get("layout")
        if isinstance(lay, (list, tuple)):
            lay = _migrate_grid_layout(lay)          # play/seek → playseek
            # An un-customised previous default is bumped to the current default
            # (so the new 回転 cell lands top-middle for existing users).
            if list(lay) == _MOUSE_GRID_PREV_DEFAULT:
                lay = list(MOUSE_GRID_DEFAULT["layout"])
            if _valid_grid_layout(lay):
                out["layout"] = list(lay)
        if "reveal_ms" in data:
            out["reveal_ms"] = _clamp_reveal_ms(data.get("reveal_ms"))
        if "display_ms" in data:
            out["display_ms"] = _clamp_display_ms(data.get("display_ms"))
        if "lines" in data:
            out["lines"] = bool(data.get("lines"))
    return out


def save_mouse_grid(prefs: dict) -> None:
    """Best-effort persist of the mouse-grid prefs (sanitised: a bad layout is
    replaced by the default)."""
    try:
        p = prefs or {}
        lay = _migrate_grid_layout(p.get("layout") or [])
        if not _valid_grid_layout(lay):
            lay = list(MOUSE_GRID_DEFAULT["layout"])
        MOUSE_GRID_PATH.parent.mkdir(parents=True, exist_ok=True)
        MOUSE_GRID_PATH.write_text(
            json.dumps({"on": bool(p.get("on", False)),
                        "layout": [str(k) for k in lay],
                        "reveal_ms": _clamp_reveal_ms(
                            p.get("reveal_ms", MOUSE_GRID_REVEAL_MS_DEFAULT)),
                        "display_ms": _clamp_display_ms(
                            p.get("display_ms", MOUSE_GRID_DISPLAY_MS_DEFAULT)),
                        "lines": bool(p.get("lines", MOUSE_GRID_LINES_DEFAULT)),
                        "version": 1},
                       ensure_ascii=False, indent=2), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass


def save_anon_profile(tags, emptify_private: bool) -> None:
    """Best-effort persist of the anonymization profile."""
    try:
        ANON_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "tags": [[int(g), int(e)] for g, e in tags],
            "emptify_private": bool(emptify_private),
        }
        ANON_PROFILE_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass


# ------------------------------------------- whole-settings Export / Import
#: The settings files carried by the Settings dialog's Export / Import (one
#: bundle file → the same settings on another PC). ivus_color.json is left out
#: on purpose: it is keyed by SeriesInstanceUID (per-case data, not a pref).
SETTINGS_BUNDLE_FILES = (
    TAG_CONDITIONS_PATH, EXPORT_FIELDS_PATH, ANON_PROFILE_PATH,
    DISPLAY_QUALITY_PATH, ADVANCED_QUALITY_PATH, LANGUAGE_PATH,
    DICOMFOLDER_SORT_PATH, DICOMFOLDER_OPTIONS_PATH, LIVE_CAPS_PATH,
    CT_COLORMAP_PATH, CORONARY_PARAMS_PATH, MOUSE_GRID_PATH,
    LV_ENDO_PATH, LV_WALL_BANDS_PATH, STARTUP_DISPLAY_PATH,
)
SETTINGS_BUNDLE_FORMAT = "Multi-DicomViewer settings"
SETTINGS_BUNDLE_DEFAULT_NAME = "Settings.txt"


def snapshot_settings() -> dict:
    """Raw bytes of every bundled settings file (None = absent), so a caller
    can save temporarily and put everything back with restore_settings."""
    snap = {}
    for p in SETTINGS_BUNDLE_FILES:
        try:
            snap[p] = p.read_bytes()
        except OSError:
            snap[p] = None
    return snap


def restore_settings(snap: dict) -> None:
    """Put back a snapshot_settings() result (absent files are removed)."""
    for p, data in snap.items():
        try:
            if data is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(data)
        except OSError:
            pass


def export_settings_bundle(path: str) -> int:
    """Write every bundled settings file into ONE file at *path* (JSON text).
    A file not saved yet is recorded as null, so importing it resets that
    setting to the default. Returns how many files had saved content."""
    from datetime import datetime
    files = {}
    for p in SETTINGS_BUNDLE_FILES:
        try:
            files[p.name] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            files[p.name] = None
    payload = {
        "format": SETTINGS_BUNDLE_FORMAT,
        "version": 1,
        "exported": datetime.now().isoformat(timespec="seconds"),
        "settings": files,
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    return sum(1 for v in files.values() if v is not None)


def import_settings_bundle(path: str) -> int:
    """Replace the local settings with those in the bundle at *path*. Raises
    ValueError (or OSError) on a file that is not a settings bundle, BEFORE
    anything is written. Returns how many settings files were written."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != SETTINGS_BUNDLE_FORMAT \
            or not isinstance(data.get("settings"), dict):
        raise ValueError("not a Multi-DicomViewer settings file")
    files = data["settings"]
    known = {p.name: p for p in SETTINGS_BUNDLE_FILES}
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for name, body in files.items():
        p = known.get(name)
        if p is None:                       # unknown entry (newer app) — skip
            continue
        if body is None:                    # unset on the source PC → default
            p.unlink(missing_ok=True)
            continue
        p.write_text(json.dumps(body, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        n += 1
    return n
