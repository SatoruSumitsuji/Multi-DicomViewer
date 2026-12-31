"""Coronary Tree panel — a dockable list of the coronary centrelines that make
up a CT Territory analysis, shown as their parent/child branch tree.

Like the Case Presentation panel it is a :class:`SnapDock`, so it can FLOAT or
dock into the left Studies frame (tabbed with Studies / Case Presentation). One
instance is kept by the shell. The panel owns the ``CoronaryTree`` model; the CT
viewer registers vessels into it (roots LM / LAD / LCX / RCA, or snapped
branches) and reads back the selection / visibility to draw the overlays. This
first increment covers the model, the tree view, edit actions (rename /
re-parent / delete) and ``.corotree.json`` save / load; the viewer wiring and
the on-image overlay follow.
"""
from __future__ import annotations

import json
import os
import traceback

import numpy as np

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPalette
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from multi_dicomviewer.core import full_lv as full_lv_mod
from multi_dicomviewer.core import settings as settings_mod
from multi_dicomviewer.core import territory_file as territory_file_mod
from multi_dicomviewer.core.centerline import CenterLine
from multi_dicomviewer.core.coronary_territory import (
    ROOT_ROLES, SEED_GROUPS, CoronaryTree, format_territory_report,
    seed_group_common, seed_group_of, short_vessel_name)
from multi_dicomviewer.core.lv_function import LVFunction
from multi_dicomviewer.i18n import t
from multi_dicomviewer.ui.snap_dock import SnapDock

#: 「元ファイルごと削除」 moves CPR files into this sub-folder beside them (kept
#: so a mistake can be undone by hand). The app never reads anything in it.
DELETED_DIR_NAME = "_deleted"


def in_deleted_dir(p) -> bool:
    """True when *p* lies inside a DELETED_DIR_NAME folder (at any depth, any
    case) — such files are never loaded or listed (user 2026-11-26: deleted
    CPR lines came back)."""
    try:
        parts = os.path.abspath(str(p)).replace("\\", "/").split("/")
    except (TypeError, ValueError):
        return False
    return any(x.lower() == DELETED_DIR_NAME for x in parts[:-1])


def is_deleted_dir_name(name) -> bool:
    return str(name).lower() == DELETED_DIR_NAME

#: One colour per root trunk; branches inherit their root's colour. Soft/pale
#: tones so the lines read on a grey CT: LAD pale blue, LCX pale yellow, RCA pale
#: green, LM red (the left main — the most important trunk, so it stands out;
#: the old pale purple read as grey). Legacy LM-LAD/LM-LCX keys alias to
#: LAD/LCX so an old tree still colours before it is normalised.
ROOT_COLORS = {
    "LM":  "#e53935",       # red (was pale purple #b4a7d6)
    "LAD": "#6fa8dc",       # pale blue
    "LCX": "#bf9000",       # dark(er) yellow — readable on a light panel
    "RCA": "#93c47d",       # pale green
    "LM-LAD": "#6fa8dc", "LM-LCX": "#bf9000",   # legacy aliases
}
#: Perfusion-territory fill colours (RGBA 0-1) matching the tree colours but PALE
#: (a translucent wash over the myocardium): LAD blue, LCX yellow, RCA green, and
#: a set Target's distal territory in red on top. Labels 1..4 in that order.
TERRITORY_FILLS = [
    (0.36, 0.58, 0.94, 0.30),    # 1 LAD  — blue (light wash so coronaries show)
    (1.00, 0.85, 0.40, 0.28),    # 2 LCX  — yellow
    (0.58, 0.77, 0.49, 0.28),    # 3 RCA  — green
    (0.918, 0.50, 0.50, 0.42),   # 4 Target territory — red
]
#: Coronary Tree tab buttons: LEFT-aligned text (Mac centred some of them, so a
#: button squeezed in a narrow dock showed only the middle of its label).
_BTN_CSS = "padding: 2px 6px; text-align: left;"
#: 接続 / 保存 stand out with an outline (user 2026-11-30): 保存 in the
#: app's Save colour (the CPR / LV Save buttons), 接続 in orange
_SAVE_OUTLINE_CSS = ("QPushButton{border:2px solid #7b3fa0;border-radius:3px;"
                     "padding:1px 6px;text-align:left;}")
#: 保存 (.corotree.json) — the purple outline of the LV/Coronary/Territory
#: tab's save buttons (moved here, user 2026-12-03)
_SAVE_OUTLINE_CSS = ("QPushButton{border:2px solid #7b3fa0;"
                     "border-radius:3px;padding:1px 6px;text-align:left;}"
                     "QPushButton:disabled{color:#a8a8a8;"
                     "border-color:#d0c0dc;}")
_CONNECT_OUTLINE_CSS = ("QPushButton{border:2px solid #e08a00;"
                        "border-radius:3px;padding:1px 6px;text-align:left;}")
#: Clinical display order for root trunks — LM first (not alphabetical).
_ROOT_ORDER = {"LM": 0, "LAD": 1, "LCX": 2, "RCA": 3}
#: Root role → territory label. LM now has its OWN label/colour (was 0 = the
#: transparent "LM stub / unassigned", so the LM-supplied septal base showed
#: uncoloured). Targets shift to 5..10 to make room (see _territory_systems_full).
_ROLE_TERR_LABEL = {"LAD": 1, "LCX": 2, "RCA": 3, "LM": 4}
#: Target-territory fill alpha (kept when the user changes the colour).
_TARGET_ALPHA = 0.42
#: A small palette for the Target-territory colour — distinct from the base
#: LAD-blue / LCX-yellow / RCA-green so a target still stands out. "その他…" opens
#: a full colour picker.
TARGET_COLOR_CHOICES = [
    ("赤", "#e06666"),
    ("橙", "#f6b26b"),
    ("桃", "#e78ac3"),
    ("紫", "#9b59b6"),
    ("白", "#f2f2f2"),
]
#: Reserved for the (future-phase) perfusion-territory overlay — pale red.
TARGET_COLOR = "#ea9999"
_UID_ROLE = Qt.ItemDataRole.UserRole          # vessel vid on an item (None on a group)
_CTUID_ROLE = Qt.ItemDataRole.UserRole + 1    # source-CT UID on every item
_GRP_ROLE = Qt.ItemDataRole.UserRole + 2      # CT-group header → its UID
#: a 「未接続」 Draw Point group header → "LAD" / "LCX" / "RCA" / "-" (なし)
_SGRP_ROLE = Qt.ItemDataRole.UserRole + 3
#: Centreline resample step (mm) when rebuilding a .cpr.json's control points —
#: dense enough for a coronary vessel; territory granularity, not correctness.
_CPR_STEP_MM = 0.5
#: 接続 (auto-connect) snap tolerance: a branch endpoint within this distance of
#: an existing vessel attaches to it. Was 3 mm; widened to 5 mm per user request;
#: 3 mm again (user 2026-12-19: ONE limit — the 接続 button, the automatic 接続
#: after AutoTrack / ManualTrack and ManualTrack's first-point check alike).
_CONNECT_TOL_MM = 3.0
CONNECT_TOL_MM = _CONNECT_TOL_MM

#: Vessel list columns: Vessel, Role, Excl., Branches, AutoTrace, FinTrace,
#: Myocardium. Excl. (除外) = a checkbox: that line is left out of the
#: Territory (user 2026-11-19 — RCA #1-3, an LM without real side branches).
#: Every column but Vessel can be folded to a narrow "×" (header ×). The
#: Vessel column is the line's name (名前を変更 renames the serial 01, 02 …);
#: ファイル名更新 names the files <name> + the tree's ONE FixName (row 2).
# (the AutoTrace column is gone — user 2026-11-25: FinTrace ◯ / × now
# says whether 側枝抽出 reached the branch point)
_C_NAME, _C_ROLE, _C_EXCL, _C_BR, _C_FIN, _C_MYO = range(6)
_N_COLS = 6
_COL_DEFAULT_W = {_C_ROLE: 76, _C_EXCL: 64, _C_BR: 76,
                  _C_FIN: 84, _C_MYO: 120}
#: columns not shown (user 2026-11-30: 種類 removed — 自動延長 / 中心点補正
#: go by 状況 alone); the index is kept so the other columns stay put
_HIDDEN_COLS = (_C_BR,)
#: AutoTrace / FinTrace cell marks
_MARK_YES, _MARK_NO = "◯", "×"
#: 状況 △ (user 2026-12-03): extended by 一括自動延長, not checked yet
_MARK_AUTO = "△"


class _VesselList(QTreeWidget):
    """The vessel list: a left-click selects as usual; a RIGHT-click only
    opens the menu — the selection stays as it is (user 2026-12-03)."""

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.RightButton:
            e.accept()
            return
        super().mousePressEvent(e)
#: ui_state key of the folded columns (v2: FinTrace inserted → indices moved)
_FOLD_KEY = "corotree_folded_cols5"   # v5: AutoTrace removed
_COL_FOLDED_W = 20
_X_W = 14                                     # the "×" hit area at a header's right


class _XHeader(QHeaderView):
    """Vessel-list header: each column but the first carries a "×" at its right
    edge. Clicking it folds the column to a narrow "×"-only column (to see the
    columns needed now in the narrow panel); clicking that "×" unfolds it."""

    toggled = pyqtSignal(int)
    #: a "+" left of a column's "×" (none at present)
    plusClicked = pyqtSignal(int)
    #: columns that carry the "+" (only while unfolded)
    PLUS_COLS = ()

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.folded: set = set()
        self.setSectionsClickable(True)
        self.setMinimumSectionSize(_COL_FOLDED_W)   # allow the narrow "×" column

    def _x_rect(self, idx):
        from PyQt6.QtCore import QRect
        x = self.sectionViewportPosition(idx)
        w = self.sectionSize(idx)
        if idx in self.folded:
            return QRect(x, 0, w, self.height())
        return QRect(x + w - _X_W - 2, 0, _X_W, self.height())

    def _plus_rect(self, idx):
        """The "+" hit area just left of the "×" (None when not offered)."""
        if idx not in self.PLUS_COLS or idx in self.folded:
            return None
        from PyQt6.QtCore import QRect
        xr = self._x_rect(idx)
        return QRect(xr.left() - _X_W - 1, 0, _X_W, self.height())

    def paintSection(self, painter, rect, idx):
        painter.save()
        super().paintSection(painter, rect, idx)
        painter.restore()
        if idx == _C_NAME:
            return
        from PyQt6.QtCore import QRect
        if idx in self.PLUS_COLS and idx not in self.folded:
            pr = QRect(rect.right() - 2 * _X_W - 2, rect.top(), _X_W,
                       rect.height())
            painter.save()
            painter.setPen(QColor("#1a5fb4"))
            f = painter.font()
            f.setBold(True)
            painter.setFont(f)
            painter.drawText(pr, int(Qt.AlignmentFlag.AlignCenter), "+")
            painter.restore()
        if idx in self.folded:
            r = rect
        else:
            r = QRect(rect.right() - _X_W - 1, rect.top(), _X_W, rect.height())
        painter.save()
        painter.setPen(QColor("#b00000"))
        f = painter.font()
        f.setBold(True)
        painter.setFont(f)
        painter.drawText(r, int(Qt.AlignmentFlag.AlignCenter), "×")
        painter.restore()

    def mousePressEvent(self, e):
        idx = self.logicalIndexAt(e.position().toPoint())
        if (idx > _C_NAME and e.button() == Qt.MouseButton.LeftButton
                and self._x_rect(idx).contains(e.position().toPoint())):
            self.toggled.emit(idx)
            return
        pr = self._plus_rect(idx) if idx > _C_NAME else None
        if (pr is not None and e.button() == Qt.MouseButton.LeftButton
                and pr.contains(e.position().toPoint())):
            self.plusClicked.emit(idx)
            return
        super().mousePressEvent(e)


def _col_delegate_cls():
    from PyQt6.QtWidgets import QStyledItemDelegate

    class _ColDelegate(QStyledItemDelegate):
        """No cell is typed into, except the Vessel name of the row being
        renamed (名前を変更 → edited in place, user 2026-11-19); the FixName is
        the row-2 field. The typed name goes to *on_commit*, not the model."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.edit_vid = ""           # the row allowed to be edited
            self.on_commit = None        # callback(vid, text)

        def createEditor(self, parent, option, index):
            from PyQt6.QtWidgets import QLineEdit
            if (not self.edit_vid or index.column() != _C_NAME
                    or index.siblingAtColumn(0).data(_UID_ROLE)
                    != self.edit_vid):
                return None
            return QLineEdit(parent)

        def setModelData(self, editor, model, index):
            vid = index.siblingAtColumn(0).data(_UID_ROLE)
            if self.on_commit is not None and vid:
                self.on_commit(vid, editor.text())

        def paint(self, painter, option, index):
            """A selected row reads at a glance (user 2026-12-01: the light
            grey + thin pale-blue bar was hard to see): a darker blue-grey
            background across the row and a near-black bar, wider, at the
            very left (also under the fold / indent area)."""
            from PyQt6.QtCore import QRect
            from PyQt6.QtWidgets import QStyle, QStyleOptionViewItem
            if not (option.state & QStyle.StateFlag.State_Selected):
                self._paint_cell(painter, option, index)
                return
            r = option.rect
            painter.save()
            painter.setClipping(False)
            bg = QColor(_SEL_BG)
            painter.fillRect(r, bg)
            if index.column() == 0:
                left = QRect(0, r.top(), max(0, r.left()), r.height())
                if left.width() > 0:
                    painter.fillRect(left, bg)   # the fold / indent area
                painter.fillRect(QRect(0, r.top(), _SEL_BAR_W, r.height()),
                                 QColor(_SEL_BAR))
            painter.restore()
            opt = QStyleOptionViewItem(option)
            opt.state &= ~QStyle.StateFlag.State_Selected   # (our colours)
            self._paint_cell(painter, opt, index)

        # 除外 / Excl.: the check box CENTRED in its cell, under the column
        # title (user 2026-12-03: Qt puts it at the cell's left edge)
        @staticmethod
        def _check_rect(option):
            from PyQt6.QtCore import QRect
            from PyQt6.QtWidgets import QApplication, QStyle
            wd = option.widget
            st = wd.style() if wd is not None else QApplication.style()
            cw = st.pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth,
                                option, wd)
            ch = st.pixelMetric(QStyle.PixelMetric.PM_IndicatorHeight,
                                option, wd)
            r = option.rect
            return QRect(r.x() + (r.width() - cw) // 2,
                         r.y() + (r.height() - ch) // 2, cw, ch)

        def _paint_cell(self, painter, option, index):
            if index.column() != _C_EXCL:
                super().paint(painter, option, index)
                return
            from PyQt6.QtWidgets import (QApplication, QStyle,
                                         QStyleOptionViewItem)
            o = QStyleOptionViewItem(option)
            self.initStyleOption(o, index)
            on = o.checkState == Qt.CheckState.Checked
            has = bool(o.features & QStyleOptionViewItem.ViewItemFeature
                       .HasCheckIndicator)
            o.features &= ~QStyleOptionViewItem.ViewItemFeature \
                .HasCheckIndicator
            wd = option.widget
            st = wd.style() if wd is not None else QApplication.style()
            st.drawControl(QStyle.ControlElement.CE_ItemViewItem, o, painter,
                           wd)
            if not has:
                return
            c = QStyleOptionViewItem(option)
            c.rect = self._check_rect(option)
            c.state = (c.state & ~QStyle.StateFlag.State_HasFocus) | (
                QStyle.StateFlag.State_On if on
                else QStyle.StateFlag.State_Off)
            st.drawPrimitive(QStyle.PrimitiveElement
                             .PE_IndicatorItemViewItemCheck, c, painter, wd)

        def editorEvent(self, event, model, option, index):
            if index.column() != _C_EXCL:
                return super().editorEvent(event, model, option, index)
            from PyQt6.QtCore import QEvent
            et = event.type()
            if et not in (QEvent.Type.MouseButtonPress,
                          QEvent.Type.MouseButtonRelease,
                          QEvent.Type.MouseButtonDblClick):
                return super().editorEvent(event, model, option, index)
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            if not (index.flags() & Qt.ItemFlag.ItemIsUserCheckable) \
                    or not (index.flags() & Qt.ItemFlag.ItemIsEnabled):
                return False
            if not self._check_rect(option).contains(
                    event.position().toPoint()):
                return False                     # (the old left-edge spot)
            if et == QEvent.Type.MouseButtonRelease:
                cur = index.data(Qt.ItemDataRole.CheckStateRole)
                cur = int(getattr(cur, "value", cur) or 0)
                new = (Qt.CheckState.Unchecked if cur == 2
                       else Qt.CheckState.Checked)
                model.setData(index, new, Qt.ItemDataRole.CheckStateRole)
            return True
    return _ColDelegate


#: the vessel list's selected row (user 2026-12-01: easy to see)
_SEL_BG = "#c3d3e8"
_SEL_BAR = "#1b2733"
_SEL_BAR_W = 5


class CoronaryTreeWindow(SnapDock):
    """Dockable coronary-tree list. Float or dock into the left Studies frame."""

    #: a vessel row was selected (vessel id, or "" when cleared)
    vesselSelected = pyqtSignal(str)
    #: a vessel's centreline visibility was toggled (vessel id, on)
    visibilityChanged = pyqtSignal(str, bool)
    #: the tree changed (add / delete / re-parent / load / clear / connect)
    treeChanged = pyqtSignal()

    # ---- per-source-CT bundle plumbing --------------------------------------
    def _bundle(self, uid=None):
        """State bundle for a CT UID (the ACTIVE one by default); created lazily."""
        uid = self._active_uid if uid is None else (uid or "")
        b = self._by_uid.get(uid)
        if b is None:
            b = {"tree": CoronaryTree(), "hidden": set(), "targets": [],
                 "full_lv": None, "full_lv_path": "", "territory": None,
                 "myo_ml": None, "ct_dir": "", "last_path": None,
                 "terr_path": "", "label": "", "visible": True,
                 "series": {}, "paths": {}}   # paths: vid → its .cpr.json file
            self._by_uid[uid] = b
        return b

    def _use_uid(self, uid, ct_dir=None, label=None, series=None):
        """Make *uid* the ACTIVE CT (its bundle then backs _tree/_hidden/…).
        *series* = the .cpr.json's embedded meta (patient/date/series_number) kept
        for the group label when the CT isn't loaded for a live lookup."""
        uid = uid or ""
        # CONSOLIDATE per BASE UID. A CT re-opened several times (every Territory ⇄
        # LVモード / CoronaryTreeモード switch re-opens it) can surface under slightly
        # different SeriesUID strings ("…", "…#2"), and the tree vs the FullLv may
        # each carry their own variant. Without this, a second variant spawns a NEW,
        # EMPTY bundle, so the tree and the FullLv split across two bundles: dropping
        # FullLv.json in CoronaryTreeモード then landed on the empty one (has_tree
        # False) → the editable LV showed instead of Territory. Reuse the FIRST bundle
        # whose base matches so a CT's tree + FullLv always share ONE bundle.
        if uid:
            base = uid.split("#", 1)[0]
            for existing in self._by_uid:
                if existing == uid or existing.split("#", 1)[0] == base:
                    uid = existing
                    break
        self._active_uid = uid
        b = self._bundle()
        if ct_dir:
            b["ct_dir"] = ct_dir
        if label:
            b["label"] = label
        if series:
            # keep any non-empty fields (don't let a later meta-less load wipe them)
            for k, v in series.items():
                if v not in (None, ""):
                    b["series"][k] = v
        return b

    def _uid_label(self, uid, series=None):
        """CT-group label = 検査日(8桁) / 症例 / シリーズ番号 (study date / patient /
        Se#), built ONLY from the .corotree.json's own embedded *series* meta. If
        all three are present → just those; if any is missing → append the source
        UID; if none → the UID alone.

        By design the label is NOT enriched from the live CT or an associated
        FullLv / other file: a row that still shows a bare UID is the SIGNAL that
        this is an OLD corotree.json with no embedded 症例/検査日/Se# — i.e. re-save
        it to fix the name. Backfilling from elsewhere would hide that signal
        (user request, 2026-10-21). The meta is embedded at SAVE time (_write_to
        pulls it from the live CT then), so a freshly saved tree labels correctly
        on its own."""
        emb = series or {}

        def pick(*keys):
            for k in keys:
                v = emb.get(k)
                if v not in (None, ""):
                    return str(v).strip()
            return ""

        name = pick("patient", "patient_id")
        date = pick("date", "study_date")                   # 8-digit, no dashes
        sn = pick("series_number")
        se = f"Se{sn}" if sn else ""
        # Display order per request: 日付 → 症例名 → シリーズ番号 (so a glance tells
        # which source data a dataset derives from). Same order in the LV tab.
        parts = [p for p in (date, name, se) if p]
        short = (uid[:16] + "…") if uid and len(uid) > 16 else uid
        if len(parts) == 3:                                 # all present → no ID
            return "CT: " + " ".join(parts)
        if parts:                                           # some missing → + ID
            return "CT: " + " ".join(parts) + " / " \
                + (short or t("(ID不明)"))
        return "CT: " + (short or t("(未指定)"))             # nothing → ID only

    # The rest of the panel keeps its single-tree code; these properties point it
    # at the ACTIVE CT's bundle. _populate / overlay iterate self._by_uid directly.
    @property
    def _tree(self): return self._bundle()["tree"]
    @_tree.setter
    def _tree(self, v): self._bundle()["tree"] = v

    @property
    def _hidden(self): return self._bundle()["hidden"]
    @_hidden.setter
    def _hidden(self, v): self._bundle()["hidden"] = v

    @property
    def _targets(self): return self._bundle()["targets"]
    @_targets.setter
    def _targets(self, v): self._bundle()["targets"] = v

    @property
    def _full_lv_data(self): return self._bundle()["full_lv"]
    @_full_lv_data.setter
    def _full_lv_data(self, v):
        b = self._bundle()
        b["full_lv"] = v
        if v is not None:
            self._unloaded(b).discard("full")    # a FullLv load shows it again

    @property
    def _full_lv_path(self): return self._bundle().get("full_lv_path", "")
    @_full_lv_path.setter
    def _full_lv_path(self, v): self._bundle()["full_lv_path"] = v or ""

    @property
    def _territory(self): return self._bundle()["territory"]
    @_territory.setter
    def _territory(self, v):
        b = self._bundle()
        b["territory"] = v
        if v is not None:
            self._unloaded(b).discard("terr")    # a load / Calc shows it again

    @property
    def _myo_ml(self): return self._bundle()["myo_ml"]
    @_myo_ml.setter
    def _myo_ml(self, v): self._bundle()["myo_ml"] = v

    @property
    def _ct_dir(self): return self._bundle()["ct_dir"]
    @_ct_dir.setter
    def _ct_dir(self, v): self._bundle()["ct_dir"] = v

    @property
    def _last_path(self): return self._bundle()["last_path"]
    @_last_path.setter
    def _last_path(self, v):
        b = self._bundle()
        b["last_path"] = v
        if v:
            self._unloaded(b).discard("tree")    # a load / save shows it again
        # Every load / save sets the path: the tree as it is NOW is the file's
        # content → the baseline for the 「変更あり・未保存」 readout.
        try:
            b["coro_base"] = self._tree_sig(b.get("tree"))
        except Exception:                                # noqa: BLE001
            b["coro_base"] = None
        b["coro_cur"] = b["coro_base"]

    @staticmethod
    def _tree_sig(tree):
        """The SAVED content of *tree* (what .corotree.json holds) as a string —
        display-only state (hidden vessels, selection) is not part of it."""
        if tree is None:
            return None
        return json.dumps(tree.to_json().get("vessels") or [],
                          sort_keys=True, ensure_ascii=False)

    def _tree_changed_mark(self) -> None:
        """treeChanged → the active tree's current signature is stale."""
        try:
            self._bundle()["coro_cur"] = None
        except Exception:                                # noqa: BLE001
            pass

    def corotree_dirty_for_series(self, series_uid: str) -> bool:
        """True when *series_uid*'s tree was changed since its .corotree.json
        was loaded / saved (unsaved edits)."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if not b or b.get("coro_base") is None:
            return False
        cur = b.get("coro_cur")
        if cur is None:
            try:
                cur = self._tree_sig(b.get("tree"))
            except Exception:                            # noqa: BLE001
                return False
            b["coro_cur"] = cur
        return cur != b["coro_base"]

    def _terr_sig(self):
        """Territory settings saved in .territory.json besides the two links."""
        return json.dumps(
            {"targets": [{"vid": tg.get("vid"), "idx": int(tg.get("idx", 0)),
                          "hidden": bool(tg.get("hidden", False)),
                          "name": str(tg.get("name", "") or "")}
                         for tg in (self._targets or []) if tg.get("vid")],
             "alpha": round(float(getattr(self, "_terr_alpha", 0.45)), 3),
             "shown": bool(getattr(self, "_targets_shown", True))},
            sort_keys=True)

    def territory_changed_for_series(self, series_uid: str) -> bool:
        """True when the Targets / opacity differ from the loaded / saved
        .territory.json (the tree / FullLv sides are checked separately)."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if not b or not b.get("terr_path") or b.get("terr_base") is None:
            return False
        if u != self._active_uid:
            return False                 # Targets live on the active bundle only
        try:
            return self._terr_sig() != b["terr_base"]
        except Exception:                                # noqa: BLE001
            return False

    @property
    def _ct_uid(self): return self._active_uid
    @_ct_uid.setter
    def _ct_uid(self, v): self._use_uid(v)

    def __init__(self, shell):
        super().__init__(t("Coronary Tree"))
        self._shell = shell
        # Per-source-CT state: each 3-D CT gets its OWN CoronaryTree + Territory,
        # keyed by its series UID, so two CTs' CPRs never merge. `_tree`, `_hidden`,
        # `_targets`, `_full_lv_data`, `_territory`, `_myo_ml`, `_ct_dir`,
        # `_last_path` are PROPERTIES onto the ACTIVE CT's bundle (see below).
        self._by_uid: dict[str, dict] = {}
        self._active_uid: str = ""          # the CT currently being worked on
        self._building = False
        self._overlay_on: bool = False      # ツリー表示 toggle (off until pressed)
        # FullLv display toggles — INDEPENDENT of the tree overlay and of each
        # other, so the loaded .FullLv data stays put while its two visuals are
        # shown/hidden on demand. Default ON: loading a FullLv is a request to see
        # it (territory auto-shows on compute; the viewer draws Epi/Endo borders).
        self._territory_on: bool = True     # 領域色 (perfusion-territory tint)
        self._lv_borders_on: bool = True    # 境界線 (Epi/Endo boundary traces)
        #: Territory fill opacity (領域色透過度), adjustable from the panel so the
        #: colours can be made vivid without opening Settings. Persisted in the
        #: coronary params; higher = more opaque (also drives the Windows VR
        #: surfaces so they match the Mac's stronger colour).
        try:
            self._terr_alpha = float((settings_mod.load_coronary_params()
                                      or {}).get("territory_opacity", 0.45))
        except Exception:                                # noqa: BLE001
            self._terr_alpha = 0.45
        self._overlay_btn = None            # the ツリー表示/非表示 toggle button
        self._targets_shown = True          # global show/hide of all Target overlays
        self._target_mode = False           # click-a-vessel-to-set-a-target toggle
        self._target_btn = None
        # Appearance params (line / territory / target colours) from Settings ▸
        # Coronary Tree / Territory. Target colour is now PER target number (1..6).
        self._coro_params = settings_mod.load_coronary_params()
        self.setAcceptDrops(True)           # drag .cpr.json onto the panel

        central = QWidget()
        self.setWidget(central)
        central.setMinimumWidth(200)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(3)

        # Compact, docked-friendly rows: a fixed prefix label + short buttons, so
        # the text never elides in a narrow left-dock.
        def _row(prefix, specs):
            row = QHBoxLayout()
            row.setSpacing(3)
            lbl = QLabel(prefix)
            lbl.setStyleSheet("font-weight:bold;")
            row.addWidget(lbl)
            made = []
            for spec in specs:
                if isinstance(spec, int):        # a gap (px) between buttons
                    row.addSpacing(spec)
                    continue
                label, tip, fn, checkable = spec
                b = QPushButton(label)
                b.setToolTip(tip)
                b.setCheckable(checkable)
                if checkable:
                    b.clicked.connect(fn)
                else:
                    b.clicked.connect(fn)
                b.setStyleSheet(_BTN_CSS)
                row.addWidget(b)
                made.append(b)
            row.addStretch(1)
            outer.addLayout(row)
            return made

        # CPR row: フォルダ更新 / 接続 / 全消去 above the vessel list (user
        # 2026-12-02, 6.1.0: the tab is the vessel list; 読込 = drag & drop,
        # ツリー表示 / 保存 and the Territory parts are in the
        # LV/Coronary/Territory tab). 消去 of single lines = the list's
        # right-click 削除 (Ctrl / Shift multi-selection).
        cpr_btns = _row(t("CPR："), [
            (t("フォルダ更新"),
             t("CPRフォルダと同期：役割・接続は保持したまま、フォルダの .cpr.json で"
               "中心線を更新／フォルダに無い血管を一覧から削除／新しい .cpr.json を"
               "未接続で追加（元の .cpr.json ファイルは変更しません）。"
               "FixName があればファイル名を「血管名 + FixName」に更新します"),
             self._folder_update, False),
            (t("一括自動延長"),
             t("一括自動延長：状況が × の CPR 線すべてに自動延長（近位端から、"
               "続けて遠位端から Auto-Track）を順に行います。途中の確認・警告は"
               "出しません。終わった線の状況は △（自動延長済み・未確認）になります。"
               "1本ずつ確認・修正し、状況を ◯ にしてください（ダブルクリック）"),
             self._batch_all_clicked, False),
            (t("接続"), t("読み込んだ枝を最近接端点で接続 (3mm以内)"),
             self._connect, False),
            (t("保存"), t("冠動脈ツリーを .corotree.json に保存"),
             self._save_as, False),
            # 全表示 / 全非表示 (user 2026-12-19): every CPR line's 表示 check
            (t("全表示"), t("一覧の全ての CPR 線を表示します（全ての CT）"),
             lambda: self._set_all_shown(True), False),
            (t("全非表示"), t("一覧の全ての CPR 線を非表示にします（全ての CT）"),
             lambda: self._set_all_shown(False), False),
            # 全消去 set apart so it is not hit by mistake (user 2026-12-19)
            self._CLEAR_ALL_GAP_PX,
            (t("全消去"), t("全ての血管を消去 (.cpr.json は残る)"),
             self._clear_all, False),
        ])
        self._show_all_btn, self._hide_all_btn, self._clear_all_btn = \
            cpr_btns[4], cpr_btns[5], cpr_btns[6]
        self._batch_all_btn = cpr_btns[1]
        self._batch_all_btn.setStyleSheet(_CONNECT_OUTLINE_CSS)  # stands out
        # 一括自動延長: hidden (user 2026-12-13: a tree is made by Draw Line /
        # Draw Point / editing only); its handler is kept
        self._batch_all_btn.setVisible(False)
        self._connect_btn = cpr_btns[2]
        self._connect_btn.setStyleSheet(_CONNECT_OUTLINE_CSS)   # stands out
        self._corotree_save_btn = cpr_btns[3]
        self._corotree_save_btn.setStyleSheet(_SAVE_OUTLINE_CSS)
        self._rename_btn = self._bulk_auto_btn = self._bulk_undo_btn = None
        # FixName row: ONE FixName for the whole tree (e.g. @030) — the files
        # become <vessel name> + FixName on ファイル名更新.
        fix_row = QHBoxLayout()
        fix_row.setSpacing(3)
        fix_lbl = QLabel(t("FixName："))
        fix_lbl.setStyleSheet("font-weight:bold;")
        fix_row.addWidget(fix_lbl)
        self._fix_edit = QLineEdit()
        self._fix_edit.setPlaceholderText(t("例：@030"))
        self._fix_edit.setToolTip(t(
            "ツリー全体で1つの FixName。ファイル名更新でファイル名を"
            "「血管名 + FixName」にします"))
        self._fix_edit.setMaximumWidth(160)
        self._fix_edit.textEdited.connect(self._on_fix_edited)
        fix_row.addWidget(self._fix_edit)
        # Open Folder: the folder holding the listed CPR lines' .cpr.json files
        # in Explorer / Finder, one click (user 2026-11-19)
        self._open_folder_btn = QPushButton(t("Open Folder"))
        self._open_folder_btn.setToolTip(t(
            "一覧の CPR 線のファイル（.cpr.json）が入っているフォルダを開きます"))
        self._open_folder_btn.clicked.connect(self._open_cpr_folder)
        fix_row.addWidget(self._open_folder_btn)
        fix_row.addStretch(1)
        outer.addLayout(fix_row)
        self._last_batch = None              # undo record of the last 一括AutoTrace
        # files of lines taken off the list (「リストから消去」 / 全消去) this
        # session — a rename onto one moves it to _deleted without asking
        self._list_removed: set = set()
        # ツリー表示 / 保存: in the LV/Coronary/Territory tab now (6.1.0);
        # 読込み = drag & drop of a .corotree.json.
        self._overlay_btn = None
        self._tree_save_btn = None
        # 「Territory VR」 row REMOVED (2026-11-16): the Territory review's right
        # pane is a VR by itself (Territoryモード), and the VR aid while building a
        # tree is the CPR 「Open VR」 — one VR button, no mix-up. _vr_shown stays
        # as the tab's record of the Territory VR (領域色 ON → VR ON).
        self._vr_shown = True                # matches apply_full_lv's auto-on VR
        # Targets: set by the VR right-click 「ここにターゲット設定」; shown /
        # hidden from the LV/Coronary/Territory tab (this button is placed
        # there), deleted / undone in Territory Manage (6.1.0).
        self._targets_vis_btn = QPushButton(
            t("非表示") if self._targets_shown else t("表示"))
        self._targets_vis_btn.setToolTip(t("設定した Target/灌流域の表示を切替"))
        self._targets_vis_btn.setStyleSheet(_BTN_CSS)
        self._targets_vis_btn.clicked.connect(self._toggle_targets_shown)

        # 領域色 row: show/hide the perfusion-territory tint + an opacity (透過度)
        # list. Built here, placed in the LV/Coronary/Territory tab (the
        # shell's analysis panel adopts _terr_ctrl_w / _terr_res_w).
        self._terr_ctrl_w = QWidget()
        lv_row = QHBoxLayout(self._terr_ctrl_w)
        lv_row.setContentsMargins(0, 0, 0, 0)
        lv_row.setSpacing(3)
        terr_lbl = QLabel(t("領域色："))
        terr_lbl.setStyleSheet("font-weight:bold;")
        lv_row.addWidget(terr_lbl)
        self._terr_vis_btn = QPushButton(
            t("非表示") if self._territory_on else t("表示"))
        self._terr_vis_btn.setToolTip(
            t("心筋の灌流領域色 (LM/LAD/LCX/RCA) を表示/非表示"))
        self._terr_vis_btn.setStyleSheet(_BTN_CSS)
        self._terr_vis_btn.clicked.connect(self._toggle_territory_color)
        lv_row.addWidget(self._terr_vis_btn)
        lv_row.addWidget(QLabel(t("透過度")))
        # Pick the transparency from a list (0% = 不透過 … 100% = 完全透過), not a
        # ±1 spin. Item data = transparency %, so alpha = 1 − data/100.
        self._terr_alpha_combo = QComboBox()
        for _tp in range(0, 101, 10):
            if _tp == 0:
                _lab = t("0% (不透過)")
            elif _tp == 100:
                _lab = t("100% (完全透過)")
            else:
                _lab = f"{_tp}%"
            self._terr_alpha_combo.addItem(_lab, _tp)
        cur_tp = int(round((1.0 - self._terr_alpha) * 100))
        cur_tp = max(0, min(100, int(round(cur_tp / 10.0)) * 10))
        self._terr_alpha_combo.setCurrentIndex(
            max(0, self._terr_alpha_combo.findData(cur_tp)))
        self._terr_alpha_combo.setToolTip(
            t("領域色の透過度 (0%=不透過 … 100%=完全透過)。Mac・Windows 共通、"
              "設定不要で変更"))
        # `activated` fires the moment the user PICKS an item from the popup (one
        # interaction), even when re-picking the same value — so the opacity
        # applies on a single selection, not only after a change/second click.
        self._terr_alpha_combo.activated.connect(self._on_terr_alpha_combo)
        lv_row.addWidget(self._terr_alpha_combo)
        lv_row.addStretch(1)
        self._lv_border_vis_btn = None       # 境界線 removed (guarded elsewhere)

        split = QSplitter(Qt.Orientation.Vertical)
        outer.addWidget(split, 1)

        self._tree_w = _VesselList()
        self._tree_w.setColumnCount(_N_COLS)
        # Vessel, Role, Excl., Branches, FinTrace, Myocardium.
        # (user 2026-11-30: 分岐 → 種類, FinTrace → 状況)
        self._col_labels = [t("血管"), t("役割"), t("除外・Excl."), t("種類"),
                            t("状況"), t("心筋量")]
        hdr = _XHeader(self._tree_w)
        self._tree_w.setHeader(hdr)
        self._tree_w.setHeaderLabels(self._col_labels)
        hdr.setStretchLastSection(False)
        hdr.toggled.connect(self._toggle_col_fold)
        self._tree_w.headerItem().setToolTip(
            _C_ROLE, t("列名右の × で列を折りたたみ（× をもう一度押すと戻ります）"))
        self._tree_w.headerItem().setToolTip(
            _C_EXCL, t("チェックした CPR 線は Territory 計算から除外します（RCA #1-3、側枝のない LM など）"))
        # 血管 column: fitted to the vessel names when the list is built, and
        # resizable by hand (user 2026-11-30: ResizeToContents fixed it to the
        # long 「CT: …」 row — that row now runs on over the empty columns to
        # its right, so it no longer sets the width). Once the user drags it,
        # their width is kept.
        hdr.setSectionResizeMode(_C_NAME, QHeaderView.ResizeMode.Interactive)
        # rows the user folded (v → >) stay folded across list rebuilds;
        # only a click on > opens them again (user 2026-11-30: they kept
        # opening by themselves)
        self._collapsed_keys = set()
        self._tree_w.itemCollapsed.connect(
            lambda it: self._collapsed_keys.add(self._row_key(it)))
        self._tree_w.itemExpanded.connect(
            lambda it: self._collapsed_keys.discard(self._row_key(it)))
        self._name_w_user = False
        self._name_w_auto = False
        hdr.sectionResized.connect(self._on_name_col_resized)
        for c, w in _COL_DEFAULT_W.items():
            self._tree_w.setColumnWidth(c, w)
        for c in _HIDDEN_COLS:
            self._tree_w.setColumnHidden(c, True)
        self._col_w = dict(_COL_DEFAULT_W)       # width to restore on unfold
        self._col_delegate = _col_delegate_cls()(self._tree_w)
        self._col_delegate.on_commit = self._rename_commit
        self._col_delegate.closeEditor.connect(self._rename_closed)
        self._tree_w.setItemDelegate(self._col_delegate)
        try:
            folded = settings_mod.load_ui_state(_FOLD_KEY, []) or []
        except Exception:                                # noqa: BLE001
            folded = []
        for c in folded:
            if isinstance(c, int) and _C_NAME < c < _N_COLS:
                self._set_col_folded(c, True, save=False)
        # Ctrl = arbitrary multi-select, Shift = contiguous range (for 消去).
        self._tree_w.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        # the selected row looks selected also while the image has the focus
        # (user 2026-11-30: a line picked on the image showed no selection in
        # the list — Qt greys the selection of an unfocused list)
        pal = self._tree_w.palette()
        for role in (QPalette.ColorRole.Highlight,
                     QPalette.ColorRole.HighlightedText):
            pal.setColor(QPalette.ColorGroup.Inactive, role,
                         pal.color(QPalette.ColorGroup.Active, role))
        self._tree_w.setPalette(pal)
        self._tree_w.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tree_w.customContextMenuRequested.connect(self._menu)
        self._tree_w.itemChanged.connect(self._on_item_changed)
        self._tree_w.itemSelectionChanged.connect(self._on_selection)
        self._tree_w.itemDoubleClicked.connect(self._on_item_double_clicked)
        # a double-click on a vessel NAME → 編集 (user 2026-11-30), caught on
        # the list itself: Qt's itemDoubleClicked is lost when the list is
        # rebuilt between the two clicks (the first click's selection
        # refreshes it); a double-click never folds / opens a row (only >)
        self._tree_w.setExpandsOnDoubleClick(False)
        self._tree_w.viewport().installEventFilter(self)
        split.addWidget(self._tree_w)

        # ---- Territory results (populated when a FullLv is loaded) ----
        # Placed in the LV/Coronary/Territory tab (6.1.0), not here.
        terr = QWidget()
        self._terr_res_w = terr
        tv = QVBoxLayout(terr)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.setSpacing(2)
        self._terr_lbl = QLabel(t("Territory: FullLv 未読込"))
        self._terr_lbl.setStyleSheet("font-weight:bold;")
        tv.addWidget(self._terr_lbl)
        # (The linked source-files line lives under the viewer's Territory bar now,
        # not here in the panel — see ct_viewer.set_territory_source_names.)
        self._targets_w = QTreeWidget()
        # Column 0 = show/hide CHECKBOX (its own column), 1 = Target number, then
        # 血管 / 位置 / 心筋% / 灌流域mL.
        self._targets_w.setColumnCount(6)
        self._targets_w.setHeaderLabels(
            ["", t("Target"), t("血管"), t("位置"), t("心筋 %"), t("灌流域 mL")])
        self._targets_w.setColumnWidth(0, 28)
        self._targets_w.setColumnWidth(1, 52)
        self._targets_w.setColumnWidth(2, 96)
        self._targets_w.setColumnWidth(3, 52)
        self._targets_w.setColumnWidth(4, 56)
        self._targets_w.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu)
        self._targets_w.customContextMenuRequested.connect(self._targets_menu)
        self._targets_w.itemSelectionChanged.connect(self._on_target_selection)
        # Column-0 checkbox = per-target show/hide (checked = shown).
        self._targets_w.itemChanged.connect(self._on_target_item_changed)
        tv.addWidget(self._targets_w, 1)
        self._terr_out = QPlainTextEdit()
        self._terr_out.setReadOnly(True)
        self._terr_out.setFont(QFont("Consolas", 9))
        self._terr_out.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._terr_out.setMaximumHeight(150)
        tv.addWidget(self._terr_out)

        # The hint / result text (側枝抽出 lists every line): in the splitter
        # too, scrollable, so the dividers can be dragged right down (a long
        # result no longer fixes the list's height — user 2026-11-25).
        from PyQt6.QtWidgets import QScrollArea
        self._hint = QLabel("")
        self._hint.setStyleSheet("color:#888;")
        self._hint.setWordWrap(True)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignTop
                                | Qt.AlignmentFlag.AlignLeft)
        self._hint.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._hint_area = QScrollArea()
        self._hint_area.setWidget(self._hint)
        self._hint_area.setWidgetResizable(True)
        self._hint_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self._hint_area.setMinimumHeight(0)
        split.addWidget(self._hint_area)
        for i in range(split.count()):
            split.setCollapsible(i, True)
        split.setSizes([480, 80])
        self._split = split
        self._refresh_hint()

        # Push the on-image overlay whenever the tree, selection or a vessel's
        # visibility changes (the shell fans it out to every CT viewer).
        self.treeChanged.connect(self._tree_changed_mark)   # 変更あり readout
        self.treeChanged.connect(self._push_overlay)
        self.treeChanged.connect(self._compute_territory)   # tree edit → re-assign
        self.vesselSelected.connect(lambda *_: self._push_overlay())

    # ------------------------------------------------------------- model
    @property
    def tree(self) -> CoronaryTree:
        return self._tree

    def _unique_vid(self) -> str:
        # Unique across EVERY loaded CT (案A), not just the active tree, so a
        # vessel id resolves to one CT when a viewer reports it (VR hide / target).
        used = set()
        for b in self._by_uid.values():
            used.update(b["tree"].vessels)
        n = len(used) + 1
        vid = f"v{n}"
        while vid in used:
            n += 1
            vid = f"v{n}"
        return vid

    def _load_cpr(self):
        """Load one or more per-vessel .cpr.json files as UNCONNECTED vessels
        (role defaults to branch; set roots via right-click ▸ 役割). Press 接続
        afterwards to attach them by nearest endpoint. Files can also be dragged
        and dropped onto the panel (see dropEvent)."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, t("CPR (.cpr.json) を読込"),
            os.path.dirname(self._last_path) if self._last_path else "",
            t("CPR (*.cpr.json)"))
        if paths:
            self._load_cpr_paths(paths)

    def _load_cpr_paths(self, paths):
        """Load the given .cpr.json paths (file dialog or drag & drop) as
        unconnected vessels — each routed to the tree of ITS OWN source CT (by
        series UID), so CPRs from different 3-D CTs stay in separate CoronaryTrees
        rather than merging. The LAST CT loaded becomes the active one."""
        added, errs, skipped = 0, [], 0
        first_uid = None
        last_uid = None
        paths = [p for p in (paths or []) if not in_deleted_dir(p)]
        for p in paths:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("format") != "MDV-CPR":
                    errs.append(f"{os.path.basename(p)}: " + t("CPR形式でない"))
                    continue
                ctrl = data.get("ctrl")
                if not ctrl or len(ctrl) < 2:
                    errs.append(f"{os.path.basename(p)}: " + t("中心点が不足"))
                    continue
                ser = data.get("series") or {}
                uid = ser.get("series_uid", "") or ""
                src_dir = data.get("src_dir", "") or ""
                # Route to THIS CT's tree (create it on first sight).
                self._use_uid(uid, ct_dir=src_dir, series=ser)
                last_uid = uid
                if first_uid is None:
                    first_uid = uid
                # strip ".cpr.json" → vessel name
                name = os.path.splitext(
                    os.path.splitext(os.path.basename(p))[0])[0]
                # Skip a name already in THIS CT's tree (dup drop / corotree + cpr).
                if name in {v.name for v in self._tree.vessels.values()}:
                    skipped += 1
                    continue
                ctrl = np.asarray(ctrl, float)
                cl = CenterLine.from_points(ctrl, step_mm=_CPR_STEP_MM)
                new_vid = self._unique_vid()
                self._tree.add_vessel(new_vid, name or "vessel",
                                      "branch", cl.points, ctrl=ctrl)
                self._apply_cpr_meta(self._tree.vessels[new_vid], data)
                self._bundle()["paths"][new_vid] = p   # for in-place overwrite
                added += 1
                self._last_path = p
            except (OSError, ValueError) as exc:            # noqa: BLE001
                errs.append(f"{os.path.basename(p)}: {exc}")
        if last_uid is not None:             # active = the last CT loaded
            self._use_uid(last_uid)
        self._populate()
        self.treeChanged.emit()
        # CPR読込 just loads the vessels; the 3-D CT + overlay come up only when
        # the user presses ツリー表示 (which auto-loads the CT if needed). If the
        # overlay is already ON, refresh it so the newly-loaded vessels appear.
        if self._overlay_on:
            self._push_overlay()
        msg = t("{n} 本を読込（役割を設定して「接続」→「ツリー表示」）。", n=added)
        if errs:
            msg += " " + t("失敗 {e} 件。", e=len(errs))
        self._hint.setText(msg)
        if errs:
            self._warn("\n".join(errs[:8]))

    def register_cpr(self, data, name=None, path=None) -> bool:
        """Register an in-memory CPR (a viewer's 登録 button) as an unconnected
        vessel — same routing as loading its .cpr.json (to the source-CT bundle by
        series UID) but without a file. A duplicate name is auto-uniquified rather
        than skipped, since 登録 is a deliberate single action. *path* = the .cpr.json
        it was saved to (kept for in-place overwrite). Returns True on add."""
        if not isinstance(data, dict) or data.get("format") != "MDV-CPR":
            self._warn(t("CPR形式ではありません。"))
            return False
        ctrl = data.get("ctrl")
        if not ctrl or len(ctrl) < 2:
            self._warn(t("中心点が不足しています。"))
            return False
        ser = data.get("series") or {}
        uid = ser.get("series_uid", "") or ""
        src_dir = data.get("src_dir", "") or ""
        self._use_uid(uid, ct_dir=src_dir, series=ser)
        # Next re-saving a line that is already in the tree (same .cpr.json) →
        # update that vessel in place instead of adding a duplicate.
        if path:
            key = os.path.normcase(os.path.abspath(path))
            paths = self._bundle()["paths"]
            same = next((vid for vid, pp in paths.items()
                         if pp and os.path.normcase(os.path.abspath(pp)) == key
                         and vid in self._tree.vessels), None)
            if same is not None:
                self._apply_cpr_meta(self._tree.vessels[same], data)
                return self.update_vessel_cpr(same, np.asarray(ctrl, float), path)
        nm = (str(name).strip() if name else "") or "vessel"
        nm = self._unique_name(nm)               # "LAD" taken → "LAD-2"
        ctrl_arr = np.asarray(ctrl, float)
        cl = CenterLine.from_points(ctrl_arr, step_mm=_CPR_STEP_MM)
        new_vid = self._unique_vid()
        self._tree.add_vessel(new_vid, nm, "branch", cl.points, ctrl=ctrl_arr)
        self._apply_cpr_meta(self._tree.vessels[new_vid], data)
        if path:
            self._bundle()["paths"][new_vid] = path   # enable in-place overwrite
        self._populate()
        self.treeChanged.emit()
        self._show_confirmed([new_vid])
        # Always push: even with the 2-D ツリー表示 toggle OFF, the VR coronary tubes
        # are drawn (force=True), so a just-Saved CPR shows on the VR immediately.
        self._push_overlay()
        self._hint.setText(t("「{n}」を登録しました（役割を設定して「接続」→"
                             "「ツリー表示」）。", n=nm))
        # Surface the panel so the just-added vessel is visible.
        self.show()
        self.raise_()
        return True

    # ---- edit an already-saved CPR line (Resume / overwrite) --------------
    def vid_for_path(self, path) -> str:
        """The vid whose .cpr.json is *path* (any CT), or "" (SaveEdit)."""
        if not path:
            return ""
        key = os.path.normcase(os.path.abspath(path))
        for b in self._by_uid.values():
            for vid, pp in b["paths"].items():
                if (pp and vid in b["tree"].vessels and os.path.normcase(
                        os.path.abspath(pp)) == key):
                    return vid
        return ""

    def cpr_resume_data(self, vid: str) -> dict | None:
        """The data needed to RE-EDIT vessel *vid*: its control points, source-CT
        UID and the .cpr.json path (if known). None if the vid isn't found."""
        uid = self._ct_of_vessel(vid)
        if not uid:
            return None
        b = self._by_uid[uid]
        v = b["tree"].vessels.get(vid)
        if v is None:
            return None
        ctrl = getattr(v, "ctrl", None)
        if ctrl is None or len(ctrl) < 2:        # fall back to the sampled line
            ctrl = v.points
        return {
            "uid": uid,
            "name": v.name,
            "ctrl": [list(map(float, np.asarray(q, float))) for q in ctrl],
            "path": b["paths"].get(vid, "") or "",
            "series": dict(b.get("series") or {}),
            "src_dir": b.get("ct_dir", "") or "",
            # kept on the re-edited line so its re-save doesn't lose them
            "meta": self._vessel_file_meta(v),
        }

    @staticmethod
    def _vessel_file_meta(v) -> dict:
        """Vessel *v*'s AutoTrace / ctrl_manual / names as .cpr.json fields."""
        out = {"auto_traced": bool(getattr(v, "auto_traced", False))}
        if getattr(v, "fin_traced", False):
            out["fin_traced"] = True
        if getattr(v, "auto_ext", False):
            out["auto_ext"] = True
        if getattr(v, "excluded", False):
            out["territory_excluded"] = True
        if getattr(v, "ctrl_manual", None) is not None:
            out["ctrl_manual"] = np.asarray(v.ctrl_manual, float).round(4).tolist()
        if getattr(v, "detail_name", ""):
            out["detail_name"] = v.detail_name
        if getattr(v, "fix_name", ""):
            out["fix_name"] = v.fix_name
        if getattr(v, "draw_mode", ""):
            out["draw_mode"] = v.draw_mode
            if getattr(v, "batch_pending", False):
                out["batch_pending"] = True
        if getattr(v, "recentred", None):        # 中心点補正 record
            out["recentred"] = [bool(x) for x in v.recentred]
        if getattr(v, "manual_pts", None):       # 手動補正 points (12-15)
            out["manual_pts"] = np.asarray(v.manual_pts, float).round(
                4).tolist()
        if getattr(v, "seed_group", ""):         # Draw Point group
            out["seed_group"] = v.seed_group
        return out

    def _show_confirmed(self, vids) -> None:
        """A CPR line just confirmed (registered / overwritten / Auto-Track
        and its branches) is DRAWN on the image (user 2026-11-26: 「08」 was
        in the tree but nothing showed until ツリー + 表示): the tree overlay
        goes on (button label too — the CT is shown already, no re-show) and
        those vessels are un-hidden. Push the overlay after this."""
        unhid = False
        for vid in vids or []:
            uid = self._ct_of_vessel(vid) if vid else ""
            hid = self._by_uid[uid]["hidden"] if uid in self._by_uid else ()
            if vid in hid:
                hid.discard(vid)
                unhid = True
        if not self._overlay_on:
            self._overlay_on = True
            if self._overlay_btn is not None:
                self._overlay_btn.setText(t("非表示"))
        if unhid:
            self._populate()                     # its 表示 check back on

    def update_vessel_cpr(self, vid: str, ctrl, path: str = "") -> bool:
        """Overwrite vessel *vid*'s centreline IN PLACE from edited control points
        (keeps its name / role / parent), refresh the overlay, and remember the
        saved .cpr.json *path*. Used by the CPR-line right-click ▸ 上書き保存."""
        uid = self._ct_of_vessel(vid)
        if not uid:
            return False
        b = self._by_uid[uid]
        v = b["tree"].vessels.get(vid)
        if v is None or ctrl is None or len(ctrl) < 2:
            return False
        ctrl_arr = np.asarray(ctrl, float)
        # A corrected line goes back to FinTrace × (the viewer wrote the file
        # without fin_traced then); an unchanged re-save keeps ◯.
        if not self._same_ctrl(v.ctrl, ctrl_arr):
            v.fin_traced = False
        cl = CenterLine.from_points(ctrl_arr, step_mm=_CPR_STEP_MM)
        # the side branches' junctions follow (anchors) and the line keeps
        # the tree's proximal → distal (user 2026-11-27)
        b["tree"].replace_points(vid, cl.points, ctrl_arr)
        if path:
            b["paths"][vid] = path
        self._populate()
        self.treeChanged.emit()
        self._show_confirmed([vid])
        self._push_overlay()
        self._hint.setText(t("「{n}」を上書き保存しました。", n=v.name))
        return True

    def _folder_update(self) -> None:
        """フォルダ更新 (button): sync with the CPR folder, then — when a FixName
        is set — rename the files to <vessel name> + FixName (preview first;
        user 2026-11-25: 「@007」 + フォルダ更新 left the files unrenamed, the
        ファイル名更新 button having been folded into this one)."""
        if not self._resync_from_folder():
            return                               # no folder / cancelled
        if self._tree_fix() and self._rename_plan_raw():
            self._batch_rename(ask=True)

    def _resync_from_folder(self, folder: str | None = None):
        """CPRフォルダで更新 — reconcile the ACTIVE CT's tree with a folder of
        per-vessel ``<name>.cpr.json`` files, KEEPING the existing roles/connections
        (which live only in the tree / .corotree.json, never in a .cpr.json):

          - a vessel whose ``<name>.cpr.json`` is still in the folder is KEPT (its
            role + parent untouched) and its centreline updated if the file differs;
          - a ``.cpr.json`` with no matching vessel is ADDED as an unconnected branch
            (rename / new line → unconnected, as agreed);
          - a vessel with no matching file in the folder is REMOVED, and any DIRECT
            child it had is re-marked UNCONNECTED (parent=None) rather than deleted,
            so a sub-tree is never silently dropped.

        Matched by sanitized vessel NAME == .cpr.json filename stem, scoped to the
        active CT by series UID so another case's files can neither bleed in nor
        trigger a wrong deletion. The .cpr.json files on disk are never written."""
        import re
        uid = self._active_uid
        b = self._by_uid.get(uid)
        if b is None or not isinstance(b.get("tree"), CoronaryTree):
            self._warn(t("先に CPR / ツリーを読み込んでください。"))
            return
        tree = b["tree"]

        def _safe(nm):
            return re.sub(r'[\\/:*?"<>|]', "_", (nm or "").strip()).strip()

        # 1) choose the folder (default: where this CT's vessels' .cpr.json live);
        #    ファイル名更新 passes the renamed files' folder (no dialog).
        if not folder:
            start = self._tree_save_dir()
            folder = QFileDialog.getExistingDirectory(
                self, t("CPRフォルダを選択（このCTの .cpr.json があるフォルダ）"),
                start)
        if not folder:
            return
        # 2) scan *.cpr.json recursively; keep THIS CT's (or uid-less) files, and
        #    remember names that belong to a DIFFERENT case so they neither update
        #    nor (wrongly) delete a same-named vessel of this CT.
        base_uid = uid.split("#", 1)[0]
        files: dict = {}             # safe-name → {"ctrl": list, "path": str}
        other_names: set = set()     # safe-names found but for a DIFFERENT case
        dup = 0
        for root, _dirs, fnames in os.walk(folder):
            _dirs[:] = [d_ for d_ in _dirs if not is_deleted_dir_name(d_)]
            for fn in fnames:
                if not fn.lower().endswith(".cpr.json"):
                    continue
                p = os.path.join(root, fn)
                if in_deleted_dir(p):            # the chosen folder is _deleted
                    continue
                try:
                    with open(p, encoding="utf-8") as f:
                        cd = json.load(f)
                except (OSError, ValueError):
                    continue
                if cd.get("format") != "MDV-CPR":
                    continue
                ctrl = cd.get("ctrl")
                if not ctrl or len(ctrl) < 2:
                    continue
                stem = os.path.splitext(os.path.splitext(fn)[0])[0]
                safe = _safe(stem)
                if not safe:
                    continue
                cuid = (cd.get("series") or {}).get("series_uid", "") or ""
                if cuid and base_uid and cuid.split("#", 1)[0] != base_uid:
                    other_names.add(safe)        # a different case → leave alone
                    continue
                if safe in files:
                    dup += 1
                files[safe] = {"ctrl": ctrl, "path": p, "data": cd}
        if not files:
            self._warn(t("このCTの .cpr.json がフォルダに見つかりませんでした。"))
            return
        # 3) diff the active tree against the folder (match by sanitized name).
        to_update = []               # (vid, ctrl_arr, path) centreline changed
        matched = set()
        to_remove = []
        for vid, v in tree.vessels.items():
            safe = _safe(v.name)
            fd = files.get(safe)
            if fd is None:
                # keep a vessel whose name exists only in ANOTHER case's file
                # (ambiguous — never delete it); delete only a truly-absent name.
                if safe not in other_names:
                    to_remove.append(vid)
                continue
            matched.add(safe)
            b["paths"][vid] = fd["path"]     # its file (Open Folder / rename)
            self._apply_cpr_meta(v, fd.get("data"))      # AutoTrace / names
            try:
                ctrl_arr = np.asarray(fd["ctrl"], float)
            except Exception:                                # noqa: BLE001
                continue
            cur = v.ctrl
            if cur is not None:
                cur_arr = np.asarray(cur, float)
                if cur_arr.shape == ctrl_arr.shape \
                        and np.allclose(cur_arr, ctrl_arr, atol=1e-3):
                    continue                     # already in sync → no update
            to_update.append((vid, ctrl_arr, fd["path"]))
        to_add = [(safe, files[safe]) for safe in files if safe not in matched]
        if not (to_update or to_remove or to_add):
            self._populate()                     # AutoTrace / names may differ
            self._hint.setText(t("フォルダと一致しています（更新はありません）。"))
            return True
        # 4) confirm — the removals are the only destructive part, so name them.
        rem_names = [tree.vessels[v].name for v in to_remove]
        msg = t("CPRフォルダで更新しますか?\n追加 {a} 本 / 更新 {u} 本 / 削除 {d} 本",
                a=len(to_add), u=len(to_update), d=len(to_remove))
        if rem_names:
            shown = t("・").join(rem_names[:12]) + (" …" if len(rem_names) > 12 else "")
            msg += "\n" + t("削除される血管: {names}", names=shown)
            msg += "\n" + t("（削除された親の子は未接続に戻ります）")
        if QMessageBox.question(self, t("CPRフォルダで更新"), msg) \
                != QMessageBox.StandardButton.Yes:
            return False
        # 5) apply — all on the active CT's tree/bundle.
        # 5a) updates: keep name/role/parent, swap only the geometry.
        updated_vids = set()
        for vid, ctrl_arr, path in to_update:
            try:
                cl = CenterLine.from_points(ctrl_arr, step_mm=_CPR_STEP_MM)
            except Exception:                                # noqa: BLE001
                continue
            tree.replace_points(vid, cl.points, ctrl_arr)  # children follow
            b["paths"][vid] = path
            updated_vids.add(vid)
        # 5b) removals: orphan the DIRECT children (→ unconnected), then drop. A
        #     child always has role 'branch' (roots never have a parent), so only
        #     parent/junction need clearing.
        for vid in to_remove:
            for cv in tree.vessels.values():
                if cv.parent == vid:
                    cv.parent = None
                    cv.junction = None
            tree.vessels.pop(vid, None)
            b["hidden"].discard(vid)
            b["paths"].pop(vid, None)
        # 5c) additions: unconnected branches (user assigns role / 接続 after).
        for safe, fd in to_add:
            try:
                ctrl_arr = np.asarray(fd["ctrl"], float)
                cl = CenterLine.from_points(ctrl_arr, step_mm=_CPR_STEP_MM)
            except Exception:                                # noqa: BLE001
                continue
            new_vid = self._unique_vid()
            tree.add_vessel(new_vid, safe, "branch", cl.points, ctrl=ctrl_arr)
            self._apply_cpr_meta(tree.vessels[new_vid], fd.get("data"))
            b["paths"][new_vid] = fd["path"]
        # 5d) a child whose PARENT geometry changed: its junction already
        #     followed its connection point (replace_points, user 2026-11-27 —
        #     it used to snap the child's FIRST point, its distal end when
        #     the child was stored distal → proximal).
        self._populate()
        self.treeChanged.emit()
        if self._overlay_on:
            self._push_overlay()
        # Session lines on the CT whose file was re-edited since (the pre-edit
        # shape) are hidden — the tree now shows the current one.
        _sv = self._source_viewer()
        if _sv is not None and hasattr(_sv, "_cpr_retire_outdated"):
            try:
                _sv._cpr_retire_outdated()
            except Exception:                            # noqa: BLE001
                pass
        parts = []
        if to_add:
            parts.append(t("追加 {n}", n=len(to_add)))
        if to_update:
            parts.append(t("更新 {n}", n=len(to_update)))
        if to_remove:
            parts.append(t("削除 {n}", n=len(to_remove)))
        msg = t("CPRフォルダで更新しました（{s}）。", s=" / ".join(parts))
        if dup:
            msg += " " + t("※同名ファイルが {d} 件あり最後の1つを採用。", d=dup)
        if b.get("territory") is not None and (to_remove or to_update or to_add):
            msg += " " + t("※灌流テリトリーは再計算してください。")
        self._hint.setText(msg)
        return True

    def _toggle_overlay(self):
        """ツリー表示 / ツリー非表示 button: toggle the whole coronary overlay on
        the 3-D CT. Turning it ON also (re)opens the source CT if it isn't
        loaded, so one click gives a CT with the tree drawn on it."""
        if not self._tree.vessels:
            self._warn(t("先に CPR を読み込んでください。"))
            return
        self._set_overlay(not self._overlay_on)

    def _set_overlay(self, on: bool):
        """Set the overlay on/off, update the button label, (re)show the source
        CT when turning on, and push the overlay (draw when on, clear when off).
        Used by the toggle button and by ツリー読込 / .corotree.json drop (on)."""
        self._overlay_on = bool(on)
        if self._overlay_btn is not None:
            self._overlay_btn.setText(t("非表示") if on else t("表示"))
        if on:
            # overlay_spec now returns the vessels; showing the CT triggers the
            # overlay refresh (and again once the volume finishes decoding).
            st = self._show_source_ct(prompt=True)
            self._hint.setText(
                t("ツリー表示: {s}", s=st) if st
                else t("元の3DCTが特定できません。CPRを読み込み直すか"
                       "フォルダを選択してください。"))
        else:
            self._push_overlay()             # overlay_spec is now empty → clear
            self._hint.setText(t("ツリー非表示"))
        self._push_territory()               # re-assert the (independent) tint state

    def _toggle_territory_color(self) -> None:
        """LV ▸ 領域色: show/hide the perfusion-territory tint, independent of the
        coronary tree overlay. The FullLv data stays loaded; only the tint draws
        or clears."""
        self.set_territory_color(not self._territory_on)

    def set_territory_color(self, on: bool) -> None:
        """Programmatically show/hide the 領域色 (perfusion-territory tint) and sync
        the button label. Used by the mode switches so Territory always STARTS with
        the colour ON and CoronaryTreeモード starts with it OFF, regardless of what
        the toggle was left on before."""
        self._territory_on = bool(on)
        if getattr(self, "_terr_vis_btn", None) is not None:
            self._terr_vis_btn.setText(
                t("非表示") if self._territory_on else t("表示"))
        if self._territory_on:
            # 領域色 is painted onto the VR heart, so turning the colour ON implies
            # turning the VR ON — do it silently (the viewer shows its own「VR作成中」
            # while it builds) so the user never has to find the separate VR button.
            self._ensure_vr_on()
            from multi_dicomviewer.core import perf_trace
            perf_trace.mark("VR on (_ensure_vr_on)")
            # The colour-fill / territory surfaces take a moment → show「領域色作成中」.
            self._run_busy(t("領域色作成中…"), self._push_territory)
        else:
            try:
                self._push_territory()               # clearing the tint is instant
            except Exception:                        # noqa: BLE001
                pass

    def _ensure_vr_on(self) -> None:
        """Turn the right-pane VR ON if it isn't already. 領域色 (perfusion-territory
        colour) renders ONLY on the VR heart, so 領域色オン must imply VRオン —
        otherwise the colour has nothing to render on and the pane stays a bare
        coronary-line view. Never turns the VR OFF; no-op when already shown."""
        self._refresh_vr_state()                     # the viewer's REAL state
        if bool(getattr(self, "_vr_shown", True)):
            return
        self._vr_shown = True
        if self._shell is not None and hasattr(self._shell, "coronary_vr_visible"):
            try:
                self._shell.coronary_vr_visible(True)
            except Exception:                        # noqa: BLE001
                pass

    def _on_terr_alpha_combo(self, _i: int) -> None:
        """領域色透過度 list changed → recolour the territory (MPR tint + Mac/Windows
        VR) at the new opacity and persist it. List value = transparency %, so the
        fill alpha (opacity) = 1 − transparency/100 (0% → opaque, 100% → clear)."""
        tp = self._terr_alpha_combo.currentData()
        if tp is None:
            return
        self._terr_alpha = max(0.0, min(1.0, 1.0 - int(tp) / 100.0))
        try:
            cp = settings_mod.load_coronary_params()
            cp["territory_opacity"] = self._terr_alpha
            settings_mod.save_coronary_params(cp)
        except Exception:                                # noqa: BLE001
            pass
        if self._territory_on:
            # Paint the newly-picked % in the combo RIGHT NOW: the recolour below
            # blocks the GUI thread for a moment (esp. on Windows) and otherwise
            # the box keeps showing the OLD value until it finishes, so it looks
            # like nothing happened. Then run the (possibly slow) territory
            # recolour behind the busy/progress window so the user sees it working.
            from PyQt6.QtWidgets import QApplication
            self._terr_alpha_combo.repaint()
            QApplication.processEvents()
            self._run_busy(t("領域色の透過度を変更中…"), self._push_territory)

    def _toggle_lv_borders(self) -> None:
        """LV ▸ 境界線: show/hide the Epi/Endo boundary traces on the source CT,
        independent of everything else. The FullLv data stays loaded; the viewer
        just draws or hides the border lines (no-op viewers are skipped)."""
        self._lv_borders_on = not self._lv_borders_on
        if getattr(self, "_lv_border_vis_btn", None) is not None:
            self._lv_border_vis_btn.setText(
                t("非表示") if self._lv_borders_on else t("表示"))
        if self._shell is not None \
                and hasattr(self._shell, "coronary_lv_borders"):
            try:
                self._shell.coronary_lv_borders(self._lv_borders_on)
            except Exception:                            # noqa: BLE001
                pass

    def show_coronary_only(self) -> None:
        """CoronaryTree edit mode (Territory bar 「CoronaryTreeモード」): hide the
        perfusion-territory tint AND the Epi/Endo borders, and make sure the
        coronary tree overlay is ON — so only the CPR lines show and can be
        edited. The FullLv data stays loaded (re-shown via LVモード / 領域色)."""
        self._territory_on = False
        if getattr(self, "_terr_vis_btn", None) is not None:
            self._terr_vis_btn.setText(t("表示"))
        try:
            self._push_territory()                       # clears the MPR/VR tint
        except Exception:                                # noqa: BLE001
            pass
        self._lv_borders_on = False
        if getattr(self, "_lv_border_vis_btn", None) is not None:
            self._lv_border_vis_btn.setText(t("表示"))
        if self._shell is not None \
                and hasattr(self._shell, "coronary_lv_borders"):
            try:
                self._shell.coronary_lv_borders(False)   # hide Epi/Endo borders
            except Exception:                            # noqa: BLE001
                pass
        try:
            self._set_overlay(True)                      # coronary tree overlay ON
        except Exception:                                # noqa: BLE001
            pass

    # ------------------------------------------------- Territory VR state
    def _refresh_vr_state(self) -> None:
        """Read the viewer's actual Territory VR state."""
        sh = self._shell
        if sh is None or not hasattr(sh, "coronary_vr_shown"):
            return
        try:
            st = sh.coronary_vr_shown()
        except Exception:                                   # noqa: BLE001
            st = None
        if st is not None and bool(st) != bool(getattr(self, "_vr_shown", True)):
            self._vr_shown = bool(st)

    def _show_source_ct(self, prompt: bool = True) -> str:
        """Ask the shell to show the tree's source CT (by UID / saved folder / the
        tree-file's own folder / optional prompt) and refresh the overlay.
        *prompt* False = never scan or pop a dialog (the automatic CPR-load path).
        Returns a short status string."""
        if self._shell is None or not hasattr(self._shell, "coronary_show_ct"):
            return ""
        # The folder the .cpr.json / .corotree.json came from — the CT usually
        # lives here or in a subfolder, so a deliberate 画像表示 can find it
        # without asking.
        cpr_dir = os.path.dirname(self._last_path) if self._last_path else ""
        try:
            return self._shell.coronary_show_ct(
                self._ct_uid, self._ct_dir, cpr_dir=cpr_dir, prompt=prompt) or ""
        except Exception:                                   # noqa: BLE001
            return ""

    # --------------------------------------------------- drag & drop
    @staticmethod
    def _collect_cpr_paths(urls) -> list:
        """Every .cpr.json among the dropped URLs — files directly, and (for a
        dropped FOLDER) every .cpr.json found under it recursively. Sorted for a
        stable load order."""
        out = []
        for u in urls or []:
            f = u.toLocalFile()
            if not f:
                continue
            if os.path.isdir(f):
                for root, _dirs, names in os.walk(f):
                    _dirs[:] = [d_ for d_ in _dirs if not is_deleted_dir_name(d_)]
                    for nm in names:
                        if nm.lower().endswith(".cpr.json"):
                            out.append(os.path.join(root, nm))
            elif f.lower().endswith(".cpr.json"):
                out.append(f)
        out = [p for p in out if not in_deleted_dir(p)]
        # De-dup on a normalised key (a folder + a file inside it can overlap,
        # and QUrl vs os.walk spell separators differently) but keep one path.
        seen = {}
        for p in out:
            seen.setdefault(os.path.normcase(os.path.normpath(p)), p)
        return sorted(seen.values())

    def dragEnterEvent(self, e):
        """Accept a drag that carries at least one .cpr.json file OR a folder
        (which may contain .cpr.json files)."""
        md = e.mimeData()
        if md is not None and md.hasUrls() and any(
                (u.toLocalFile() and (os.path.isdir(u.toLocalFile())
                 or u.toLocalFile().lower().endswith(".cpr.json")))
                for u in md.urls()):
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        md = e.mimeData()
        if md is not None and md.hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        """Load every .cpr.json dropped onto the panel — individual files and/or
        all .cpr.json inside any dropped folder."""
        md = e.mimeData()
        paths = self._collect_cpr_paths(md.urls()) \
            if (md is not None and md.hasUrls()) else []
        if paths:
            e.acceptProposedAction()
            self._load_cpr_paths(paths)
        else:
            super().dropEvent(e)

    def _connect(self, quiet: bool = False) -> str:
        """Grow the tree: attach every loose branch to the nearest connected
        vessel by its nearest endpoint (3 mm). Roots must be set first.
        The message (also on the hint line); *quiet* (Draw Line/Point's
        automatic 接続): no warning window — its text is returned."""
        if not self._tree.vessels:
            msg = t("先に CPR を読み込んでください。")
            if not quiet:
                self._warn(msg)
            return msg
        if not self._tree.roots():
            msg = t("ルート (LM / LAD / LCX / RCA) を1本以上設定して"
                    "ください。血管を右クリック →「役割」で設定できます。")
            if not quiet:
                self._warn(msg)
            return msg
        res = self._tree.connect_all(snap_tol_mm=_CONNECT_TOL_MM)
        newly = list(res["connected"])
        # 端側 (user 2026-12-12): a line's end on the MIDDLE of a loose line
        # → that line cut there (no question, 5 mm) so the three ends meet,
        # no parent set; whichever of them reaches a trunk takes the other
        # two (end to end) in the next round
        n_split = 0
        while True:
            k = self._split_end_side()
            if not k:
                break
            n_split += k
            res = self._tree.connect_all(snap_tol_mm=_CONNECT_TOL_MM)
            newly += res["connected"]
        bridged = sum(1 for vid in newly
                      if self._bridge_to_parent(vid) > 0)
        self._populate()
        self.treeChanged.emit()
        if n_split:
            self._push_overlay()
        msg = t("{c} 本を接続しました。", c=len(newly))
        if n_split:
            msg += t("（端側で接していた {s} 本を分割）", s=n_split)
        if bridged:
            msg += t("（{b} 本は合流点まで線を延長）", b=bridged)
        if res["unconnected"]:
            msg += t(" 未接続 {u} 本（{tol:g}mm以内に幹/枝がありません。近い"
                     "枝を先に接続するか、右クリックで親を指定）。",
                     u=len(res["unconnected"]), tol=_CONNECT_TOL_MM)
        self._hint.setText(msg)
        return msg

    def _split_end_side(self) -> int:
        """Cut every loose line another line's end touches in its middle
        (core end_side_hit, 3 mm): no gap at the cut, both parts loose (no
        parent — set by Connect once one reaches a trunk). The number cut."""
        tree = self._tree
        n, skip = 0, set()
        for _ in range(500):
            hit = tree.end_side_hit(_CONNECT_TOL_MM, skip=skip)
            if hit is None:
                break
            vid, idx = hit
            new = self.split_vessel(vid, idx, gap_mm=0.0, quiet=True)
            tree = self._tree
            if not new or new not in tree.vessels:
                skip.add(vid)
                continue
            nv = tree.vessels[new]
            nv.parent = None                     # both parts loose
            nv.junction = None
            nv.anchor = None
            n += 1
        return n

    def _emit_renamed(self) -> None:
        """treeChanged for a NAME-only change (vessel name / FixName / file
        rename): the Territory result is kept (user 2026-11-25 — a name does
        not change the territory, so no blank and no recompute)."""
        self._rename_only = True
        try:
            self.treeChanged.emit()
        finally:
            self._rename_only = False

    def selected_vid(self) -> str | None:
        it = self._tree_w.currentItem()
        return None if it is None else it.data(0, _UID_ROLE)

    def rename_vessel(self, vid: str, name: str) -> None:
        """Public: set a vessel's name (used by the shell after the post-draw
        name prompt for a branch)."""
        v = self._tree.vessels.get(vid)
        if v is not None and name and name.strip():
            v.name = self._unique_name(name.strip(), vid)   # no duplicate
            self._populate()
            self._emit_renamed()

    # ---- one name per line (user 2026-12-21: the same name on two lines —
    # e.g. in 親を変更's list — was very confusing): a name is "used" by a
    # line when it is its Vessel-column name, its name without the FixName
    # or its full name (letter case ignored). Names made by the program get
    # "-2", "-3" …; a name typed by the user that is taken is refused. -----
    def _name_owner(self, name, except_vid=None):
        """The vid of ANOTHER line already using *name*, or None."""
        k = (name or "").strip().lower()
        if not k:
            return None
        try:
            fix = self._tree_fix()
        except Exception:                                # noqa: BLE001
            fix = ""
        for ovid, ov in self._tree.vessels.items():
            if ovid == except_vid:
                continue
            try:
                used = {self._display_name(ov), self._rename_base(ov, fix),
                        ov.name or ""}
            except Exception:                            # noqa: BLE001
                used = {ov.name or ""}
            if k in {u.strip().lower() for u in used if u}:
                return ovid
        return None

    def _role_name(self, role, except_vid=None, folder=None,
                   fix="") -> str:
        """A line named after its role (LM / LAD / LCX / RCA): *role*, or —
        when another line has that name — *role*-2, -3 … as other names
        (user 2026-12-21); with *folder*, also no <name><fix>.cpr.json
        there."""
        def free(nm):
            if self._name_owner(nm, except_vid) is not None:
                return False
            return not (folder and os.path.exists(
                os.path.join(folder, nm + (fix or "") + ".cpr.json")))
        if free(role):
            return role
        k = 2
        while not free(f"{role}-{k}"):
            k += 1
        return f"{role}-{k}"

    def _unique_name(self, name, except_vid=None) -> str:
        """*name*, or *name*-2, -3 … — the first no other line uses."""
        base = (name or "").strip() or "vessel"
        if self._name_owner(base, except_vid) is None:
            return base
        k = 2
        while self._name_owner(f"{base}-{k}", except_vid) is not None:
            k += 1
        return f"{base}-{k}"

    # ----------------------------------------------------------- display
    # --- configurable colours (Settings ▸ Coronary Tree / Territory) ---------
    def _root_color(self, role: str) -> str:
        """Line / tube colour for a root system — user-set in Settings, falling
        back to the shipped ROOT_COLORS (and to grey for an unknown role)."""
        lc = (self._coro_params or {}).get("line_colors") or {}
        base = role.split("-")[-1] if role else role     # LM-LAD → LAD (legacy)
        return lc.get(role) or lc.get(base) \
            or ROOT_COLORS.get(role) or ROOT_COLORS.get(base) or "#888888"

    def _target_hex(self, n: int) -> str:
        """Territory/marker colour for Target number *n* (1-based), by 6-slot
        palette from Settings (wraps past 6)."""
        tc = (self._coro_params or {}).get("target_colors") \
            or settings_mod.CORONARY_PARAMS_DEFAULT["target_colors"]
        try:
            return tc[(int(n) - 1) % 6]
        except (TypeError, ValueError, IndexError):
            return tc[0]

    def _target_rgba(self, n: int):
        """Target *n* fill as an (r,g,b,a) 0-1 tuple (alpha = _TARGET_ALPHA)."""
        c = QColor(self._target_hex(n))
        if not c.isValid():
            c = QColor("#e06666")
        return (c.redF(), c.greenF(), c.blueF(), _TARGET_ALPHA)

    def coronary_params_refresh(self) -> None:
        """Re-read the appearance params (after a Settings change) and redraw the
        tree + overlay + territory with the new colours / sizes."""
        self._coro_params = settings_mod.load_coronary_params()
        if not self._building:
            self._populate()                     # line colours in the list
        self._push_overlay()                     # line colours on MPR/VR
        self._push_territory()                    # territory + target colours

    def _root_role(self, vid: str) -> str:
        anc = self._tree.ancestors(vid)          # loop-safe
        v = self._tree.vessels.get(anc[-1] if anc else vid)
        return v.role if v is not None else ""

    def _kind_text(self, vid: str) -> str:
        """The 種類 column (user 2026-11-30): 範囲 / 延長 — the Draw mode
        the line was set with; "" for any other line (an ordinary CPR /
        Auto-Track line). Drawn yet or not is not shown (自動延長 /
        中心点補正 take both)."""
        v = self._tree.vessels[vid]
        mode = getattr(v, "draw_mode", "") or ""
        if mode == "extend":
            return t("延長")
        if mode == "range":
            return t("範囲")
        return ""

    def _junction_text(self, vid: str) -> str:
        """Where the line hangs (root / 未接続 / @parent n% / mm) — the 種類
        cell's tooltip."""
        v = self._tree.vessels[vid]
        if v.parent is None:
            # A true trunk shows "root"; a loose branch (parent None but NOT a
            # root role) shows "未接続" so it is never mistaken for a trunk.
            return t("root") if v.role in ROOT_ROLES else t("未接続")
        p = self._tree.vessels.get(v.parent)
        pname = p.name if p is not None else v.parent
        if p is None or p.n < 2 or v.junction is None:
            return f"@{pname}"
        # Junction position along the parent as BOTH an arc-length fraction (0% =
        # proximal/ostium, 100% = distal) and mm from the parent's proximal end;
        # points are uniform arc-length samples, so idx maps linearly to length.
        jj = (p.n - 1 - v.junction) if self._tree.runs_reversed(v.parent) \
            else v.junction                       # from the parent's proximal end
        frac = jj / (p.n - 1)
        total_mm = float(np.linalg.norm(np.diff(p.points, axis=0), axis=1).sum())
        return f"@{pname} {round(100 * frac)}% / {frac * total_mm:.0f}mm"

    # ---- column fold (×) ------------------------------------------------------
    def _toggle_col_fold(self, col: int) -> None:
        hdr = self._tree_w.header()
        self._set_col_folded(col, col not in hdr.folded)

    def _set_col_folded(self, col: int, fold: bool, save: bool = True) -> None:
        """Fold column *col* to a narrow "×" (fold) or bring it back."""
        if col in _HIDDEN_COLS:
            return                               # not shown at all
        hdr = self._tree_w.header()
        hi = self._tree_w.headerItem()
        if fold:
            if col not in hdr.folded:
                w = self._tree_w.columnWidth(col)
                if w > _COL_FOLDED_W:
                    self._col_w[col] = w
            hdr.folded.add(col)
            hi.setText(col, "")
            self._tree_w.setColumnWidth(col, _COL_FOLDED_W)
            hi.setToolTip(col, self._col_labels[col] + " — " + t("× で表示"))
        else:
            hdr.folded.discard(col)
            hi.setText(col, self._col_labels[col])
            self._tree_w.setColumnWidth(
                col, self._col_w.get(col, _COL_DEFAULT_W.get(col, 70)))
            hi.setToolTip(col, t("列名右の × で列を折りたたみ（× をもう一度押すと戻ります）"))
        hdr.viewport().update()
        if save:
            try:
                settings_mod.save_ui_state(_FOLD_KEY,
                                           sorted(hdr.folded))
            except Exception:                            # noqa: BLE001
                pass

    # ---- per-vessel .cpr.json info (AutoTrace / DetailName / FixName) ---------
    @staticmethod
    def _apply_cpr_meta(v, data) -> None:
        """Copy a .cpr.json's auto_traced / detail_name / fix_name / ctrl_manual
        onto vessel *v*. A field the file doesn't carry leaves *v* as it is (an
        older file, or one re-saved before the names were set)."""
        if not isinstance(data, dict):
            return
        if "auto_traced" in data:
            v.auto_traced = bool(data.get("auto_traced"))
        # The file is the record of FinTrace (◯ writes the key, × removes it).
        v.fin_traced = bool(data.get("fin_traced"))
        v.auto_ext = bool(data.get("auto_ext"))      # 状況 △
        v.excluded = bool(data.get("territory_excluded"))
        # Draw Point group (user 2026-12-13): the file is the record
        v.seed_group = seed_group_of(data.get("seed_group"))
        # Draw(範囲内) / (延長): the file is the record (側枝抽出 clears pending)
        md = data.get("draw_mode")
        v.draw_mode = md if md in ("range", "extend") else ""
        v.batch_pending = bool(v.draw_mode and data.get("batch_pending"))
        # 中心点補正 record: the file is the record (a flag per ctrl point)
        mp = data.get("manual_pts")              # 手動補正 points (12-15)
        try:
            v.manual_pts = (np.asarray(mp, float).reshape(-1, 3).tolist()
                            if isinstance(mp, list) and mp else None)
        except (TypeError, ValueError):
            v.manual_pts = None
        rc = data.get("recentred")
        v.recentred = ([bool(x) for x in rc] if isinstance(rc, list) and rc
                       else None)
        for key in ("detail_name", "fix_name"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                setattr(v, key, val.strip())
        cm = data.get("ctrl_manual")
        if cm:
            try:
                v.ctrl_manual = np.asarray(cm, float).reshape(-1, 3)
            except Exception:                            # noqa: BLE001
                pass

    @staticmethod
    def _same_ctrl(a, b, tol_mm: float = 0.05) -> bool:
        if a is None or b is None:
            return False
        try:
            a = np.asarray(a, float).reshape(-1, 3)
            b = np.asarray(b, float).reshape(-1, 3)
        except (TypeError, ValueError):
            return False
        return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol_mm))

    @staticmethod
    def _display_name(v) -> str:
        """Vessel-column text: the line's name WITHOUT the FixName (kept as
        detail_name once renamed / after ファイル名更新, whose file + vessel name
        is <name> + FixName); the vessel name until then."""
        det = (getattr(v, "detail_name", "") or "").strip()
        return det or (v.name or "")

    # ---- the tree's ONE FixName (row 2) -------------------------------------
    def _tree_fix(self) -> str:
        """The active tree's FixName; an older tree carried it per vessel → the
        first one is adopted."""
        tr = self._tree
        fx = (getattr(tr, "fix_name", "") or "").strip()
        if not fx:
            fx = next(((v.fix_name or "").strip() for v in tr.vessels.values()
                       if (v.fix_name or "").strip()), "")
            if fx:
                tr.fix_name = fx
        return fx

    def _sync_fix_edit(self) -> None:
        ed = getattr(self, "_fix_edit", None)
        if ed is None:
            return
        fx = self._tree_fix()
        if ed.text() != fx:
            ed.blockSignals(True)
            ed.setText(fx)
            ed.blockSignals(False)

    def _cpr_folder(self) -> str:
        """The folder of the CPR line files shown in the list: the selected
        line's file first, else any listed line's, else the last saved."""
        import os
        b = self._bundle()
        paths = b.get("paths") or {}
        cand = []
        try:
            vid = self.selected_vid()
        except Exception:                                # noqa: BLE001
            vid = None
        if vid and paths.get(vid):
            cand.append(paths[vid])
        cand += [p for k, p in paths.items()
                 if p and k in self._tree.vessels]
        cand += [p for p in paths.values() if p]
        for p in cand:
            d = os.path.dirname(os.path.abspath(p))
            if os.path.isdir(d):
                return d
        # no line file known yet: the CT's Next folder (where Next / Save
        # write the NN.cpr.json), before the tree file's own folder
        try:
            sv = self._source_viewer()
            nd = sv._cpr_next_dir() if sv is not None \
                and hasattr(sv, "_cpr_next_dir") else ""
        except Exception:                                # noqa: BLE001
            nd = ""
        if nd and os.path.isdir(nd):
            return nd
        lp = b.get("last_path") or ""
        d = os.path.dirname(os.path.abspath(lp)) if lp else ""
        return d if d and os.path.isdir(d) else ""

    def _open_cpr_folder(self) -> None:
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        d = self._cpr_folder()
        if not d:
            self._warn(t("CPR 線のファイルがまだありません（保存すると開けます）。"))
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    def _on_fix_edited(self, text) -> None:
        self._tree.fix_name = (text or "").strip()
        self._refresh_rename_btn()

    def _fin_text(self, v) -> str:
        if getattr(v, "fin_traced", False):
            return _MARK_YES
        return _MARK_AUTO if getattr(v, "auto_ext", False) else _MARK_NO

    def _make_item(self, vid: str) -> QTreeWidgetItem:
        v = self._tree.vessels[vid]
        role_txt = v.role if v.role in ROOT_ROLES else t("枝")
        cols = [""] * _N_COLS
        cols[_C_NAME] = self._display_name(v)
        cols[_C_ROLE] = role_txt
        cols[_C_FIN] = self._fin_text(v)
        cols[_C_MYO] = self._myo_text(vid)
        it = QTreeWidgetItem(cols)
        it.setData(0, _UID_ROLE, vid)
        it.setData(0, _CTUID_ROLE, self._active_uid)   # which CT this vessel is in
        it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        it.setCheckState(0, Qt.CheckState.Unchecked
                         if vid in self._hidden else Qt.CheckState.Checked)
        it.setForeground(0, QColor(self._root_color(self._root_role(vid))))
        # 役割 under its column title (user 2026-12-03)
        it.setTextAlignment(_C_ROLE, int(Qt.AlignmentFlag.AlignCenter))
        for c, on in ((_C_FIN, getattr(v, "fin_traced", False)),):
            it.setTextAlignment(c, int(Qt.AlignmentFlag.AlignCenter))
            it.setForeground(c, QColor(
                "#1a7f37" if on else ("#c26a00" if getattr(
                    v, "auto_ext", False) else "#b00000")))
        it.setToolTip(_C_FIN, t("状況：◯ = 完了、△ = 自動延長済み・未確認（以前の線）、× = 未完了（中心点補正の対象は × だけ）。手で切り替えます：ダブルクリック（△ / × → ◯、◯ → ×）、複数行は Shift/Ctrl で選んで右クリック（SaveNext / SaveEdit / Save&Exit では変わりません）"))
        it.setToolTip(_C_NAME, self._junction_text(vid))   # where it hangs
        it.setCheckState(_C_EXCL, Qt.CheckState.Checked
                         if getattr(v, "excluded", False)
                         else Qt.CheckState.Unchecked)
        it.setToolTip(_C_EXCL, t("チェックした CPR 線は Territory 計算から除外します（RCA #1-3、側枝のない LM など）"))
        # Monospace 心筋量 column so the padded % / mL line up vertically.
        mf = QFont("Consolas")
        mf.setStyleHint(QFont.StyleHint.Monospace)
        it.setFont(_C_MYO, mf)
        return it

    @staticmethod
    def _row_key(it):
        """A list row's identity across rebuilds: a vessel (CT, vid), a CT
        group, or a CT's 「未接続」 group."""
        vid = it.data(0, _UID_ROLE)
        ct = it.data(0, _CTUID_ROLE) or ""
        if vid:
            return ("v", ct, vid)
        g = it.data(0, _GRP_ROLE)
        if g is not None:
            return ("g", g)
        sg = it.data(0, _SGRP_ROLE)
        if sg:
            return ("s", ct, sg)
        return ("l", ct)

    def _walk_rows(self):
        out = []

        def walk(p):
            for i in range(p.childCount()):
                ch = p.child(i)
                out.append(ch)
                walk(ch)
        walk(self._tree_w.invisibleRootItem())
        return out

    def _populate(self):
        # trunks proximal→distal by the Ao 基部点 (a role set to LM / LAD /
        # LCX / RCA, a line registered or re-saved, a tree loaded)
        for _b in self._by_uid.values():
            try:
                # a loop / a lost parent → 未接続 again (user 2026-12-03:
                # such lines were drawn but missing from the list)
                _b["tree"].repair_parents()
            except Exception:                            # noqa: BLE001
                pass
            try:
                _b["tree"].orient_roots()
            except Exception:                            # noqa: BLE001
                pass
        self._building = True
        self._tree_w.blockSignals(True)
        # the selection (the line edited last stays marked, user 2026-11-30)
        # and the current row come back after the rebuild
        keep_sel = {self._row_key(it) for it in self._tree_w.selectedItems()}
        cur = self._tree_w.currentItem()
        keep_cur = self._row_key(cur) if cur is not None else None
        self._tree_w.clear()
        saved_active = self._active_uid
        # One top-level group per source CT — collapsible (▲▼) with a show/hide-all
        # checkbox and a 症例/検査日/Se# label — shown even for a SINGLE CT so the
        # source 3-D CT is always identified. Only CTs that actually hold vessels
        # get a header (no empty placeholder when nothing is loaded).
        uids = [u for u, b in self._by_uid.items() if b["tree"].vessels]
        for uid in uids:
            self._active_uid = uid           # route self._tree/_hidden/… to this CT
            b = self._bundle()
            tree = b["tree"]
            lbl = self._uid_label(uid, b.get("series"))   # live meta + embedded
            b["label"] = lbl                               # cache for relabel diff
            grp = QTreeWidgetItem([lbl])
            grp.setData(0, _GRP_ROLE, uid)
            grp.setData(0, _CTUID_ROLE, uid)
            grp.setFlags(grp.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            grp.setCheckState(0, Qt.CheckState.Checked if b.get("visible", True)
                              else Qt.CheckState.Unchecked)
            gf = grp.font(0); gf.setBold(True); grp.setFont(0, gf)
            grp.setForeground(0, QColor("#1a3a6b"))
            self._tree_w.addTopLevelItem(grp)
            grp.setFirstColumnSpanned(True)      # runs on over the empty cols
            parent = grp
            loose = set(tree.unconnected())

            def add_recursive(vid, parent_item, _tree=tree):
                it = self._make_item(vid)
                if parent_item is None:
                    self._tree_w.addTopLevelItem(it)
                else:
                    parent_item.addChild(it)
                for c in _tree.children(vid):
                    add_recursive(c, it, _tree)

            # Clinical order LM → LAD → LCX → RCA (LM on top), not alphabetical;
            # any other root role sorts after, then by name for stability.
            def _root_key(r):
                role = tree.vessels[r].role if r in tree.vessels else ""
                return (_ROOT_ORDER.get(role, 99), tree.vessels[r].name
                        if r in tree.vessels else "")

            for r in sorted(tree.roots(), key=_root_key):
                add_recursive(r, parent)
            if loose:
                lg = QTreeWidgetItem([t("（未接続 {n}）", n=len(loose))])
                lg.setData(0, _CTUID_ROLE, uid)
                lg.setForeground(0, QColor("#b00000"))
                if parent is None:
                    self._tree_w.addTopLevelItem(lg)
                else:
                    parent.addChild(lg)
                lg.setFirstColumnSpanned(True)
                # with their own lines below them (user 2026-11-26: a
                # separate / Auto-Track branch hung on an unconnected line
                # was missing from the list)
                # by Draw Point group (user 2026-12-13): LAD / LCX / RCA /
                # なし, once any loose line has a group
                order = [vid for vid in tree.vessels if vid in loose]
                by_g: dict = {}
                for vid in order:
                    by_g.setdefault(tree.vessels[vid].seed_group or "-",
                                    []).append(vid)
                if set(by_g) == {"-"}:
                    for vid in order:
                        add_recursive(vid, lg)
                else:
                    for g in (*SEED_GROUPS, "-"):
                        if g not in by_g:
                            continue
                        sh = QTreeWidgetItem([t("{g}（{n}）", g=(
                            g if g != "-" else t("なし")), n=len(by_g[g]))])
                        sh.setData(0, _CTUID_ROLE, uid)
                        sh.setData(0, _SGRP_ROLE, g)
                        sh.setForeground(0, QColor(ROOT_COLORS.get(
                            g, "#666666")))
                        sf = sh.font(0); sf.setBold(True); sh.setFont(0, sf)
                        sh.setToolTip(0, t("AutoTrack の点のグループ（混在・"
                                           "AutoTrack 以外の線は「なし」）。"
                                           "線の右クリック ▸ グループ で変更"))
                        lg.addChild(sh)
                        sh.setFirstColumnSpanned(True)
                        for vid in by_g[g]:
                            add_recursive(vid, sh)
        self._active_uid = saved_active
        self._tree_w.expandAll()
        folded = getattr(self, "_collapsed_keys", set())
        for it in self._walk_rows():
            k = self._row_key(it)
            if k in folded:
                it.setExpanded(False)        # as the user left it
            if k == keep_cur:                # (the selection left as is)
                from PyQt6.QtCore import QItemSelectionModel
                self._set_current_quiet(
                    it, QItemSelectionModel.SelectionFlag.NoUpdate)
            if k in keep_sel:
                it.setSelected(True)
        self._fit_name_col()
        self._tree_w.blockSignals(False)
        self._building = False
        self._refresh_hint()
        self._sync_fix_edit()
        self._refresh_bulk_btns()

    def _name_col_fit_w(self) -> int:
        """The 血管 column width that shows every vessel name in full (the
        「CT: …」 / 「未接続」 rows run on over the next columns, so they do
        not count)."""
        tw = self._tree_w
        fm = tw.fontMetrics()
        ind = tw.indentation()
        best = 0

        def depth(it):
            d = 0
            p = it.parent()
            while p is not None:
                d += 1
                p = p.parent()
            return d

        def walk(it):
            nonlocal best
            if not it.isFirstColumnSpanned():
                f = it.font(_C_NAME)
                w = (QFontMetrics(f).horizontalAdvance(it.text(_C_NAME))
                     if f is not None else fm.horizontalAdvance(
                         it.text(_C_NAME)))
                # the branch indent, the check box / decoration, a margin
                best = max(best, w + ind * (depth(it) + 1) + 40)
            for i in range(it.childCount()):
                walk(it.child(i))
        for i in range(tw.topLevelItemCount()):
            walk(tw.topLevelItem(i))
        return max(80, best)

    def _fit_name_col(self) -> None:
        """Fit the 血管 column to the vessel names — unless the user has set
        its width by hand."""
        if getattr(self, "_name_w_user", False):
            return
        self._name_w_auto = True
        try:
            self._tree_w.setColumnWidth(_C_NAME, self._name_col_fit_w())
        finally:
            self._name_w_auto = False

    def _on_name_col_resized(self, col, _old, _new) -> None:
        if col == _C_NAME and not getattr(self, "_name_w_auto", False) \
                and not getattr(self, "_building", False):
            self._name_w_user = True             # the user's width is kept

    def _refresh_hint(self):
        n = len(self._tree.vessels)
        roots = len(self._tree.roots())
        loose = len(self._tree.unconnected())
        self._hint.setText(
            t("{n} 本 / ルート {r} / 未接続 {u}", n=n, r=roots, u=loose))

    # -------------------------------------------------------- edit slots
    def _activate_item_ct(self, item) -> None:
        """Switch the active CT bundle to the one the given tree item belongs to
        (案A: each item carries its source-CT UID). No-op for a None item or one
        whose CT is already active."""
        if item is None:
            return
        uid = item.data(0, _CTUID_ROLE)
        if uid and uid != self._active_uid and uid in self._by_uid:
            self._active_uid = uid

    def _on_selection(self):
        if self._edit_lock_hold():               # editing: the selection stays
            return
        self._activate_item_ct(self._tree_w.currentItem())
        self.vesselSelected.emit(self.selected_vid() or "")
        self._sync_fix_edit()                    # the selected row's CT
        self._refresh_bulk_btns()                # 一括AutoTrace counts the selection

    def eventFilter(self, obj, ev):                    # noqa: N802
        try:
            from PyQt6.QtCore import QEvent, QTimer
            if (ev.type() == QEvent.Type.MouseButtonDblClick
                    and obj is self._tree_w.viewport()
                    and ev.button() == Qt.MouseButton.LeftButton):
                pos = ev.position().toPoint()
                it = self._tree_w.itemAt(pos)
                if (it is not None and self._tree_w.columnAt(pos.x())
                        == _C_NAME and not it.isFirstColumnSpanned()):
                    vid = it.data(0, _UID_ROLE)
                    if vid and getattr(self, "_rename_item", None) is None:
                        self._activate_item_ct(it)
                        # after the event (a dialog / the edit may follow)
                        QTimer.singleShot(
                            0, lambda _v=vid: self.edit_row_dbl(_v))
                        return True              # handled: no Qt editor
        except RuntimeError:
            pass
        return super().eventFilter(obj, ev)

    def _on_item_double_clicked(self, item, _col=0):
        """Double-click a vessel row → SELECT + highlight it on the image (rename is
        on the right-click menu now); on the vessel NAME → 編集 at once (user
        2026-11-30, edit_row_dbl). A CT-group header double-click is ignored."""
        if item is None or item.data(0, _GRP_ROLE):
            return
        vid = item.data(0, _UID_ROLE)
        if not vid:
            return
        self._activate_item_ct(item)
        if _col == _C_FIN and _C_FIN not in self._tree_w.header().folded:
            # FinTrace cell: toggle ◯/× — on every selected row when this row is
            # part of a multi-selection (Shift / Ctrl), else just this one.
            sel = self._selected_vids()
            if vid not in sel:
                sel = [vid]
            v = self._tree.vessels.get(vid)
            if v is not None:
                self._set_fin_traced(sel, not v.fin_traced)
            return
        if _col == _C_NAME:
            self.edit_row_dbl(vid)               # the name → 編集
            return
        self.vesselSelected.emit(vid)        # re-highlight the selected vessel
        self._push_overlay()

    def remove_saved_path(self, path) -> bool:
        """The line saved as *path* taken back (a 側枝候補 confirm undone
        with Ctrl+Z, user 2026-12-01): off the list (its CT's tree) and its
        file moved to _deleted (as 元ファイルごと削除). True = removed."""
        vid = self.vid_for_path(path)
        if not vid:
            return False
        key = os.path.normcase(os.path.abspath(path))
        for b in self._by_uid.values():
            pp = b["paths"].get(vid)
            if not pp or os.path.normcase(os.path.abspath(pp)) != key:
                continue
            self._retire_cpr_files(b, [vid])
            b["tree"].vessels.pop(vid, None)
            b["hidden"].discard(vid)
            b["paths"].pop(vid, None)
            self._populate()
            self.treeChanged.emit()
            self._push_overlay()
            return True
        return False

    def list_order_vids(self) -> list:
        """The active CT's vids in the order the list shows them (top to
        bottom)."""
        out = []

        def _walk(parent):
            for i in range(parent.childCount()):
                ch = parent.child(i)
                vid = ch.data(0, _UID_ROLE)
                if vid and vid in self._tree.vessels and vid not in out \
                        and (ch.data(0, _CTUID_ROLE) or "") in (
                            "", self._active_uid):
                    out.append(vid)
                _walk(ch)
        _walk(self._tree_w.invisibleRootItem())
        return out

    def _batch_all_clicked(self) -> None:
        """「一括自動延長」 (user 2026-12-03, 6.1.0): every × line of this CT
        extended (近位 → 遠位) one after another, no question / warning on
        the way; each then 状況 △. Runs on the CT viewer of this tree."""
        v = self._source_viewer()
        sh = self._shell
        if v is None or sh is None or not hasattr(sh,
                                                  "coronary_batch_extend"):
            self._tell(t("一括自動延長：このツリーの CT を 3D 表示で開いてください。"))
            return
        sh.coronary_batch_extend(v, mode="all")

    def batch_next_vid(self) -> str:
        """自動延長 one line at a time (user 2026-12-01): the top-most line
        of the list still to extend (状況 ×) not run yet in this round; when
        every one has been run, the round starts again from the top. ""
        when none."""
        todo = set(self.batch_targets_to_tree())
        if not todo:
            return ""
        order = [v for v in self.list_order_vids() if v in todo]
        order += [v for v in self.batch_targets_to_tree() if v not in order]
        done = self.__dict__.setdefault("_extend_round", {}).setdefault(
            self._active_uid, set())
        rest = [v for v in order if v not in done]
        if not rest:
            done.clear()
            rest = order
        return rest[0]

    def batch_mark_run(self, vid: str) -> int:
        """*vid* ran in this round of 自動延長; returns how many lines are
        left to run in the round."""
        done = self.__dict__.setdefault("_extend_round", {}).setdefault(
            self._active_uid, set())
        done.add(vid)
        return len([v for v in self.batch_targets_to_tree()
                    if v not in done])

    def _item_for_vid(self, vid: str):
        """The QTreeWidgetItem carrying *vid* (searched across all CT groups), or
        None if that vessel isn't currently shown in the tree."""
        def _walk(parent):
            for i in range(parent.childCount()):
                ch = parent.child(i)
                if ch.data(0, _UID_ROLE) == vid:
                    return ch
                r = _walk(ch)
                if r is not None:
                    return r
            return None
        return _walk(self._tree_w.invisibleRootItem())

    def select_row(self, vid: str) -> None:
        """Select *vid*'s row alone (the tree's right-click ▸ 選択): it turns
        orange on the image."""
        it = self._item_for_vid(vid)
        if it is None:
            return
        ed = self.editing_vid()
        if ed and vid != ed:                     # end the edit first
            self._tell(t(self._EDIT_LOCK_MSG))
            return
        self._tree_w.clearSelection()
        self._set_current_quiet(it)
        it.setSelected(True)
        if self.selected_vid() == vid:
            self._push_overlay()

    def _set_current_quiet(self, it, flags=None) -> None:
        """setCurrentItem without Qt's auto-scroll — it opens every folded
        row above *it* (only > opens them, user 2026-11-30)."""
        tw = self._tree_w
        auto = tw.hasAutoScroll()
        tw.setAutoScroll(False)
        try:
            if flags is None:
                tw.setCurrentItem(it)
            else:
                tw.setCurrentItem(it, 0, flags)
        finally:
            tw.setAutoScroll(auto)

    _EDIT_LOCK_MSG = ("編集中です。Exit / Save&Exit / SaveNext / 編集終了 / "
                      "選択を解除 のどれかで編集を終えてから、ほかの線を"
                      "選んでください。")
    _EDIT_ONLY_SEL_MSG = ("編集できるのは選択中の線（1本）だけです。"
                          "先にその線を選択してください。")

    def _tell(self, msg: str) -> None:
        """Say *msg* in the panel's hint line and the status bar (no box:
        it follows a click)."""
        try:
            self._hint.setText(msg)
        except Exception:                                # noqa: BLE001
            pass
        sh = self._shell
        try:
            if sh is not None and hasattr(sh, "statusBar"):
                sh.statusBar().showMessage(msg, 8000)
        except Exception:                                # noqa: BLE001
            pass

    def can_edit_vid(self, vid: str) -> bool:
        """編集 may open *vid* (user 2026-12-01): only the selected line, and
        only when exactly one is selected (nothing selected: any line — it
        is selected as it opens); never while a line is being edited (that
        edit is ended explicitly first)."""
        if not vid or vid not in self._tree.vessels:
            return False
        if self.editing_vid():
            return False
        sel = self._selected_vids()
        if len(sel) > 1:
            return False
        return not sel or sel[0] == vid

    def _edit_lock_hold(self) -> bool:
        """While a line is being edited, the list's selection stays on it
        alone (user 2026-12-01): any other selection is put back and the
        user told how to end the edit. True = it was put back."""
        ed = self.editing_vid()
        if not ed or getattr(self, "_edit_lock_busy", False):
            return False
        if self._selected_vids() == [ed]:
            return False
        it = self._item_for_vid(ed)
        if it is None:
            return False
        self._edit_lock_busy = True
        tw = self._tree_w
        try:
            tw.blockSignals(True)
            tw.clearSelection()
            self._set_current_quiet(it)
            it.setSelected(True)
        finally:
            tw.blockSignals(False)
            self._edit_lock_busy = False
        self._push_overlay()
        self._tell(t(self._EDIT_LOCK_MSG))
        return True

    def editing_vid(self) -> str:
        """The vid of the line being edited in the source viewer ("" =
        none)."""
        v = self._source_viewer()
        ev = (getattr(v, "_coro_edit_vid", "") or "") if v is not None else ""
        if ev and not self._edit_alive(v):
            # left over (the short-axis closed without ending the edit —
            # user 2026-12-02: 21 could not be ended nor another line
            # edited): it is no edit any more
            try:
                v._coro_edit_end()
            except Exception:                            # noqa: BLE001
                v._coro_edit_vid = ""
            return ""
        return ev if ev in self._tree.vessels else ""

    @staticmethod
    def _edit_alive(v) -> bool:
        """The viewer really has the line open: its short-axis, a parked
        line Save rebuilds, or a line saved with the VR open."""
        if getattr(v, "_cpr", None) is not None:
            return True
        if getattr(v, "_cpr_headless", None) is not None:
            return True
        try:
            return v._cpr_parked_target() is not None
        except Exception:                                # noqa: BLE001
            return False

    def edit_row(self, vid: str) -> None:
        """The tree's right-click ▸ 編集 (user 2026-11-30): the row selected
        and its line opened for editing on the image (short-axis + edit
        points, as the image line's right-click ▸ 編集)."""
        if vid not in self._tree.vessels:
            return
        if not self.can_edit_vid(vid):           # user 2026-12-01
            self._tell(t(self._EDIT_LOCK_MSG) if self.editing_vid()
                       else t(self._EDIT_ONLY_SEL_MSG))
            return
        self.select_row(vid)
        v = self._source_viewer()
        if v is not None and hasattr(v, "_ct_mode_auto"):
            try:
                v._ct_mode_auto("coronary")      # view-only in LVモード
            except Exception:                            # noqa: BLE001
                pass
        sh = self._shell
        if sh is not None and hasattr(sh, "coronary_resume_edit"):
            sh.coronary_resume_edit(vid)

    def edit_row_dbl(self, vid: str) -> None:
        """The vessel name double-clicked: exactly the right-click ▸ 編集
        (user 2026-11-30: the same behaviour, no question asked). On the
        line being edited already (編集 is greyed out there) only its row
        is selected."""
        if vid not in self._tree.vessels:
            return
        if vid == self.editing_vid():
            self.select_row(vid)
            return
        self.edit_row(vid)

    def edit_end(self) -> None:
        """The tree's right-click ▸ 編集終了 (user 2026-11-30): the line
        being edited is saved to its own file (= Save&Exit) and its
        short-axis closed."""
        v = self._source_viewer()
        if v is None or not getattr(v, "_coro_edit_vid", ""):
            return
        if hasattr(v, "_cpr_save_and_exit"):
            v._cpr_save_and_exit()
        if getattr(v, "_coro_edit_vid", "") and getattr(v, "_cpr", None) is None:
            # not saved (its short-axis could not be built): asked, then
            # the edit ends anyway — never stuck (user 2026-12-02)
            r = QMessageBox.question(
                self, t("編集終了"),
                t("短軸を作れないため保存できませんでした。保存せずに編集を"
                  "終了しますか？（ファイルとツリーの線は前回保存のまま）"))
            if r == QMessageBox.StandardButton.Yes:
                try:
                    v._coronary_exit()
                except Exception:                        # noqa: BLE001
                    pass
                v._coro_edit_end()
                self._push_overlay()
                self._tell(t("編集を終了しました（保存はしていません）。"))

    def select_vessel(self, vid: str) -> None:
        """Public (shell): select + highlight the tree row for *vid* — driven by a
        CLICK on that vessel's CPR line in the viewer (Coronary Tree / Territory
        mode). Activates the owning CT, selects the row (scrolls it into view) and
        pushes the overlay so the image highlight matches. No-op if the vid isn't
        shown or is already current. An EMPTY *vid* clears the selection (the
        image line's 選択を解除 / Deselect) so the orange highlight goes."""
        ed = self.editing_vid()
        if ed and vid != ed:
            # editing: no other line is selected, nor the selection cleared,
            # until the edit is ended (user 2026-12-01)
            self._tell(t(self._EDIT_LOCK_MSG))
            return
        if not vid:
            if self._tree_w.currentItem() is not None                     or self._tree_w.selectedItems():
                self._tree_w.clearSelection()
                self._tree_w.setCurrentItem(None)
                self._on_selection()
                self._push_overlay()
            return
        it = self._item_for_vid(vid)
        if it is None:
            return
        if (it is self._tree_w.currentItem() and it.isSelected()
                and len(self._tree_w.selectedItems()) == 1):
            return                               # shown so already
        self._activate_item_ct(it)
        # that row alone, selected (a current-but-unselected row or other
        # selected rows left the list showing no / the wrong selection)
        self._tree_w.blockSignals(True)
        self._tree_w.clearSelection()
        self._tree_w.blockSignals(False)
        self._set_current_quiet(it)          # → _on_selection → vesselSelected
        it.setSelected(True)
        self._scroll_to_visible(it)
        self._push_overlay()

    def _scroll_to_visible(self, it) -> None:
        """Scroll *it* into view WITHOUT opening folded rows (only > opens
        them, user 2026-11-30): inside a folded row, its folded ancestor is
        scrolled to instead."""
        target = it
        p = it.parent()
        while p is not None:
            if not p.isExpanded():
                target = p
            p = p.parent()
        if target is it:
            self._tree_w.scrollToItem(it)
        else:
            self._tree_w.scrollTo(self._tree_w.indexFromItem(target))

    def vessel_name(self, vid: str) -> str:
        """*vid*'s vessel name ("" if unknown) — the active CT's first."""
        uids = [self._active_uid] + [u for u in self._by_uid
                                     if u != self._active_uid]
        for uid in uids:
            b = self._by_uid.get(uid)
            if b is not None and vid in b["tree"].vessels:
                return str(b["tree"].vessels[vid].name or "")
        return ""

    def _bundle_uid(self, vid: str):
        """The CT bundle key owning *vid*, or None. Unlike _ct_of_vessel the
        key may be "" (a CT without a SeriesInstanceUID still has a bundle),
        so separate / connect / 自動追跡 work there too."""
        for uid, b in self._by_uid.items():
            if vid in b["tree"].vessels:
                return uid
        return None

    def _ct_of_vessel(self, vid: str) -> str:
        """Which CT bundle owns a vid (first match); "" if none."""
        for uid, b in self._by_uid.items():
            if vid in b["tree"].vessels:
                return uid
        return ""

    def hide_vessel(self, vid: str) -> None:
        """Hide one vessel's centreline (VR right-click ▸ この血管を非表示). Unchecks
        it in the tree; the MPR overlay + VR tube then drop it."""
        uid = self._ct_of_vessel(vid)
        if not uid:
            return
        b = self._by_uid[uid]
        if vid in b["hidden"]:
            return
        b["hidden"].add(vid)
        self._populate()                     # reflect the unchecked state
        self._push_overlay()

    def _on_item_changed(self, item, _col):
        if self._building:
            return
        if _col == _C_EXCL:
            vid = item.data(0, _UID_ROLE)
            v = self._tree.vessels.get(vid) if vid else None
            if v is not None:
                on = item.checkState(_C_EXCL) == Qt.CheckState.Checked
                if bool(v.excluded) != on:
                    self._activate_item_ct(item)
                    # Deferred: _set_excluded rebuilds the list (_populate),
                    # which deletes *item* — doing that inside its own
                    # itemChanged made Qt touch freed memory afterwards (a
                    # random access-violation crash on ticking 除外).
                    from PyQt6.QtCore import QTimer
                    QTimer.singleShot(
                        0, lambda _v=vid, _on=on: self._set_excluded([_v], _on))
            return
        if _col not in (0, -1):
            return
        grp_uid = item.data(0, _GRP_ROLE)
        if grp_uid and grp_uid in self._by_uid:
            # CT group header checkbox → show/hide ALL of that CT's coronaries.
            on = item.checkState(0) == Qt.CheckState.Checked
            self._by_uid[grp_uid]["visible"] = on
            self._push_overlay()
            return
        vid = item.data(0, _UID_ROLE)
        if vid:
            self._activate_item_ct(item)
            on = item.checkState(0) == Qt.CheckState.Checked
            # Cascade to the WHOLE subtree: toggling a parent branch shows/hides
            # every descendant branch too — so collapsing a parent and unchecking
            # it controls its children as well. Works whether the parent is
            # expanded or collapsed.
            desc = []
            try:
                desc = self._descendant_vids(vid)
            except Exception:                            # noqa: BLE001
                desc = []
            saved_map = getattr(self, "_subtree_saved", None)
            if saved_map is None:
                saved_map = self._subtree_saved = {}
            uid = self._active_uid
            if not on:
                # Turning OFF: remember which descendants were ALREADY hidden
                # individually, then hide the whole subtree.
                saved_map[(uid, vid)] = {d for d in desc if d in self._hidden}
                self._hidden.add(vid)
                for d in desc:
                    self._hidden.add(d)
            else:
                # Turning ON: show the parent and RESTORE each descendant to its
                # individual state from before the parent was switched off (a
                # branch hidden on its own stays hidden; the rest come back).
                self._hidden.discard(vid)
                saved = saved_map.pop((uid, vid), None)
                for d in desc:
                    if saved is not None and d in saved:
                        self._hidden.add(d)
                    else:
                        self._hidden.discard(d)
            # Mirror the resulting state onto the child items' checkboxes (block
            # our own itemChanged re-entrancy while we do).
            self._tree_w.blockSignals(True)
            self._sync_subtree_check(item)
            self._tree_w.blockSignals(False)
            for v2 in [vid] + desc:
                self.visibilityChanged.emit(v2, v2 not in self._hidden)
            self._push_overlay()

    def _descendant_vids(self, vid: str) -> list:
        """Every branch vid below *vid* in the active tree (recursive)."""
        out = []
        for c in self._tree.children(vid):
            out.append(c)
            out += self._descendant_vids(c)
        return out

    def _sync_subtree_check(self, item) -> None:
        """Set every child item's checkbox under *item* to match the current
        _hidden set (call with itemChanged signals blocked)."""
        for i in range(item.childCount()):
            ch = item.child(i)
            cvid = ch.data(0, _UID_ROLE)
            if cvid:
                ch.setCheckState(0, Qt.CheckState.Unchecked if cvid in self._hidden
                                 else Qt.CheckState.Checked)
            self._sync_subtree_check(ch)

    # --------------------------------------------------------- overlay
    # ---- the tab closed (×) / opened: shown on the CT only while open --------
    def _notify_shown_changed(self) -> None:
        from PyQt6.QtCore import QTimer
        sh = getattr(self, "_shell", None)
        if sh is not None and hasattr(sh, "corotree_dock_shown_changed"):
            QTimer.singleShot(0, sh.corotree_dock_shown_changed)

    def hideEvent(self, e):  # noqa: N802 (Qt override)
        super().hideEvent(e)
        self._notify_shown_changed()

    def showEvent(self, e):  # noqa: N802 (Qt override)
        super().showEvent(e)
        self._notify_shown_changed()

    # ---- ⊗ Unload (user 2026-11-17) -----------------------------------------
    @staticmethod
    def _unloaded(b) -> set:
        """The kinds ("tree" / "full" / "terr") Unloaded for bundle *b*: their
        data is kept but they count as not loaded and nothing of them shows
        until a file of that kind is loaded again."""
        u = b.get("unloaded")
        if not isinstance(u, set):
            u = b["unloaded"] = set()
        return u

    def _bundle_for_series(self, series_uid: str):
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        return self._by_uid.get(u) if u else None

    def is_unloaded(self, series_uid: str, kind: str) -> bool:
        b = self._bundle_for_series(series_uid)
        if b is None:
            return False
        u = self._unloaded(b)
        if kind == "terr":                   # built from the tree + FullLv
            return bool(u & {"terr", "tree", "full"})
        return kind in u

    def unload_for_series(self, series_uid: str, kind: str) -> bool:
        """Unload *kind* for *series_uid*'s CT (the Territory goes with its
        corotree / FullLv). Data kept, only no longer loaded / shown."""
        b = self._bundle_for_series(series_uid)
        if b is None or kind not in ("tree", "full", "terr"):
            return False
        self._unloaded(b).add(kind)
        if kind == "tree" and b is self._by_uid.get(self._active_uid):
            self._overlay_on = False
            if self._overlay_btn is not None:
                self._overlay_btn.setText(t("表示"))
        self._push_overlay()
        self._push_territory()
        return True

    def unloaded_name_for_series(self, series_uid: str, kind: str):
        """The file name of an Unloaded *kind* (shown greyed with ↻), "*"
        for an unsaved one (a computed Territory without a file), None when
        it isn't Unloaded."""
        b = self._bundle_for_series(series_uid)
        if b is None or not self.is_unloaded(series_uid, kind):
            return None
        if kind == "tree":
            ok = bool(getattr(b.get("tree"), "vessels", None))
            path = b.get("last_path") or ""
        elif kind == "full":
            ok = b.get("full_lv") is not None
            path = b.get("full_lv_path") or ""
        else:
            ok = b.get("territory") is not None
            path = b.get("terr_path") or ""
        if not ok:
            return None
        return os.path.basename(path) if path else "*"

    def discard_load(self, series_uid: str, kind: str, created: bool,
                     prev_active: str = "") -> bool:
        """A dropped corotree / FullLv whose source CT was not found and the
        user cancelled (user 2026-12-02): its data leaves the panel — the CT's
        bundle is removed when this drop made it (*created*), else that file is
        Unloaded (kept) — and the CT shown before (*prev_active*) is active
        again."""
        key = self.uid_for_series(series_uid) if series_uid else ""
        if not key:
            base = (series_uid or "").split("#", 1)[0]
            key = next((u for u in self._by_uid
                        if u and u.split("#", 1)[0] == base), "")
        if not key or key not in self._by_uid:
            return False
        if created:
            del self._by_uid[key]
        else:
            self.unload_for_series(key, kind)
        if created or self._active_uid == key:
            self._active_uid = (prev_active if prev_active in self._by_uid
                                else next(iter(self._by_uid), ""))
            self._bundle()
        self._populate()
        self._push_overlay()
        self._push_territory()
        return True

    def reload_for_series(self, series_uid: str, kind: str) -> bool:
        """↻ next to an Unloaded file: it is loaded (shown) again from the
        kept data at once. The Territory brings its corotree + FullLv back."""
        b = self._bundle_for_series(series_uid)
        if b is None:
            return False
        u = self._unloaded(b)
        if kind == "terr":
            u.difference_update({"terr", "tree", "full"})
        else:
            u.discard(kind)
        self._push_overlay()
        return True

    # ---- Ao 基部点 (user 2026-12-02) ------------------------------------
    def ao_root_for_series(self, series_uid: str):
        """The Ao 基部点 (world mm) of the CT showing *series_uid*, or None."""
        u = self.uid_for_series(series_uid)
        b = self._by_uid.get(u) if u else None
        ao = getattr(b["tree"], "ao_root", None) if b else None
        return None if ao is None else np.asarray(ao, float).copy()

    def set_ao_root(self, series_uid: str, P, ct_dir=None,
                    series=None) -> list:
        """Set the Ao 基部点 of *series_uid*'s CT (its bundle made if new) —
        every trunk then runs proximal→distal from it. Saved with the
        .corotree.json. Returns the vids reversed."""
        u = self.uid_for_series(series_uid) or series_uid
        keep = self._active_uid
        b = self._use_uid(u, ct_dir=ct_dir, series=series)
        flipped = b["tree"].set_ao_root(P)
        if keep and keep in self._by_uid:
            self._active_uid = keep
        if flipped:
            self._populate()
            self.treeChanged.emit()
            self._push_overlay()
        return flipped

    # ---- LMend / Graft points (user 2026-12-14; LMend 12-15) -------------
    def landmarks_for_series(self, series_uid: str):
        """{"ostia": {"LM": xyz}, "grafts": [xyz], "no_lm": bool} of the CT
        showing *series_uid*, or None (no tree for it yet)."""
        u = self.uid_for_series(series_uid)
        b = self._by_uid.get(u) if u else None
        if not b:
            return None
        tr = b["tree"]
        return {"ostia": {k: np.asarray(v, float).copy()
                          for k, v in (getattr(tr, "ostia", {}) or {}).items()},
                "grafts": [np.asarray(p, float).copy()
                           for p in getattr(tr, "grafts", []) or []],
                "no_lm": bool(getattr(tr, "no_lm", False))}

    def set_landmarks(self, series_uid: str, ostia, grafts, ct_dir=None,
                      series=None, no_lm=None) -> None:
        """Keep the ostia / Graft points of *series_uid*'s CT (its bundle
        made if new) — saved with the .corotree.json."""
        u = self.uid_for_series(series_uid) or series_uid
        keep = self._active_uid
        b = self._use_uid(u, ct_dir=ct_dir, series=series)
        b["tree"].ostia = {str(k): np.asarray(v, float).reshape(3).copy()
                           for k, v in (ostia or {}).items()}
        b["tree"].grafts = [np.asarray(p, float).reshape(3).copy()
                            for p in grafts or []]
        if no_lm is not None:                    # None = unchanged
            b["tree"].no_lm = bool(no_lm)
        if "LM" in b["tree"].ostia:              # an LMend: not No-LM
            b["tree"].no_lm = False
        if keep and keep in self._by_uid:
            self._active_uid = keep

    def note_lm_dir(self, series_uid: str, folder: str) -> None:
        """The folder *series_uid*'s AoRoute / LMend / Graft files are in
        (the CPR folder) — kept with its bundle for this session, so a CT
        opened again checks them (user 2026-12-19)."""
        u = self.uid_for_series(series_uid)
        b = self._by_uid.get(u) if u else None
        if b is not None and folder:
            b["lm_dir"] = str(folder)

    def lm_dir_for_series(self, series_uid: str) -> str:
        """The point files' folder noted for *series_uid*'s CT ("")."""
        u = self.uid_for_series(series_uid)
        b = self._by_uid.get(u) if u else None
        return str((b or {}).get("lm_dir") or "")

    def drop_missing_files(self, series_uid: str) -> list:
        """A CT opened (again) / its CPR setting entered: the lines of its
        tree whose .cpr.json is no longer where it was saved (moved /
        renamed / deleted by hand — user 2026-12-19: the old CPR@003 moved
        into 「OLD」 came back on a new start) are dropped; a direct child
        goes back to 未接続. Lines never saved, the one being edited, and
        a tree whose .corotree.json is still there are kept. Returns the
        names dropped."""
        u = self.uid_for_series(series_uid)
        b = self._by_uid.get(u) if u else None
        if b is None or not isinstance(b.get("tree"), CoronaryTree):
            return []
        lp = b.get("last_path") or ""
        if (isinstance(lp, str) and lp.lower().endswith(".corotree.json")
                and os.path.isfile(lp)):
            return []                            # backed by its tree file
        tree = b["tree"]
        try:
            edit = self.editing_vid() or ""
        except Exception:                                # noqa: BLE001
            edit = ""
        gone = [vid for vid, p in list((b.get("paths") or {}).items())
                if p and vid != edit and vid in tree.vessels
                and not os.path.isfile(p)]
        if not gone:
            return []
        names = []
        for vid in gone:
            for cv in tree.vessels.values():
                if cv.parent == vid:
                    cv.parent = None
                    cv.junction = None
            v = tree.vessels.pop(vid, None)
            if v is not None:
                names.append(v.name)
            b["hidden"].discard(vid)
            b["paths"].pop(vid, None)
        try:
            self._populate()
            self.treeChanged.emit()
            if self._overlay_on:
                self._push_overlay()
            self._hint.setText(t(
                "保存先から無くなった .cpr.json の線 {n} 本は読み込みません。",
                n=len(names)))
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        return names

    def uid_for_series(self, series_uid: str) -> str:
        """Which loaded-CT bundle a pane's shown SeriesUID belongs to (base match,
        tolerating the "#…" suffix); "" if none. Lets the shell push each pane the
        overlay of the CT it is actually displaying (per-CT trees, 案A)."""
        if not series_uid:
            return ""
        base = series_uid.split("#", 1)[0]
        for uid in self._by_uid:
            if uid == series_uid or uid.split("#", 1)[0] == base:
                return uid
        return ""

    def full_lv_for_series(self, series_uid: str):
        """The FullLv (CT-Territory LV bundle) dict the dock currently holds for
        the CT showing *series_uid*, or None. Lets the shell decide whether a
        freshly-shown CT should re-enter the perfusion-territory review (VR):
        only while its analysis is still docked here (gone once the panel no
        longer has a bundle for it)."""
        u = self.uid_for_series(series_uid)
        if not u:
            return None
        b = self._by_uid.get(u)
        if b and "full" in self._unloaded(b):
            return None                      # Unloaded: kept, not loaded
        return b.get("full_lv") if b else None

    def active_uid(self) -> str:
        """The CT bundle currently being worked on (the one a just-dropped file
        installed into). "" when nothing is loaded."""
        return self._active_uid or ""

    def tree_vessels_for_series(self, series_uid: str) -> bool:
        """True when the dock holds a Coronary Tree WITH ≥1 vessel for the CT
        showing *series_uid*. Lets the shell detect when a pane now has BOTH a
        corotree and a FullLv (→ Territory). Accepts a bare uid too."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        if not u:
            return False
        b = self._by_uid.get(u)
        if b and "tree" in self._unloaded(b):
            return False                     # Unloaded: kept, not loaded
        tree = b.get("tree") if b else None
        return bool(tree is not None and getattr(tree, "vessels", None))

    def stop_lines_for_series(self, series_uid: str,
                              skip_vid: str = "") -> list:
        """Every line of *series_uid*'s tree for Auto-Track to stop at — the
        HIDDEN ones too (the tree data, not what is drawn) — as (points,
        ignore_start, ignore_end): a line's PROXIMAL end (a branch origin
        on the vessel being traced) is ignored; an unconnected 「枝」 has
        no known proximal end → both. *skip_vid*: the line being edited."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if not b or "tree" in self._unloaded(b):
            return []
        return self._stop_lines_of(b["tree"], skip_vid)

    def has_role_for_series(self, series_uid: str, role: str) -> bool:
        """A line with the role *role* in *series_uid*'s vessel list?"""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if not b or "tree" in self._unloaded(b):
            return False
        tr = b.get("tree")
        return tr is not None and any(
            getattr(v, "role", "") == role for v in tr.vessels.values())

    def line_near_for_series(self, series_uid: str, P, skip=None):
        """The line of *series_uid*'s tree nearest the point *P* (world
        mm) — the same lines AutoTrack skips a point on (user
        2026-12-15: refused when set) — as (distance mm, name), or None.
        *skip* = the (edit) points of a line left out — the tree line they
        lie on (端点の追加: the line being extended, user 2026-12-19)."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if not b or "tree" in self._unloaded(b):
            return None
        tr = b.get("tree")
        if tr is None:
            return None
        Q = np.asarray(P, float).reshape(3)
        S = (np.asarray(skip, float).reshape(-1, 3) if skip is not None
             else np.zeros((0, 3)))
        best = None
        for vid, v in tr.vessels.items():
            L = np.asarray(v.points, float)
            if L.ndim != 2 or len(L) < 2:
                continue
            if len(S) and self._line_is(L, S):
                continue
            d = float(np.linalg.norm(L - Q, axis=1).min())
            if best is None or d < best[0]:
                best = (d, str(v.name or vid))
        return best

    @staticmethod
    def _line_is(L, S, tol_mm: float = 1.0) -> bool:
        """The points *S* lie on the tree line *L* (8 in 10 within
        *tol_mm*): the same line."""
        dm = np.array([float(np.linalg.norm(L - q, axis=1).min()) for q in S])
        return bool(len(dm)) and float(np.mean(dm <= tol_mm)) >= 0.8

    def reconnect_line_at(self, P, tol_mm: float = 1.5) -> str:
        """端点の追加 at a line's first point (user 2026-12-19): the line
        with an end at *P* (within *tol_mm*) lets go of its parent, then
        接続 (quiet) — its junction is found again. The message."""
        Q = np.asarray(P, float).reshape(3)
        best = None
        for vid, v in self._tree.vessels.items():
            L = np.asarray(v.points, float)
            if L.ndim != 2 or len(L) < 2:
                continue
            d = min(float(np.linalg.norm(L[0] - Q)),
                    float(np.linalg.norm(L[-1] - Q)))
            if d <= tol_mm and (best is None or d < best[0]):
                best = (d, vid)
        if best is not None:
            v = self._tree.vessels[best[1]]
            if v.role not in ROOT_ROLES and v.parent is not None:
                v.parent = None
                v.junction = None
                self._tree._set_anchor(best[1])
        if not self._tree.roots():
            return ""
        return self._connect(quiet=True)

    @staticmethod
    def _stop_lines_of(tr, skip_vid: str = "") -> list:
        """stop_lines_for_series on the tree *tr* (see there)."""
        out = []
        for vid, v in tr.vessels.items():
            if vid == skip_vid:
                continue
            P = np.asarray(v.points, float)
            if P.ndim != 2 or len(P) < 2:
                continue
            if not v.parent and tr.runs_reversed(vid):
                out.append((P, True, True))      # unconnected branch
            else:
                pi = tr.proximal_idx(vid)
                out.append((P, pi == 0, pi != 0))
        return out

    def corotree_path_for_series(self, series_uid: str) -> str:
        """The .corotree.json path the dock loaded for *series_uid*'s CT (for the
        bottom-bar filename readout), or ""."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if b and "tree" in self._unloaded(b):
            return ""
        return (b.get("last_path") or "") if b else ""

    def territory_for_series(self, series_uid: str) -> bool:
        """True when a Territory result (TerritoryEngine) is computed for the CT
        showing *series_uid* (→ Territoryモード available)."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if b and self._unloaded(b) & {"terr", "tree", "full"}:
            return False                     # Unloaded (or its sources were)
        return bool(b and b.get("territory") is not None)

    def territory_path_for_series(self, series_uid: str) -> str:
        """The .territory.json path loaded / saved for *series_uid*'s CT (for
        the bottom-bar readout), or "" (none, or a fresh unsaved Calc)."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if b and self._unloaded(b) & {"terr", "tree", "full"}:
            return ""
        return (b.get("terr_path") or "") if b else ""

    def full_lv_path_for_series(self, series_uid: str) -> str:
        """The .FullLv.json path the dock loaded for *series_uid*'s CT (for the
        bottom-bar filename readout), or ""."""
        u = self.uid_for_series(series_uid) or (
            series_uid if series_uid in self._by_uid else "")
        b = self._by_uid.get(u) if u else None
        if b and "full" in self._unloaded(b):
            return ""
        return (b.get("full_lv_path") or "") if b else ""

    def overlay_spec(self, force: bool = False, uid: str | None = None) -> list:
        """The on-image overlay: one entry per VISIBLE vessel with 2+ points —
        its world-mm centreline, root colour and name — for the CT viewers to
        reproject onto their MPR planes. The currently-selected vessel is
        flagged so the viewer can highlight it. Empty while the ツリー表示 toggle
        is OFF (so the overlay only shows on demand) — unless *force* (the VR
        pane always shows the colour-coded coronaries). *uid* selects which
        source-CT's tree to emit (default: the active one); a hidden CT group
        (visible=False) emits nothing."""
        if not self._overlay_on and not force:
            return []
        if uid is None:
            uid = self._active_uid
        b = self._by_uid.get(uid)
        if b is None or not b.get("visible", True):
            return []
        if "tree" in self._unloaded(b):
            return []                        # Unloaded corotree: not drawn
        saved = self._active_uid
        self._active_uid = uid
        try:
            sel = self.selected_vid()
            out = []
            for vid, v in b["tree"].vessels.items():
                if vid in b["hidden"]:
                    continue
                pts = np.asarray(v.points, float)
                if pts.ndim != 2 or pts.shape[0] < 2:
                    continue
                out.append({
                    "vid": vid,
                    "name": v.name,
                    "points": pts.tolist(),
                    "root": self._root_role(vid),   # root system "LM"/"LAD"/…
                    "role": v.role,                 # OWN role (LM trunk ×1.5)
                    "color": self._root_color(self._root_role(vid)),
                    "selected": (vid == sel),
                })
            return out
        finally:
            self._active_uid = saved

    def refresh_ct_labels(self) -> None:
        """Re-derive each CT group's label from the now-loaded CT's live metadata
        (the shell calls this after a source CT is shown); repopulate only if a
        label actually changed, so it doesn't fight the user's interaction."""
        changed = False
        for uid, b in self._by_uid.items():
            if not b["tree"].vessels:
                continue
            new = self._uid_label(uid, b.get("series"))
            if new != b.get("label"):
                b["label"] = new
                changed = True
        if changed and not self._building:
            self._populate()

    def _push_overlay(self):
        """Ask the shell to fan the current overlay out to every CT viewer."""
        if self._shell is not None \
                and hasattr(self._shell, "coronary_overlay_refresh"):
            try:
                self._shell.coronary_overlay_refresh()
            except Exception:                            # noqa: BLE001
                pass

    def _push_targets_only(self):
        """Push ONLY the Target markers (fast) — used while DRAGGING a Target so the
        marker follows the cursor without rebuilding every tube / the VR volume mask."""
        if self._shell is not None \
                and hasattr(self._shell, "coronary_targets_only_refresh"):
            try:
                self._shell.coronary_targets_only_refresh()
            except Exception:                            # noqa: BLE001
                pass

    # -------------------------------------------------------- territory
    def load_full_lv(self, data_or_path, src_path: str = "",
                     keep_targets: bool = False) -> bool:
        """Load a FullLv (parsed dict OR a .FullLv.json path) as the LV side of
        the territory analysis, then compute + show the report. Public — the
        shell calls it on a .FullLv.json drop. *src_path* lets the caller record
        the source filename when it passes the parsed dict (so the Territory
        heading's source line is filled BEFORE the compute runs)."""
        data = data_or_path
        if isinstance(data_or_path, str):
            src_path = data_or_path
            try:
                with open(data_or_path, encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError) as exc:            # noqa: BLE001
                self._warn(t("FullLv 読込失敗: {e}", e=str(exc)))
                return False
        if not full_lv_mod.is_full_lv(data):
            self._warn(t("FullLv (.FullLv.json) 形式ではありません。"))
            return False
        fser = full_lv_mod.series_uid(data)
        # 案A: attach the FullLv to the CT bundle it belongs to (by series UID).
        # If that CT is loaded, switch to it FIRST so territory lands on the right
        # tree; otherwise keep the active CT and warn on a UID mismatch.
        match_uid = self.uid_for_series(fser) if fser else ""
        # No question when another CT's tree is active (user 2026-12-02): the
        # FullLv goes to ITS OWN CT's bundle below, and that CT is looked for
        # next — only when it can't be found is the user asked
        # (MainWindow.coronary_show_ct).
        # Attach the FullLv to ITS OWN series bundle (a loaded match, else a bundle
        # keyed by its own UID) — NEVER to a stale/empty active bundle from another
        # case. This keeps each case's LV in its own bundle (fixes case-2 FullLv
        # landing in case-1's bundle after 全消去 / when its CT isn't loaded yet).
        if fser:
            self._use_uid(match_uid or fser)
        self._full_lv_data = data
        if src_path:
            self._full_lv_path = src_path            # for the linked-file readout
        if not self._ct_dir:
            self._ct_dir = ((data.get("src") or {}).get("src_dir")) or ""
        if not keep_targets:
            self._targets = []
        # (keep_targets: Territory Calc — the Targets set / loaded from a
        # .territory.json stay, user 2026-11-30; _recompute_targets drops
        # any whose line is gone)
        self._compute_territory()
        return True

    # ---- .territory.json: save / load a Territory result -----------------
    # (Territory: Calc / Load / Save on the CT viewer.) The file LINKS to the
    # corotree.json + FullLv.json (+ their SHA-1, the Targets, the params and the
    # result as computed) — see core/territory_file.py.
    def territory_default_path(self) -> str:
        """Suggested XXXX.territory.json: next to the FullLv (else the corotree),
        named after the CT being analysed — 'PATIENT;20260629_Se006' (user
        2026-12-31: named after the FullLv / corotree it took another
        series' number — a source of mistakes); only when that CT's series
        is not known, after the FullLv (else the corotree)."""
        src = self._full_lv_path or self._last_path or ""
        d = os.path.dirname(src) if src else (self._ct_dir or "")
        stem = self._series_file_stem()
        if not stem:
            base = os.path.basename(src)
            for suf in (".FullLv.json", ".corotree.json", ".json"):
                if base.lower().endswith(suf.lower()):
                    base = base[:-len(suf)]
                    break
            stem = base or "territory"
        name = stem + ".territory.json"
        return os.path.join(d, name) if d else name

    def _series_file_stem(self) -> str:
        """The file-name stem of the CT this tree belongs to, as the LV files
        are named: 'PATIENT;20260629_Se006' (patient;date_Se + series
        number); '' when its series number is not known."""
        import re
        try:
            s = self._corotree_series_block() or {}
        except Exception:                                # noqa: BLE001
            s = {}
        sn = str(s.get("series_number") or "").strip()
        if not sn:
            return ""
        try:
            seno = "Se%03d" % int(sn)
        except (TypeError, ValueError):
            seno = "Se" + sn
        head = ";".join(str(p).strip() for p in (s.get("patient"),
                                                  s.get("date"))
                        if p and str(p).strip())
        stem = (head + "_" + seno) if head else seno
        return re.sub(r'[\\/:*?"<>|]', "_", stem).strip()

    def save_territory(self, path: str | None = None) -> bool:
        """Save the current Territory to a ``.territory.json``. Needs a computed
        Territory and SAVED corotree.json + FullLv.json (the file links to them).
        *path* None → a Save dialog (default XXXX.territory.json)."""
        if (self._territory is None or not self._tree.vessels
                or self._full_lv_data is None):
            self._warn(t("Territory が計算されていません。先に Calc を押してください。"))
            return False
        if not self._last_path:
            self._warn(t("先に冠動脈ツリーを .corotree.json に保存してください"
                         "（territory は corotree.json へのリンクを持ちます）。"))
            return False
        if not self._full_lv_path:
            self._warn(t("先に LV を .FullLv.json に保存してください"
                         "（territory は FullLv.json へのリンクを持ちます）。"))
            return False
        # the LIVE CT's folder (as the corotree save does): a CT found by
        # hand is recorded, not the stale saved path (user 2026-12-06)
        _sh = getattr(self, "_shell", None)
        if _sh is not None and hasattr(_sh, "coronary_series_meta"):
            try:
                live = (_sh.coronary_series_meta(self._ct_uid)
                        or {}).get("src_dir", "") or ""
            except Exception:                            # noqa: BLE001
                live = ""
            if live and os.path.isdir(live):
                self._ct_dir = live
        series = self._corotree_series_block()
        src_meta = {
            "series_uid": self._ct_uid, "src_dir": self._ct_dir,
            "patient": series.get("patient", ""),
            "date": series.get("date", ""),
            "series_number": series.get("series_number", ""),
        }
        from datetime import datetime
        res = {"myocardium_ml": (None if self._myo_ml is None
                                 else float(self._myo_ml)),
               "systems": [ln for ln in self._territory_summary_text().split(chr(10))
                           if ln],
               "targets": [f"{self._target_label(i)} {tg.get('pct', 0.0):.1f}% / "
                           f"{tg.get('ml', 0.0):.1f}mL"
                           for i, tg in enumerate(self._targets, 1)]}
        data, err = territory_file_mod.build(
            src_meta=src_meta,
            corotree_path=self._last_path, full_lv_path=self._full_lv_path,
            targets=[dict(tg) for tg in self._targets],
            params={"territory_opacity": float(getattr(self, "_terr_alpha", 0.45)),
                    "targets_shown": bool(getattr(self, "_targets_shown", True))},
            result=res, saved_at=datetime.now().strftime("%Y%m%d;%H%M"))
        if data is None:
            self._warn(t("territory を保存できません: {e}", e=t(err)))
            return False
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, t("Territory を保存"), self.territory_default_path(),
                t("Territory (*.territory.json)"))
            if not path:
                return False
        if not path.lower().endswith(".territory.json"):
            stem = path[:-5] if path.lower().endswith(".json") else path
            path = stem + ".territory.json"
        try:
            from multi_dicomviewer.core.file_backup import backup_existing
            backup_existing(path)                # the previous version → .bak
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except OSError as exc:
            self._warn(t("保存に失敗しました: {e}", e=str(exc)))
            return False
        self._bundle()["terr_path"] = path
        self._bundle()["terr_base"] = self._terr_sig()
        self._hint.setText(t("Territory を保存しました: {p}",
                             p=os.path.basename(path)))
        return True

    def load_territory(self, data, coro, full, path: str = "",
                       coro_path: str = "", lv_path: str = "") -> bool:
        """Install a Territory from its .territory.json + the two linked files
        already parsed (the shell resolves the links): restores the tree, the
        FullLv, the Targets and the params, then recomputes the Territory."""
        if not territory_file_mod.is_territory(data):
            self._warn(t("Territory (.territory.json) 形式ではありません。"))
            return False
        if not isinstance(coro, dict) or not full_lv_mod.is_full_lv(full):
            self._warn(t("リンク先 (corotree.json / FullLv.json) の中身が不正です。"))
            return False
        uid = (territory_file_mod.series_uid(data)
               or full_lv_mod.series_uid(full)
               or (coro.get("series") or {}).get("series_uid", "") or "")
        ser = coro.get("series") or {}
        match = self.uid_for_series(uid) if uid else ""
        self._use_uid(match or uid, ct_dir=(territory_file_mod.src_dir(data)
                                            or full_lv_mod.src_dir(full)),
                      series=ser)
        _old = self._tree
        self._tree = CoronaryTree.from_json(coro)
        self._tree.carry_marks(_old)             # set before this file: kept
        self._dedupe_tree()
        self._hidden.clear()
        self._last_path = coro_path or territory_file_mod.corotree_path(data)
        self._full_lv_path = lv_path or territory_file_mod.full_lv_path(data)
        self._bundle()["terr_path"] = path or ""
        p = territory_file_mod.params(data)
        if "territory_opacity" in p:
            try:
                self._terr_alpha = max(0.0, min(1.0, float(p["territory_opacity"])))
                self._sync_terr_alpha_combo()
            except Exception:                            # noqa: BLE001
                pass
        if "targets_shown" in p:
            self._targets_shown = bool(p["targets_shown"])
        self._full_lv_data = full
        self._targets = [{"vid": tg.get("vid"), "idx": int(tg.get("idx", 0)),
                          "hidden": bool(tg.get("hidden", False)),
                          "name": str(tg.get("name", "") or "")}
                         for tg in territory_file_mod.targets(data)
                         if tg.get("vid")]
        if not getattr(self, "_targets_shown", True):
            for tg in self._targets:             # one show flag per target
                tg["hidden"] = True
            self._targets_shown = True
        self._populate()
        self._compute_territory(calc=True)   # engine + targets + overlay
        self._bundle()["terr_base"] = self._terr_sig()
        self._hint.setText(t("Territory を読込みました: {p}",
                             p=os.path.basename(path) if path else "territory"))
        return self._territory is not None

    def _sync_terr_alpha_combo(self) -> None:
        """Reflect self._terr_alpha on the 透過度 combo without re-triggering it."""
        combo = getattr(self, "_terr_alpha_combo", None)
        if combo is None:
            return
        tp = int(round((1.0 - float(self._terr_alpha)) * 100))
        i = combo.findData(tp)
        if i >= 0:
            combo.blockSignals(True)
            combo.setCurrentIndex(i)
            combo.blockSignals(False)

    def _compute_territory(self, calc: bool = False) -> None:
        """Re-entrancy guard around the actual compute. _run_busy pumps the event
        loop (QApplication.processEvents) while the busy dialog is up, which can
        deliver an event that calls _compute_territory again mid-run — re-opening
        the dialog in an endless show/hide loop (the Mac hang on a corotree +
        FullLv drop). Coalesce to the in-flight compute instead.

        The Territory is computed only once the user asked for it (user
        2026-11-19): 「Territory: Calc」 (main_window arms the bundle's
        one-shot ``terr_calc``) or a loaded .territory.json (*calc* True).
        Any tree edit afterwards does NOT recompute (user 2026-11-25: every
        edit re-ran the slow compute) — it blanks the result (「—」) until
        Calc is pressed again."""
        if getattr(self, "_computing_territory", False):
            return
        if getattr(self, "_rename_only", False) and not calc:
            return                       # a name change keeps the result
        b = self._bundle()
        if not (calc or b.pop("terr_calc", False)):
            self._territory_blank()
            return
        self._computing_territory = True
        try:
            self._compute_territory_impl()
        finally:
            self._computing_territory = False

    def _territory_blank(self) -> None:
        """No Territory yet (Calc not pressed): an empty result + readout."""
        had = self._territory is not None
        self._territory = None
        self._myo_ml = None
        self._terr_lbl.setText(
            t("Territory: FullLv 未読込") if self._full_lv_data is None
            else t("Territory: 未計算（Calc で計算）"))
        self._terr_out.setPlainText("")
        if had:
            try:
                self._populate()
                self._refresh_targets_table()
                self._push_territory()
            except Exception:                            # noqa: BLE001
                pass

    def _compute_territory_impl(self) -> None:
        """(Re)build the TerritoryEngine from the current tree + loaded FullLv and
        refresh the report. Called on FullLv load and whenever the tree changes
        (assignment depends on the centrelines)."""
        self._territory = None
        self._myo_ml = None
        if self._full_lv_data is None:
            self._terr_lbl.setText(t("Territory: FullLv 未読込"))
            self._terr_out.setPlainText("")
            self._refresh_targets_table()
            return
        if not self._tree.vessels:
            self._terr_lbl.setText(t("Territory: 血管なし"))
            self._terr_out.setPlainText("")
            return
        lvf = LVFunction.from_full(self._full_lv_data)
        if lvf is None:
            self._terr_lbl.setText(t("Territory: 心筋を構築できません"))
            self._terr_out.setPlainText("")
            return
        # The engine build (nearest-centreline assignment of every myocardial
        # voxel) + the tree/overlay refresh is the slow part — run it behind a busy
        # window so the tree display doesn't look stuck.
        def _work():
            lines, eng = format_territory_report(self._tree, lvf)
            self._territory = eng
            self._myo_ml = float(lvf.myocardial_volume_ml())
            self._terr_lbl.setText(
                t("Territory: 心筋(緻密層) {v:.1f} mL", v=self._myo_ml))
            self._terr_out.setPlainText("\n".join(lines))
            self._populate()             # fill the 心筋量 column (engine now exists)
            self._recompute_targets()
            self._push_overlay()
            self._push_territory()
        try:
            self._run_busy(t("Territory を計算中…"), _work)
        except Exception as exc:                            # noqa: BLE001
            self._terr_out.setPlainText(t("解析失敗: {e}", e=str(exc)))
            return

    def _myo_text(self, vid: str) -> str:
        """Territory at the vessel's PROXIMAL point = its WHOLE subtree from the
        ostium, as 'ml mL / pct%'. 「—」 when not computed (no Calc yet, or
        the tree was edited since). A parent includes its children, so values
        nest and the sum can exceed 100% (expected)."""
        eng = self._territory
        if vid not in self._tree.vessels:
            return ""
        if eng is None:
            return "—" if self._full_lv_data is not None else ""
        try:
            _mask, ml = eng.territory(vid, self._tree.proximal_idx(vid))
        except Exception:                                # noqa: BLE001
            return ""
        pct = (100.0 * ml / self._myo_ml) if self._myo_ml else 0.0
        # % to 1 decimal (same precision as the mL), right-aligned 5 wide so the %
        # sign lines up; then the mL starts right after "/ " (monospace column → the
        # mL start lines up too, with only a single space after the slash).
        return f"{pct:>5.1f}% / {ml:.1f}mL"

    def _recompute_targets(self) -> None:
        """Recompute each target's mL / % against the current engine, dropping any
        whose vessel no longer exists; then refill the table."""
        eng = self._territory
        good = []
        for tg in self._targets:
            vid = tg["vid"]
            if eng is None or vid not in self._tree.vessels:
                continue
            n = self._tree.vessels[vid].n
            idx = max(0, min(int(tg["idx"]), n - 1))
            _mask, ml = eng.territory(vid, idx)
            pct = (100.0 * ml / self._myo_ml) if self._myo_ml else 0.0
            good.append({"vid": vid, "idx": idx, "ml": ml, "pct": pct,
                         "hidden": tg.get("hidden", False),
                         "name": tg.get("name", "") or ""})
        self._targets = good
        self._refresh_targets_table()

    def _refresh_targets_table(self) -> None:
        self._targets_w.blockSignals(True)      # our own setCheckState re-entrancy
        self._targets_w.clear()
        for i, tg in enumerate(self._targets, 1):
            v = self._tree.vessels.get(tg["vid"])
            # Show the vessel's OWN name exactly as the tree does (e.g. S@L… / D@L…)
            # — short_vessel_name mangles already-short names (S@LAD → LAD) and the
            # root-role prefix was misleading for a branch.
            label = v.name if v is not None else tg["vid"]
            # 位置 = arc-length from the vessel's PROXIMAL end as a % of its length
            # (points are uniform arc-length samples, so idx maps linearly).
            n = v.n if v is not None else 1
            pos = (100.0 * int(tg["idx"]) / (n - 1)) if n > 1 else 0.0
            # Col 0 = checkbox only (empty text); col 1 = centred BLACK Target
            # number; then 血管 / 位置 / 心筋% / 灌流域mL.
            calc = self._territory is not None   # 「—」 until Calc
            it = QTreeWidgetItem(["", str(i), label, f"{pos:.0f}%",
                                  f"{tg['pct']:.1f}%" if calc else "—",
                                  f"{tg['ml']:.1f}" if calc else "—"])
            it.setData(0, _UID_ROLE, i - 1)     # row → index into _targets
            it.setTextAlignment(1, Qt.AlignmentFlag.AlignHCenter
                                | Qt.AlignmentFlag.AlignVCenter)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            hidden = tg.get("hidden", False)
            it.setCheckState(0, Qt.CheckState.Unchecked if hidden
                             else Qt.CheckState.Checked)
            # Target number black (grey when hidden).
            it.setForeground(1, QColor("#999999" if hidden else "#000000"))
            if hidden:
                for c in range(self._targets_w.columnCount()):
                    it.setForeground(c, QColor("#999999"))
            nm = str(tg.get("name", "") or "")
            if nm:
                it.setToolTip(1, nm)
            self._targets_w.addTopLevelItem(it)
        self._targets_w.blockSignals(False)
        self._sync_targets_vis_btn()
        self._target_mgr_refresh()

    def _on_target_item_changed(self, it, col):
        """Column-0 checkbox toggled → set that target's hidden flag and refresh."""
        if col != 0:
            return
        ti = it.data(0, _UID_ROLE)
        if not (isinstance(ti, int) and 0 <= ti < len(self._targets)):
            return
        hidden = (it.checkState(0) != Qt.CheckState.Checked)
        if self._targets[ti].get("hidden", False) == hidden:
            return                               # no real change (avoid churn)
        self._targets[ti]["hidden"] = hidden
        # Deferred: the refresh clear()s the table, deleting *it* inside its
        # own itemChanged (use-after-free crash risk, as with 除外).
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, self._refresh_targets_table)
        self._push_target_view()

    def add_target(self, vid: str, idx: int) -> None:
        """Public (shell): set a Target at (vid, idx) — a click on the CT vessel.
        Adds it, computes its distal territory, refreshes the table + overlay."""
        if self._territory is None or vid not in self._tree.vessels:
            return
        n = self._tree.vessels[vid].n
        idx = max(0, min(int(idx), n - 1))
        _mask, ml = self._territory.territory(vid, idx)
        pct = (100.0 * ml / self._myo_ml) if self._myo_ml else 0.0
        self._targets.append({"vid": vid, "idx": idx, "ml": ml, "pct": pct,
                              "hidden": False})
        self._refresh_targets_table()
        # The red dot is instant, but the territory colour-fill + VR surfaces take
        # a moment — show a busy window so it doesn't look stuck.
        self._run_busy(t("灌流域を計算中…"),
                       lambda: (self._push_overlay(), self._push_territory()))

    def _run_busy(self, msg, fn):
        """Run *fn* behind a modal busy window (the territory colour-fill / VR
        rebuild is a short but visible wait). An indeterminate (marquee) bar + an
        animated trailing '…' make the window read as actively working rather than
        frozen. NOTE: a single heavy VTK/CPU step blocks the GUI thread, so the
        dots advance at step boundaries, not perfectly continuously — the VR pane
        itself animates during its build (see _vr_busy_frame)."""
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QApplication, QProgressDialog
        dlg = QProgressDialog(msg, "", 0, 0, self)
        dlg.setWindowTitle(t("Territory"))
        dlg.setCancelButton(None)
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setValue(0)
        dots = {"n": 0}

        def _tick():
            dots["n"] = (dots["n"] + 1) % 4
            dlg.setLabelText(msg + "．" * dots["n"])

        anim = QTimer(dlg)
        anim.timeout.connect(_tick)
        anim.start(300)
        dlg.show()
        QApplication.processEvents()
        try:
            return fn()
        finally:
            anim.stop()
            dlg.reset()
            dlg.deleteLater()

    def _toggle_targets_shown(self):
        """全ターゲット 表示 / 非表示: sets EVERY target's own show flag (so the
        per-target checkboxes here and in Territory Manage always match what
        is drawn — user 2026-11-27) — any shown → all hidden, else all shown."""
        any_shown = self._targets_shown and any(
            not tg.get("hidden", False) for tg in self._targets)
        for tg in self._targets:
            tg["hidden"] = any_shown
        self._targets_shown = True
        self._sync_targets_vis_btn()
        self._refresh_targets_table()
        self._push_target_view()

    def _sync_targets_vis_btn(self) -> None:
        b = getattr(self, "_targets_vis_btn", None)
        if b is not None:
            any_shown = self._targets_shown and any(
                not tg.get("hidden", False) for tg in self._targets)
            b.setText(t("非表示") if any_shown else t("表示"))

    def _push_target_view(self) -> None:
        """A target show / hide / name / delete: DRAW only — the markers and the
        colour map from the cached masks (user 2026-11-27: every click rebuilt
        all the coronary tubes and composed the territory twice). Nothing is
        recomputed."""
        self._push_targets_only()
        self._push_territory()

    def _delete_last_target(self):
        if self._targets:
            self._target_undo_push()
            self._targets.pop()
            self._refresh_targets_table()
            self._push_target_view()

    # ---- 元に戻す for target deletes (Territory Manage; not Ctrl+Z) ------
    def _target_undo_stack(self) -> list:
        """The active CT's undo stack of target lists (before each delete)."""
        by = self.__dict__.setdefault("_tgt_undo_by", {})
        return by.setdefault(self._active_uid or "", [])

    def _target_undo_push(self) -> None:
        import copy
        st = self._target_undo_stack()
        st.append(copy.deepcopy(list(self._targets)))
        del st[:-50]                             # bounded

    def target_undo_available(self) -> bool:
        return bool(self._target_undo_stack())

    def target_undo(self) -> bool:
        """Bring back the targets as they were before the last delete (names
        and the hidden state too). True = something was restored."""
        st = self._target_undo_stack()
        if not st:
            return False
        prev = st.pop()
        keep = []
        for tg in prev:
            vid = tg.get("vid")
            if vid not in self._tree.vessels:
                continue                         # its vessel is gone
            if self._territory is not None:
                try:
                    _m, ml = self._eng_territory(vid, int(tg.get("idx", 0)))
                    tg["ml"] = ml
                    tg["pct"] = ((100.0 * ml / self._myo_ml)
                                 if self._myo_ml else 0.0)
                except Exception:                        # noqa: BLE001
                    pass
            keep.append(tg)
        self._targets = keep
        self._refresh_targets_table()
        self._push_target_view()
        return True

    def _eng_territory(self, vid, idx):
        """eng.territory(vid, idx) cached per engine — a target's mask is
        computed ONCE, then only drawn (show / hide / name / colour)."""
        eng = self._territory
        if eng is None:
            return None, 0.0
        c = getattr(self, "_terr_mask_cache", None)
        if c is None or c.get("eng") is not eng:
            c = self._terr_mask_cache = {"eng": eng, "m": {}}
        k = (vid, int(idx))
        hit = c["m"].get(k)
        if hit is None:
            hit = c["m"][k] = eng.territory(vid, int(idx))
            if len(c["m"]) > 64:                 # bounded (drags add many)
                c["m"].pop(next(iter(c["m"])))
        return hit

    def _territory_full_mask(self):
        """Full-volume 0/1 [z,y,x] mask of the SELECTED target's distal territory
        (or the union of all targets when none is selected), for the CT tint.
        None when there is nothing to draw."""
        eng = self._territory
        if eng is None or not self._targets or not self._targets_shown:
            return None
        fd = self._full_lv_data or {}
        bld = fd.get("bld") or {}
        epi = fd.get("epi") or {}
        sp = bld.get("spacing") or epi.get("spacing")
        vs = ((bld.get("endo") or {}).get("vol_shape")
              or (epi.get("region") or {}).get("vol_shape"))
        if not sp or not vs:
            return None
        sx, sy, sz = (float(s) for s in sp)
        vs = [int(s) for s in vs]
        # the show checkboxes alone decide (user 2026-11-27: a selected row
        # no longer tints only its own target — that read as a mismatch)
        tgs = [tg for tg in self._targets if not tg.get("hidden")]
        full = np.zeros(vs, bool)
        for tg in tgs:
            mask_v, _ml = self._eng_territory(tg["vid"], tg["idx"])
            c = eng.centers[mask_v]
            if len(c) == 0:
                continue
            fx = np.clip(np.round(c[:, 0] / sx).astype(int), 0, vs[2] - 1)
            fy = np.clip(np.round(c[:, 1] / sy).astype(int), 0, vs[1] - 1)
            fz = np.clip(np.round(c[:, 2] / sz).astype(int), 0, vs[0] - 1)
            full[fz, fy, fx] = True
        return full

    def _territory_systems_full(self):
        """Full-volume int-label [z,y,x] map of the perfusion territories for the
        CT colour overlay: 1=LAD, 2=LCX, 3=RCA (the whole myocardium partitioned by
        nearest-coronary system), and 4=a set Target's distal territory ON TOP of
        the base. Returns (label_mask uint8, TERRITORY_FILLS) or (None, None)."""
        eng = self._territory
        if eng is None or not self._territory_on:
            return None, None
        fd = self._full_lv_data or {}
        bld = fd.get("bld") or {}
        epi = fd.get("epi") or {}
        sp = bld.get("spacing") or epi.get("spacing")
        vs = ((bld.get("endo") or {}).get("vol_shape")
              or (epi.get("region") or {}).get("vol_shape"))
        if not sp or not vs:
            return None, None
        sx, sy, sz = (float(s) for s in sp)
        vs = [int(s) for s in vs]
        c = eng.centers
        if len(c) == 0:
            return None, None
        code_to_vid = eng.assignment["code_to_vid"]
        roles = tuple(self._root_role(vid) for vid in code_to_vid)
        # The LAD/LCX/RCA base map only depends on the engine + the roles:
        # built ONCE, then copied (user 2026-11-27: the colour map was rebuilt
        # from scratch on every target show / hide).
        bc = getattr(self, "_terr_base_cache", None)
        if not (bc is not None and bc["eng"] is eng and bc["roles"] == roles
                and bc["vs"] == tuple(vs) and bc["sp"] == (sx, sy, sz)):
            fx = np.clip(np.round(c[:, 0] / sx).astype(int), 0, vs[2] - 1)
            fy = np.clip(np.round(c[:, 1] / sy).astype(int), 0, vs[1] - 1)
            fz = np.clip(np.round(c[:, 2] / sz).astype(int), 0, vs[0] - 1)
            code = np.asarray(eng.assignment["code"])
            # per-vessel-code → LAD/LCX/RCA label (1/2/3); 0 = LM stub / none.
            clabel = np.zeros(len(code_to_vid), np.uint8)
            for ci, role in enumerate(roles):
                clabel[ci] = _ROLE_TERR_LABEL.get(role, 0)
            safe = np.clip(code, 0, max(0, len(code_to_vid) - 1))
            labels_v = np.where(code >= 0, clabel[safe], 0).astype(np.uint8)
            base = np.zeros(vs, np.uint8)
            base[fz, fy, fx] = labels_v
            bc = self._terr_base_cache = {
                "eng": eng, "roles": roles, "vs": tuple(vs),
                "sp": (sx, sy, sz), "fx": fx, "fy": fy, "fz": fz,
                "base": base}
        fx, fy, fz = bc["fx"], bc["fy"], bc["fz"]
        full = bc["base"].copy()
        # Target territories → labels 4..9 by target NUMBER (Target1..6), each its
        # own colour, ON TOP of the base (honours per-target hidden + selection).
        if self._targets_shown and self._targets:
            # the show checkboxes alone decide which targets are tinted (a
            # selected row no longer limits it — user 2026-11-27)
            picks = [i for i in range(len(self._targets))
                     if not self._targets[i].get("hidden")]
            for i in picks:
                tg = self._targets[i]
                mv, _ml = self._eng_territory(tg["vid"], tg["idx"])
                if mv.any():
                    full[fz[mv], fy[mv], fx[mv]] = 5 + (i % 6)   # Target(i+1): 5..10
        # Colours: LAD/LCX/RCA/LM systems (configurable hue, user opacity) then the
        # six Target fills (labels 5..10), so index = label-1.
        line = (self._coro_params or {}).get("line_colors") or {}
        alpha = float(getattr(self, "_terr_alpha", 0.45))

        def _fill(role, a=alpha):
            c = QColor(line.get(role) or ROOT_COLORS.get(role) or "#888888")
            return (c.redF(), c.greenF(), c.blueF(), a)

        colors = [_fill("LAD"), _fill("LCX"), _fill("RCA"), _fill("LM")]
        colors += [self._target_rgba(n) for n in range(1, 7)]   # T1..T6
        return full, colors

    def _territory_summary_text(self) -> str:
        """Compact per-system summary (myocardium + LM/LAD/LCX/RCA %/mL), one line
        each, for the VR overlay. Empty when nothing is computed."""
        eng = self._territory
        if eng is None or self._myo_ml is None:
            # not computed (no Calc yet / edited since): 「—」 like the panel
            if self._full_lv_data is None or not self._tree.vessels:
                return ""
            roles = [self._tree.vessels[vid].role for vid in self._tree.roots()]
            return "\n".join(["Myocardium —"] + [
                f"{r} —" for r in ("LM", "LAD", "LCX", "RCA") if r in roles])
        total = eng.myocardium_ml
        by_role: dict = {}
        for vid in self._tree.roots():
            v = self._tree.vessels[vid]
            _m, ml = self._eng_territory(vid, self._tree.proximal_idx(vid))
            by_role[v.role] = by_role.get(v.role, 0.0) + ml
        lines = [f"Myocardium {self._myo_ml:.1f}mL"]
        for role in ("LM", "LAD", "LCX", "RCA"):
            if role in by_role:
                ml = by_role[role]
                pct = (100.0 * ml / total) if total > 0 else 0.0
                lines.append(f"{role} {pct:.1f}% / {ml:.1f}mL")
        return "\n".join(lines)

    def _target_summary_text(self) -> str:
        """Per-target list for the VR bottom-left overlay: 'Target-N pct%/mL' for
        each VISIBLE target, same %/mL style as the per-system summary. Empty when
        no targets are shown."""
        if not self._targets_shown or not self._targets:
            return ""
        lines = []
        for i, tg in enumerate(self._targets, 1):
            if tg.get("hidden"):
                continue
            if self._territory is None:          # 「—」 until Calc
                lines.append(f"{self._target_label(i)} —")
                continue
            lines.append(f"{self._target_label(i)} {tg.get('pct', 0.0):.1f}% / "
                         f"{tg.get('ml', 0.0):.1f}mL")
        return "\n".join(lines)

    def _target_label(self, n: int) -> str:
        """The n-th (1-based) target's display name: its own name (Territory
        Manage) or 「Target-N」."""
        i = int(n) - 1
        if 0 <= i < len(self._targets):
            nm = str(self._targets[i].get("name", "") or "").strip()
            if nm:
                return nm
        return f"Target-{int(n)}"

    def set_target_name(self, n: int, name: str) -> None:
        """Territory Manage: name the n-th (1-based) target — shown instead of
        「Target-N」 in the right pane's bottom-right result (and saved in the
        .territory.json)."""
        i = int(n) - 1
        if not (0 <= i < len(self._targets)):
            return
        name = str(name or "").strip()
        if str(self._targets[i].get("name", "") or "") == name:
            return
        self._targets[i]["name"] = name
        self._refresh_targets_table()
        self._push_territory()               # the VR target text (no recompute)

    def open_target_manager(self) -> None:
        """「Territory Manage」 (row 3) / a right-click on the VR target result:
        the target list in its own window (raised when already open)."""
        dlg = getattr(self, "_target_mgr", None)
        if dlg is None:
            from multi_dicomviewer.ui.territory_manager import \
                TerritoryManagerDialog
            dlg = TerritoryManagerDialog(self, self.window())
            self._target_mgr = dlg
        dlg.refresh()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _target_mgr_refresh(self) -> None:
        dlg = getattr(self, "_target_mgr", None)
        if dlg is not None and dlg.isVisible():
            try:
                dlg.refresh()
            except Exception:                    # noqa: BLE001
                pass

    def _push_territory(self):
        """Compute the perfusion-territory colour map (LAD/LCX/RCA + Target) and
        ask the shell to overlay it on the CT (cleared when the 領域色 toggle is
        off); also push the per-system summary text for the VR overlay. Gated on
        the independent 領域色 (_territory_on) flag, NOT the tree overlay."""
        if self._shell is None \
                or not hasattr(self._shell, "coronary_territory_refresh"):
            return
        if self._territory_on:
            mask, colors = self._territory_systems_full()
        else:
            mask, colors = None, None
        try:
            self._shell.coronary_territory_refresh(mask, colors)
        except Exception:                                # noqa: BLE001
            pass
        if hasattr(self._shell, "coronary_territory_summary"):
            txt = self._territory_summary_text() if self._territory_on else ""
            try:
                self._shell.coronary_territory_summary(txt)
            except Exception:                            # noqa: BLE001
                pass
        if hasattr(self._shell, "coronary_target_summary"):
            ttxt = self._target_summary_text() if self._overlay_on else ""
            try:
                self._shell.coronary_target_summary(ttxt)
            except Exception:                            # noqa: BLE001
                pass

    def _toggle_target_mode(self):
        if self._target_btn is None:         # (no 設定 button since 6.1.0)
            return
        self._target_mode = self._target_btn.isChecked()
        if self._target_mode and self._territory is None:
            self._warn(t("先に FullLv を読み込んでください（Territory 未計算）。"))
            self._target_btn.setChecked(False)
            self._target_mode = False
            return
        if self._shell is not None \
                and hasattr(self._shell, "coronary_target_mode"):
            self._shell.coronary_target_mode(self._target_mode)

    def _on_target_selection(self):
        self._push_target_view()      # re-highlight / re-tint (draw only)

    def _clear_targets(self):
        if self._targets:
            self._target_undo_push()
        self._targets = []
        self._refresh_targets_table()
        self._push_target_view()

    def toggle_target_n(self, n: int) -> None:
        """Show/hide the n-th (1-based) target's territory — used by the VR pane's
        right-click on a target marker."""
        i = int(n) - 1
        if 0 <= i < len(self._targets):
            self._targets[i]["hidden"] = not self._targets[i].get("hidden", False)
            self._refresh_targets_table()
            self._push_target_view()

    def delete_target_n(self, n: int) -> None:
        """Delete the n-th (1-based) target — used by the VR pane's right-click on
        a target marker."""
        i = int(n) - 1
        if 0 <= i < len(self._targets):
            self._target_undo_push()
            del self._targets[i]
            self._refresh_targets_table()
            self._push_target_view()

    def move_target_n(self, n: int, vid: str, idx: int,
                      phase: str = "end") -> None:
        """Move the n-th (1-based) target to (vid, idx) — a VR marker drag.

        *phase* 'preview' (during the drag) just repositions the marker via the overlay
        so it FOLLOWS the cursor — cheap, no territory recompute, no busy window. On the
        first preview of a drag the target's pre-move state is remembered (for 元に戻る).
        *phase* 'end' (on release) leaves the marker where it was dropped and asks
        whether to recompute here — so a wrong drop doesn't waste a (slow) recompute,
        and the point no longer drifts in an endless 再計算 loop."""
        i = int(n) - 1
        if not (0 <= i < len(self._targets)):
            return
        if self._territory is None or vid not in self._tree.vessels:
            return
        nn = self._tree.vessels[vid].n
        idx = max(0, min(int(idx), nn - 1))
        if phase == "preview":
            # Remember the pre-drag state ONCE (for 元に戻る), then move the marker only
            # (targets-only push → no tube / VR-mask rebuild → the drag stays smooth).
            dr = getattr(self, "_target_drag", None)
            if dr is None or dr.get("n") != n:
                self._target_drag = {"n": n, "orig": dict(self._targets[i])}
            self._targets[i].update({"vid": vid, "idx": idx})
            self._push_targets_only()
            return
        # phase == "end": the marker is ALREADY at the drop (cheap preview push), so
        # DON'T rebuild the overlay / territory here — that redraw was the wait the
        # user felt before the dialog. Just ask (deferred so the modal isn't opened
        # from inside the VR pointer handler) whether to recompute at this point.
        self._targets[i].update({"vid": vid, "idx": idx})
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._confirm_target_move(int(n), vid, int(idx)))

    def _confirm_target_move(self, n: int, vid: str, idx: int) -> None:
        """After a Target drag ends, ask INSTANTLY (no recompute/redraw yet) what to
        do at the new point. 再計算 = recompute + redraw the territory from here;
        元の位置に戻る = just move the marker back (no recompute, no redraw)."""
        i = int(n) - 1
        if not (0 <= i < len(self._targets)):
            self._target_drag = None
            return
        dr = getattr(self, "_target_drag", None)
        orig = dr.get("orig") if dr else None
        box = QMessageBox(self)
        box.setWindowTitle(t("ターゲット移動"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(t("この点で灌流域を再計算しますか？"))
        b_calc = box.addButton(t("再計算"), QMessageBox.ButtonRole.AcceptRole)
        b_undo = box.addButton(t("元の位置に戻る"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_calc)
        box.exec()
        ch = box.clickedButton()
        if ch is b_calc:
            # This target's colour off first (user 2026-12-18: the old
            # territory stayed tinted while the new one was computed — なし,
            # then the new colour once it is ready). The marker stays.
            was_hidden = bool(self._targets[i].get("hidden"))
            if not was_hidden:
                self._targets[i]["hidden"] = True
                try:
                    self._push_territory()
                    from PyQt6.QtWidgets import QApplication
                    QApplication.processEvents()
                finally:
                    self._targets[i]["hidden"] = False
            # Recompute the territory at the new point, THEN redraw (behind a busy
            # window) — only now, after the user asked for it.
            _mask, ml = self._territory.territory(vid, idx)
            pct = (100.0 * ml / self._myo_ml) if self._myo_ml else 0.0
            self._targets[i].update({"vid": vid, "idx": idx, "ml": ml, "pct": pct})
            self._refresh_targets_table()
            self._run_busy(t("灌流域を再計算中…"),
                           lambda: (self._push_overlay(), self._push_territory()))
        elif orig is not None:
            # 元の位置に戻る (or dialog dismissed): move the marker back ONLY — cheap
            # targets-only push, no territory recompute and no full overlay redraw.
            self._targets[i] = dict(orig)
            self._refresh_targets_table()
            self._push_targets_only()
        self._target_drag = None

    def _targets_menu(self, pos):
        it = self._targets_w.itemAt(pos)
        if it is None:
            return
        ti = it.data(0, _UID_ROLE)
        if not (isinstance(ti, int) and 0 <= ti < len(self._targets)):
            return
        hidden = self._targets[ti].get("hidden", False)
        menu = QMenu(self)
        a_vis = menu.addAction(t("表示") if hidden else t("非表示"))
        a_del = menu.addAction(t("削除"))
        col_menu = menu.addMenu(t("領域の色変更"))
        col_acts = {}
        for name, hexv in TARGET_COLOR_CHOICES:
            col_acts[col_menu.addAction(t(name))] = hexv
        a_custom = col_menu.addAction(t("その他…"))
        ch = menu.exec(self._targets_w.viewport().mapToGlobal(pos))
        if ch is a_vis:
            self._targets[ti]["hidden"] = not hidden
            self._refresh_targets_table()
            self._push_target_view()
        elif ch is a_del:
            del self._targets[ti]
            self._refresh_targets_table()
            self._push_target_view()
        elif ch in col_acts:
            self.set_target_color(col_acts[ch], ti + 1)
        elif ch is a_custom:
            self._pick_target_color(ti + 1)

    def _pick_target_color(self, n: int = 1) -> None:
        """Open a full colour picker for Target *n*'s territory/marker colour."""
        from PyQt6.QtWidgets import QColorDialog
        cur = QColor(self._target_hex(n))
        c = QColorDialog.getColor(cur, self, t("ターゲット{n}の色", n=n))
        if c.isValid():
            self.set_target_color(c.name(), n)

    def set_target_color(self, hex_or_color, n: int = 1) -> None:
        """Set Target *n*'s colour (its 6-slot palette entry, persisted to
        Settings so it stays), then refresh. Accepts a '#rrggbb' string. *n* comes
        from the panel's target table or the VR right-click (both 1-based)."""
        c = QColor(hex_or_color)
        if not c.isValid():
            return
        slot = (int(n) - 1) % 6
        tc = list((self._coro_params or {}).get("target_colors")
                  or settings_mod.CORONARY_PARAMS_DEFAULT["target_colors"])
        while len(tc) < 6:
            tc.append(settings_mod.CORONARY_PARAMS_DEFAULT["target_colors"][len(tc)])
        tc[slot] = c.name()
        self._coro_params["target_colors"] = tc
        settings_mod.save_coronary_params(self._coro_params)   # persist the slot
        self._run_busy(t("灌流域を再描画中…"),
                       lambda: (self._refresh_targets_table(),
                                self._push_target_view()))

    def target_specs(self, uid: str | None = None) -> list:
        """Target markers/territories for the CT overlay: each = the target 3-D
        point (on its vessel) + its distal territory volume, for the viewer to
        draw a marker (and, later, a colour fill). Empty when the overlay is off
        or nothing is set. Territory/Target analysis is single-CT (the active
        one), so a pane showing a DIFFERENT source CT gets nothing (*uid*)."""
        if uid is not None and uid != self._active_uid:
            return []
        if not self._overlay_on or not self._targets or not self._targets_shown:
            return []
        sel = None
        it = self._targets_w.currentItem()
        if it is not None:
            sel = it.data(0, _UID_ROLE)
        out = []
        for i, tg in enumerate(self._targets):
            if tg.get("hidden"):
                continue
            v = self._tree.vessels.get(tg["vid"])
            if v is None:
                continue
            pts = np.asarray(v.points, float)
            idx = max(0, min(int(tg["idx"]), len(pts) - 1))
            out.append({
                "n": i + 1,
                "vid": tg["vid"],
                "idx": idx,
                "point": pts[idx].tolist(),
                "ml": tg["ml"],
                "pct": tg["pct"],
                "selected": (i == sel),
                "color": self._target_hex(i + 1),   # per-target colour (1..6)
            })
        return out

    def _menu(self, pos):
        it = self._tree_w.itemAt(pos)
        self._activate_item_ct(it)      # 案A: operate on the clicked item's CT
        vid = it.data(0, _UID_ROLE) if it is not None else None
        menu = QMenu(self)
        # 選択 / 選択を解除 (user 2026-11-29): the line selected = orange on
        # the image (its right-click ▸ 編集 there); un-select from here too
        cur = self.selected_vid()
        ed_now = self.editing_vid()
        a_sel = menu.addAction(t("選択"))
        a_sel.setEnabled(vid is not None and vid != cur and not ed_now)
        a_unsel = menu.addAction(t("選択を解除"))
        a_unsel.setEnabled((bool(cur) or bool(self._tree_w.selectedItems()))
                           and not ed_now)       # editing: 編集終了 first
        # 編集 / 編集終了 (user 2026-11-30): open the line for editing (its
        # short-axis + edit points on the image) / save it and close
        ed_vid = self.editing_vid()
        a_edit = menu.addAction(t("編集"))
        # only the selected line (one), not while another is edited
        a_edit.setEnabled(vid is not None and self.can_edit_vid(vid))
        a_edit_end = menu.addAction(t("編集終了"))
        a_edit_end.setEnabled(bool(ed_vid))
        menu.addSeparator()
        role_menu = menu.addMenu(t("役割"))
        role_acts = {}
        for r in (*ROOT_ROLES, "branch"):
            a = role_menu.addAction(t("枝") if r == "branch" else r)
            role_acts[a] = r
        a_rev = menu.addAction(t("向きを反転 (近位↔遠位)"))
        a_ren = menu.addAction(t("名前を変更"))
        a_par = menu.addAction(t("親を変更…"))
        a_del = menu.addAction(t("削除 (枝ごと)"))
        for a in (a_rev, a_ren, a_par, a_del):
            a.setEnabled(vid is not None)
        role_menu.setEnabled(vid is not None)
        menu.addSeparator()
        # The selected rows (or just the clicked one) for the two bulk items.
        sel = self._selected_vids()
        if vid is not None and vid not in sel:
            sel = [vid]
        a_fin_on = menu.addAction(t("状況を ◯ にする ({n}本)", n=len(sel)))
        a_fin_off = menu.addAction(t("状況を × にする ({n}本)", n=len(sel)))
        a_fin_on.setEnabled(bool(sel))
        a_fin_off.setEnabled(bool(sel))
        a_man = menu.addAction(t("手動の点に戻す"))
        a_man.setEnabled(any(self._tree.vessels[x].ctrl_manual is not None
                             for x in sel))
        # グループ (user 2026-12-13): the Draw Point group of the lines
        grp_menu = menu.addMenu(t("グループ ({n}本)", n=len(sel)))
        grp_acts = {}
        cur_g = {getattr(self._tree.vessels[x], "seed_group", "") for x in sel
                 if x in self._tree.vessels}
        for g in (*SEED_GROUPS, ""):
            a = grp_menu.addAction(g or t("なし"))
            a.setCheckable(True)
            a.setChecked(cur_g == {g})
            grp_acts[a] = g
        grp_menu.setEnabled(bool(sel))
        chosen = menu.exec(self._tree_w.viewport().mapToGlobal(pos))
        if chosen in grp_acts:
            self.set_seed_group(sel, grp_acts[chosen])
            return
        if chosen is a_sel and vid is not None:
            self.select_row(vid)
            return
        if chosen is a_unsel:
            self.select_vessel("")
            return
        if chosen is a_edit and vid is not None:
            self.edit_row(vid)
            return
        if chosen is a_edit_end:
            self.edit_end()
            return
        if False:                                # (種類 removed 2026-11-30)
            pass
            return
        if chosen in (a_fin_on, a_fin_off):
            self._set_fin_traced(sel, chosen is a_fin_on)
            return
        if chosen is a_man:
            self._revert_manual(sel)
            return
        if chosen in role_acts and vid is not None:
            self._apply_role(vid, role_acts[chosen])
        elif chosen is a_rev and vid is not None:
            self._reverse(vid)
        elif chosen is a_ren:
            self._rename()
        elif chosen is a_par:
            self._reparent()
        elif chosen is a_del:
            # every selected line (Ctrl / Shift) + its downstream branches —
            # the former 消去 button's job (that button is gone)
            self._delete_selected()

    def _apply_role(self, vid, role) -> None:
        """役割 ▸ LM / LAD / LCX / RCA / 枝. For a root role, first ask whether
        the vessel should also take the role's name (user 2026-11-25: the
        name was nearly always changed to it by hand afterwards). Yes = the
        same as 名前を変更 to that name (its .cpr.json follows); No = the role
        only."""
        v = self._tree.vessels.get(vid)
        if v is None:
            return
        rename = False
        # the role's name, or 「役割-2」… when another line has it (12-21)
        rname = self._role_name(role, vid) if role in ROOT_ROLES else role
        if role in ROOT_ROLES and self._display_name(v) != rname:
            rename = QMessageBox.question(
                self, t("役割"),
                t("血管名称を役割名「{role}」に変更しますか？\n（{name} → {role}）",
                  role=rname, name=self._display_name(v)),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            ) == QMessageBox.StandardButton.Yes
        self._tree.set_role(vid, role)
        undo = {vid: (v.name, v.detail_name)}
        if rename:
            v.name = v.detail_name = rname
        self._populate()
        self.treeChanged.emit()
        if rename:
            # the file follows at once (<name> + FixName), as with 名前を変更
            self._batch_rename(only={vid}, ask=False, undo=undo)

    def _reverse(self, vid):
        """Flip a vessel's proximal↔distal direction. A connected branch is also
        detached so 接続 re-attaches it with the corrected direction; a root just
        flips (fix an ostium drawn at the wrong end)."""
        self._tree.reverse_vessel(vid)
        v = self._tree.vessels.get(vid)
        if v is not None and v.role not in ROOT_ROLES:
            v.parent = None                 # re-attach on next 接続
            v.junction = None
        self._populate()
        self.treeChanged.emit()

    def vessel_connected(self, vid) -> bool:
        """Vessel *vid* hangs on a parent (a connected branch)."""
        uid = self._ct_of_vessel(vid) if vid else ""
        v = (self._by_uid[uid]["tree"].vessels.get(vid)
             if uid in self._by_uid else None)
        return bool(v is not None and v.parent is not None)

    def reverse_vessel_line(self, vid) -> bool:
        """The CPR edit's 逆順 (user 2026-12-30): flip vessel *vid* as the
        line being edited was flipped — a connected branch lets go of its
        parent (as 向きを反転), a trunk just flips; the children follow."""
        uid = self._ct_of_vessel(vid) if vid else ""
        if uid not in self._by_uid:
            return False
        tree = self._by_uid[uid]["tree"]
        v = tree.vessels.get(vid)
        if v is None:
            return False
        tree.reverse_vessel(vid)
        if v.role not in ROOT_ROLES:
            v.parent = None                 # re-attach on next 接続
            v.junction = None
        self._populate()
        self.treeChanged.emit()
        return True

    def _rename(self):
        """名前を変更: type the new name right in the selected row's Vessel
        cell (Enter = rename, Esc = cancel) — no separate window."""
        vid = self.selected_vid()
        if not vid:
            return
        it = None
        cur = self._tree_w.currentItem()
        if cur is not None and cur.data(0, _UID_ROLE) == vid:
            it = cur
        else:
            from PyQt6.QtWidgets import QTreeWidgetItemIterator
            itr = QTreeWidgetItemIterator(self._tree_w)
            while itr.value() is not None:
                if itr.value().data(0, _UID_ROLE) == vid:
                    it = itr.value()
                    break
                itr += 1
        if it is None:
            return
        dlg = getattr(self, "_col_delegate", None)
        if dlg is None:
            return
        dlg.edit_vid = vid
        was = self._building
        self._building = True                    # setFlags fires itemChanged
        try:
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsEditable)
        finally:
            self._building = was
        self._rename_item = it
        self._tree_w.scrollToItem(it)
        self._tree_w.setCurrentItem(it, _C_NAME)
        self._tree_w.editItem(it, _C_NAME)

    def _rename_closed(self, *_a):
        """The in-place name editor closed (Enter / Esc / focus out)."""
        dlg = getattr(self, "_col_delegate", None)
        if dlg is not None:
            dlg.edit_vid = ""
        it = getattr(self, "_rename_item", None)
        self._rename_item = None
        if it is not None:
            was = self._building
            self._building = True
            try:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            except RuntimeError:                 # row rebuilt meanwhile
                pass
            finally:
                self._building = was

    def _rename_commit(self, vid, name):
        """Apply the name typed in place (unchanged / empty = nothing)."""
        v = self._tree.vessels.get(vid)
        name = (name or "").strip()
        if v is None or not name or name == self._display_name(v):
            return
        owner = self._name_owner(name, vid)
        if owner is not None:                    # one name per line (12-21)
            ov = self._tree.vessels.get(owner)
            from PyQt6.QtCore import QTimer
            msg = t("「{n}」は別の線（{o}）の名前に使われています。"
                    "別の名前にしてください。", n=name,
                    o=self._display_name(ov) if ov is not None else owner)
            QTimer.singleShot(0, lambda: self._warn(msg))
            return
        undo = {vid: (v.name, v.detail_name)}
        # The Vessel-column name (the DetailName of old): the file becomes
        # <name> + FixName.
        v.name = v.detail_name = name
        # rebuild after the editor has closed (we are inside its commit)
        from PyQt6.QtCore import QTimer

        def _apply():
            self._populate()
            self._emit_renamed()
            # The file follows at once (<name> + FixName), no extra step;
            # not renamed (変更しない …) → the old name back
            self._batch_rename(only={vid}, ask=False, undo=undo)
        QTimer.singleShot(0, _apply)

    def _reparent(self):
        vid = self.selected_vid()
        if not vid:
            return
        v = self._tree.vessels[vid]
        if v.role in ROOT_ROLES:                 # a true trunk has no parent
            self._warn(t("ルート(LM/LAD/LCX/RCA)の親は変更できません。"
                         "役割を「枝」に変えてから接続してください。"))
            return
        top, rest = self._reparent_choices(vid)
        if not any(ok for _l, _k, ok in rest):
            self._warn(t("親にできる血管がありません。"))
            return
        new_parent = self._reparent_pick(top, rest, v.parent)
        if not new_parent:
            return
        # Safety: a manual re-parent must respect the same proximity rule as 接続.
        # The nearer of the branch's two endpoints must be within _CONNECT_TOL_MM
        # of the chosen parent's centreline (this is exactly the distance
        # set_parent would snap at). Farther → 選択不可: do NOT change the tree.
        best = self._tree._nearest_endpoint_to(vid, [new_parent])
        if best is None or best["dist"] > _CONNECT_TOL_MM:
            d = ("—" if best is None else f"{best['dist']:.1f}")
            self._warn(t(
                "選択不可です。選んだ親まで {d} mm 離れています"
                "（接続可能距離は {tol:.0f} mm 以内）。\n"
                "近い枝を選ぶか、先に接続し直してください。",
                d=d, tol=_CONNECT_TOL_MM))
            return
        self._tree.set_parent(vid, new_parent)   # junction = nearest endpoint
        self._bridge_to_parent(vid)
        self._populate()
        self.treeChanged.emit()

    def _reparent_choices(self, vid):
        """The two parts of 親を変更's list (user 2026-12-21): *top* = the
        lines it can be connected to (its nearer end within
        _CONNECT_TOL_MM of the line, not itself / its own branches), *rest*
        = every other line — its own branches greyed (a cycle). Each
        [(label, vid, selectable)]; roots first (LM / LAD / LCX / RCA),
        then branches by name; a label is the line's name (a root its role
        and name), made unique with " [n]"."""
        banned = {vid, *self._tree.descendants(vid)}
        keys = [k for k in self._tree.vessels if k != vid]

        def _sort_key(k):
            vv = self._tree.vessels[k]
            nm = self._display_name(vv)
            if vv.role in ROOT_ROLES:
                return (0, ROOT_ROLES.index(vv.role), nm)
            return (1, 0, nm)
        keys.sort(key=_sort_key)
        label, seen = {}, {}
        for k in keys:
            vv = self._tree.vessels[k]
            nm = self._display_name(vv) or k
            if vv.role in ROOT_ROLES:
                base = vv.role if nm == vv.role else f"{vv.role}（{nm}）"
            else:
                base = nm
            n = seen.get(base, 0) + 1
            seen[base] = n
            label[k] = base if n == 1 else f"{base} [{n}]"
        top = []
        for k in keys:
            if k in banned:
                continue
            try:
                best = self._tree._nearest_endpoint_to(vid, [k])
            except Exception:                            # noqa: BLE001
                best = None
            if best is not None and best["dist"] <= _CONNECT_TOL_MM:
                top.append((label[k], k, True))
        rest = [(label[k], k, k not in banned) for k in keys]
        return top, rest

    def _reparent_pick(self, top, rest, current=None):
        """親を変更's window: the connectable lines first, a separator, then
        every line (user 2026-12-21). Returns the chosen vid or None."""
        from PyQt6.QtGui import QFont
        from PyQt6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox,
                                     QLabel, QVBoxLayout)
        dlg = QDialog(self)
        dlg.setWindowTitle(t("親を変更"))
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(t("新しい親:")))
        cb = QComboBox(dlg)
        cb.setMaxVisibleItems(30)
        mdl = cb.model()

        def header(text):
            cb.addItem(text, None)
            it = mdl.item(cb.count() - 1)
            it.setEnabled(False)
            f = QFont(it.font())
            f.setBold(True)
            it.setFont(f)

        header(t("変更可能な血管（接続できる距離）"))
        if not top:
            cb.addItem("  " + t("（変更可能な血管はありません）"), None)
            mdl.item(cb.count() - 1).setEnabled(False)
        for lab, k, _ok in top:
            cb.addItem("  " + lab, k)
        cb.insertSeparator(cb.count())
        header(t("すべての線"))
        for lab, k, ok in rest:
            cb.addItem("  " + lab, k)
            if not ok:
                mdl.item(cb.count() - 1).setEnabled(False)
        sel = next((i for i in range(cb.count()) if cb.itemData(i) == current
                    and mdl.item(i) is not None and mdl.item(i).isEnabled()),
                   None)
        if sel is None:
            sel = next((i for i in range(cb.count())
                        if cb.itemData(i) is not None
                        and mdl.item(i) is not None
                        and mdl.item(i).isEnabled()), 0)
        cb.setCurrentIndex(sel)
        lay.addWidget(cb)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return cb.currentData() or None

    #: a connected line whose proximal end is farther than this (mm) from
    #: its connection point is extended to it (shorter = already touching)
    BRIDGE_MIN_MM = 0.3

    def _bridge_to_parent(self, vid: str) -> float:
        """After a connect (user 2026-11-27): extend the line's proximal end
        in a straight line (the shortest way) to its connection point on the
        parent, so it visibly joins the parent instead of stopping up to
        5 mm short ("つながってない？"). The .cpr.json is rewritten like
        Auto-Track (its drawing direction kept), so フォルダ更新 keeps it.
        Returns the mm added (0 = nothing to do)."""
        tree = self._tree
        v = tree.vessels.get(vid)
        if v is None or v.parent is None or v.n == 0:
            return 0.0
        A = tree.anchor(vid)
        if A is None:
            return 0.0
        A = np.asarray(A, float)
        gap = float(np.linalg.norm(np.asarray(v.points[0], float) - A))
        if gap <= self.BRIDGE_MIN_MM:
            return 0.0
        base = np.asarray(v.ctrl if v.ctrl is not None and len(v.ctrl) >= 1
                          else v.points, float).reshape(-1, 3)
        if len(base) and float(np.linalg.norm(base[0] - A)) <= self.BRIDGE_MIN_MM:
            base = base[1:]                      # (never a duplicate point)
        ctrl = np.vstack([A[None, :], base])
        self._set_vessel_ctrl(tree, vid, ctrl)
        b = self._bundle()
        path = b["paths"].get(vid, "") or ""
        old = self._read_cpr(path) if path else None
        if path and old is not None:
            fc = np.asarray(old.get("ctrl") or [], float).reshape(-1, 3)
            out = ctrl
            # keep the file's drawing direction (it may run distal → proximal)
            if len(fc) >= 2 and (
                    np.linalg.norm(fc[0] - ctrl[-1]) + np.linalg.norm(fc[-1] - ctrl[1])
                    < np.linalg.norm(fc[0] - ctrl[1]) + np.linalg.norm(fc[-1] - ctrl[-1])):
                out = ctrl[::-1]
            nd = self._cpr_file_with(old, out)
            for k in ("auto_traced", "fin_traced"):        # keep its marks
                if k in old:
                    nd[k] = old[k]
            if old.get("ctrl_manual") is not None:
                nd["ctrl_manual"] = old["ctrl_manual"]
            self._write_cpr(path, nd)
        return gap

    def _delete(self):
        vid = self.selected_vid()
        if not vid:
            return
        victims = [vid, *self._tree.descendants(vid)]
        name = self._tree.vessels[vid].name
        mode = self._ask_delete_mode(
            t("{name} とその下流の枝 {k} 本を削除しますか?", name=name,
              k=len(victims) - 1))
        if mode is None:
            return
        b = self._bundle()
        if mode == "file":
            self._retire_cpr_files(b, victims)
        else:
            self._note_list_removed(b, victims)
        for k in victims:
            self._tree.vessels.pop(k, None)
            b["paths"].pop(k, None)
        if mode == "file":
            self._lines_deleted(set(victims))
        self._populate()
        self.treeChanged.emit()

    #: sub-folder (next to the CPR files) that 「元ファイルごと削除」 moves
    #: them to — kept, so a mistake can be undone by hand; folder scans
    #: (フォルダ更新 / 読込 / a dropped folder) skip it
    DELETED_DIR = DELETED_DIR_NAME

    def _lines_deleted(self, vids) -> None:
        """「元ファイルごと削除」 of *vids* (user 2026-12-30): a viewer
        editing one of them drops that line from the image at once."""
        sh = self._shell
        f = getattr(sh, "coronary_lines_deleted", None) if sh else None
        if callable(f):
            try:
                f(set(vids))
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()

    def _ask_delete_mode(self, text: str):
        """Delete prompt (user 2026-11-26): 「元ファイルごと削除」 → "file",
        「リストから消去」 → "list", 「キャンセル」 → None."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(t("削除"))
        box.setText(text)
        box.setInformativeText(t(
            "「元ファイルごと削除」は CPR ファイルを同じフォルダの "
            "_deleted フォルダへ移します（手で戻せます）。"))
        b_file = box.addButton(t("元ファイルごと削除"),
                               QMessageBox.ButtonRole.DestructiveRole)
        b_list = box.addButton(t("リストから消去"),
                               QMessageBox.ButtonRole.AcceptRole)
        b_cancel = box.addButton(t("キャンセル"),
                                 QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_cancel)
        box.setEscapeButton(b_cancel)
        box.exec()
        ch = box.clickedButton()
        return ("file" if ch is b_file else "list" if ch is b_list
                else None)

    def _ask_name_clash(self, fname: str, can_overwrite: bool = True):
        """A rename onto a name whose file exists (user 2026-11-26):
        「上書き」 → "overwrite" (default; the old file goes to _deleted),
        「-1 を付ける」 → "suffix", 「変更しない」 → None. *can_overwrite* False
        (another line uses that file): no 上書き."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(t("ファイル名更新"))
        box.setText(t("同名ファイルがあります：{a}", a=fname))
        if can_overwrite:
            box.setInformativeText(t(
                "「上書き」は今あるファイルを同じフォルダの _deleted "
                "フォルダへ移してから保存します（手で戻せます）。"))
        else:
            box.setInformativeText(t(
                "そのファイルは別の CPR 線が使っているので上書きできません。"))
        b_over = (box.addButton(t("上書き"),
                                QMessageBox.ButtonRole.AcceptRole)
                  if can_overwrite else None)
        b_sfx = box.addButton(t("「-1」などを付けた名前にする"),
                              QMessageBox.ButtonRole.ActionRole)
        b_no = box.addButton(t("変更しない"),
                             QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_over if b_over is not None else b_sfx)
        box.setEscapeButton(b_no)
        box.exec()
        ch = box.clickedButton()
        if b_over is not None and ch is b_over:
            return "overwrite"
        return "suffix" if ch is b_sfx else None

    def _file_owner(self, path: str):
        """The vessel id (any CT) whose CPR file is *path*, else None — only
        a line still in the list counts (a path left behind by one taken off
        it does not)."""
        key = os.path.normcase(os.path.abspath(path))
        bundles = getattr(self, "_by_uid", None) or {"": self._bundle()}
        for bb in bundles.values():
            listed = getattr(bb.get("tree"), "vessels", None)
            for vid, p in (bb.get("paths") or {}).items():
                if listed is not None and vid not in listed:
                    continue
                if p and os.path.normcase(os.path.abspath(p)) == key:
                    return vid
        return None

    def _note_list_removed(self, b, vids) -> None:
        """「リストから消去」 / 全消去 of *vids* (bundle *b*): their files stay
        on disk but the user sees the lines gone (user 2026-12-20: a rename
        onto 「LAD」 after LAD was taken off the list said the name was
        taken) — remembered, so such a rename moves the file to _deleted
        (as 上書き) without asking."""
        rm = getattr(self, "_list_removed", None)
        if rm is None:
            rm = self._list_removed = set()
        for vid in vids:
            p = (b.get("paths") or {}).get(vid)
            if p and os.path.isfile(p):
                rm.add(os.path.normcase(os.path.abspath(p)))

    def _retire_path(self, p: str) -> bool:
        """Move file *p* into the DELETED_DIR beside it (a name already
        there gets a time stamp). True when moved."""
        import datetime
        import shutil
        dd = os.path.join(os.path.dirname(p), self.DELETED_DIR)
        dst = os.path.join(dd, os.path.basename(p))
        try:
            os.makedirs(dd, exist_ok=True)
            if os.path.exists(dst):
                stem = os.path.basename(p)[:-len(".cpr.json")] \
                    if p.lower().endswith(".cpr.json") \
                    else os.path.splitext(os.path.basename(p))[0]
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                dst = os.path.join(dd, f"{stem}_{ts}.cpr.json")
                k = 2
                while os.path.exists(dst):
                    dst = os.path.join(dd, f"{stem}_{ts}_{k}.cpr.json")
                    k += 1
            shutil.move(p, dst)
            return True
        except OSError:
            return False

    def _retire_cpr_files(self, b, vids) -> int:
        """Move the CPR files of *vids* (bundle *b*) into the DELETED_DIR
        beside each (a name already there gets a time stamp). Returns how
        many were moved; a failure is reported, the rest goes on."""
        moved, failed = 0, []
        for vid in vids:
            p = (b.get("paths") or {}).get(vid)
            if not p or not os.path.isfile(p):
                continue
            if self._retire_path(p):
                moved += 1
            else:
                failed.append(os.path.basename(p))
        if failed:
            self._warn(t("次のファイルを _deleted へ移せませんでした:\n{f}",
                         f="\n".join(failed)))
        return moved

    def _delete_selected(self):
        """消去 button — remove the vessels SELECTED in the list (each + its
        downstream branches) from the tree. Multi-selection via Ctrl / Shift."""
        # 案A: a selection can span CTs — group the chosen vids by their source
        # CT so each is removed from its OWN tree.
        by_ct: dict[str, list] = {}
        for it in self._tree_w.selectedItems():
            vid = it.data(0, _UID_ROLE)
            uid = it.data(0, _CTUID_ROLE)
            if not vid or not uid or uid not in self._by_uid:
                continue
            if vid in self._by_uid[uid]["tree"].vessels \
                    and vid not in by_ct.get(uid, ()):
                by_ct.setdefault(uid, []).append(vid)
        if not by_ct:
            self._warn(t("血管リストで消去する血管を選択してください。"))
            return
        victims: dict[str, set] = {}
        total_sel = total_vic = 0
        for uid, vids in by_ct.items():
            tree = self._by_uid[uid]["tree"]
            vic = set()
            for vid in vids:
                vic.add(vid)
                vic.update(tree.descendants(vid))
            victims[uid] = vic
            total_sel += len(vids)
            total_vic += len(vic)
        mode = self._ask_delete_mode(
            t("選択した {n} 本（下流の枝を含め計 {k} 本）を削除しますか?",
              n=total_sel, k=total_vic))
        if mode is None:
            return
        for uid, vic in victims.items():
            b = self._by_uid[uid]
            if mode == "file":
                self._retire_cpr_files(b, vic)
            else:
                self._note_list_removed(b, vic)
            for v in vic:
                b["tree"].vessels.pop(v, None)
                b["hidden"].discard(v)
                b["paths"].pop(v, None)
        if mode == "file":
            self._lines_deleted({v for vic in victims.values() for v in vic})
        self._populate()
        self.treeChanged.emit()

    #: the gap (px) between 全非表示 and 全消去 (user 2026-12-19)
    _CLEAR_ALL_GAP_PX = 24

    def _set_all_shown(self, on: bool) -> None:
        """全表示 / 全非表示 (user 2026-12-19): every listed CPR line of every
        loaded CT shown / hidden at once — as ticking each row's 表示 (its
        CT row's check too); 全表示 also turns the tree overlay on."""
        changed = []
        for b in self._by_uid.values():
            vids = list(b["tree"].vessels)
            if not vids:
                continue
            if on:
                changed += [v for v in vids if v in b["hidden"]]
                b["hidden"].clear()
                b["visible"] = True
            else:
                changed += [v for v in vids if v not in b["hidden"]]
                b["hidden"].update(vids)
        if not any(b["tree"].vessels for b in self._by_uid.values()):
            return
        self._subtree_saved = {}             # no parent's saved sub-states
        if on and not self._overlay_on:
            self._overlay_on = True
            if self._overlay_btn is not None:
                self._overlay_btn.setText(t("非表示"))
        self._populate()
        for v in changed:
            self.visibilityChanged.emit(v, bool(on))
        self._push_overlay()

    def _clear_all(self):
        # 案A: clears EVERY loaded CT's vessels.
        if not any(b["tree"].vessels for b in self._by_uid.values()):
            return
        if QMessageBox.question(
                self, t("全消去"),
                t("全ての血管を消去しますか?")) == QMessageBox.StandardButton.Yes:
            for b in self._by_uid.values():
                _old = b["tree"]
                self._note_list_removed(b, list(_old.vessels))
                for v in list(_old.vessels):
                    b["paths"].pop(v, None)
                b["tree"] = CoronaryTree()
                b["tree"].carry_marks(_old)      # AoRoute / os / Graft stay
                b["hidden"] = set()
            self._populate()
            self.treeChanged.emit()

    # ------------------------------------------------------------- files
    # ---- 一括 row: AutoTrace / undo / rename ----------------------------------
    def _refresh_bulk_btns(self) -> None:
        """一括AutoTrace (n本) — the not-yet-auto-traced count (selection-aware);
        取消 only after a batch; ファイル名更新 when a file is not yet named
        <vessel name> + FixName."""
        b = getattr(self, "_bulk_auto_btn", None)
        if b is None:
            return
        n = len(self._batch_targets())
        b.setText(t("一括AutoTrace ({n}本)", n=n))
        b.setEnabled(n > 0)
        self._bulk_undo_btn.setEnabled(bool(self._last_batch))
        self._rename_btn.setEnabled(bool(self._rename_plan_raw()))

    _refresh_rename_btn = _refresh_bulk_btns

    def _selected_vids(self) -> list:
        """Vessel ids of the selected rows in the ACTIVE CT (group rows skipped)."""
        out = []
        for it in self._tree_w.selectedItems():
            vid = it.data(0, _UID_ROLE)
            if (vid and (it.data(0, _CTUID_ROLE) or "") == self._active_uid
                    and vid in self._tree.vessels):
                out.append(vid)
        return out

    def _batch_targets(self) -> list:
        """Lines for 一括AutoTrace: the selected rows that aren't auto-traced, or
        (nothing selected) every not-yet-auto-traced line of the active CT."""
        sel = self._selected_vids()
        if sel:
            return [vid for vid in sel
                    if not self._tree.vessels[vid].auto_traced]
        # Nothing selected: a line marked FinTrace ◯ (finished by hand) is left
        # alone — select it explicitly to auto-trace it anyway.
        return [vid for vid, v in self._tree.vessels.items()
                if not v.auto_traced and not v.fin_traced]

    def _retarget_viewer_path(self, old, new) -> None:
        """A renamed .cpr.json: the viewer's Overwrite / Next target for that
        line (its last path, the line's _cpr_file / _cpr_saved) follows to the
        new file, so a later Save does not bring the old name back."""
        v = self._source_viewer()
        if v is None or not old or not new:
            return
        nc = os.path.normcase(os.path.abspath(old))

        def same(p):
            return isinstance(p, str) and p and \
                os.path.normcase(os.path.abspath(p)) == nc
        if same(getattr(v, "_cpr_last_path", None)):
            v._cpr_last_path = new
        for lst in (getattr(v, "_measures", None) or {}).values():
            for m in lst or []:
                if not isinstance(m, dict):
                    continue
                for key in ("_cpr_file", "_cpr_saved"):
                    if same(m.get(key)):
                        m[key] = new

    def _source_viewer(self):
        """The CT viewer showing this tree's source 3-D CT (for its volume)."""
        sh = self._shell
        if sh is None or not hasattr(sh, "coronary_source_viewer"):
            return None
        try:
            return sh.coronary_source_viewer(self._active_uid)
        except Exception:                                # noqa: BLE001
            return None

    @staticmethod
    def _read_cpr(path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return d if isinstance(d, dict) else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _write_cpr(path, data) -> bool:
        try:
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, path)
            return True
        except OSError:
            return False

    # ---- separate / connect a CPR line (user 2026-11-18) -------------------
    def _serial_name(self, folder: str) -> str:
        """The next serial (NN) in *folder* — the same numbering as Next —
        that no line of the tree uses as its name either (user 2026-12-21:
        no duplicate names)."""
        from multi_dicomviewer.viewers.cpr_mixin import CPRMixin
        nm = CPRMixin._cpr_next_serial(folder)
        try:
            n = int(nm)
        except ValueError:
            return nm
        while (self._name_owner(nm) is not None
               or os.path.exists(os.path.join(folder, nm + ".cpr.json"))):
            n += 1
            nm = f"{n:02d}"
        return nm

    @staticmethod
    def _cpr_file_with(base, ctrl, series=None, src_dir="") -> dict:
        """A .cpr.json payload for *ctrl*: *base* (the original file) with
        its line replaced, or a minimal MDV-CPR record."""
        if isinstance(base, dict):
            nd = dict(base)
        else:
            nd = {"format": "MDV-CPR", "version": 1, "type": "cpr",
                  "series": dict(series or {}), "src_dir": src_dir or ""}
        nd["ctrl"] = np.asarray(ctrl, float).round(4).tolist()
        for k in ("ctrl_manual", "gap_pts", "fin_traced"):
            nd.pop(k, None)
        st0 = dict(nd.get("state") or {})
        st0["idx"] = 0                           # the old index may not fit
        nd["state"] = st0
        return nd

    #: 「ここで separate」: the gap left between the two lines (mm)
    SPLIT_GAP_MM = 1.5

    def split_vessel(self, vid: str, idx: int, folder: str = "",
                     gap_mm=None, quiet: bool = False) -> str:
        """「ここで separate」: cut vessel *vid* at its sample *idx* into two
        lines. The proximal part keeps the vessel (name / role / parent /
        file); the distal part becomes a new line named by the next serial
        (NN, its NN.cpr.json next to the original file, else in *folder*),
        attached to the proximal end, taking the side branches beyond the
        cut. Returns the new vessel id, or "" (with a message).
        *gap_mm*: the gap at the cut (None = SPLIT_GAP_MM); *quiet* (端側
        in Connect): no message, no folder asked, no refresh."""
        warn = (lambda _m: None) if quiet else self._warn
        uid = self._bundle_uid(vid)
        if uid is None:
            return ""
        self._use_uid(uid)
        b = self._bundle()
        tree = b["tree"]
        v = tree.vessels.get(vid)
        if v is None or v.n < 4:
            return ""
        idx = int(idx)
        if not (1 <= idx <= v.n - 2):
            warn(t("線の端では分離できません。もう少し内側を右クリック"
                         "してください。"))
            return ""
        # A CONNECTED line stored distal → proximal: turn it proximal →
        # distal first (its side branches follow), so the part that keeps the
        # vessel is really the proximal one (user 2026-11-27).
        if v.parent is not None and tree.runs_reversed(vid):
            tree.reverse_vessel(vid)
            idx = v.n - 1 - idx
        ctrl = np.asarray(v.ctrl if v.ctrl is not None and len(v.ctrl) >= 2
                          else v.points, float)
        # A small GAP at the cut (user 2026-11-25: the two lines looked like
        # one): the proximal part ends half of it before, the distal part
        # starts half of it after (along the line).
        pts_ = np.asarray(v.points, float)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_, axis=0),
                                                  axis=1))]
        s0 = float(arc[idx])
        half = 0.5 * (self.SPLIT_GAP_MM if gap_mm is None else float(gap_mm))
        if s0 - half <= arc[0] + 0.5 or s0 + half >= arc[-1] - 0.5:
            half = 0.0                            # no room: a plain cut

        def at(sv):
            return np.array([np.interp(sv, arc, pts_[:, i]) for i in range(3)])
        Pp, Pd = at(s0 - half), at(s0 + half)
        # each edit point's place along the line (arc length of its nearest
        # sample)
        pos = [float(arc[int(np.argmin(np.linalg.norm(pts_ - c, axis=1)))])
               for c in ctrl]
        near = 0.5                                # mm: an edit point AT the cut
        prox = [c for c, sp in zip(ctrl, pos) if sp < s0 - half
                and np.linalg.norm(c - Pp) > near] + [Pp]
        dist = [Pd] + [c for c, sp in zip(ctrl, pos) if sp > s0 + half
                       and np.linalg.norm(c - Pd) > near]
        if len(prox) < 2 or len(dist) < 2:
            warn(t("分離後の線が短すぎます。もう少し内側を右クリック"
                         "してください。"))
            return ""
        path = b["paths"].get(vid, "") or ""
        d0 = os.path.dirname(path) if path else ""
        if not (d0 and os.path.isdir(d0)):
            d0 = folder if folder and os.path.isdir(folder) else ""
        if not d0 and quiet:
            return ""
        if not d0:
            d0 = QFileDialog.getExistingDirectory(
                self, t("分離した線の保存先フォルダ（連番 NN.cpr.json）"),
                b.get("ct_dir", "") or "")
            if not d0:
                return ""
        name = self._serial_name(d0)
        new_path = os.path.join(d0, name + ".cpr.json")
        movers = [c for c, cv in tree.vessels.items()
                  if cv.parent == vid and cv.junction is not None
                  and int(cv.junction) > idx]
        mv_anchor = {c: tree.anchor(c) for c in movers}
        self._set_vessel_ctrl(tree, vid, np.asarray(prox, float))
        v.ctrl_manual = None
        v.fin_traced = False
        new_vid = self._unique_vid()
        dpts = CenterLine.from_points(np.asarray(dist, float),
                                      step_mm=_CPR_STEP_MM).points
        nv = tree.add_vessel(new_vid, name, "branch", dpts,
                             ctrl=np.asarray(dist, float))
        nv.auto_traced = bool(v.auto_traced)
        nv.seed_group = getattr(v, "seed_group", "")   # both keep the group
        nv.parent = vid
        nv.junction = int(v.n - 1)               # at the proximal part's end
        for c in movers:
            cv = tree.vessels[c]
            cv.parent = new_vid
            A = mv_anchor.get(c)
            if A is None:
                A = cv.points[0]
            cv.junction = int(np.argmin(np.linalg.norm(nv.points - A, axis=1)))
            cv.anchor = None                     # re-derived from the junction
        if vid in b["hidden"]:
            b["hidden"].add(new_vid)
        old = self._read_cpr(path) if path else None
        if path and old is not None:
            self._write_cpr(path, self._cpr_file_with(old, prox))
        nd_new = self._cpr_file_with(old, dist, b.get("series"),
                                     b.get("ct_dir", ""))
        if nv.seed_group:
            nd_new["seed_group"] = nv.seed_group
        if self._write_cpr(new_path, nd_new):
            b["paths"][new_vid] = new_path
        if quiet:
            return new_vid
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        self._hint.setText(t("「{a}」を分離しました → 遠位側「{b}」。",
                             a=v.name, b=name))
        return new_vid

    def connect_vessels(self, a: str, ea: str, b_: str, eb: str,
                        vol=None, dims=None) -> str:
        """「connect」: join two lines whose ends *ea* / *eb* ("first" /
        "last") lie within the 接続 distance into ONE line. The line that
        ENDS at the join keeps its identity (name / role / parent / file);
        the other is appended (reversed if drawn the other way), the gap
        bridged along the contrast lumen when the CT is given (straight
        otherwise), its side branches re-attached, its file moved to a
        _merged folder. Returns the kept vessel id, or "" (with a message)."""
        uid = self._bundle_uid(a)
        if uid is None or uid != self._bundle_uid(b_) or a == b_:
            self._warn(t("同じ CT の別々の 2 本の線の端を選んでください。"))
            return ""
        self._use_uid(uid)
        bd = self._bundle()
        tree = bd["tree"]
        va, vb = tree.vessels.get(a), tree.vessels.get(b_)
        if va is None or vb is None:
            return ""

        def end_pt(v, e):
            return np.asarray(v.points[0] if e == "first" else v.points[-1],
                              float)
        gap = float(np.linalg.norm(end_pt(va, ea) - end_pt(vb, eb)))
        if gap > _CONNECT_TOL_MM:
            self._warn(t("2つの端が {d:.1f} mm 離れています（接続できるのは "
                         "{tol:.0f} mm 以内）。", d=gap, tol=_CONNECT_TOL_MM))
            return ""
        # Which line keeps its identity: the one that ENDS at the join; with
        # both ends alike, a root / an attached line / the longer one.
        def rank(v):
            return (v.role in ROOT_ROLES, v.parent is not None, v.n)
        if (ea == "last") != (eb == "last"):
            keep_a = ea == "last"
        else:
            keep_a = rank(va) >= rank(vb)
        k, ek, d, ed = (a, ea, b_, eb) if keep_a else (b_, eb, a, ea)
        vk, vd = tree.vessels[k], tree.vessels[d]

        def ctrl_of(v):
            c = v.ctrl if v.ctrl is not None and len(v.ctrl) >= 2 else v.points
            return [np.asarray(q, float) for q in c]
        ck, cd = ctrl_of(vk), ctrl_of(vd)
        if ek == "last":                          # K … join → D
            if ed == "last":
                cd = cd[::-1]
            first, second = ck, cd
        else:                                     # both "first": D⁻¹ → K
            first, second = cd[::-1], ck
        bridge = []
        if vol is not None and dims is not None and gap > 1.0:
            try:
                from multi_dicomviewer.core.cpr_autotrack import trace_vessel
                res = trace_vessel(vol, tuple(float(x) for x in dims),
                                   [first[-1], second[0]])
                if res is not None and res.ok and len(res.ctrl_mm) > 2:
                    bridge = [np.asarray(q, float) for q in res.ctrl_mm[1:-1]]
            except Exception:                            # noqa: BLE001
                bridge = []
        if float(np.linalg.norm(first[-1] - second[0])) < 0.5:
            second = second[1:]
        merged = np.asarray(first + bridge + second, float)
        kids_d = [c for c, cv in tree.vessels.items() if cv.parent == d]
        a_d = {c: tree.anchor(c) for c in kids_d}    # their points on D (3-D)
        if vk.parent == d:                        # K hung on D → D's place
            vk.parent, vk.junction = vd.parent, vd.junction
        self._set_vessel_ctrl(tree, k, merged)    # re-snaps every child of K
        for c in kids_d:                          # D's branches → K, same place
            cv = tree.vessels[c]
            cv.parent = k
            A = a_d.get(c)
            if A is not None and vk.n:
                cv.junction = int(np.argmin(np.linalg.norm(vk.points - A,
                                                           axis=1)))
            tree._set_anchor(c)
        vk.auto_traced = bool(vk.auto_traced and vd.auto_traced)
        # the same group → kept, different → なし (user 2026-12-13)
        if vk.seed_group != vd.seed_group:
            vk.seed_group = ""
        vk.fin_traced = False
        vk.ctrl_manual = None
        tree.vessels.pop(d, None)
        bd["hidden"].discard(d)
        pk = bd["paths"].get(k, "") or ""
        pd_ = bd["paths"].pop(d, "") or ""
        if pk:
            old = self._read_cpr(pk)
            if old is not None:
                nd = self._cpr_file_with(old, merged)
                if vk.seed_group:
                    nd["seed_group"] = vk.seed_group
                else:
                    nd.pop("seed_group", None)
                self._write_cpr(pk, nd)
        if pd_ and os.path.isfile(pd_):
            try:                                  # keep it, out of the folder
                mdir = os.path.join(os.path.dirname(pd_), "_merged")
                os.makedirs(mdir, exist_ok=True)
                os.replace(pd_, os.path.join(mdir, os.path.basename(pd_)))
            except OSError:
                pass
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        self._hint.setText(t("「{b}」を「{a}」に接続して 1 本にしました。",
                             a=vk.name, b=vd.name))
        return k

    # ---- 自動追跡 (user 2026-11-18) -----------------------------------------
    _STOP_TEXT = {
        "lumen": "内腔が途切れた", "thin": "細くなった",
        "widening": "急に太くなった（心腔・大動脈など）",
        "aorta": "大動脈に到達（内腔中心から半径10mm以上が内腔）",
        "turn": "急に曲がった", "revisit": "追跡済みの線に当たった",
        "bifurcation": "分岐で太さ・向きが同程度（幹を決めない）",
        "edge": "画像の端", "length": "長さの上限", "contrast": "造影が弱い",
        "cancel": "停止（ここまでを残しました）", "short": "線が短い",
        "existing": "既存の CPR 線に到達（終点をその線上に置きました）",
        "fork": "分岐（進む内腔を選んでください）",
        "timeout": "時間切れ（この線の追跡が終わらなかった）",
        "points": "点数の上限（50点）に到達",
        "no_ao": "Ao基部点が未設定（近位は省略）",
        "start_on_line": "始点が他の線の上（近位は省略）",
        "ostium": "LMend に到達",
        "graft": "グラフト（Graft ×）の手前で停止",
        "error": "エラー"}

    @classmethod
    def stop_text(cls, code: str) -> str:
        return t(cls._STOP_TEXT.get(code, code or "—"))

    def _vessel_folder(self, b, vid, folder="") -> str:
        path = b["paths"].get(vid, "") or ""
        d0 = os.path.dirname(path) if path else ""
        if d0 and os.path.isdir(d0):
            return d0
        if folder and os.path.isdir(folder):
            return folder
        return QFileDialog.getExistingDirectory(
            self, t("自動追跡した線の保存先フォルダ（連番 NN.cpr.json）"),
            b.get("ct_dir", "") or "") or ""

    def add_auto_branches(self, vid: str, segments, folder: str = "") -> list:
        """Side branches found by 自動追跡 from vessel *vid*: each becomes its
        own line (next serial NN, its NN.cpr.json next to *vid*'s file),
        hung on its parent (``seg.parent`` = -1 → *vid*, else that earlier
        segment) at the nearest sample. Returns the new vessel ids."""
        uid = self._bundle_uid(vid)
        if uid is None or not segments:
            return []
        self._use_uid(uid)
        b = self._bundle()
        tree = b["tree"]
        if vid not in tree.vessels:
            return []
        d0 = self._vessel_folder(b, vid, folder)
        if not d0:
            return []
        made = []
        for seg in segments:
            pv = vid if seg.parent < 0 or seg.parent >= len(made) \
                else made[seg.parent]
            if not pv or pv not in tree.vessels:
                made.append("")
                continue
            ctrl = np.asarray(seg.ctrl, float)
            name = self._serial_name(d0)
            nv_id = self._unique_vid()
            pts = CenterLine.from_points(ctrl, step_mm=_CPR_STEP_MM).points
            nv = tree.add_vessel(nv_id, name, "branch", pts, ctrl=ctrl)
            nv.auto_traced = True
            # 種類 延長, 状況 × (user 2026-11-30): a side branch Auto-Track
            # found is a line to extend further — it came with 種類 blank,
            # so 自動延長 never took it
            nv.draw_mode = "extend"
            nv.batch_pending = False
            # 状況 is never judged automatically (user 2026-11-30): × until
            # the user sets ◯ by hand
            nv.fin_traced = False
            par = tree.vessels[pv]
            nv.parent = pv
            nv.junction = int(np.argmin(
                np.linalg.norm(par.points - pts[0], axis=1)))
            if vid in b["hidden"]:
                b["hidden"].add(nv_id)
            p = os.path.join(d0, name + ".cpr.json")
            rec = self._cpr_file_with(None, ctrl, b.get("series"),
                                      b.get("ct_dir", ""))
            rec["auto_traced"] = True
            rec["draw_mode"] = "extend"          # its file keeps 種類 延長
            rec.pop("batch_pending", None)
            rec.pop("fin_traced", None)
            if self._write_cpr(p, rec):
                b["paths"][nv_id] = p
            made.append(nv_id)
        made = [m for m in made if m]
        self._populate()
        self.treeChanged.emit()
        self._show_confirmed([vid] + made)
        self._push_overlay()
        return made

    def auto_extend(self, vid: str, vol, dims, folder: str = "",
                    cancel=None, progress=None) -> dict | None:
        """Auto-Track on a registered line: extend vessel *vid*
        distally through the lumen (its file rewritten) and add every branch
        met on the way as its own line. {"trunk_mm", "branches", "stop"}."""
        from multi_dicomviewer.core.cpr_autoextend import (extend_vessel,
                                                           manual_params)
        uid = self._bundle_uid(vid)
        if uid is None or vol is None or dims is None:
            return None
        self._use_uid(uid)
        b = self._bundle()
        tree = b["tree"]
        v = tree.vessels.get(vid)
        if v is None:
            return None
        ctrl = np.asarray(v.ctrl if v.ctrl is not None and len(v.ctrl) >= 2
                          else v.points, float)
        res = extend_vessel(vol, dims, ctrl, prm=manual_params(), cancel=cancel,
                            progress=progress)
        from multi_dicomviewer.core.cpr_autoextend import (save_log,
                                                           stop_detail)
        log_path = save_log(res.log)
        trunk_mm = 0.0
        if res.trunk is not None:
            add = np.asarray(res.trunk.ctrl, float)[1:]
            if len(add):
                trunk_mm = float(np.linalg.norm(
                    np.diff(res.trunk.path, axis=0), axis=1).sum())
                merged = np.vstack([ctrl, add])
                self._set_vessel_ctrl(tree, vid, merged)
                v.ctrl_manual = None
                v.fin_traced = False
                path = b["paths"].get(vid, "") or ""
                old = self._read_cpr(path) if path else None
                if path and old is not None:
                    self._write_cpr(path, self._cpr_file_with(old, merged))
        from multi_dicomviewer.core import cpr_autoextend as _cae
        if not _cae.AUTO_SIDE_BRANCHES:
            res.branches = []                    # 自動側枝抽出 なし
        made = self.add_auto_branches(vid, res.branches, folder) \
            if res.branches else []
        if not made:
            self._populate()
            self.treeChanged.emit()
            self._show_confirmed([vid])
            self._push_overlay()
        out = {"trunk_mm": trunk_mm, "branches": made, "stop": res.stop,
               "found": len(res.branches),
               "lost": len(res.branches) - len(made), "log_path": log_path,
               "detail": stop_detail(res.log)}
        self._hint.setText(self.auto_extend_text(v.name, out))
        return out

    def install_auto_tree(self, vessels, folder: str, series=None,
                          src_dir: str = "", replace: bool = True) -> dict:
        """全自動抽出 (user 2026-11-28): the extracted lines
        (core.coronary_autotree.AutoVessel, parents first) become the tree of
        the ACTIVE CT — each its own NN.cpr.json in *folder* (auto_traced),
        the ostium lines as LM / LAD / LCX / RCA roots, every branch hung on
        its parent where it leaves it, the 未接続血管 left unconnected.
        *replace*: the current tree is replaced (its files are not
        touched). The LM / LAD / LCX / RCA lines are NAMED after their role
        at once (user 2026-11-29: no question per line), their files
        following (<name> + FixName). {"lines", "roots", "branches",
        "unconnected", "paths"}."""
        b = self._bundle()
        if series:
            b["series"] = dict(series)
        if src_dir and not b.get("ct_dir"):
            b["ct_dir"] = src_dir
        if replace:
            _old = self._tree
            self._tree = CoronaryTree()
            self._tree.carry_marks(_old)         # AoRoute / os / Graft stay
            b["tree"] = self._tree
            b["paths"].clear()
            b["hidden"].clear()
        tree = self._tree
        os.makedirs(folder, exist_ok=True)
        made, out = {}, {"lines": 0, "roots": 0, "branches": 0,
                         "unconnected": 0, "paths": []}
        fix = self._tree_fix() or ""
        for av in vessels:
            ctrl = np.asarray(av.ctrl, float)
            if len(ctrl) < 2:
                continue
            name = self._serial_name(folder)
            base = ""
            role = av.role if av.role in ROOT_ROLES else "branch"
            if role in ROOT_ROLES:
                # named after the role at once (no question), the file too;
                # 「役割-2」… when another line / file has it (12-21)
                base = self._role_name(role, None, folder, fix)
                name = base + fix
            vid = self._unique_vid()
            pts = CenterLine.from_points(ctrl, step_mm=_CPR_STEP_MM).points
            nv = tree.add_vessel(vid, name, role, pts, ctrl=ctrl)
            nv.auto_traced = True
            if base:
                nv.detail_name = base
                nv.fix_name = fix
            pv = made.get(av.parent) if av.parent is not None else None
            if pv is not None and pv in tree.vessels:
                par = tree.vessels[pv]
                nv.parent = pv
                nv.junction = int(np.argmin(
                    np.linalg.norm(par.points - pts[0], axis=1)))
                tree._set_anchor(vid)
                out["branches"] += 1
            elif nv.role in ROOT_ROLES:
                out["roots"] += 1
            else:
                out["unconnected"] += 1
            p = os.path.join(folder, name + ".cpr.json")
            rec = self._cpr_file_with(None, ctrl, b.get("series"),
                                      b.get("ct_dir", "") or src_dir)
            rec["auto_traced"] = True
            if base:
                rec["detail_name"] = base
                if fix:
                    rec["fix_name"] = fix
            if self._write_cpr(p, rec):
                b["paths"][vid] = p
                out["paths"].append(p)
            made[av.key] = vid
            out["lines"] += 1
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        self._hint.setText(self.auto_tree_text(out))
        return out

    #: a Draw Point line's end this near the LMend (mm) = it ended there
    LM_END_MM = 1.0
    #: an LAD / LCX line's end this near the LMend counts as ended on it
    #: (user 2026-12-17: a series begun just past the LMend stopped on the
    #: LM line a few mm off — the LAD / LCX came out as LM's 枝); the line
    #: is then begun ON the LMend
    LM_JOIN_MM = 5.0

    def install_seed_lines(self, lines, folder: str, series=None,
                           src_dir: str = "", groups=None,
                           lm_end=None) -> dict:
        """Draw Point (user 2026-12-11): the grown centrelines
        (core.coronary_seedtrace.SeedLine) ADDED to the active CT's tree,
        each its own NN.cpr.json in *folder* (auto_traced), unconnected —
        the user sets the trunks (LM / LAD / LCX / RCA) and the parents in
        the list. *groups*: each point's Draw Point group → the line's
        seed_group (all its points of one group, else なし). *lm_end*: the
        LMend — an LAD / LCX line ending on it (within LM_JOIN_MM, then
        begun ON it) gets the role (and name) LAD / LCX (user 2026-12-15),
        when no line has it yet. A line of the group LM (user 2026-12-18:
        the LM drawn by hand when the auto LM could not be made) gets the
        role LM — its aorta end first, ended ON the LMend (lm_to_lmend) —
        and a line with the role LM from before goes back to 枝 (as
        install_lm_line).
        {"lines", "paths", "vids", "roles"}."""
        b = self._bundle()
        if series:
            b["series"] = dict(series)
        if src_dir and not b.get("ct_dir"):
            b["ct_dir"] = src_dir
        tree = self._tree
        os.makedirs(folder, exist_ok=True)
        out = {"lines": 0, "paths": [], "vids": [], "roles": {}}
        LM = (None if lm_end is None
              else np.asarray(lm_end, float).reshape(3))
        taken = {getattr(v, "role", "") for v in tree.vessels.values()}
        lm_old = [vid for vid, v in tree.vessels.items()
                  if getattr(v, "role", "") == "LM"]
        lm_done = False
        ao = getattr(tree, "ao_root", None)
        for ln in lines or []:
            ctrl = np.asarray(getattr(ln, "ctrl", ln), float).reshape(-1, 3)
            if len(ctrl) < 2:
                continue
            grp = self.seed_line_group(ln, groups)
            role = ""
            if grp == "LM" and not lm_done:
                ctrl = self.lm_to_lmend(ctrl, LM, ao, self.LM_JOIN_MM,
                                        self.LM_END_MM)
                role = "LM"
                lm_done = True
                for ov in lm_old:                # the old LM → 枝 (kept)
                    if ov in tree.vessels:
                        tree.set_role(ov, "branch")
                        out.setdefault("demoted", []).append(ov)
            elif LM is not None and grp in ("LAD", "LCX") \
                    and grp not in taken:
                d0 = float(np.linalg.norm(ctrl[0] - LM))
                d1 = float(np.linalg.norm(ctrl[-1] - LM))
                if min(d0, d1) <= self.LM_JOIN_MM:
                    role = grp                   # ended at the LMend
                    if d1 < d0:
                        ctrl = ctrl[::-1].copy()     # LMend = proximal
                    ctrl = self.start_on_lm(ctrl, LM, self.LM_END_MM)
                    taken.add(role)
            name = self._serial_name(folder)
            vid = self._unique_vid()
            pts = CenterLine.from_points(ctrl, step_mm=_CPR_STEP_MM).points
            nv = tree.add_vessel(vid, name, role or "branch", pts, ctrl=ctrl)
            nv.auto_traced = True
            nv.seed_group = grp
            if role:                             # 「役割-2」… if taken (12-21)
                nv.name = nv.detail_name = self._role_name(role, vid)
                out["roles"][vid] = role
            p = os.path.join(folder, name + ".cpr.json")
            rec = self._cpr_file_with(None, ctrl, b.get("series"),
                                      b.get("ct_dir", "") or src_dir)
            rec["auto_traced"] = True
            gp = [np.asarray(g, float).reshape(3)
                  for g in (getattr(ln, "gaps", None) or [])]
            if gp:                               # no lumen in its band
                rec["gap_pts"] = np.asarray(gp, float).round(4).tolist()
            if nv.seed_group:
                rec["seed_group"] = nv.seed_group
            if self._write_cpr(p, rec):
                b["paths"][vid] = p
                out["paths"].append(p)
            out["lines"] += 1
            out["vids"].append(vid)
        if out["roles"]:                         # their files follow
            try:
                self._batch_rename(only=set(out["roles"]), ask=False,
                                   undo=self._stem_undo(b, out["roles"]))
            except Exception:                            # noqa: BLE001
                traceback.print_exc()
        # every line drawn on the image at once (user 2026-12-11: nothing
        # showed until a line was edited) — the tree overlay on, as a
        # confirmed CPR line
        self._show_confirmed(out["vids"])
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        self._hint.setText(self.seed_lines_text(out))
        return out

    def install_lm_line(self, ctrl, folder: str, series=None,
                        src_dir: str = "") -> dict:
        """The LM traced from the LMend (user 2026-12-15): ADDED to the
        active CT's tree as the role 「LM」 (named LM), its own .cpr.json in
        *folder*. A line with the role LM already there goes back to 枝
        (kept — delete it if not wanted). {"vid", "path", "demoted"}."""
        b = self._bundle()
        if series:
            b["series"] = dict(series)
        if src_dir and not b.get("ct_dir"):
            b["ct_dir"] = src_dir
        tree = self._tree
        ctrl = np.asarray(ctrl, float).reshape(-1, 3)
        out = {"vid": "", "path": "", "demoted": []}
        if len(ctrl) < 2:
            return out
        for vid, v in tree.vessels.items():
            if getattr(v, "role", "") == "LM":
                tree.set_role(vid, "branch")
                out["demoted"].append(vid)
        os.makedirs(folder, exist_ok=True)
        name = self._serial_name(folder)
        vid = self._unique_vid()
        pts = CenterLine.from_points(ctrl, step_mm=_CPR_STEP_MM).points
        nv = tree.add_vessel(vid, name, "LM", pts, ctrl=ctrl)
        nv.auto_traced = True
        p = os.path.join(folder, name + ".cpr.json")
        rec = self._cpr_file_with(None, ctrl, b.get("series"),
                                  b.get("ct_dir", "") or src_dir)
        rec["auto_traced"] = True
        if self._write_cpr(p, rec):
            b["paths"][vid] = p
            out["path"] = p
        nv.name = nv.detail_name = self._role_name("LM", vid)  # LM-2 … (12-21)
        out["vid"] = vid
        try:
            self._batch_rename(only={vid}, ask=False,
                               undo=self._stem_undo(b, [vid]))
            out["path"] = b["paths"].get(vid, out["path"])
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
        self._show_confirmed([vid])
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        return out

    @staticmethod
    def lm_to_lmend(ctrl, LM=None, ao=None, join_mm: float = 5.0,
                    tol: float = 1.0):
        """A Draw Point line of the group LM as the LM (user 2026-12-18):
        the aorta end first (the end nearer *ao*, the AoRoute点; without it
        the end farther from the LMend) and — when the line passes within
        *join_mm* of the LMend *LM* — cut there (a run on into the LAD /
        LCX dropped) and ended ON the LMend (its last point within *tol*
        replaced). No point is left level with or past the LMend
        (coronary_seedtrace.end_on_lmend)."""
        c = np.asarray(ctrl, float).reshape(-1, 3)
        if len(c) < 2:
            return c
        if LM is not None:
            from multi_dicomviewer.core.coronary_seedtrace import \
                end_on_lmend
            out = CoronaryTreeWindow._lm_to_lmend(c, LM, ao, join_mm, tol)
            if len(out) >= 2 and np.allclose(out[-1], LM):
                out = end_on_lmend(out, LM, ao)
                if len(out) < 2:
                    return np.asarray(ctrl, float).reshape(-1, 3)
            return out
        return CoronaryTreeWindow._lm_to_lmend(c, LM, ao, join_mm, tol)

    @staticmethod
    def _lm_to_lmend(c, LM, ao, join_mm, tol):
        A = None if ao is None else np.asarray(ao, float).reshape(3)
        if LM is None:
            if A is not None and (float(np.linalg.norm(c[-1] - A))
                                  < float(np.linalg.norm(c[0] - A))):
                c = c[::-1].copy()
            return c
        LM = np.asarray(LM, float).reshape(3)
        best = None
        for j in range(len(c) - 1):              # nearest spot on the line
            a, b = c[j], c[j + 1]
            ab = b - a
            L2 = float(ab @ ab)
            u = 0.0 if L2 <= 0 else max(0.0, min(1.0, float((LM - a) @ ab)
                                                 / L2))
            Q = a + u * ab
            d = float(np.linalg.norm(LM - Q))
            if best is None or d < best[0]:
                best = (d, j, Q)
        d, j, Q = best
        if d > join_mm:                          # not at the LMend: as it is
            if float(np.linalg.norm(c[0] - LM)) < float(np.linalg.norm(
                    c[-1] - LM)):
                c = c[::-1].copy()
            return c
        head = [p for p in c[:j + 1]] + [Q]      # c[0] … the LMend spot
        tail = [p for p in c[j + 1:]][::-1] + [Q]  # c[-1] … the LMend spot

        def _arc(ps):
            return sum(float(np.linalg.norm(ps[i + 1] - ps[i]))
                       for i in range(len(ps) - 1))

        if A is not None:
            keep = head if (float(np.linalg.norm(head[0] - A))
                            <= float(np.linalg.norm(tail[0] - A))) else tail
        else:
            keep = head if _arc(head) >= _arc(tail) else tail
        pts = [p for p in keep[:-1]
               if float(np.linalg.norm(p - LM)) > tol] + [LM]
        if len(pts) < 2:
            return c
        return np.asarray(pts, float)

    @staticmethod
    def start_on_lm(ctrl, LM, tol: float = 1.0):
        """*ctrl* (its first point at the LMend *LM*) begun ON the LMend:
        LM put in front unless the first point is within *tol* mm; a first
        point behind the LMend (the line ran on into the LM — no hook
        back) dropped."""
        c = np.asarray(ctrl, float).reshape(-1, 3)
        LM = np.asarray(LM, float).reshape(3)
        if len(c) and float(np.linalg.norm(c[0] - LM)) <= tol:
            return c
        pts = [LM] + [p for p in c]
        while len(pts) > 2 and float((pts[1] - pts[0])
                                     @ (pts[2] - pts[1])) < 0.0:
            del pts[1]
        return np.asarray(pts, float)

    @staticmethod
    def seed_line_group(ln, groups) -> str:
        """A Draw Point line's group from its points' groups (*groups*[i]
        of point i): the one group, or "" (なし) when mixed / none."""
        if not groups:
            return ""
        return seed_group_common(
            [groups[int(s)] if 0 <= int(s) < len(groups) else ""
             for s in getattr(ln, "seeds", None) or []])

    @staticmethod
    def seed_lines_text(out, skipped: int = 0) -> str:
        s = t("AutoTrack：{n} 本の線を血管リストに登録しました。", n=out.get(
            "lines", 0))
        if skipped:
            s += " " + t("（{k} 点は既存の線の上・内腔なしのため使いませんでした）",
                         k=skipped)
        rl = out.get("roles") or {}
        if rl:
            s += " " + t("LMend で止まった線を役割 {r} にしました。",
                         r=" / ".join(sorted(set(rl.values()))))
        return s + " " + t("幹（LM / LAD / LCX / RCA）と各枝の親を設定して"
                           "ください。")

    @staticmethod
    def auto_tree_text(out) -> str:
        return t("全自動抽出：{n} 本（幹 {r} / 枝 {b} / 未接続 {u}）を登録しました。"
                 "役割・名前を確認し、必要なら線を修正してください。",
                 n=out.get("lines", 0), r=out.get("roots", 0),
                 b=out.get("branches", 0), u=out.get("unconnected", 0))

    def batch_plans(self) -> list:
        """自動延長's lines (user 2026-11-30: 側枝抽出 renamed — it is the
        Auto-Track extension): every line of the active CT whose 種類 is
        延長 and 状況 × — not extended yet, or stopped on its way (a line
        that reached another one is ◯). 範囲 lines are not extended
        (中心点補正 draws / corrects them). [("extend", vid)]."""
        # (user 2026-11-30, later: 種類 removed) every line with 状況 × —
        # ◯ lines are left alone; a line not drawn yet is drawn first
        # △ (一括自動延長 done, user 2026-12-03) is left out too
        return [("extend", vid) for vid, v in self._tree.vessels.items()
                if not getattr(v, "fin_traced", False)
                and not getattr(v, "auto_ext", False) and v.n >= 1]

    def batch_jobs(self) -> list:
        """自動延長's lines in order (batch_plans). The older jobs — a
        Draw(範囲内) line drawn between its points, a loose branch traced
        proximally ("range" / "tree") — are no longer run here (user
        2026-11-30); _batch_plan_line / batch_extend still take them."""
        return self.batch_plans()

    def batch_targets_to_tree(self) -> list:
        """The vids of 側枝抽出's lines (batch_jobs order)."""
        return [vid for _k, vid in self.batch_jobs()]

    #: 側枝抽出: one line may take at most this long (s); then it is given
    #: up (FinTrace ×) and the next one runs
    BATCH_LINE_TIMEOUT_S = 90.0
    #: 自動延長's Auto-Track (side branches traced too) may take longer
    BATCH_AT_TIMEOUT_S = 300.0
    #: an Auto-Track stop that means "traced to the distal end": the vessel
    #: thinned out / the contrast faded → 状況 ◯ (user 2026-11-30)
    AT_END_STOPS = ("thin", "contrast")

    def _run_line(self, fn, cancel, progress, timeout_s):
        """Run *fn(cancel, progress, log)* in a worker thread while the GUI
        keeps running (the stop button / repaint work; the progress text is
        updated from here, never from the worker). Returns (result, log,
        "ok" | "timeout" | "error")."""
        import threading
        import time
        from PyQt6.QtWidgets import QApplication
        box = {"res": None, "err": None, "prog": None}
        abort = {"on": False}
        log = []

        def _cancel():
            return abort["on"] or (cancel is not None and cancel())

        def _prog(*a):
            box["prog"] = a

        def _work():
            try:
                box["res"] = fn(_cancel, _prog, log)
            except Exception as exc:                     # noqa: BLE001
                import traceback
                traceback.print_exc()
                box["err"] = exc

        th = threading.Thread(target=_work, daemon=True)
        th.start()
        t0 = time.monotonic()
        last = None
        app = QApplication.instance()
        while th.is_alive():
            th.join(0.03)
            if box["prog"] is not None and box["prog"] is not last:
                last = box["prog"]
                if progress is not None:
                    progress(*last)
            elif app is not None:
                app.processEvents()
            if time.monotonic() - t0 > timeout_s and not abort["on"]:
                abort["on"] = True                       # ask it to stop …
                t1 = time.monotonic()
                while th.is_alive() and time.monotonic() - t1 < 3.0:
                    th.join(0.05)
                    if app is not None:
                        app.processEvents()
                if th.is_alive():                        # … else leave it
                    return None, list(log), "timeout"
                return box["res"], list(log), "timeout"
        if box["err"] is not None:
            return None, list(log), "error"
        return box["res"], list(log), "ok"

    def batch_extend(self, vol, dims, cancel=None, progress=None,
                     only=None, mode="", ao_root=None,
                     on_line=None) -> dict:
        """側枝抽出 (user 2026-11-25): every unconnected branch line (a few
        points at a branch's distal end) is traced PROXIMALLY until it meets
        another line of the tree; then it is connected there (FinTrace ◯).
        A line that stops on its way stays unconnected (FinTrace ×) and the
        next one goes on. Each is traced against the tree as it is then (a
        line traced earlier counts too). Files are rewritten like
        Auto-Track. Each line runs in a worker thread (the GUI stays
        responsive) with a time limit (BATCH_LINE_TIMEOUT_S): a line that
        does not finish is given up (×, "timeout") and the next one runs.
        {"done": [{vid, name, reached, added_mm, stop, parent}],
        "cancelled", "changed": {vid: old path}}.

        *mode* (user 2026-12-03, 6.1.0): "one" = 自動延長 of the line *only*
        [vid] whatever its 状況; "all" = 一括自動延長 of every × line, each
        then 状況 △. Both trace from the START (toward *ao_root*, the Ao
        基部点) first, then from the END — each direction at most
        AUTOTRACK_MAX_PTS points, the trunk only."""
        from multi_dicomviewer.core.cpr_autoextend import (save_log,
                                                           trace_to_tree)
        out = {"done": [], "cancelled": False, "changed": {}, "log_path": "",
               "mode": mode}
        if vol is None or dims is None:
            return out
        tree = self._tree
        b = self._bundle()
        todo = self.batch_jobs()
        if mode == "one":
            todo = [("extend", x) for x in (only or [])
                    if x in tree.vessels and tree.vessels[x].n >= 1]
        elif only is not None:               # 自動延長: one line (2026-12-01)
            todo = [j for j in todo if j[1] in set(only)]
        # 状況 △ after 自動延長 too (user 2026-12-03), not only 一括
        self._ext_opts = ({"proximal": True,
                           "mark": mode in ("one", "all"),
                           "ao": (None if ao_root is None
                                  else tuple(map(float, ao_root)))}
                          if mode in ("one", "all") else {})
        logs = []
        for k, (kind, vid) in enumerate(todo):
            if cancel is not None and cancel():
                out["cancelled"] = True
                break
            if kind in ("range", "extend"):
                self._batch_plan_line(vol, dims, kind, vid, k, len(todo),
                                      cancel, progress, out, logs, b)
                if out["cancelled"]:
                    break
                if self._ext_opts.get("mark") and len(todo) > 1:
                    # 状況 △ in the list as each line is done (user
                    # 2026-12-03: how far 一括自動延長 has got)
                    self._populate()
                if mode == "all" and on_line is not None:
                    # its distal end shown as each line is done (user
                    # 2026-12-03)
                    try:
                        self._push_overlay()
                        on_line(vid)
                    except Exception:                    # noqa: BLE001
                        import traceback
                        traceback.print_exc()
                continue
            v = tree.vessels.get(vid)
            if v is None or v.parent is not None:
                continue
            # never a line hanging on this one (directly or further down)
            # as its target: that would make a loop
            below = set(tree.descendants(vid))
            others = [(o, ov.points) for o, ov in tree.vessels.items()
                      if o != vid and o not in below and ov.n >= 2]
            if not others:
                break
            seed = np.asarray(v.ctrl if v.ctrl is not None
                              and len(v.ctrl) >= 2 else v.points, float)

            def prog(_st, line_mm, total_mm, _k=0, _n=0, _i=k, _nm=v.name):
                if progress is not None:
                    progress("batch", line_mm, total_mm, _i + 1, len(todo),
                             _nm)

            tree_ok = [p for o, p in others
                       if tree.vessels[o].role in ROOT_ROLES
                       or tree.vessels[o].parent is not None]
            tg = [p for _o, p in others]
            logs.append({"batch_line": k + 1, "of": len(todo),
                         "seed": [[round(float(c), 2) for c in q]
                                  for q in seed]})

            def job(cc, pp, lg, _s=seed, _tg=tg, _o=tree_ok or None):
                return trace_to_tree(vol, dims, _s, _tg, cancel=cc,
                                     progress=pp, orient=_o, log=lg)

            r, lg, how = self._run_line(
                job, cancel,
                lambda *a: prog(*a[:3]), self.BATCH_LINE_TIMEOUT_S)
            if r is None:                    # timed out / failed: next line
                logs.extend(lg)
                logs.append({"batch_line": k + 1, "gave_up": how})
                v.fin_traced = False
                out["done"].append({"vid": vid, "name": v.name,
                                    "kind": "tree",
                                    "reached": False, "added_mm": 0.0,
                                    "stop": how, "parent": None})
                if cancel is not None and cancel():
                    out["cancelled"] = True
                    break
                continue
            logs.extend(r.log)
            if how == "timeout":
                r.stop = "timeout" if not r.reached else r.stop
            elif r.stop == "cancel" and not r.reached:
                out["cancelled"] = True
            changed = (len(r.ctrl) != len(seed)
                       or not np.allclose(r.ctrl, seed))
            if changed:
                path = b["paths"].get(vid, "") or ""
                out["changed"][vid] = path
                self._set_vessel_ctrl(tree, vid, r.ctrl)
                v.ctrl_manual = None
                old = self._read_cpr(path) if path else None
                if path and old is not None:
                    self._write_cpr(path, self._cpr_file_with(old, r.ctrl))
            parent = None
            if r.reached and 0 <= r.target < len(others):
                parent = others[r.target][0]
                if vid in tree.ancestors(parent):        # (never a loop)
                    parent = None
                else:
                    tree.set_parent(vid, parent, int(r.junction))
            v.fin_traced = bool(parent)
            out["done"].append({"vid": vid, "name": v.name, "kind": "tree",
                                "reached": bool(parent),
                                "added_mm": float(r.added_mm),
                                "stop": r.stop, "parent": parent})
            if out["cancelled"]:
                break
        self._ext_opts = {}
        # 一括自動延長 ends with 接続 (user 2026-12-03): the lines extended
        # this time are attached like the 接続 button does (nearest end,
        # 5 mm; the line extended straight to its junction)
        if mode == "all" and not out["cancelled"]:
            try:
                self._batch_connect(out)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        try:
            out["log_path"] = save_log(logs) if logs else ""
        except Exception:                                # noqa: BLE001
            out["log_path"] = ""
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        self._hint.setText(self.batch_extend_text(out))
        return out

    def _batch_connect(self, out) -> None:
        """接続 inside 一括自動延長: connect_all + the bridge to the junction,
        quietly (no warnings); the counts go to *out* ("connected",
        "unconnected") for the result text; a rewritten file is listed in
        out["changed"] like the extension's."""
        tree = self._tree
        if not tree.vessels or not tree.roots():
            out["connected"], out["unconnected"] = [], []
            out["connect_skipped"] = True
            return
        res = tree.connect_all(snap_tol_mm=_CONNECT_TOL_MM)
        b = self._bundle()
        for vid in res["connected"]:
            path = b["paths"].get(vid, "") or ""
            if self._bridge_to_parent(vid) > 0 and path:
                out["changed"].setdefault(vid, path)
        out["connected"] = list(res["connected"])
        out["unconnected"] = list(res["unconnected"])

    #: a Draw(範囲内) / (延長) line whose start / end is this close (mm) to
    #: another line is connected there (a branch on its parent)
    PLAN_CONNECT_MM = 3.0
    #: the stretch (mm) a range line could not follow the lumen above which
    #: the result says 「要確認」 (a bend with too few points)
    PLAN_GAP_WARN_MM = 5.0

    def _plan_connect(self, tree, vid, others):
        """Connect line *vid* to the nearest of *others* [(vid, points)] that
        one of its ends is within PLAN_CONNECT_MM of (set_parent: the end
        at the parent becomes the proximal one). A trunk stays a root.
        Returns the parent vid or None."""
        v = tree.vessels[vid]
        if v.role in ROOT_ROLES or v.parent is not None or v.n < 2:
            return v.parent
        best, bd = None, self.PLAN_CONNECT_MM
        for o, P in others:
            P = np.asarray(P, float)
            if len(P) < 1:
                continue
            for q in (v.points[0], v.points[-1]):
                d = float(np.linalg.norm(P - q, axis=1).min())
                if d < bd:
                    best, bd = o, d
        if best is None or vid in tree.ancestors(best):
            return None
        tree.set_parent(vid, best, None)
        return best

    def _batch_precomputed(self, vol, dims, pts, cancel, prog):
        """The line through *pts* traced in the background worker (a
        RangeResult) — waiting, the screen alive, while it is still being
        traced; None when it was not queued / failed (traced here then)."""
        try:
            from multi_dicomviewer.core.bg_precompute import get_precompute
            pc = get_precompute()
            if pc.take(vol, dims, pts) is None                     and not pc.pending(vol, dims, pts):
                return None
            from PyQt6.QtWidgets import QApplication
            app = QApplication.instance()
            prog(None, 0, 1, 0.5)

            def _idle():
                if app is not None:
                    app.processEvents()
            r = pc.wait(vol, dims, pts, cancel=cancel, idle=_idle,
                        timeout_s=self.BATCH_LINE_TIMEOUT_S)
            return r if r is not None and r.ok else None
        except Exception:                                # noqa: BLE001
            return None

    def _batch_plan_line(self, vol, dims, kind, vid, k, n, cancel, progress,
                         out, logs, b) -> None:
        """One line of 自動延長 (延長; a 範囲 line still works the old way):
        a line not drawn yet is first drawn between its points
        (trace_range; a line the Auto toggle traced already is kept; the
        new points 自動CPR編集点距離 apart), connected to a line its start /
        end lies on; 延長 then goes on from its END exactly as the image's
        Auto-Track (_batch_autotrack, user 2026-11-30: side branches too,
        registered as their own 延長 lines) until it meets another line
        (connected there) or stops. 状況 ◯ when it met another line or was
        traced to its distal end (changed by hand any time); a line that
        cannot be drawn keeps its points (×)."""
        from multi_dicomviewer.core.cpr_autotrack import thin_ctrl
        from multi_dicomviewer.core.cpr_between import trace_range
        tree = self._tree
        v = tree.vessels.get(vid)
        if v is None:
            return
        try:
            sp = float(settings_mod.load_coronary_params().get("cpr_ctrl_mm",
                                                                5))
        except Exception:                                # noqa: BLE001
            sp = 5.0
        pts = np.asarray(v.ctrl if v.ctrl is not None and len(v.ctrl) >= 2
                         else v.points, float)
        rec = {"vid": vid, "name": v.name, "kind": kind, "reached": False,
               "added_mm": 0.0, "stop": "ok", "parent": v.parent,
               "gap_mm": 0.0, "met": False}
        logs.append({"batch_line": k + 1, "of": n, "plan": kind,
                     "seed": [[round(float(c), 2) for c in q] for q in pts]})

        def prog_r(_st, _i, _n, frac, _nm=v.name):
            if progress is not None:
                progress("batch_range", float(frac) * 100.0, 100.0, k + 1, n,
                         _nm)

        ctrl = pts
        pending = bool(getattr(v, "batch_pending", False))
        if pending and not getattr(v, "auto_traced", False):
            def job(cc, pp, _lg, _p=pts):
                return trace_range(vol, dims, _p, cancel=cc, progress=pp)

            # traced already in the background while the points were placed
            # (core.bg_precompute) — or wait for the one being traced
            r = self._batch_precomputed(vol, dims, pts, cancel, prog_r)
            how = "ok"
            if r is None:
                r, _lg, how = self._run_line(job, cancel,
                                             lambda *a: prog_r(*a),
                                             self.BATCH_LINE_TIMEOUT_S)
            else:
                logs.append({"batch_line": k + 1, "precomputed": True})
            if r is None or not r.ok:
                stop = how if r is None else r.stop
                if stop not in self._STOP_TEXT:  # "error: …" → its log
                    logs.append({"batch_line": k + 1, "range_fail": stop})
                    stop = "error"
                if stop == "cancel":
                    out["cancelled"] = True
                rec["stop"] = stop
                out["done"].append(rec)          # × : the points are kept
                return
            ctrl = r.ctrl
            try:                                 # 自動CPR編集点距離 apart
                th = thin_ctrl(r.path, ctrl, pts, sp)
                if len(th) >= 2:
                    ctrl = th
            except Exception:                            # noqa: BLE001
                pass
            rec["gap_mm"] = float(r.gap_mm)
        below = set(tree.descendants(vid))
        others = [(o, ov.points) for o, ov in tree.vessels.items()
                  if o != vid and o not in below and ov.n >= 2
                  and not getattr(ov, "batch_pending", False)]
        old_ctrl = np.asarray(v.ctrl, float) if v.ctrl is not None else None
        self._set_vessel_ctrl(tree, vid, ctrl)
        at_branches = []
        opts = getattr(self, "_ext_opts", None) or {}
        if kind == "extend" and opts.get("proximal"):
            # 自動延長 / 一括自動延長 (user 2026-12-03): from the START first
            # (toward the Ao 基部点 — it stops on another line, a sudden
            # widening or the aorta), then from the END as before
            pr = self._batch_proximal(vol, dims, vid, ctrl, sp, k, n, cancel,
                                      progress, logs, v.name, others,
                                      opts.get("ao"))
            rec["prox_mm"] = pr["mm"]
            rec["prox_stop"] = pr["stop"]
            if pr["ctrl"] is not None and len(pr["ctrl"]) >= 2:
                ctrl = pr["ctrl"]
                self._set_vessel_ctrl(tree, vid, ctrl)
            if pr["stop"] == "cancel":
                out["cancelled"] = True
        if kind == "extend" and not out["cancelled"]:
            # the same as Auto-Track on the line (user 2026-11-30): from its
            # distal end, the normal strength, ends ON another tree line it
            # meets, side branches traced too (registered as 延長 lines
            # below), and from the stop section once more by itself
            at = self._batch_autotrack(vol, dims, vid, ctrl, sp, k, n,
                                       cancel, progress, logs, v.name,
                                       trunk_only=bool(opts))
            rec["added_mm"] = at["mm"]
            rec["stop"] = at["stop"]
            rec["met"] = at["met"]
            if at["stop"] == "cancel" and not at["met"]:
                out["cancelled"] = True
            if at["ctrl"] is not None and len(at["ctrl"]) >= 2:
                self._set_vessel_ctrl(tree, vid, at["ctrl"])
            at_branches = at["branches"]
        par = self._plan_connect(tree, vid, others)
        rec["parent"] = par if par is not None else v.parent
        rec["drawn"] = True                      # drawn between its points
        # ◯ = 延長: met another line, or traced to its distal end (else ×
        # — the next 自動延長 tries again); a 範囲 line: drawn
        rec["end"] = bool(kind == "extend" and not rec["met"]
                          and rec["stop"] in self.AT_END_STOPS)
        rec["reached"] = (bool(rec["met"] or rec["end"]) if kind == "extend"
                          else True)
        v.batch_pending = False
        # 状況 is not judged automatically (user 2026-11-30): left as it was
        # (×) — the user sets ◯ by hand; 一括自動延長: △ (user 2026-12-03)
        if opts.get("mark") and not out["cancelled"] \
                and rec["stop"] not in ("error", "timeout"):
            v.auto_ext = True
            v.fin_traced = False                 # (△ shows only when not ◯)
            rec["auto_ext"] = True
        if old_ctrl is not None and not getattr(v, "auto_traced", False) \
                and v.ctrl_manual is None:
            v.ctrl_manual = old_ctrl             # the user's points (undo)
        v.auto_traced = True
        path = b["paths"].get(vid, "") or ""
        out["changed"][vid] = path
        old = self._read_cpr(path) if path else None
        if path and old is not None:
            nd = self._cpr_file_with(old, v.ctrl)
            nd.pop("batch_pending", None)
            nd["auto_traced"] = True
            if v.fin_traced:
                nd["fin_traced"] = True
            else:
                nd.pop("fin_traced", None)
            if getattr(v, "auto_ext", False):
                nd["auto_ext"] = True            # 状況 △
            else:
                nd.pop("auto_ext", None)
            if v.ctrl_manual is not None:
                nd["ctrl_manual"] = np.asarray(v.ctrl_manual,
                                               float).round(4).tolist()
            self._write_cpr(path, nd)
        # its side branches: their own 延長 lines hung on it (as Auto-Track)
        rec["branches"] = 0
        if at_branches:
            try:
                made = self.add_auto_branches(vid, at_branches)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
                made = []
            rec["branches"] = len(made)
            for nv_id in made:
                out["changed"][nv_id] = b["paths"].get(nv_id, "") or ""
        out["done"].append(rec)

    def _batch_proximal(self, vol, dims, vid, ctrl, sp, k, n, cancel,
                        progress, logs, name, others, ao) -> dict:
        """自動延長's first pass (user 2026-12-03): line *vid* traced on from
        its START (the line turned round, traced toward the Ao 基部点 *ao*,
        turned back). Not run when the Ao 基部点 is not set or the start
        lies on another line already (a branch on its parent). {"ctrl"
        (start → end, None = unchanged), "mm", "stop"}."""
        v = self._tree.vessels[vid]
        C = np.asarray(ctrl, float)
        if ao is None:
            return {"ctrl": None, "mm": 0.0, "stop": "no_ao"}
        if v.parent is not None:
            return {"ctrl": None, "mm": 0.0, "stop": "start_on_line"}
        for _o, P in others:
            P = np.asarray(P, float)
            if len(P) and float(np.linalg.norm(
                    P - C[0], axis=1).min()) <= self.PLAN_CONNECT_MM:
                return {"ctrl": None, "mm": 0.0, "stop": "start_on_line"}
        at = self._batch_autotrack(vol, dims, vid, C[::-1].copy(), sp, k, n,
                                   cancel, progress, logs, name,
                                   trunk_only=True, ao_root=ao)
        pts = at["ctrl"]
        return {"ctrl": (None if pts is None else np.asarray(pts,
                                                             float)[::-1]),
                "mm": at["mm"], "stop": at["stop"]}

    def _batch_autotrack(self, vol, dims, vid, ctrl, sp, k, n, cancel,
                         progress, logs, name, trunk_only=False,
                         ao_root=None) -> dict:
        """自動延長's Auto-Track on line *vid* (edit points *ctrl*, start →
        end): core.cpr_autoextend.extend_vessel with manual_params — as the
        image's Auto-Track — stopping ON another line of the tree it meets
        (LineStops); a stop that is not a cancel / a line met / the length
        limit is tried once more from the stop section (3 mm on), kept only
        when that gets further. {"ctrl", "mm", "stop", "met", "branches"}."""
        from multi_dicomviewer.core.cpr_autoextend import (AUTOTRACK_MAX_PTS,
                                                           LineStops,
                                                           end_on_line,
                                                           extend_vessel,
                                                           manual_params,
                                                           stop_detail)
        lines = self._stop_lines_of(self._tree, vid)
        cap = int(AUTOTRACK_MAX_PTS)             # 点数の上限 (2026-12-03)
        _v = self._tree.vessels.get(vid)
        _r = str(getattr(_v, "role", "") or "").upper()
        grp = _r if _r in ("LAD", "LCX", "RCA") else ""   # its ostium

        def prog_e(*a):
            if progress is not None and len(a) >= 3:
                try:
                    progress("batch_ext", float(a[1]), float(a[2]), k + 1, n,
                             name)
                except (TypeError, ValueError):
                    pass

        def run(base, guided, maxp=cap):
            met = {}

            def job(cc, pp, lg, _b=np.asarray(base, float)):
                stops = LineStops(lines, base=_b)

                def on_step(line_id, depth, path, course):
                    if line_id == 0 and not met:
                        h = stops.hit(np.asarray(path, float)[-1])
                        if h is not None:
                            met["Q"] = h[1]          # ends on that line
                            return False
                    return not cc()
                return extend_vessel(vol, dims, _b,
                                     prm=manual_params(
                                         ctrl_mm=sp, max_pts=int(maxp),
                                         trunk_only=bool(trunk_only),
                                         ao_root=ao_root, group=grp),
                                     cancel=cc, progress=pp,
                                     on_step=on_step, guided=guided, log=lg)
            res, lg, how = self._run_line(job, cancel, prog_e,
                                          self.BATCH_AT_TIMEOUT_S)
            logs.extend(lg)
            return res, met, lg, how

        def compose(base, res, met):
            base = [list(map(float, q)) for q in base]
            add = []
            mm = 0.0
            if res is not None and res.trunk is not None \
                    and len(res.trunk.ctrl) > 1:
                add = np.asarray(res.trunk.ctrl, float)[1:]
                mm = float(np.linalg.norm(np.diff(res.trunk.path, axis=0),
                                          axis=1).sum())
            if len(add) > cap:                   # 点数の上限
                add = add[:cap]
            if met.get("Q") is not None:
                add = end_on_line(add, met["Q"])
            pts = base + [list(map(float, q)) for q in add]
            return np.asarray(pts, float), mm

        base = np.asarray(ctrl, float)
        res, met, lg, how = run(base, False)
        if res is None:
            return {"ctrl": None, "mm": 0.0, "met": False, "branches": [],
                    "stop": how if how != "ok" else "error"}
        stop = "existing" if met.get("Q") is not None else (
            res.stop if how == "ok" else how)
        pts, mm = compose(base, res, met)
        branches = list(res.branches or [])
        q = (stop_detail(lg) or {}).get("q")
        left = cap - (len(pts) - len(base)) - 1  # the retry's own budget
        if (q is not None and stop not in ("cancel", "existing", "reached",
                                           "length", "timeout", "error",
                                           "aorta", "points")
                and left > 0
                and not (cancel is not None and cancel())):
            base2 = np.vstack([pts, np.asarray(q, float)[None]])
            res2, met2, _lg2, how2 = run(base2, True, left)
            got = res2 is not None and (
                met2.get("Q") is not None or res2.branches
                or (res2.trunk is not None and len(res2.trunk.ctrl) > 1))
            if got:
                pts2, mm2 = compose(base2, res2, met2)
                pts, mm = pts2, mm + mm2 + 3.0
                branches += list(res2.branches or [])
                stop = "existing" if met2.get("Q") is not None else (
                    res2.stop if how2 == "ok" else how2)
                met = met2
        from multi_dicomviewer.core import cpr_autoextend as _cae
        if not _cae.AUTO_SIDE_BRANCHES:
            branches = []                        # 自動側枝抽出 なし
        return {"ctrl": pts, "mm": float(mm), "met": met.get("Q") is not None,
                "stop": stop, "branches": branches}

    def recentre_targets(self) -> list:
        """中心点補正's lines (user 2026-11-30): every line of the active CT
        with FinTrace × and ≥ 2 points — LM / LAD / LCX / RCA and the
        branches, also a Draw(範囲内) / (延長) line not drawn yet (未描出:
        only its clicked points are centred, see recentre_lines; leaving
        them out answered 「ありません」 on a tree of such lines). Parents
        before their branches."""
        tree = self._tree
        # every line with 状況 × (user 2026-11-30, later: 種類 removed)
        # △ (一括自動延長 done = centred already, user 2026-12-03): left out
        vids = [vid for vid, v in tree.vessels.items()
                if not v.fin_traced and not getattr(v, "auto_ext", False)
                and v.n >= 2]
        return sorted(vids, key=lambda x: len(tree.ancestors(x)))

    #: 中心点補正's live view: each point stays on screen this long (s)
    RECENTRE_LOOK_S = 0.08

    def recentre_lines(self, vol, dims, cancel=None, progress=None,
                       on_look=None) -> dict:
        """中心点補正 (user 2026-11-30): every recentre_targets line moved
        onto the centre of its lumen (core.cpr_recentre.recentre_line; a
        branch keeps its start on its parent). Each runs in a worker thread
        (the GUI stays responsive). FinTrace stays ×; the points before are
        kept as the hand points (手動の点に戻す) when there are none yet;
        the .cpr.json rewritten. {"done": [{vid, name, moved_mm}],
        "failed": [names], "cancelled", "changed": {vid: path}}.
        *on_look(vid, ctrl, rec)* (GUI thread): each point's search range /
        lumen as it is centred (the short-axis live view, user 2026-11-30;
        see lumen_centre.centre_points)."""
        import time as _time

        from multi_dicomviewer.core.cpr_recentre import (recentre_points,
                                                         recentre_split)
        pace = float(self.RECENTRE_LOOK_S)
        out = {"done": [], "failed": [], "unchanged": [], "cancelled": False,
               "changed": {}}
        if vol is None or dims is None:
            return out
        dims = tuple(float(d) for d in dims)
        try:
            sp = float(settings_mod.load_coronary_params().get("cpr_ctrl_mm",
                                                                5))
        except Exception:                                # noqa: BLE001
            sp = 5.0
        tree = self._tree
        b = self._bundle()
        targets = self.recentre_targets()
        n = len(targets)
        for k, vid in enumerate(targets):
            if cancel is not None and cancel():
                out["cancelled"] = True
                break
            v = tree.vessels.get(vid)
            if v is None:
                continue
            if progress is not None:
                progress("recentre", 0.0, 0.0, k + 1, n, v.name)
            ctrl = np.asarray(v.ctrl if v.ctrl is not None
                              and len(v.ctrl) >= 2 else v.points, float)
            keep = v.parent is not None
            pend = bool(getattr(v, "batch_pending", False))
            clicks = ctrl.copy()
            drawn = False
            if pend and getattr(v, "draw_mode", "") != "extend":
                # a 範囲 line not drawn yet (user 2026-11-30): drawn between
                # its points first (traced in the background already while
                # they were placed), then corrected like any line — a
                # stretch not clearly seen keeps the user's points
                dc, why = self._recentre_draw_range(
                    vol, dims, ctrl, sp, cancel,
                    lambda *_a, _k=k, _nm=v.name: progress(
                        "recentre", 0.0, 0.0, _k + 1, n, _nm)
                    if progress is not None else None)
                if dc is None:
                    if why == "cancel" or (cancel is not None and cancel()):
                        out["cancelled"] = True
                        break
                    out["failed"].append(
                        v.name + " (" + t("点の間を描けず") + ")")
                    continue
                ctrl, drawn, pend = dc, True, False

            def job(_cc, _pp, _lg, _c=ctrl, _k=keep, _pend=pend):
                op = None
                if on_look is not None:
                    def op(_i, rec):
                        _pp("look", rec)           # → the GUI thread
                        _time.sleep(pace)          # … time to draw it
                if _pend:
                    # 未描出 (側枝抽出 not run yet): only the clicked points
                    # to their lumen centre — none added, still 未描出
                    pp, mv_ = recentre_points(vol, dims, _c, keep_start=_k,
                                              on_point=op)
                    return pp, None, mv_, 0.0
                # the points kept, new ones only between two ≥ sp apart,
                # every point to its lumen centre (user 2026-11-30)
                return recentre_split(vol, dims, _c, keep_start=_k,
                                      ctrl_mm=sp, on_point=op)

            def show(*a, _vid=vid, _c=ctrl):
                if a and a[0] == "look" and on_look is not None:
                    try:
                        on_look(_vid, _c, a[1])
                    except Exception:                    # noqa: BLE001
                        import traceback
                        traceback.print_exc()
            r, _lg, how = self._run_line(job, cancel, show,
                                         self.BATCH_LINE_TIMEOUT_S)
            if r is None or len(r[0]) < 2:
                if how != "ok" and cancel is not None and cancel():
                    out["cancelled"] = True
                    break
                out["failed"].append(v.name)
                continue
            nc, _path, mv, corr_mm = r
            added = 0 if pend else int(corr_mm)          # recentre_split
            if mv <= 0.0 and not drawn and not added:
                # nothing clearly seen to correct: left exactly as it was
                # (user 2026-11-30: 無理して修正しない)
                out["unchanged"].append(v.name)
                continue
            if mv <= 0.0 and not added:
                nc = ctrl                         # drawn, nothing to correct
            self._set_vessel_ctrl(tree, vid, nc)
            if v.ctrl_manual is None:
                v.ctrl_manual = clicks.copy()     # 手動の点に戻す: before
            v.fin_traced = False
            if drawn:
                v.batch_pending = False
                v.auto_traced = True
                below = set(tree.descendants(vid))
                self._plan_connect(tree, vid, [
                    (o, ov.points) for o, ov in tree.vessels.items()
                    if o != vid and o not in below and ov.n >= 2
                    and not getattr(ov, "batch_pending", False)])
            path = b["paths"].get(vid, "") or ""
            out["changed"][vid] = path
            d = self._read_cpr(path) if path else None
            if d is not None:
                nd = self._cpr_file_with(d, v.ctrl)
                nd["ctrl_manual"] = np.asarray(v.ctrl_manual,
                                               float).round(4).tolist()
                if drawn:
                    nd.pop("batch_pending", None)
                    nd["auto_traced"] = True
                if not self._write_cpr(path, nd):
                    out["failed"].append(v.name + " (" + t("保存失敗") + ")")
            if pend:
                # 側枝抽出 later: trace between the centred points now, in
                # the background (core.bg_precompute), so nobody waits then
                try:
                    from multi_dicomviewer.core.bg_precompute import (
                        get_precompute)
                    get_precompute().submit(
                        vol, dims, np.asarray(v.ctrl, float).tolist())
                except Exception:                        # noqa: BLE001
                    pass
            out["done"].append({"vid": vid, "name": v.name,
                                "moved_mm": float(mv),
                                "corr_mm": float(corr_mm),
                                "added": int(added),
                                "pending": pend,
                                "drawn": drawn,
                                # (the viewer: its session copy no longer
                                # waits — _cpr_plans_done)
                                "kind": "range" if drawn else "",
                                "n_pts": int(len(nc))})
        if out["done"]:
            self._last_batch = None
            self._populate()
            self.treeChanged.emit()
            self._push_overlay()
        return out

    def _recentre_draw_range(self, vol, dims, pts, sp, cancel, prog):
        """中心点補正 on a 範囲 line not drawn yet: the line between its
        points *pts* (cpr_between.trace_range — taken from the background
        trace when it is there), the new points *sp* mm apart (the user's
        points always kept). (ctrl, "ok") or (None, why)."""
        from multi_dicomviewer.core.cpr_autotrack import thin_ctrl
        from multi_dicomviewer.core.cpr_between import trace_range
        P = np.asarray(pts, float)
        if len(P) < 2:
            return None, "short"

        def _p(*_a):
            if prog is not None:
                prog()
        r = self._batch_precomputed(vol, dims, P, cancel, _p)
        how = "ok"
        if r is None:
            r, _lg, how = self._run_line(
                lambda cc, pp, _lg: trace_range(vol, dims, P, cancel=cc,
                                                progress=pp),
                cancel, _p, self.BATCH_LINE_TIMEOUT_S)
        if r is None or not r.ok:
            return None, (how if r is None else r.stop)
        ctrl = np.asarray(r.ctrl, float)
        try:
            th = thin_ctrl(r.path, ctrl, P, sp)
            if len(th) >= 2:
                ctrl = th
        except Exception:                                # noqa: BLE001
            pass
        return (ctrl, "ok") if len(ctrl) >= 2 else (None, "short")

    @staticmethod
    def recentre_text(out) -> str:
        done = out.get("done") or []
        L = [t("中心点補正：状況 × の {n} 本を内腔の中心へ補正しました。",
               n=len(done))]
        if out.get("cancelled"):
            L.append(t("（停止しました。残りの線は未処理です）"))
        for d in done:
            if d.get("pending"):
                L.append("- " + t("「{n}」 延長（未延長）：置いた点だけを中心へ"
                                  "（最大 {mm:.1f} mm 移動・点は増やさず、"
                                  "延長は自動延長で）",
                                  n=d["name"], mm=d["moved_mm"]))
                continue
            if d.get("drawn"):
                L.append("- " + t("「{n}」 範囲：点の間を描いて中心へ補正"
                                  "（最大 {mm:.1f} mm 移動）",
                                  n=d["name"], mm=d["moved_mm"]))
                continue
            L.append("- " + t("「{n}」 点を中心へ補正（{a} 点追加・"
                              "最大 {mm:.1f} mm 移動）",
                              n=d["name"], a=int(d.get("added", 0)),
                              mm=d["moved_mm"]))
        un = out.get("unchanged") or []
        if un:
            L.append(t("補正なし（はっきり追える所がない・ずれがごく小さい）："
                       "{n} 本（{names}）", n=len(un),
                       names=", ".join(un[:12])))
        fl = out.get("failed") or []
        if fl:
            L.append(t("失敗：{n} 本（{names}）", n=len(fl),
                       names=", ".join(fl[:12])))
        return "\n".join(L)

    @staticmethod
    def _join_ext(ctrl, ext):
        """The drawn line *ctrl* (start → end) + its extension *ext* (the
        edit points start → new end, beginning on the drawn line): the
        extension's points past the drawn end are appended."""
        ctrl = np.asarray(ctrl, float)
        ext = np.asarray(ext, float)
        if len(ext) < 2:
            return ctrl
        # the extension point nearest the drawn end; what follows is new
        j = int(np.argmin(np.linalg.norm(ext - ctrl[-1], axis=1)))
        tail = ext[j + 1:]
        return np.vstack([ctrl, tail]) if len(tail) else ctrl

    @classmethod
    def extend_text(cls, out) -> str:
        """自動延長 / 一括自動延長's result (user 2026-12-03): per line the
        proximal and the distal extension with where each stopped."""
        done = out.get("done") or []
        mode = out.get("mode")
        L = []
        if mode == "all":
            L.append(t("一括自動延長：状況 × の {n} 本を近位端・遠位端から延長しました。"
                       "終わった線の状況は △ です（確認・修正後、ダブルクリックで ◯）。",
                       n=len(done)))
        if out.get("cancelled"):
            L.append(t("（停止しました。残りの線は未処理です）"))
        cap_hit = []
        for d in done:
            ps = d.get("prox_stop", "")
            L.append(("△ " if d.get("auto_ext") else "- ") + t(
                "「{n}」 近位 {a:.0f} mm（{s}）／ 遠位 {b:.0f} mm（{u}）",
                n=d["name"], a=float(d.get("prox_mm", 0.0) or 0.0),
                s=cls.stop_text(ps) if ps else "—",
                b=float(d.get("added_mm", 0.0) or 0.0),
                u=cls.stop_text(d.get("stop", ""))))
            if "points" in (ps, d.get("stop")):
                cap_hit.append(d["name"])
        if cap_hit and mode == "one":
            L.append("")
            L.append(t("⚠ 点数の上限（{k}点）に達したため止めました。心腔・心耳などに"
                       "迷い込んでいないか、短軸で確認してください。", k=50))
        if mode == "one" and done and not out.get("cancelled"):
            L.append(t("遠位端で止まりました。止まった位置を確認し、必要なら点を"
                       "修正して Auto-Track を再施行してください。"))
        return "\n".join(L)

    @classmethod
    def batch_extend_text(cls, out) -> str:
        if out.get("mode") in ("one", "all"):
            txt = cls.extend_text(out)
            if out.get("mode") == "all":
                if out.get("connect_skipped"):
                    txt += "\n" + t("接続：ルート（LM / LAD / LCX / RCA）が"
                                    "ないため行いませんでした。")
                elif "connected" in out:
                    txt += "\n" + t("接続：{c} 本を接続しました（未接続 {u} 本）。",
                                     c=len(out["connected"]),
                                     u=len(out.get("unconnected") or []))
            return txt
        done = out.get("done") or []
        plans = [d for d in done if d.get("kind") in ("range", "extend")]
        done = [d for d in done if d.get("kind") not in ("range", "extend")]
        ok = [d for d in done if d["reached"]]
        ng = [d for d in done if not d["reached"]]
        L = []
        if plans:
            # a summary only — no ◯ / × per line (user 2026-11-30)
            ext = [d for d in plans if d["kind"] == "extend"]
            mm = sum(float(d.get("added_mm", 0.0) or 0.0) for d in ext)
            nb = sum(int(d.get("branches", 0) or 0) for d in plans)
            L.append(t("自動延長：延長の {n} 本に Auto-Track を行いました"
                       "（合計 {mm:.0f} mm 延長、側枝 {k} 本を新しい延長の線と"
                       "して追加）。状況（◯ / ×）は変えていません。",
                       n=len(plans), mm=mm, k=nb))
            bad = [d for d in plans if d.get("stop") in ("timeout", "error")]
            if bad:
                L.append(t("終わらなかった線：{names}", names=", ".join(
                    str(d["name"]) for d in bad[:12])))
        if done or not plans:
            L.append(t("自動延長：{n} 本中 {a} 本が分岐部まで到達（状況 ◯）、"
                       "{b} 本は途中で停止（状況 ×）。",
                       n=len(done), a=len(ok), b=len(ng)))
        if out.get("cancelled"):
            L.append(t("（停止しました。残りの線は未処理です）"))
        for d in ok:
            L.append("◯ " + t("「{n}」 {mm:.0f} mm 延長 → 接続",
                               n=d["name"], mm=d["added_mm"]))
        for d in ng:
            L.append("× " + t("「{n}」 {mm:.0f} mm 延長（{s}）",
                               n=d["name"], mm=d["added_mm"],
                               s=cls.stop_text(d["stop"])))
        return "\n".join(L)

    @classmethod
    def auto_extend_text(cls, name, out) -> str:
        lost = int(out.get("lost", 0) or 0)
        tail = ("\n" + t("⚠ 見つかった分枝 {k} 本を登録できませんでした。", k=lost)
                if lost else "")
        det = cls.detail_text(out.get("detail") or {})
        if det:
            tail += "\n\n" + det
        for k, f in enumerate(out.get("fork_view") or []):
            tail += "\n" + t("候補 {k}: 左ペインの{pos}（中心から {d:.1f} mm）・"
                              "径 {r:.1f} mm・進行方向から {a:.0f}°・{hu:.0f} HU",
                              k=k + 1, pos=f.get("pos", ""),
                              d=float(f.get("dist", 0.0)),
                              r=2.0 * float(f["r"]), a=float(f["ang"]),
                              hu=float(f["hu"]))
        if out.get("probe_shown"):
            tail += "\n" + t("左ペイン: 止まった断面（最後の点から 3 mm 先）を表示中"
                              "（OK で元に戻ります）")
        if out.get("log_path"):
            tail += "\n" + t("診断ログ: {p}", p=out["log_path"])
        if not out["trunk_mm"] and not out["branches"]:
            return t("「{n}」: 追跡できる内腔が見つかりませんでした（{s}）。",
                     n=name, s=cls.stop_text(out["stop"])) + tail
        return t("「{n}」を {mm:.0f} mm 延長、分枝 {k} 本を追加しました"
                 "（幹の停止: {s}）。", n=name, mm=out["trunk_mm"],
                 k=len(out["branches"]), s=cls.stop_text(out["stop"])) + tail

    @staticmethod
    def detail_text(dt) -> str:
        """Why the trunk stopped: what the last 3 mm section held and why
        each lumen region there was not taken (values included)."""
        if not dt:
            return ""
        L = [t("最後の断面: {k} 歩目（{mm:.0f} mm）、3 mm 先の内腔候補 {n} 個",
               k=dt.get("step", 0), mm=dt.get("mm", 0.0),
               n=dt.get("regions", 0))]
        if dt.get("lumen") is not None and dt.get("bg") is not None:
            L.append(t("基準: 内腔 {a:.0f} HU / 背景 {b:.0f} HU / 閾値 {c:.0f} HU"
                       " / 径 {r:.1f} mm", a=float(dt["lumen"]),
                       b=float(dt["bg"]), c=float(dt.get("thr") or 0),
                       r=float(dt.get("r") or 0)))
        why = dt.get("why") or {}
        if not dt.get("regions") and dt.get("event") == "nothing found":
            L.append("・" + t("3 mm 先の断面（半径 5 mm）に閾値を超える内腔なし"))
        for k, lst in why.items():
            n = len(lst)
            if k == "low_hu":
                L.append("・" + t("造影が薄い: {k} 個（最高 {a:.0f} HU < 必要 "
                                  "{b:.0f} HU）", k=n,
                                  a=max(x["hu"] for x in lst),
                                  b=lst[0].get("need", 0)))
            elif k == "not_connected":
                L.append("・" + t("今の点とつながっていない: {k} 個（途中の最低 "
                                  "{a:.0f} HU < 必要 {b:.0f} HU）", k=n,
                                  a=max(x.get("seg_min", 0) for x in lst),
                                  b=lst[0].get("need", 0)))
            elif k == "chamber":
                L.append("・" + t("心腔・大動脈など太い領域: {k} 個", k=n))
            elif k == "big":
                L.append("・" + t("離れた太い領域: {k} 個", k=n))
            elif k == "traced":
                L.append("・" + t("追跡済みの線の上: {k} 個", k=n))
            elif k == "angle":
                L.append("・" + t("進行方向から 75° 以上: {k} 個", k=n))
        pk = dt.get("pick") or {}
        if dt.get("event") in ("too thin", "widens") and pk:
            L.append("・" + t("採用した内腔の径 {r:.2f} mm（限度 {l} mm）",
                              r=float(pk.get("r", 0)), l=dt.get("limit")))
        return "\n".join(L)

    def _set_vessel_ctrl(self, tree, vid, ctrl) -> None:
        """Replace a vessel's centreline (ctrl + resampled points) and re-snap the
        junction of each direct child onto the new line."""
        ctrl = np.asarray(ctrl, float)
        # the ctrl is used AS GIVEN (the caller chose its direction, e.g.
        # 側枝抽出 = proximal → distal); the children follow their anchors
        tree.replace_points(
            vid, CenterLine.from_points(ctrl, step_mm=_CPR_STEP_MM).points,
            ctrl, keep_direction=False)

    def _batch_auto_trace(self) -> None:
        """一括AutoTrace: auto-trace every target line in turn (foreground; the
        progress window can Cancel after the current line), overwrite each
        .cpr.json (ctrl + auto_traced, the hand points kept as ctrl_manual) and
        update the tree. 取消 restores the last batch."""
        targets = self._batch_targets()
        if not targets:
            self._hint.setText(t("自動トレースが必要な線はありません。"))
            return
        v = self._source_viewer()
        vol = getattr(v, "_vol", None) if v is not None else None
        if vol is None:
            self._warn(t("先にこのツリーの 3DCT を表示してください。"))
            return
        if hasattr(v, "_coro_lm_register"):
            v._coro_lm_register()                # LMend / Graft
        tree = self._tree
        b = self._bundle()
        if QMessageBox.question(
                self, t("一括AutoTrace"),
                t("{n} 本の線を自動トレースします。結果は各 .cpr.json に上書きします"
                  "（「取消」で元に戻せます）。よろしいですか？", n=len(targets))) \
                != QMessageBox.StandardButton.Yes:
            return
        import threading
        from PyQt6.QtCore import QEventLoop, QTimer
        from PyQt6.QtWidgets import QProgressDialog
        from multi_dicomviewer.core.cpr_autotrack import (gap_ctrl_pts, thin_ctrl,
                                                          trace_vessel)
        dims = tuple(float(d) for d in v._dims)
        try:
            sp = float(settings_mod.load_coronary_params().get("cpr_ctrl_mm", 5))
        except Exception:                                # noqa: BLE001
            sp = 5.0
        dlg = QProgressDialog(self)
        dlg.setWindowTitle(t("一括AutoTrace"))
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setRange(0, 100 * len(targets))
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setCancelButtonText(t("Cancel"))
        dlg.setMinimumWidth(340)
        dlg.show()
        undo, failed, done_names = [], [], []
        cancelled = False
        for k, vid in enumerate(targets):
            if cancelled or vid not in tree.vessels:
                break
            ves = tree.vessels[vid]
            clicks = ves.ctrl if ves.ctrl is not None and len(ves.ctrl) >= 2 \
                else ves.points[[0, -1]]
            clicks = [np.asarray(q, float) for q in clicks]
            st = {"frac": 0.0, "res": None, "done": False}

            def prog(stage, i, n, frac, _st=st):
                _st["frac"] = frac
                return True                      # finish the current line

            def work(_st=st, _clicks=clicks):
                try:
                    _st["res"] = trace_vessel(vol, dims, _clicks, progress=prog)
                except Exception:                        # noqa: BLE001
                    _st["res"] = None
                finally:
                    _st["done"] = True
            dlg.setLabelText(t("{i}/{n} 本：{name}", i=k + 1, n=len(targets),
                               name=ves.name))
            threading.Thread(target=work, daemon=True).start()
            loop = QEventLoop()
            tm = QTimer()
            tm.setInterval(50)

            def poll(_st=st, _k=k):
                dlg.setValue(int(100 * _k + 100 * min(1.0, _st["frac"])))
                if _st["done"]:
                    loop.quit()
            tm.timeout.connect(poll)
            tm.start()
            loop.exec()
            tm.stop()
            if dlg.wasCanceled():
                cancelled = True                 # stop after this line
            res = st["res"]
            if res is None or not res.ok or len(res.ctrl_mm) < 2:
                failed.append(ves.name)
                continue
            ctrl = np.asarray(res.ctrl_mm, float)
            try:
                th = thin_ctrl(res.path_mm, ctrl, clicks, sp)
                if len(th) >= 2:
                    ctrl = np.asarray(th, float)
            except Exception:                            # noqa: BLE001
                pass
            path = b["paths"].get(vid, "") or ""
            old_file = self._read_cpr(path) if path else None
            undo.append({"vid": vid, "ctrl": None if ves.ctrl is None
                         else np.asarray(ves.ctrl, float).copy(),
                         "auto": ves.auto_traced,
                         "fin": ves.fin_traced,
                         "manual": None if ves.ctrl_manual is None
                         else np.asarray(ves.ctrl_manual, float).copy(),
                         "path": path, "file": old_file})
            if ves.ctrl_manual is None:
                ves.ctrl_manual = np.asarray(clicks, float)
            self._set_vessel_ctrl(tree, vid, ctrl)
            ves.auto_traced = True
            ves.fin_traced = False               # the line changed → FinTrace ×
            if old_file is not None:
                nd = dict(old_file)
                nd["ctrl"] = ctrl.round(4).tolist()
                nd["auto_traced"] = True
                nd.pop("fin_traced", None)
                nd["ctrl_manual"] = np.asarray(ves.ctrl_manual,
                                               float).round(4).tolist()
                try:
                    gp = gap_ctrl_pts(res.path_mm, ctrl, res.gaps)
                except Exception:                    # noqa: BLE001
                    gp = []
                if gp:
                    nd["gap_pts"] = np.asarray(gp, float).round(4).tolist()
                else:
                    nd.pop("gap_pts", None)
                st0 = dict(nd.get("state") or {})
                st0["idx"] = 0                   # old index may not fit the new line
                nd["state"] = st0
                if not self._write_cpr(path, nd):
                    failed.append(ves.name + " (" + t("保存失敗") + ")")
            done_names.append(ves.name)
        dlg.close()
        dlg.deleteLater()
        self._last_batch = {"uid": self._active_uid, "items": undo} if undo else None
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        msg = t("一括AutoTrace：{n} 本を自動トレースしました。", n=len(done_names))
        if cancelled:
            msg += " " + t("（キャンセルで中断）")
        self._hint.setText(msg)
        if failed:
            self._warn(msg + "\n" + t("失敗：{n} 本（{names}）", n=len(failed),
                                      names=t("・").join(failed[:12])))

    def _restore_vessel(self, tree, b, rec) -> None:
        vid = rec["vid"]
        ves = tree.vessels.get(vid)
        if ves is None:
            return
        if rec["ctrl"] is not None:
            self._set_vessel_ctrl(tree, vid, rec["ctrl"])
        ves.auto_traced = bool(rec["auto"])
        ves.fin_traced = bool(rec.get("fin", False))
        ves.ctrl_manual = rec["manual"]
        if rec.get("path") and rec.get("file") is not None:
            self._write_cpr(rec["path"], rec["file"])

    def _batch_auto_undo(self) -> None:
        """取消: put the last 一括AutoTrace's lines back to their hand points (tree
        + .cpr.json files exactly as before)."""
        lb = self._last_batch
        if not lb:
            return
        b = self._by_uid.get(lb["uid"])
        if b is None:
            self._last_batch = None
            self._refresh_bulk_btns()
            return
        if QMessageBox.question(
                self, t("一括AutoTrace"),
                t("直前の一括AutoTrace（{n} 本）を取り消しますか？",
                  n=len(lb["items"]))) != QMessageBox.StandardButton.Yes:
            return
        for rec in lb["items"]:
            self._restore_vessel(b["tree"], b, rec)
        self._last_batch = None
        self._populate()
        self.treeChanged.emit()
        self._push_overlay()
        self._hint.setText(t("一括AutoTraceを取り消しました。"))

    def _revert_manual(self, vids) -> None:
        """Right-click 手動の点に戻す: back to the hand-placed points (AutoTrace →
        未), the .cpr.json rewritten likewise."""
        tree = self._tree
        b = self._bundle()
        n = 0
        for vid in vids:
            ves = tree.vessels.get(vid)
            if ves is None or ves.ctrl_manual is None:
                continue
            self._set_vessel_ctrl(tree, vid, ves.ctrl_manual)
            ves.auto_traced = False
            ves.fin_traced = False               # the line changed → FinTrace ×
            ves.ctrl_manual = None
            path = b["paths"].get(vid, "") or ""
            d = self._read_cpr(path) if path else None
            if d is not None:
                d["ctrl"] = np.asarray(ves.ctrl, float).round(4).tolist()
                d["auto_traced"] = False
                d.pop("fin_traced", None)
                d.pop("ctrl_manual", None)
                st0 = dict(d.get("state") or {})
                st0["idx"] = 0
                d["state"] = st0
                self._write_cpr(path, d)
            n += 1
        if n:
            self._last_batch = None
            self._populate()
            self.treeChanged.emit()
            self._push_overlay()
            self._hint.setText(t("{n} 本を手動の点に戻しました。", n=n))

    def set_seed_group(self, vids, group: str) -> int:
        """グループ ▸ LAD / LCX / RCA / なし on the chosen lines (user
        2026-12-13); also written into each .cpr.json (seed_group). The
        number of lines changed."""
        group = seed_group_of(group)
        tree = self._tree
        b = self._bundle()
        n = 0
        for vid in vids:
            v = tree.vessels.get(vid)
            if v is None or v.seed_group == group:
                continue
            v.seed_group = group
            path = b["paths"].get(vid, "") or ""
            d = self._read_cpr(path) if path else None
            if d is not None:
                if group:
                    d["seed_group"] = group
                else:
                    d.pop("seed_group", None)
                self._write_cpr(path, d)
            n += 1
        if n:
            self._populate()
            self.treeChanged.emit()
        return n

    def _set_excluded(self, vids, on: bool) -> None:
        """除外 / Excl. on the chosen lines: left out of (or back in) the
        Territory; also written into each .cpr.json (territory_excluded) so a
        Folder Sync / reload keeps it. An already calculated Territory is
        re-assigned (treeChanged)."""
        tree = self._tree
        b = self._bundle()
        n = 0
        for vid in vids:
            v = tree.vessels.get(vid)
            if v is None:
                continue
            v.excluded = bool(on)
            path = b["paths"].get(vid, "") or ""
            d = self._read_cpr(path) if path else None
            if d is not None and bool(d.get("territory_excluded")) != bool(on):
                if on:
                    d["territory_excluded"] = True
                else:
                    d.pop("territory_excluded", None)
                self._write_cpr(path, d)
            n += 1
        if n:
            self._populate()
            # user 2026-11-27: excluding RCA / LM blanked the Territory and the
            # right pane's VR (the ribs showed). The result and the VR stay as
            # they are; the new exclusion counts at the next Territory Calc.
            if self._territory is not None:
                self._emit_renamed()
                self._hint.setText(t("除外を変更しました。Territory への反映は"
                                     "「Territory Calc」で再計算したときです。"))
            else:
                self.treeChanged.emit()

    def _set_kind(self, vids, mode: str) -> None:
        """種類 範囲 / 延長 on the chosen rows (user 2026-11-30); also written
        into each .cpr.json (draw_mode) so a reload keeps it. The line is
        drawn already, so it is not 'pending' (中心点補正 / 自動延長 take it
        as it is); 状況 is left as it is."""
        if mode not in ("range", "extend"):
            return
        tree = self._tree
        b = self._bundle()
        n = 0
        for vid in vids:
            v = tree.vessels.get(vid)
            if v is None:
                continue
            v.draw_mode = mode
            v.batch_pending = False
            path = b["paths"].get(vid, "") or ""
            d = self._read_cpr(path) if path else None
            if d is not None and (d.get("draw_mode") != mode
                                  or d.get("batch_pending")):
                d["draw_mode"] = mode
                d.pop("batch_pending", None)
                self._write_cpr(path, d)
            n += 1
        # the line open for editing: its later save keeps the new 種類
        vw = self._source_viewer() if hasattr(self, "_source_viewer") else None
        if vw is not None and getattr(vw, "_coro_edit_vid", "") in vids:
            try:
                m = vw._cpr_source_measure()
                if m is not None:
                    m["_cpr_mode"] = mode
            except Exception:                            # noqa: BLE001
                pass
        if n:
            self._populate()
            self.treeChanged.emit()

    def mark_fin_saved(self, vid: str) -> bool:
        """SaveNext / Save&Exit saved *vid* (user 2026-12-01): 状況 ◯, also
        in its .cpr.json — in whichever CT's tree it is."""
        for b in self._by_uid.values():
            v = b["tree"].vessels.get(vid)
            if v is None:
                continue
            v.fin_traced = True
            v.auto_ext = False                   # ◯: △ no longer
            path = b["paths"].get(vid, "") or ""
            d = self._read_cpr(path) if path else None
            if d is not None and (not d.get("fin_traced")
                                  or d.get("auto_ext")):
                d["fin_traced"] = True
                d.pop("auto_ext", None)
                self._write_cpr(path, d)
            self._populate()
            self.treeChanged.emit()
            return True
        return False

    def _set_fin_traced(self, vids, on: bool) -> None:
        """FinTrace ◯/× on the chosen rows; also written into each .cpr.json
        (fin_traced) so a Folder Sync / reload keeps it."""
        tree = self._tree
        b = self._bundle()
        n = 0
        for vid in vids:
            v = tree.vessels.get(vid)
            if v is None:
                continue
            v.fin_traced = bool(on)
            v.auto_ext = False                   # set by hand: △ no longer
            path = b["paths"].get(vid, "") or ""
            d = self._read_cpr(path) if path else None
            if d is not None and (bool(d.get("fin_traced")) != bool(on)
                                  or d.get("auto_ext")):
                if on:
                    d["fin_traced"] = True
                else:
                    d.pop("fin_traced", None)
                d.pop("auto_ext", None)
                self._write_cpr(path, d)
            n += 1
        if n:
            self._populate()
            self.treeChanged.emit()

    def _rename_base(self, v, fix) -> str:
        """The line's name without the FixName (a name already ending with it,
        e.g. an older file, is not doubled)."""
        base = self._display_name(v).strip()
        if fix and base.endswith(fix) and len(base) > len(fix):
            base = base[:-len(fix)]
        return base

    def _rename_plan_raw(self) -> list:
        """(vid, base, new name, file) of every line whose .cpr.json is not yet
        <name> + FixName."""
        b = self._bundle()
        fix = self._tree_fix()
        out = []
        for vid, v in self._tree.vessels.items():
            path = b["paths"].get(vid, "") or ""
            base = self._rename_base(v, fix)
            if not path or not base:
                continue
            new = base + fix
            stem = os.path.basename(path)
            if stem.lower().endswith(".cpr.json"):
                stem = stem[:-len(".cpr.json")]
            if new != stem or v.name != new:
                out.append((vid, base, new, path))
        return out

    def _batch_rename(self, only=None, ask: bool = True,
                      undo=None) -> None:
        """_batch_rename_files, then *undo* ({vid: (name, detail_name)} — the
        names before a rename typed / chosen for those lines): a line whose
        file was NOT renamed (変更しない / a clash / a failure) gets its old
        name back, so the list never shows a name its file does not have
        (user 2026-12-20). A line not yet saved keeps the new name."""
        ok: set = set()
        try:
            self._batch_rename_files(only, ask, ok)
        finally:
            back = []
            b = self._bundle()
            for vid, (nm, dn) in (undo or {}).items():
                v = self._tree.vessels.get(vid)
                p = b["paths"].get(vid, "") or ""
                if v is None or vid in ok or not p or not os.path.isfile(p):
                    continue
                v.name, v.detail_name = nm, dn
                back.append(vid)
            if back:
                self._populate()
                self._emit_renamed()
                self._push_overlay()
                self._refresh_rename_btn()

    @staticmethod
    def _stem_undo(b, vids) -> dict:
        """*undo* for _batch_rename of new lines saved under a serial name
        (01, 02 …) and then named by role: the file's own name."""
        out = {}
        for vid in vids:
            p = (b.get("paths") or {}).get(vid) or ""
            stem = os.path.basename(p)
            if stem.lower().endswith(".cpr.json"):
                out[vid] = (stem[:-len(".cpr.json")],) * 2
        return out

    def _batch_rename_files(self, only=None, ask: bool = True,
                            ok=None) -> None:
        """ファイル名更新: rename each line's .cpr.json (and its vessel) to
        <vessel name> + the tree's FixName, write the names into the file (the
        name without FixName as detail_name), then run フォルダ更新
        on that folder. A preview lists 旧名 → 新名; duplicates / existing files /
        unusable characters / unknown files are reported and skipped.

        *only* (a set of vids) limits it to those lines and *ask* False skips the
        preview — 名前を変更 renames that one line's file at once (a line not yet
        saved to a .cpr.json is left alone; no Folder sync needed). *ok* (a
        set) gets the vids whose file has the new name afterwards."""
        if ok is None:
            ok = set()
        import re
        tree = self._tree
        b = self._bundle()
        bad_chars = re.compile(r'[\\/:*?"<>|]')
        fix = self._tree_fix()
        plan, problems = [], []
        new_names = {}
        for vid, v in tree.vessels.items():
            if only is not None and vid not in only:
                continue
            base = self._rename_base(v, fix)
            if not base:
                continue
            new = base + fix
            if bad_chars.search(new):
                problems.append(t("{a}: 使えない文字", a=new))
                continue
            path = b["paths"].get(vid, "") or ""
            if not path or not os.path.isfile(path):
                if only is None:                 # a not-yet-saved line: nothing
                    problems.append(t("{a}: 元の .cpr.json が不明", a=v.name))
                continue
            new_names.setdefault(new.lower(), []).append(vid)
            plan.append((vid, v.name, new, path))
        if only is not None:                     # a clash with any other line
            for ovid, ov in tree.vessels.items():
                if ovid not in only:
                    nm = self._rename_base(ov, fix) + fix
                    new_names.setdefault(nm.lower(), []).append(ovid)
        dups = {k for k, vs in new_names.items() if len(vs) > 1}
        final = []
        over = set()                             # dst files to put away first
        sfx_base = {}                            # vid → base with "-k" added
        for vid, old, new, path in plan:
            if new.lower() in dups:
                problems.append(t("{a}: 名前が重複", a=new))
                continue
            dst = os.path.join(os.path.dirname(path), new + ".cpr.json")
            same = os.path.normcase(os.path.abspath(dst)) \
                == os.path.normcase(os.path.abspath(path))
            if old == new and same:
                ok.add(vid)
                continue                         # already named so
            if os.path.exists(dst) and not same:
                # a file of that name is there (user 2026-11-26): 上書き /
                # 「-1」 を付ける / 変更しない — 上書き only when no line uses it;
                # the file of a line taken off the list this session goes to
                # _deleted without asking (user 2026-12-20)
                owner = self._file_owner(dst)
                dkey = os.path.normcase(os.path.abspath(dst))
                if owner is None and dkey in (
                        getattr(self, "_list_removed", None) or ()):
                    ch = "overwrite"
                else:
                    ch = self._ask_name_clash(new + ".cpr.json",
                                              can_overwrite=owner is None)
                if ch is None:
                    problems.append(t("{a}: 同名ファイルが既にある",
                                      a=new + ".cpr.json"))
                    continue
                if ch == "overwrite":
                    over.add(os.path.normcase(os.path.abspath(dst)))
                else:
                    base_ = self._rename_base(tree.vessels[vid], fix)
                    k = 1
                    while True:
                        cand = f"{base_}-{k}{fix}"
                        dst = os.path.join(os.path.dirname(path),
                                           cand + ".cpr.json")
                        if not os.path.exists(dst) \
                                and cand.lower() not in new_names:
                            break
                        k += 1
                    new_names.setdefault(cand.lower(), []).append(vid)
                    new = cand
                    sfx_base[vid] = f"{base_}-{k}"
            final.append((vid, old, new, path, dst))
        if not final:
            if not ask:
                if problems:
                    self._warn(t("ファイル名は変更していません：") + "\n"
                               + "\n".join(problems[:15]))
                self._refresh_rename_btn()
                return
            msg = t("更新するファイル名はありません。")
            if problems:
                msg += "\n" + "\n".join(problems[:15])
            self._warn(msg)
            return
        lines = [f"{o} → {n}" + (
            " " + t("（上書き）")
            if os.path.normcase(os.path.abspath(d)) in over else "")
            for _v, o, n, _p, d in final]
        msg = t("次の {n} 本のファイル名を更新します：", n=len(final)) + "\n" \
            + "\n".join(lines[:25]) + ("\n…" if len(lines) > 25 else "")
        if problems:
            msg += "\n\n" + t("スキップ：") + "\n" + "\n".join(problems[:10])
        lp = self._last_path or ""
        tree_file = lp if (lp.lower().endswith(".corotree.json")
                           and os.path.isfile(lp)) else ""
        if tree_file:
            msg += "\n\n" + t("（.corotree.json も上書き保存します）")
        if ask and QMessageBox.question(self, t("ファイル名更新"), msg) \
                != QMessageBox.StandardButton.Yes:
            return
        done, folders = 0, []
        for vid, old, new, path, dst in final:
            d = self._read_cpr(path)
            if d is None:
                problems.append(t("{a}: 読めません", a=os.path.basename(path)))
                continue
            v = tree.vessels[vid]
            base = sfx_base.get(vid) or self._rename_base(v, fix)
            if os.path.normcase(os.path.abspath(dst)) in over \
                    and os.path.isfile(dst) and not self._retire_path(dst):
                problems.append(t("{a}: 保存失敗", a=os.path.basename(dst)))
                continue                         # the old one could not go
            d["detail_name"] = base
            if fix:
                d["fix_name"] = fix
            else:
                d.pop("fix_name", None)
            if not self._write_cpr(dst, d):
                problems.append(t("{a}: 保存失敗", a=os.path.basename(dst)))
                continue
            if os.path.normcase(os.path.abspath(dst)) \
                    != os.path.normcase(os.path.abspath(path)):
                try:
                    os.remove(path)
                except OSError:
                    pass
            v.name, v.detail_name, v.fix_name = new, base, fix
            b["paths"][vid] = dst
            ok.add(vid)
            getattr(self, "_list_removed", set()).discard(
                os.path.normcase(os.path.abspath(dst)))
            self._retarget_viewer_path(path, dst)
            done += 1
            fd = os.path.dirname(dst)
            if fd not in folders:
                folders.append(fd)
        if tree_file and done:
            self._write_to(tree_file)
        self._populate()
        self._emit_renamed()
        self._push_overlay()
        self._hint.setText(t("{n} 本のファイル名を更新しました。", n=done))
        if problems and done:
            self._warn(t("{n} 本のファイル名を更新しました。", n=done) + "\n"
                       + t("スキップ：") + "\n" + "\n".join(problems[:15]))
        if only is not None:                     # paths + names already updated
            self._refresh_rename_btn()
            return
        for fd in folders:                       # Folder Sync on the new names
            self._resync_from_folder(folder=fd)

    def _warn(self, msg):
        QMessageBox.information(self, t("Coronary Tree"), msg)

    def _tree_save_dir(self) -> str:
        """Default folder for ツリー保存 / 読込 dialogs: the folder of the LAST tree
        saved/loaded this session for THIS CT (直前の保存先), else the PARENT folder of
        the SOURCE 3-D CT's own folder (当該3DCTデータのフォルダの1つ上), else a registered
        vessel's .cpr.json folder's parent; '' if unknown."""
        def _parent(d: str) -> str:
            # One level up from the CT-data folder; fall back to the folder itself
            # if it's a drive/mount root (no usable parent).
            up = os.path.dirname(os.path.normpath(d))
            return up if (up and os.path.isdir(up) and os.path.normpath(up)
                          != os.path.normpath(d)) else d
        b = self._bundle()
        lp = b.get("last_path")
        if lp:
            d = os.path.dirname(lp)
            if d and os.path.isdir(d):
                return d
        cd = b.get("ct_dir") or ""
        if cd and os.path.isdir(cd):
            return _parent(cd)
        for p in (b.get("paths") or {}).values():
            d = os.path.dirname(p) if p else ""
            if d and os.path.isdir(d):
                return _parent(d)
        return ""

    #: ui_state key: the file name of the .corotree.json saved last (any CT)
    #: — still written, no longer proposed (user 2026-12-31)
    _TREE_NAME_KEY = "corotree_last_name"

    def _tree_save_default(self) -> str:
        """The path the ツリー保存 dialog proposes: named after the CT being
        analysed — 'PATIENT;20260629_Se006.corotree.json' (user 2026-12-31:
        the name saved last, remembered across CTs, carried another series'
        number — a source of mistakes). This CT's tree file saved / loaded
        before is offered (an overwrite) when its name is of this series,
        else that series name goes in its folder (else the default folder).
        The series not known: the file saved / loaded before, else
        coronary.corotree.json."""
        lp = self._last_path or ""
        lp_ok = (lp.lower().endswith(".corotree.json")
                 and os.path.isdir(os.path.dirname(lp) or ""))
        stem = self._series_file_stem()
        if stem:
            if lp_ok and os.path.basename(lp).lower().startswith(stem.lower()):
                return lp
            d = os.path.dirname(lp) if lp_ok else self._tree_save_dir()
            name = stem + ".corotree.json"
            return os.path.join(d, name) if d else name
        if lp_ok:
            return lp
        name = "coronary.corotree.json"
        d = self._tree_save_dir()
        return os.path.join(d, name) if d else name

    def _save_as(self):
        if not self._tree.vessels:
            self._warn(t("保存する血管がありません。"))
            return
        default = self._tree_save_default()
        path, _ = QFileDialog.getSaveFileName(
            self, t("冠動脈ツリーを保存"), default, t("CoroTree (*.corotree.json)"))
        if path:
            self._write_to(path)

    def _save_overwrite(self):
        if self._last_path:
            self._write_to(self._last_path)
        else:
            self._save_as()

    def _corotree_series_block(self) -> dict:
        """The embedded ``series`` block for a corotree / territory save: the
        source-CT UID + folder + the readable identity (症例 / 検査日 / Se番号). The
        readable meta is embedded so a later load WITHOUT the CT open still labels
        the dataset clearly instead of a bare UID; pulled from the live loaded-CT
        header (via the shell), then the bundle's stored series meta."""
        series = {"series_uid": self._ct_uid, "src_dir": self._ct_dir}
        live_meta = {}
        if self._shell is not None \
                and hasattr(self._shell, "coronary_series_meta"):
            try:
                live_meta = self._shell.coronary_series_meta(self._ct_uid) or {}
            except Exception:                            # noqa: BLE001
                live_meta = {}
        stored_meta = self._bundle().get("series") or {}
        for _k in ("patient", "date", "series_number"):
            _v = live_meta.get(_k) or stored_meta.get(_k)
            if _v not in (None, ""):
                series[_k] = _v
        return series

    def _write_to(self, path):
        try:
            # Refresh the saved source folder from the LIVE loaded CT (dirname of
            # its first file) when that CT is up, so a renamed / moved source
            # folder updates the auto-open shortcut on overwrite — consistent with
            # the .cpr.json / FullLv saves. Falls back to the stored ct_dir.
            if self._shell is not None \
                    and hasattr(self._shell, "coronary_series_meta"):
                try:
                    live = (self._shell.coronary_series_meta(self._ct_uid)
                            or {}).get("src_dir", "") or ""
                except Exception:                        # noqa: BLE001
                    live = ""
                if live and os.path.isdir(live):
                    self._ct_dir = live                  # persist on the bundle too
            # Embed the source-CT identity (+ readable 症例/検査日/Se番号) so a later
            # load (or a drag&drop onto the shell) re-opens the same 3-D CT and
            # labels it clearly even without the CT open. See _corotree_series_block.
            series = self._corotree_series_block()
            data = self._tree.to_json(series=series)
            # each line's .cpr.json (relative to the tree file), so a reload
            # knows where the files are — Open Folder / FixName rename
            # (user 2026-11-25: Open Folder opened the CT's parent folder)
            paths = self._bundle().get("paths") or {}
            base = os.path.dirname(os.path.abspath(path))
            for d in data.get("vessels", []):
                cp = paths.get(d.get("vid"), "") or ""
                if cp and os.path.isfile(cp):
                    try:
                        d["cpr_file"] = os.path.relpath(
                            os.path.abspath(cp), base).replace("\\", "/")
                    except ValueError:          # another drive → absolute
                        d["cpr_file"] = os.path.abspath(cp)
            from multi_dicomviewer.core.file_backup import backup_existing
            backup_existing(path)                # the previous version → .bak
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self._last_path = path
            if str(path).lower().endswith(".corotree.json"):
                settings_mod.save_ui_state(self._TREE_NAME_KEY,
                                           os.path.basename(path))
            self._hint.setText(t("保存しました: {p}", p=path))
        except OSError as exc:
            self._warn(t("保存に失敗しました: {e}", e=str(exc)))

    def _dedupe_tree(self) -> int:
        """Drop UNCONNECTED branch vessels whose name duplicates a CONNECTED vessel
        (a root or a parented branch) — the "（未接続 N）" ghosts left when the raw
        .cpr.json files were loaded alongside a corotree. Returns the count removed."""
        connected_names = {v.name for v in self._tree.vessels.values()
                           if v.role in ROOT_ROLES or v.parent is not None}
        drop = [vid for vid, v in self._tree.vessels.items()
                if v.role not in ROOT_ROLES and v.parent is None
                and v.name in connected_names]
        for vid in drop:
            self._tree.vessels.pop(vid, None)
            self._hidden.discard(vid)
        return len(drop)

    def _refresh_vessels_from_newer_cpr(self, corotree_path: str,
                                        want_uid: str = "") -> list:
        """After loading a tree, adopt a vessel's OWN ``<vesselname>.cpr.json``
        centreline whenever it DIFFERS from the tree's inline line — the per-vessel
        .cpr.json is the authoritative edit, so it takes over. This is the recovery
        for a corotree.json saved before a vessel's CPR was edited (the old 'Save
        wrote the file but not the tree' gap): the tree would otherwise redraw the
        stale (long) line even though the vessel's .cpr.json is correct. Matched by
        the file being named for the vessel; mtime is NOT used (a corotree saved
        last can still hold a stale line, so 'newest file' is the wrong test — the
        .cpr.json content wins). Only a REAL difference is applied, so an in-sync
        tree is untouched and nothing is falsely reported.

        Searches the corotree's own folder and the source-CT folder; only applies a
        .cpr.json whose embedded series UID matches (when both are known), so a
        same-named vessel from another case can't bleed in. Returns the list of
        changed vessel names (for the hint)."""
        import re
        dirs = []
        for d in (os.path.dirname(corotree_path) if corotree_path else "",
                  self._ct_dir or ""):
            if d and os.path.isdir(d) and d not in dirs:
                dirs.append(d)
        if not dirs:
            return []
        refreshed = []
        rec = getattr(self, "_load_cpr_files", None) or {}
        sub = []                                 # one level of sub-folders
        for d in dirs:
            try:
                sub += [e.path for e in os.scandir(d) if e.is_dir()
                        and not is_deleted_dir_name(e.name)]
            except OSError:
                pass
        for vid, v in self._tree.vessels.items():
            name = (v.name or "").strip()
            if not name:
                continue
            safe = re.sub(r'[\\/:*?"<>|]', "_", name).strip()
            cand = rec.get(vid, "") if (os.path.isfile(rec.get(vid, ""))
                                        and not in_deleted_dir(rec.get(vid, ""))) \
                else ""
            for d in ([] if cand else dirs + sub):
                p = os.path.join(d, safe + ".cpr.json")
                if os.path.isfile(p):
                    cand = p
                    break
            if not cand:
                continue
            try:
                with open(cand, encoding="utf-8") as f:
                    cd = json.load(f)
            except (OSError, ValueError):
                continue
            # Safety: skip a .cpr.json that belongs to a DIFFERENT series.
            cuid = (cd.get("series") or {}).get("series_uid", "") or ""
            if want_uid and cuid and cuid.split("#", 1)[0] != want_uid.split("#", 1)[0]:
                continue
            ctrl = cd.get("ctrl")
            if not ctrl or len(ctrl) < 2:
                continue
            try:
                ctrl_arr = np.asarray(ctrl, float)
            except Exception:                            # noqa: BLE001
                continue
            self._apply_cpr_meta(v, cd)                  # AutoTrace / names
            self._bundle()["paths"].setdefault(vid, cand)
            # Only adopt when it ACTUALLY differs from the tree's current control
            # points (so an already-in-sync vessel isn't touched or falsely listed).
            cur = v.ctrl
            if cur is not None:
                cur_arr = np.asarray(cur, float)
                if cur_arr.shape == ctrl_arr.shape and (
                        np.allclose(cur_arr, ctrl_arr, atol=1e-3)
                        # the same line turned round by 接続 (the file keeps
                        # the drawn order): not a change (user 2026-11-27)
                        or np.allclose(cur_arr[::-1], ctrl_arr, atol=1e-3)):
                    continue
            try:
                cl = CenterLine.from_points(ctrl_arr, step_mm=_CPR_STEP_MM)
            except Exception:                            # noqa: BLE001
                continue
            # keep the tree's direction; the side branches' junctions follow
            self._tree.replace_points(vid, cl.points, ctrl_arr)
            self._bundle()["paths"][vid] = cand          # remember its .cpr.json
            refreshed.append(name)
        return refreshed

    def load_file(self, path) -> bool:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            self._warn(t("読込に失敗しました: {e}", e=str(exc)))
            return False
        if data.get("format") != "MDV-CoroTree":
            self._warn(t("冠動脈ツリー形式のファイルではありません。"))
            return False
        # 案A: select (or create) THIS tree's source-CT bundle FIRST, so the
        # loaded vessels land in the right CT and don't overwrite another's.
        ser = data.get("series") or {}
        uid = ser.get("series_uid", "") or ""
        self._use_uid(uid, ct_dir=ser.get("src_dir", "") or "", series=ser)
        _old = self._tree
        self._tree = CoronaryTree.from_json(data)
        self._tree.carry_marks(_old)             # set before this file: kept
        # each line's recorded .cpr.json (saved with the tree), resolved
        # against the tree file's folder
        base = os.path.dirname(os.path.abspath(path))
        self._load_cpr_files = {}
        for d in data.get("vessels", []) or []:
            cf = (d.get("cpr_file") or "") if isinstance(d, dict) else ""
            if cf:
                fp = cf if os.path.isabs(cf) else os.path.normpath(
                    os.path.join(base, cf))
                self._load_cpr_files[d.get("vid")] = fp
        # A line whose file was 「元ファイルごと削除」d after this tree was saved
        # (the file is gone, a copy sits in _deleted beside it — or the tree
        # points into _deleted) was deleted: it is not brought back, nor the
        # branches below it.
        gone = set()
        for vid_, fp in self._load_cpr_files.items():
            if vid_ not in self._tree.vessels:
                continue
            if in_deleted_dir(fp) or (not os.path.exists(fp) and os.path.isfile(
                    os.path.join(os.path.dirname(fp), DELETED_DIR_NAME,
                                 os.path.basename(fp)))):
                gone.add(vid_)
                gone.update(self._tree.descendants(vid_))
        for vid_ in gone:
            self._tree.vessels.pop(vid_, None)
            self._load_cpr_files.pop(vid_, None)
        self._dedupe_tree()          # drop unconnected ghosts of connected vessels
        self._hidden.clear()
        self._last_path = path
        # Recovery: if a vessel has a <name>.cpr.json (next to the tree / in the CT
        # folder) whose line DIFFERS from the tree's, adopt that edited line — the
        # authoritative per-vessel file wins over a corotree.json saved before the
        # edit, killing a stale long line the tree would otherwise redraw.
        refreshed = self._refresh_vessels_from_newer_cpr(path, uid)
        # A (re)load replaces the overlay but does NOT by itself end a CPR edit in
        # progress — so the line the user was editing would linger on top of the
        # fresh tree ('編集前の線が残る'). Ask the source CT viewer(s) to leave any
        # active CPR edit and drop that editable trace before the new overlay draws.
        if self._shell is not None \
                and hasattr(self._shell, "coronary_clear_cpr_edit"):
            try:
                self._shell.coronary_clear_cpr_edit()
            except Exception:                            # noqa: BLE001
                pass
        # A corotree.json drop is a CPR-editing context: this CT shows ONLY its
        # coronary lines, never an LV / territory overlay. Drop any FullLv still
        # held for THIS CT's bundle so re-opening the CT can't auto-resume the
        # perfusion-territory review (the "corotree drop also loaded LV" report).
        self._full_lv_data = None
        self._full_lv_path = ""
        self._territory = None
        self._myo_ml = None
        self._populate()
        self.treeChanged.emit()
        if refreshed:
            self._hint.setText(
                t("読込みました: {p}（{n}本の血管を最新の .cpr.json で更新: {names}）",
                  p=path, n=len(refreshed), names=t("・").join(refreshed[:8])))
        else:
            self._hint.setText(t("読込みました: {p}", p=path))
        return True

    def _load(self):
        d = self._tree_save_dir()            # source CT folder, else last-used
        path, _ = QFileDialog.getOpenFileName(
            self, t("冠動脈ツリーを読込"), d, t("CoroTree (*.corotree.json)"))
        if path and self.load_file(path):
            # ツリー読込 → turn the overlay ON and bring up the source CT.
            self._set_overlay(True)
