"""SyncCT: a live link between TWO 3-D CT viewers shown side by side so that
mouse / keyboard operations in EITHER are mirrored to the other, for comparing
two CTs under identical manipulation (e.g. the same case at MidDiastole vs
EndSystole).

Two layers of mirroring:

1. VIEW OPERATIONS (always) — pan / rotate / zoom / window-level / paging /
   thickness are echoed as an incremental DELTA (the two scans are unregistered,
   so an absolute copy is meaningless). The user aligns both views manually,
   then turns SyncCT on; from then on every gesture is echoed to the peer.
   On entry the shell offers to match the zoom so the deltas keep the pair at
   1:1 scale.

2. LV SHORT-AXIS LEVEL (when BOTH viewers are in LV-volume analysis with a valid
   long axis) — paging the short-axis level along the apex→MV-centre axis is
   mirrored, either as an absolute mm-from-apex ("mm" mode) or as a FRACTION
   between each CT's own Apex point (0) and MV-AoV point (1) ("按分" mode,
   core/lv_level.py: the MV-AoV planes and the Apex planes of the two phases
   coincide, the levels between in proportion, despite different LV
   lengths — the clinically meaningful comparison). This reuses the
   viewers' lv_cosync_* contract (built for the retired LV-CoSync).

Both layers are re-entrancy guarded so a mirrored change never echoes back.

Up to the live-3DCT-pane count (user 2026-12-21: 3 or 4 CTs too): the link
takes 2 … N viewers; an operation in one is mirrored to EVERY other one the
same way (the level link too), the undo snapshots hold all of them and the
same-scale match makes every one the first one's scale.
"""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QObject, QTimer


# ---------------------------------------------------------------- landmarks
#: The two LV points the MV-AoV+Apex step sets on a CT.
LANDMARKS = ("mv", "apex")


def lv_point(viewer, which: str):
    """The MV-AoV point (*which* = "mv") or the Apex point ("apex") of a CT
    viewer as a 3-D array (volume mm), or None when it is not set."""
    try:
        if which == "apex":
            p = getattr(viewer, "_lv_apex", None)
        else:
            mv = (getattr(viewer, "_lv_valves", None) or {}).get("mitral")
            p = None if mv is None else mv[0]
        return None if p is None else np.asarray(p, float).reshape(3)
    except Exception:                                    # noqa: BLE001
        return None


def point_available(viewers, which: str) -> bool:
    """True when every viewer has that LV point."""
    return bool(viewers) and all(lv_point(v, which) is not None
                                 for v in viewers)


def center_on_point(viewers, which: str) -> bool:
    """Image alignment by an LV point (user 2026-12-07): each CT's right pane
    becomes the long axis with its Apex→MV-AoV line vertical and its left
    pane the short axis ⟂ that line through its MV-AoV point / Apex point
    (also the image + crosshair centre); zoom stays. A CT with only that one
    point (or in 2-D) is just centred on it. Returns True when every viewer
    was moved."""
    pts = [lv_point(v, which) for v in viewers]
    if not viewers or any(p is None for p in pts):
        return False
    for v, p in zip(viewers, pts):
        aligned = False
        try:
            aligned = bool(v.sync_align_lv_axis(which))
        except Exception:                                # noqa: BLE001
            aligned = False
        if not aligned:
            v.sync_center_on(p)
    return True


class SyncViewLink(QObject):
    def __init__(self, viewer_a, viewer_b=None, parent=None):
        """SyncViewLink(a, b[, parent]) — or SyncViewLink([a, b, c …][,
        parent]): 2 … N viewers."""
        if isinstance(viewer_a, (list, tuple)):
            viewers = [v for v in viewer_a if v is not None]
            if parent is None and isinstance(viewer_b, QObject):
                parent = viewer_b
        else:
            viewers = [viewer_a, viewer_b]
        super().__init__(parent)
        self._v = list(viewers)
        self._syncing = False
        self._level_fraction = False            # False = mm, True = 按分 (fraction)
        #: Reference point of the "mm" level link: "mv" (default — user
        #: 2026-12-07: the two phases share the MV-AoV plane, the shorter LV
        #: ends before the longer one's Apex) or "apex" (when the images were
        #: aligned on the Apex point) — mm are counted from its plane.
        self._mm_ref = "mv"
        # Paired-snapshot undo/redo (method A): the shell's Undo/Redo revert the
        # last SYNCED gesture on BOTH panes together. A short debounce coalesces
        # the many per-increment sync_view_op emits of one drag into ONE entry.
        self._undo = []                         # [(snapA, snapB), …] settled states
        self._redo = []
        self._on_undo_changed = None            # shell callback to refresh buttons
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(250)
        self._settle.timeout.connect(self._push_snapshot)
        self._restoring = False
        # --- view-operation mirror ---
        for i, v in enumerate(self._v):
            v.set_sync_view_on(True)
            v.sync_view_op.connect(
                lambda kind, params, src=i: self._on_op(src, kind, params))
        # --- LV short-axis level link (only if BOTH are LV-volume with an axis) ---
        self._level_on = all(
            hasattr(v, "lv_cosync_available") and v.lv_cosync_available()
            for v in self._v)
        if self._level_on:
            for i, v in enumerate(self._v):
                v.set_lv_cosync_on(True)
                v.lv_cosync_level_changed.connect(
                    lambda mm, src=i: self._on_level(src, mm))
        self._push_snapshot(force=True)         # base state (before any gesture)

    # -- view-operation mirror -------------------------------------------
    def _others(self, src: int) -> list:
        """Every linked viewer but number *src*."""
        return [v for i, v in enumerate(self._v) if i != src]

    def _on_op(self, src: int, kind: str, params) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            for vd in self._others(src):         # every other CT (12-21)
                try:
                    vd.apply_sync_op(kind, dict(params))
                except Exception:                        # noqa: BLE001
                    pass
        finally:
            self._syncing = False
        if self._level_on and self._moves_level(kind, params):
            # user 2026-12-07: a gesture that can change the short-axis level
            # (the long-axis pane's cross-section line dragged, a recentre, a
            # paging of the long-axis pane, a tilt …) was mirrored as the SAME
            # mm, so in 按分 the pair drifted apart (and stayed apart back at
            # the MV-AoV plane). Re-match the level by 按分 / mm afterwards.
            try:
                lvl = self._v[src].lv_cosync_level_mm()
            except Exception:                            # noqa: BLE001
                lvl = None
            if lvl is not None:
                self._on_level(src, float(lvl))
        if not self._restoring:                 # coalesce this gesture's emits
            self._settle.start()

    @staticmethod
    def _moves_level(kind: str, params) -> bool:
        """True for a mirrored op that may move the short-axis level (not a
        pure zoom / pan / W-L / slab / roll)."""
        if kind in ("cross", "recenter", "page_mm", "wheel"):
            return True
        if kind == "drag":
            return (params or {}).get("tool") in ("ROTATE", "PAGING")
        return False

    # -- paired-snapshot undo / redo (method A) --------------------------
    def _snap_pair(self):
        """The view state of every linked viewer (one undo entry)."""
        try:
            return tuple(v.capture_view_state() for v in self._v)
        except Exception:                                # noqa: BLE001
            return None

    def _push_snapshot(self, force: bool = False) -> None:
        """Record the settled state of BOTH panes as one undo entry."""
        pair = self._snap_pair()
        if pair is None:
            return
        self._undo.append(pair)
        if not force:
            self._redo.clear()
        if self._on_undo_changed:
            self._on_undo_changed()

    def _restore_pair(self, pair) -> None:
        self._restoring = True
        self._settle.stop()
        try:
            for v, st in zip(self._v, pair):
                v.restore_view_state(dict(st))
        except Exception:                                # noqa: BLE001
            pass
        finally:
            self._restoring = False

    def can_undo(self) -> bool:
        return len(self._undo) >= 2

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> None:
        if len(self._undo) < 2:
            return
        self._redo.append(self._undo.pop())     # current → redo
        self._restore_pair(self._undo[-1])       # revert to the previous state
        if self._on_undo_changed:
            self._on_undo_changed()

    def redo(self) -> None:
        if not self._redo:
            return
        pair = self._redo.pop()
        self._undo.append(pair)
        self._restore_pair(pair)
        if self._on_undo_changed:
            self._on_undo_changed()

    def set_undo_callback(self, cb) -> None:
        self._on_undo_changed = cb

    def note_view_change(self) -> None:
        """A shared-toolbar action (transform / side / centreline …) changed the
        view directly (not via a drag) — schedule an undo snapshot for it too."""
        if not self._restoring:
            self._settle.start()

    # -- LV short-axis level link ----------------------------------------
    def level_link_active(self) -> bool:
        return self._level_on

    @property
    def level_fraction(self) -> bool:
        return self._level_fraction

    def set_level_fraction(self, on: bool) -> None:
        """Switch the level mirror between mm (False) and apex→base fraction /
        按分 (True), and re-apply from viewer 0 so the peer reflects it at once."""
        self._level_fraction = bool(on)
        if not self._level_on:
            return
        try:
            mm = self._v[0].lv_cosync_level_mm()
        except Exception:                                # noqa: BLE001
            mm = None
        if mm is not None:
            self._on_level(0, float(mm))

    @property
    def mm_ref(self) -> str:
        return self._mm_ref

    def set_mm_ref(self, which: str) -> None:
        """Count the "mm" level link from the Apex ("apex") or the MV-AoV
        point ("mv"), and re-apply when mm mode is on."""
        self._mm_ref = "mv" if which == "mv" else "apex"
        if self._level_on and not self._level_fraction:
            self.set_level_fraction(False)

    def _ref_level(self, v) -> float:
        """The reference point's position on *v*'s long axis, in the viewer's
        level mm (0 for the Apex on the plain apex→MV axis)."""
        try:
            info = v._lv_cosync_axis()
            p = lv_point(v, self._mm_ref)
            if info is None or p is None:
                return 0.0
            apex, axis = np.asarray(info[0], float), np.asarray(info[1], float)
            return float((p - apex) @ axis)
        except Exception:                                # noqa: BLE001
            return 0.0

    def _on_level(self, src: int, mm: float) -> None:
        if self._syncing or not self._level_on:
            return
        vs = self._v[src]
        self._syncing = True
        try:
            for vd in self._others(src):         # every other CT (12-21)
                try:
                    self._level_to(vs, vd, mm)
                except Exception:                        # noqa: BLE001
                    pass
        finally:
            self._syncing = False
        if not self._restoring:                 # level paging is undoable too
            self._settle.start()

    def _level_to(self, vs, vd, mm: float) -> None:
        """*vd*'s short-axis level set from *vs*'s (按分 or mm)."""
        if self._level_fraction:
            frac = vs.lv_cosync_level_fraction()
            if frac is not None:
                vd.lv_cosync_set_level_fraction(float(frac), silent=True)
            return
        # same mm from the reference point (MV-AoV or Apex) plane of each
        # CT, along the short-axis normal (core/lv_level.py)
        from multi_dicomviewer.core import lv_level
        d = lv_level.landmark_offset_mm(vs, self._mm_ref)
        if not (d is not None and lv_level.set_landmark_offset_mm(
                vd, self._mm_ref, d, silent=True)):
            d = float(mm) - self._ref_level(vs)
            vd.lv_cosync_set_level_mm(self._ref_level(vd) + d, silent=True)

    # -- same-scale option -----------------------------------------------
    def match_scale(self) -> None:
        """Force viewer B to viewer A's on-screen scale so both CTs read at the
        same size. Matches CORRESPONDING panes (A↔A and B↔B) so the two CTs stay
        the same scale no matter which pane is shown (Bi / Lt / Rt) — not just the
        one visible when matched. Falls back to the shown-pane match on an older
        viewer without the per-pane API."""
        a = self._v[0]
        for b in self._v[1:]:                    # every other CT (12-21)
            try:
                if hasattr(a, "sync_view_get_scale_pane") \
                        and hasattr(b, "sync_view_set_scale_pane"):
                    for k in ("A", "B"):
                        mmpp = a.sync_view_get_scale_pane(k)
                        if mmpp:
                            b.sync_view_set_scale_pane(k, mmpp)
                    continue
                ps = a.sync_view_get_scale()
                if ps:
                    b.sync_view_set_scale(ps)
            except Exception:                            # noqa: BLE001
                pass

    def viewers(self) -> list:
        return list(self._v)

    def teardown(self) -> None:
        """Drop the link: disconnect both layers and leave SyncCT / the level
        link on both viewers."""
        self._settle.stop()
        self._undo.clear()
        self._redo.clear()
        for v in self._v:
            for sig in ("sync_view_op", "lv_cosync_level_changed"):
                try:
                    getattr(v, sig).disconnect()
                except Exception:                        # noqa: BLE001
                    pass
            try:
                v.set_sync_view_on(False)
            except Exception:                            # noqa: BLE001
                pass
            try:
                v.set_lv_cosync_on(False)
            except Exception:                            # noqa: BLE001
                pass
        self._v = []
