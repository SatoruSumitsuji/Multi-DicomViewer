"""Backend-independent CPR / short-axis / CoSync logic shared by both CT
viewers (Windows VTK ``ct_viewer.py`` and Mac pygfx ``ct_viewer_pygfx.py``).

The short-axis (Curved-Planar-Reformation) feature is pure 3-D geometry over
the HU volume plus a small state machine — none of it needs a rendering
backend. Only the LIVE on-screen slice (VTK ``vtkImageReslice`` vs pygfx
``VolumeSliceMaterial.plane``) and the overlay actors/painter are backend
specific; those stay in each viewer. Everything here operates on the shared
``self._cpr`` state dict and the host attributes both viewers already expose
(``self._vol``, ``self._dims``, ``self._win``, ``self._lvl``, ``self._cpr``,
``self._measures``), so a viewer gains the whole shared surface by inheriting
this mixin.

``self._cpr`` keys (created by each viewer's ``_enter_cpr``):
    cl        CenterLine (core.centerline) — points / arclen / tangents
    u, v      (M,3) DISPLAY short-axis axes per sample (after T + rot)
    u0, v0    (M,3) base axes (pre-transform), from cl.frames, u negated
    idx       int   current REAL centreline sample index
    T         2x2   cumulative Rt90/Lt90/Flip display transform
    rot       float continuous in-plane rotation about the tangent (°)
    reversed  bool  scroll distal->proximal (IVUS pull-back direction)
    half      float cross-section half-FOV (mm)
    src, src_mi  the map pane and its trace-measure index
    ref_up    (3,)  RMF seed normal, kept for rebuilds

This module is GUI-free (only numpy + i18n) and headless-testable against a
tiny fake host that provides ``_vol`` / ``_dims`` / ``_cpr`` etc.
"""
from __future__ import annotations

import math

import numpy as np

from multi_dicomviewer.i18n import t
from multi_dicomviewer.core.centerline import CenterLine

#: 「OK（次回以降は1秒表示）」 chosen in the on-line warning (user
#: 2026-12-17): from then on, in this session, it closes by itself after 1 s
_SEED_SESSION = {"line_quick": False}


def _rodrigues(v, axis, deg):
    """*v* turned about unit *axis* by *deg* (as the CT viewer's Rotate)."""
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    th = math.radians(deg)
    v = np.asarray(v, float)
    return (v * math.cos(th) + np.cross(a, v) * math.sin(th)
            + a * float(a @ v) * (1.0 - math.cos(th)))


class CprGuideRotator:
    """MultiReg's CT long-axis Rotate (user 2026-12-25: a 3-D tilt, as the
    CT viewer's Rotate — not Spin): the guide plane (focal, screen-right,
    screen-up, normal) turned about a centreline point and cut again from the
    CT. Holds the viewer weakly: it works while that viewer still shows the
    same volume (alive()). The frame (W × H px of pxmm mm round focal) stays,
    so the pivot keeps its pixel while the plane turns about it."""

    #: degrees per pixel of drag (the CT viewer's Rotate)
    DEG_PER_PX = 0.5

    def __init__(self, viewer, key, focal, ur, vr, n3, x0, y1, W, H, pxmm,
                 th, pts):
        import weakref
        self._v = weakref.ref(viewer)
        self._vol_id = id(getattr(viewer, "_vol", None))
        self.key = key
        self.focal = np.asarray(focal, float).copy()
        self.ur = np.asarray(ur, float).copy()
        self.vr = np.asarray(vr, float).copy()
        self.n3 = np.asarray(n3, float).copy()
        self.x0, self.y1 = float(x0), float(y1)
        self.W, self.H, self.pxmm = int(W), int(H), float(pxmm)
        self.th = float(th)
        self.pts = np.asarray(pts, float).copy()

    def alive(self) -> bool:
        v = self._v()
        return (v is not None and getattr(v, "_vol", None) is not None
                and id(v._vol) == self._vol_id)

    def state(self):
        return (self.focal.copy(), self.ur.copy(), self.vr.copy(),
                self.n3.copy())

    def set_state(self, st) -> None:
        self.focal, self.ur, self.vr, self.n3 = (np.asarray(a, float).copy()
                                                 for a in st)

    def turn(self, dx, dy, pivot_idx=None) -> None:
        """A drag of (dx, dy) px in IMAGE axes (right / down): about the
        screen-up axis by dx, about the screen-right axis by dy, round the
        centreline point *pivot_idx* (None → the image centre stays)."""
        k = self.DEG_PER_PX
        u0, v0 = self.ur, self.vr
        R = (lambda w: _rodrigues(_rodrigues(w, v0, -dx * k), u0, -dy * k))
        if pivot_idx is not None and len(self.pts):
            p = self.pts[max(0, min(int(pivot_idx), len(self.pts) - 1))]
        else:
            cx = self.x0 + self.W * self.pxmm / 2.0
            cy = self.y1 - self.H * self.pxmm / 2.0
            p = self.focal + cx * u0 + cy * v0
        u, v = R(u0), R(v0)
        u = u / (np.linalg.norm(u) or 1.0)
        v = v - u * float(u @ v)
        v = v / (np.linalg.norm(v) or 1.0)
        n = np.cross(u, v)
        if float(n @ self.n3) < 0:
            n = -n
        self.focal = p + R(self.focal - p)
        self.ur, self.vr, self.n3 = u, v, n

    def render(self, scale: int = 1):
        """{image, color, curve, spacing_mm} of the plane as it is now, every
        *scale*-th pixel (a coarse view while dragging), or None when the
        viewer / volume is gone."""
        v = self._v()
        if not self.alive():
            return None
        s = max(1, int(scale))
        W, H = max(8, self.W // s), max(8, self.H // s)
        pxmm = self.pxmm * self.W / float(W)
        img, rgb, curve = v._cpr_guide_render(
            self.key, self.focal, self.ur, self.vr, self.n3, self.x0,
            self.y1, W, H, pxmm, self.th, self.pts)
        return {"image": img.astype(np.float32) if rgb is None else rgb,
                "color": rgb is not None, "curve": curve,
                "spacing_mm": pxmm}


class CPRMixin:
    """Shared short-axis geometry, CoSync query interface and numpy renderer.

    A host viewer inherits this and additionally provides the backend-specific
    pieces: ``_enter_cpr`` (build the state + enter the mode), ``_refresh`` /
    ``_cpr_sync_bar`` (redraw the panes + scrubber) and the live slice + overlay
    rendering. The methods here never touch a rendering backend."""

    # ---- scroll-direction mapping (IVUS pull-back parity) ----
    def _cpr_disp(self, idx):
        """Map a real centreline sample index <-> the DISPLAYED scrub position
        (reversed = distal->proximal, to match an IVUS pull-back). Involution."""
        c = self._cpr
        n = c["cl"].n
        return (n - 1 - int(idx)) if c.get("reversed") else int(idx)

    # ---- CoSync interface (short-axis as a synchronisable scrub source) ----
    def cpr_active(self) -> bool:
        return self._cpr is not None

    def cpr_long_axis_shown(self) -> bool:
        """Whether the short-axis' long-axis map pane (MPR / slab MIP / VR)
        is on screen now (Bi, or the side holding it) — MultiReg then adds it
        as the CT long-axis guide (user 2026-12-10). False when inactive."""
        c = self._cpr
        if c is None:
            return False
        key = c.get("src") if c.get("src") in ("A", "B") else "B"
        side = (self.current_side() if hasattr(self, "current_side")
                else "Bi")
        return side == "Bi" or side == {"A": "Lt", "B": "Rt"}[key]

    def cpr_sync_state(self):
        """(display index, count, rotation deg) of the short-axis scrub, or None
        when inactive. The DISPLAY index honours the reverse flag so CoSync
        frame numbers run distal->proximal like an IVUS."""
        c = self._cpr
        if c is None:
            return None
        return (self._cpr_disp(c["idx"]), int(c["cl"].n), float(c.get("rot", 0.0)))

    # ---- 3-D geometry of the current cross-section ----
    def _cpr_ctrl_pts3d(self):
        """The trace's 3-D control points (pseudo-centre points), or None."""
        c = self._cpr
        if c is None:
            return None
        src, mi = c.get("src"), c.get("src_mi")
        if src is None or mi is None or not (0 <= mi < len(self._measures[src])):
            return None
        return self._measures[src][mi].get("pts3d")

    def get_current_cpr(self):
        """(ctrl, points) of the current coronary centreline as lists of [x,y,z]
        world-mm, or None. Works from the built short-axis (self._cpr) OR, when
        the short-axis hasn't been built yet, straight from the DRAWN coronary
        polyline — the Coronary Tree only needs the centreline geometry, not the
        cross-section view. Shared by both viewers (VTK + pygfx)."""
        if self._cpr is not None:
            ctrl = self._cpr_ctrl_pts3d()
            if not ctrl or len(ctrl) < 2:
                return None
            pts = np.asarray(self._cpr["cl"].points, float)
        else:
            ctrl = self._coronary_trace_ctrl()
            if ctrl is None or len(ctrl) < 2:
                return None
            from multi_dicomviewer.core.centerline import CenterLine
            step = max(1e-3, min(self._dims))
            cl = CenterLine.from_points(np.asarray(ctrl, float), step_mm=step)
            if cl.n < 2:
                return None
            pts = np.asarray(cl.points, float)
        return ([list(map(float, np.asarray(P, float))) for P in ctrl],
                pts.round(4).tolist())

    def _cpr_register_to_tree(self, save_as: bool = False,
                              rearm: bool = True, fin: bool = False) -> bool:
        """Next (+ register) — the confirmed line is saved at once under a serial
        provisional name (01.cpr.json, 02.cpr.json … in the CT's Next folder; a
        line loaded / resumed / saved before overwrites its own file), then Hide
        All Result, and Draw is re-armed for the next vessel (*rearm*). Names are
        given later in the Coronary Tree (DetailName / FixName → ファイル名更新).
        *save_as* = the line's right-click 「名前を付けて保存…」 (Save As dialog).
        Save&Exit goes through here too (rearm=False). *fin*: the SaveNext /
        Save&Exit buttons — the line saved is done, 状況 ◯ (user 2026-12-01;
        自動延長 then leaves it — × again by hand to extend it)."""
        # 「端点の追加」 being drawn: confirmed first (user 2026-12-19)
        flushed = self._cpr_end_add_flush()
        if not flushed and self._cpr_nothing_to_save():
            return False                         # the line was deleted
        m = None
        ok = False
        evid0 = getattr(self, "_coro_edit_vid", "") or ""
        if rearm or fin:
            self._cpr_resume_show = None         # (SaveEdit only, 12-03)
        try:
            ok = self._cpr_register_to_tree_impl(save_as=save_as)
            if ok:
                m = self._cpr_source_measure()
                # no save sets ◯ any more (user 2026-12-03: SaveNext /
                # SaveEdit / Save&Exit — × stays ×; ◯ by hand only)
                if m is not None:
                    m["_cpr_saved"] = getattr(self, "_cpr_last_path", "") or True
                    # saved: the edits so far are no longer "unsaved"
                    if m.get("_cpr_orig_ctrl") is not None and m.get("pts3d"):
                        m["_cpr_orig_ctrl"] = [list(map(float, q))
                                               for q in m["pts3d"]]
                    # Older session copies of the SAME file are now outdated.
                    self._cpr_retire_stale_copies(m.get("_cpr_saved"), keep=m)
                    # 端点の追加 confirmed by this button: connected (again)
                    if flushed and m.pop("_manual_track", False):
                        self._manual_connect(m)
        finally:
            headless = getattr(self, "_cpr_headless", None) is not None
            self._cpr_headless = None
            if headless and self._cpr is None:   # no short-axis holds them
                self._coro_edit_end()
        if ok:
            if rearm:                            # SaveNext: Auto back on
                self._cpr_resume_auto_restore()
            if headless:
                # Saved from VR表示 (no short-axis): the line is done — it turns
                # light blue on the VR and Draw stays armed for the next vessel.
                pk = getattr(self, "_cpr_parked", None)
                if pk and pk.get("m") is m:
                    self._cpr_parked = None
                if not getattr(self, "_coronary_mpr_pending", False):
                    self._coronary_draw()
            elif (rearm and self._cpr is not None
                    and getattr(self, "_coronary_mode", False)
                    and not getattr(self, "_coronary_mpr_pending", False)):
                # Next on a built short-axis: the line is done — leave its
                # short-axis (view kept) and arm Draw for the next vessel.
                self._coronary_draw()
                self._cpr_parked = None          # saved: nothing pending now
                self._coro_edit_end()
            self._cpr_hide_all_results()
            self._coronary_sync_ui()
            if self._cpr_vr_active() and hasattr(self, "_cpr_vr_line_update"):
                self._cpr_vr_line_update()
            if fin and rearm:
                self._coro_deselect_all()        # SaveNext: no line selected
        return ok

    def _cpr_rows_on(self, mode, cpr) -> bool:
        """The CPR rows (buttons + seek bar) shown? With a CPR session /
        short axis, and kept after Save&Exit / Exit for as long as the CT
        stays in CoronaryTreeモード (user 2026-12-03: the rows swapping on
        each Exit resized the panes); they go when the mode is left."""
        if mode or cpr:
            self._cpr_rows_keep = True
            return True
        if (getattr(self, "_ct_mode_sel", None) == "coronary"
                and getattr(self, "_mode", "3D") == "3D"):
            return True                  # always in CoronaryTreeモード (12-12)
        if not getattr(self, "_cpr_rows_keep", False):
            return False
        cur = getattr(self, "_ct_current_mode", None)
        try:
            now = cur() if callable(cur) else "coronary"
        except Exception:                        # noqa: BLE001
            now = "coronary"
        if now == "coronary" and getattr(self, "_mode", "3D") == "3D":
            return True
        self._cpr_rows_keep = False
        return False

    def _cpr_defer_left(self, which, tool) -> bool:
        """CPR line setting (user 2026-12-04): the line is drawn on the
        RIGHT pane and the short axis checked on the left afterwards, so a
        Rotate / Paging drag on the right pane redraws only the right pane;
        the left one is redrawn once on release (the drag feels light).
        Only while a CPR session is on without a short axis open."""
        if which != "B" or tool not in ("ROTATE", "PAGING"):
            return False
        if getattr(self, "_cpr", None) is not None:
            return False
        if not (getattr(self, "_coronary_mode", False)
                or getattr(self, "_coronary_mpr_pending", False)):
            return False
        if getattr(self, "_mode", "3D") != "3D":
            return False
        if (getattr(self, "_vr_on", None) or {}).get("B"):
            return False
        self._left_deferred = True
        return True

    def _coro_show_point(self, point) -> None:
        """Bring the 3-D *point* to the image / crosshair centre of both
        panes (orientation and zoom kept), no undo step — 一括自動延長 shows
        each line's distal end as it is done (user 2026-12-03). (The Mac
        pygfx viewer has no _image / _center_camera — it did nothing there,
        user 2026-12-11: its pan is reset instead.)"""
        if (getattr(self, "_image", None) is None
                and getattr(self, "_vol", None) is None) \
                or getattr(self, "_mode", "3D") != "3D":
            return
        p = np.asarray(point, float).reshape(3).copy()
        if not hasattr(self, "_clamp_center"):
            if hasattr(self, "sync_center_on"):
                self.sync_center_on(p)
            return
        self._center = p
        self._clamp_center()
        self._pc = {"A": self._center.copy(), "B": self._center.copy()}
        if isinstance(getattr(self, "_pan", None), dict):
            self._pan = {"A": np.zeros(2), "B": np.zeros(2)}   # pygfx
        self._view_initial = False
        if hasattr(self, "_center_camera"):
            for k in ("A", "B"):
                self._center_camera(k)
        self._refresh()
        if hasattr(self, "_redraw_meas"):
            for k in ("A", "B"):
                self._redraw_meas(k)

    def _coro_deselect_all(self) -> None:
        """SaveNext / Save&Exit done (user 2026-12-02): the line just saved
        is no longer selected — 「選択CPR線なし」 (the list and the image)."""
        self._cpr_sel = set()
        cb = getattr(self, "_coro_select_cb", None)
        if cb is not None:
            try:
                cb("")
            except Exception:                            # noqa: BLE001
                pass
        for k in ("A", "B"):
            try:
                self._redraw_meas(k)
            except Exception:                            # noqa: BLE001
                pass

    def _cpr_mark_fin(self, m, vid="") -> None:
        """The line just saved by SaveNext / Save&Exit → 状況 ◯: in the
        Coronary Tree (and its .cpr.json), and on the session's line so an
        unchanged re-save keeps it."""
        if m is not None and m.get("pts3d"):
            m["_cpr_fin"] = True
            m["_cpr_fin_ctrl"] = [list(map(float, q)) for q in m["pts3d"]]
        tw = self._coro_tree_win()
        if tw is None or not hasattr(tw, "mark_fin_saved"):
            return
        path = getattr(self, "_cpr_last_path", "") or ""
        if not vid and path and hasattr(tw, "vid_for_path"):
            vid = tw.vid_for_path(path) or ""
        if vid:
            try:
                tw.mark_fin_saved(vid)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()

    def _cpr_retire_stale_copies(self, path, keep=None) -> int:
        """Hide every OTHER line of this session that is a copy of the CPR file
        *path* (saved as / loaded from it) — once that file is re-edited or
        overwritten, those copies show the shape from BEFORE the edit (the
        "修正前の線が残る" report: a Save&Exit line kept on screen / on the VR
        next to the re-edited one). They are hidden for good (also from Show
        All and the VR's saved lines) and stop counting as CPR lines; the file
        and the Coronary Tree hold the current shape. Returns how many."""
        import os
        if not isinstance(path, str) or not path:
            return 0
        try:
            nc = os.path.normcase(os.path.abspath(path))
        except (TypeError, ValueError):
            return 0

        def same(p):
            try:
                return (isinstance(p, str) and bool(p)
                        and os.path.normcase(os.path.abspath(p)) == nc)
            except (TypeError, ValueError):
                return False
        n = 0
        for k in ("A", "B"):
            for m in (self._measures.get(k, []) if isinstance(
                    getattr(self, "_measures", None), dict) else []):
                if m is keep or not isinstance(m, dict):
                    continue
                if same(m.get("_cpr_saved")) or same(m.get("_cpr_file")):
                    m["hidden"] = True
                    m["_cpr_stale"] = True
                    for key in ("_cpr_saved", "_cpr_file", "_cpr_src"):
                        m.pop(key, None)
                    n += 1
        if n:
            self._cpr_vr_saved_cache = None
            for k in ("A", "B"):
                try:
                    self._redraw_meas(k)
                except Exception:                    # noqa: BLE001
                    pass
            if self._cpr_vr_active() and hasattr(self, "_cpr_vr_line_update"):
                try:
                    self._cpr_vr_line_update()
                except Exception:                    # noqa: BLE001
                    pass
        return n

    def _cpr_retire_outdated(self) -> int:
        """Hide every session CPR line whose shape no longer matches its
        .cpr.json (the file was re-edited / overwritten since) — run on フォルダ
        更新. The line being edited now is kept. Returns how many."""
        import json
        import os
        cur = self._cpr_source_measure()
        n = 0
        for k in ("A", "B"):
            for m in list(self._measures.get(k, []) if isinstance(
                    getattr(self, "_measures", None), dict) else []):
                if m is cur or not isinstance(m, dict):
                    continue
                p = m.get("_cpr_saved") or m.get("_cpr_file")
                if not isinstance(p, str) or not os.path.isfile(p):
                    continue
                try:
                    with open(p, encoding="utf-8") as f:
                        ctrl = np.asarray((json.load(f) or {}).get("ctrl") or [],
                                          float)
                    mine = np.asarray(m.get("pts3d") or [], float)
                    same = (ctrl.shape == mine.shape
                            and np.allclose(ctrl, mine, atol=1e-3))
                except Exception:                    # noqa: BLE001
                    continue
                if not same:
                    m["hidden"] = True
                    m["_cpr_stale"] = True
                    for key in ("_cpr_saved", "_cpr_file", "_cpr_src"):
                        m.pop(key, None)
                    n += 1
        if n:
            self._cpr_vr_saved_cache = None
            for k in ("A", "B"):
                try:
                    self._redraw_meas(k)
                except Exception:                    # noqa: BLE001
                    pass
            if self._cpr_vr_active() and hasattr(self, "_cpr_vr_line_update"):
                try:
                    self._cpr_vr_line_update()
                except Exception:                    # noqa: BLE001
                    pass
        return n

    # ---- Next: serial provisional names (01.cpr.json, 02.cpr.json …) ---------
    def _cpr_series_uid(self) -> str:
        try:
            return (self._lv_series_meta().get("series_uid", "") or ""
                    if hasattr(self, "_lv_series_meta") else "")
        except Exception:                        # noqa: BLE001
            return ""

    def _cpr_next_dir(self) -> str:
        """The folder Next saves this CT's lines to ("" = not chosen yet)."""
        import os
        d = (getattr(self, "_cpr_next_dirs", None) or {}).get(
            self._cpr_series_uid(), "")
        return d if d and os.path.isdir(d) else ""

    def _cpr_next_pick_dir(self) -> str:
        """Ask once for the Next folder of this CT (also the folder button)."""
        from PyQt6.QtWidgets import QFileDialog
        d = QFileDialog.getExistingDirectory(
            self.window(), t("CPR線の保存先フォルダ（連番 01.cpr.json, 02.cpr.json …）"),
            self._cpr_dir_start())
        return self._cpr_next_set(d) if d else ""

    def _cpr_dir_start(self) -> str:
        """The folder the CPR-folder question opens in: the CPR folder, else
        the LV save folder (beside the CT), else the CT's own folder."""
        for f in ("_cpr_next_dir", "_lv_save_dir", "_lv_series_dir"):
            fn = getattr(self, f, None)
            try:
                d = (fn() or "") if callable(fn) else ""
            except Exception:                            # noqa: BLE001
                d = ""
            if d:
                return d
        return ""

    def _cpr_next_set(self, d) -> str:
        """*d* = this CT's CPR folder (CPR@…): the CPR lines, AoRoute /
        LMend / LM and the DrawPoint_… folders all go into it (user
        2026-12-17). A folder named 「Landmarks」 (the old layout, inside the
        CPR folder) → the folder above it. The folder set ('' = none)."""
        import os
        from multi_dicomviewer.core.coronary_landmark_files import (
            FOLDER_NAME)
        d = os.path.normpath(str(d or "")) if d else ""
        if not d:
            return ""
        if os.path.basename(d).lower() == FOLDER_NAME.lower():
            d = os.path.dirname(d)
            try:
                self._cpr_autotrack_hint(t(
                    "「Landmarks」フォルダは以前の保存先です。その上のフォルダ"
                    "「{f}」を CPR線の保存先にしました",
                    f=os.path.basename(d) or d))
            except Exception:                            # noqa: BLE001
                pass
        if getattr(self, "_cpr_next_dirs", None) is None:
            self._cpr_next_dirs = {}
        self._cpr_next_dirs[self._cpr_series_uid()] = d
        try:
            self._cpr_next_dir_refresh()
        except Exception:                                # noqa: BLE001
            pass
        return d

    def _cpr_next_dir_refresh(self) -> None:
        """The CPR row's 📁 button shows the Next folder (click = change)."""
        import os
        b = getattr(self, "_cpr_next_dir_btn", None)
        if b is None:
            return
        d = self._cpr_next_dir()
        b.setText("📁 " + (os.path.basename(d.rstrip("\\/")) or d
                          if d else t("保存先")))
        tip = t("Next の保存先フォルダ（クリックで変更）")
        b.setToolTip(tip + ("\n" + d if d else ""))

    @staticmethod
    def _cpr_next_serial(folder: str) -> str:
        """The next serial name in *folder*: one above the highest NN.cpr.json
        there (so files from an earlier session are never overwritten)."""
        import os
        import re
        hi = 0
        try:
            names = os.listdir(folder)
        except OSError:
            names = []
        for f in names:
            mm = re.fullmatch(r"(\d+)\.cpr\.json", f, flags=re.IGNORECASE)
            if mm:
                hi = max(hi, int(mm.group(1)))
        n = hi + 1
        while True:
            nm = f"{n:02d}"
            if not os.path.exists(os.path.join(folder, nm + ".cpr.json")):
                return nm
            n += 1

    # ---- Resume trace of a saved line: replace the original, or keep both ----
    def _cpr_resume_capture(self, which, mi) -> None:
        """Resume trace: remember the line's own .cpr.json (loaded / saved, or
        the tree vessel being edited) so its next save can replace it. The
        re-committed line is a new record (keeps only the id), which used to
        lose the file → a 2nd serial file + a 2nd tree vessel ("二重保存")."""
        import os
        self._cpr_resume_origin = None
        lst = self._measures.get(which, []) if isinstance(
            getattr(self, "_measures", None), dict) else []
        if not (0 <= mi < len(lst)):
            return
        m = lst[mi]
        path = ""
        for key in ("_cpr_file", "_cpr_saved"):
            p = m.get(key)
            if isinstance(p, str) and p:
                path = p
                break
        c = getattr(self, "_cpr", None)
        is_src = (c is not None and c.get("src") == which
                  and c.get("src_mi") == mi)
        vid = (getattr(self, "_coro_edit_vid", "") or "") if is_src else ""
        if not path and vid:
            path = getattr(self, "_cpr_last_path", "") or ""
        if path and os.path.isfile(path) and m.get("id") is not None:
            self._cpr_resume_origin = {"path": path, "vid": vid,
                                       "id": int(m["id"])}

    def _coro_resume_hidden_vid(self) -> str:
        """The tree vessel a トレース再開 is resuming (user 2026-12-05): its
        saved line — still with the edit points deleted since — is left
        out of the tree overlay while the resumed line (the draft, or the
        line it was committed as) is on screen. "" = none."""
        org = getattr(self, "_cpr_resume_origin", None)
        if not org or not org.get("vid"):
            return ""
        rid = org.get("id")
        d = getattr(self, "_draft", None)
        if isinstance(d, dict) and d.get("resume_id") == rid:
            return org["vid"]
        ms = getattr(self, "_measures", None) or {}
        for k in ("A", "B"):
            for m in ms.get(k, []) or []:
                if isinstance(m, dict) and m.get("id") == rid:
                    return org["vid"]
        return ""

    def _coro_resume_live_pts(self):
        """The resumed line's 3-D points as they are now (the draft being
        extended, or the line it was committed as) — drawn in place of the
        tree vessel's saved line on EVERY pane (user 2026-12-16: after
        トレース再開 the CPR line vanished from the images: the saved line
        was dropped and the draft is drawn on its own pane only). None =
        no resumed line / no 3-D points."""
        org = getattr(self, "_cpr_resume_origin", None)
        if not org or not org.get("vid"):
            return None
        rid = org.get("id")
        cands = []
        d = getattr(self, "_draft", None)
        if isinstance(d, dict) and d.get("resume_id") == rid:
            cands.append(d)
        ms = getattr(self, "_measures", None) or {}
        for k in ("A", "B"):
            for m in ms.get(k, []) or []:
                if isinstance(m, dict) and m.get("id") == rid:
                    cands.append(m)
        for m in cands:
            p3 = m.get("pts3d")
            if p3 is not None and len(p3) >= 2:
                try:
                    return [[float(c) for c in P] for P in p3]
                except Exception:                        # noqa: BLE001
                    continue
        return None

    def _cpr_resume_origin_ask(self, m):
        """Saving a resumed line whose original file exists: the original is
        replaced — same file name / tree vessel, the old shape is gone — with
        no question (user 2026-12-02: SaveNext / Save&Exit / SaveEdit alike,
        fewer clicks). Returns the original path, or None (not a resumed
        line)."""
        import os
        org = getattr(self, "_cpr_resume_origin", None)
        if (not org or m is None or m.get("id") is None
                or int(m["id"]) != org.get("id")):
            return None
        self._cpr_resume_origin = None           # once per Resume
        path = org.get("path") or ""
        if not os.path.isfile(path):
            return None
        return path

    def _cpr_next_target(self):
        """(path, is_new) Next writes the current line to: the line's own file
        when it has one (loaded / resumed / saved before), else the next serial
        name in the Next folder (asked for the first time). None = cancelled.
        A resumed line replaces its original (_cpr_resume_origin_ask)."""
        import os
        m = self._cpr_source_measure()
        org = self._cpr_resume_origin_ask(m)
        if org:
            return org, False                    # replace the original
        for key in ("_cpr_file", "_cpr_saved"):
            p = m.get(key) if m is not None else None
            if isinstance(p, str) and p and os.path.isdir(os.path.dirname(p)):
                return p, False
        last = getattr(self, "_cpr_last_path", "") or ""
        if (getattr(self, "_coro_edit_vid", "") and last
                and os.path.isdir(os.path.dirname(last))):
            return last, False                   # resumed tree vessel → its file
        d = self._cpr_next_dir() or self._cpr_next_pick_dir()
        if not d:
            return None
        return os.path.join(d, self._cpr_next_serial(d) + ".cpr.json"), True

    def _cpr_next_save(self):
        """Write the current line without a dialog (see _cpr_next_target).
        Returns the path, or None (cancelled / failed)."""
        import os
        data = self._cpr_build_data()
        if data is None:
            return None
        tgt = self._cpr_next_target()
        if tgt is None:
            return None
        path, _new = tgt
        if not self._cpr_write(path, data, quiet=True):
            return None
        evid = getattr(self, "_coro_edit_vid", "") or ""
        if evid and getattr(self, "_coro_tree_sync_cb", None) is not None:
            try:
                self._coro_tree_sync_cb(evid, self._cpr_last_path)
            except Exception:                    # noqa: BLE001
                pass
        try:                                     # no dialog: status-bar note
            sb = self.window().statusBar()
            sb.showMessage(t("保存：{p}", p=os.path.basename(path)), 6000)
        except Exception:                        # noqa: BLE001
            pass
        return self._cpr_last_path

    def _coro_edit_end(self) -> None:
        """The tree-vessel edit is over: forget it, and when one WAS being
        edited push the tree overlay again so its line (dropped from this
        viewer's overlay while edited) is drawn at once."""
        had = bool(getattr(self, "_coro_edit_vid", ""))
        self._coro_edit_vid = ""
        self._cpr_suggested_name = ""
        if not had:
            return
        shell = self.window() if hasattr(self, "window") else None
        if shell is not None and hasattr(shell, "coronary_overlay_refresh"):
            try:
                shell.coronary_overlay_refresh()
            except Exception:                            # noqa: BLE001
                pass

    def _cpr_hide_all_results(self) -> None:
        """Hide every result shown now (= Hide All Result until nothing shows);
        lines drawn later stay visible, Show All Result brings them back."""
        items = self._hideall_items() if hasattr(self, "_hideall_items") else []
        # The line still open in the short-axis (上書き保存 / Auto-Track keep
        # editing it) stays visible — hiding it left nothing drawn (user
        # 2026-11-26: a confirmed CPR line missing from the image).
        live = (self._cpr_source_measure()
                if getattr(self, "_cpr", None) is not None else None)
        items = [x for x in items if x is not live]
        if not items:
            return
        for x in items:
            x["_bulk_hidden"] = True
        self._results_hidden = True
        for k in ("A", "B"):
            self._redraw_meas(k)
            if hasattr(self, "_redraw_compare"):
                self._redraw_compare(k)
        if hasattr(self, "_update_hideall_btn"):
            self._update_hideall_btn()

    def _cpr_register_to_tree_impl(self, save_as: bool = False) -> bool:
        """「保存登録」button: SAVE the current short-axis to a .cpr.json first
        (the user names the file), THEN register that CPR into the Coronary Tree —
        routed to its source CT by series UID, with the file name as the vessel
        name (保存後登録 in one click). Cancelling the save cancels the registration.
        Shared by both viewers (VTK + pygfx). Returns True when the file was saved
        (so Save&Exit can follow through), False when cancelled / nothing to save."""
        import os
        from PyQt6.QtWidgets import QMessageBox
        # A set CPR line whose short-axis was left (VR表示 / Draw) → rebuild it
        # first, so Save works at any time once a CPR line is set.
        if self._cpr is None and self._cpr_parked_target() is not None:
            if not self._cpr_ensure_built():
                return False
        evid = getattr(self, "_coro_edit_vid", "") or ""
        # Next: no dialog (serial / own file); 名前を付けて保存…: Save As prompt.
        path = self._cpr_save() if save_as else self._cpr_next_save()
        if not path:                             # cancelled / nothing to save
            return False
        if evid:
            # A resumed Coronary-Tree vessel: the save already pushed the edit
            # into that vessel (in place) — registering again would duplicate it.
            return True
        data = self._cpr_build_data()            # includes series / src_dir / ctrl
        if data is None:
            return False
        name = os.path.basename(path)            # file name → vessel name
        for suf in (".cpr.json", ".json"):
            if name.lower().endswith(suf):
                name = name[:-len(suf)]
                break
        shell = self.window()
        if shell is None or not hasattr(shell, "coronary_register_cpr"):
            QMessageBox.information(
                self.window(), t("Coronary Tree"),
                t("保存しました。Coronary Tree パネルを開けませんでした。"))
            return True                          # file saved (registration skipped)
        try:
            shell.coronary_register_cpr(data, name or "vessel", path)
        except Exception as exc:                 # noqa: BLE001
            QMessageBox.warning(self.window(), t("Coronary Tree"),
                                t("登録に失敗しました: {e}", e=str(exc)))
        return True                              # file saved (register may have failed)

    def _cpr_save_edit(self) -> bool:
        """「SaveEdit」button (user 2026-11-30): save + register the line as
        SaveNext does, then open the SAME line for editing again — selected
        in the Coronary Tree, its short axis kept where it was (rotation /
        position) — so more can be changed and saved. A cancelled / failed
        save changes nothing. The panes are drawn once at the end
        (user 2026-12-03: ~40 renders per pane made 中心点補正 slow)."""
        import contextlib
        batch = getattr(self, "_render_batch", None)
        shell = self.window() if hasattr(self, "window") else None
        ovl = getattr(shell, "coronary_overlay_batch", None)
        with contextlib.ExitStack() as st:
            if callable(batch):
                st.enter_context(batch())        # entered first, left last:
            if callable(ovl):                    # the merged overlay refresh
                st.enter_context(ovl())          # is drawn by the batch end
            return self._cpr_save_edit_impl()

    def _cpr_save_edit_impl(self) -> bool:
        evid = getattr(self, "_coro_edit_vid", "") or ""
        if not self._cpr_register_to_tree(rearm=False):
            return False
        try:
            st = self._cpr_state_dict()
        except Exception:                                # noqa: BLE001
            st = None
        shell = self.window()
        vid = evid
        if not vid:
            w = getattr(shell, "_corotree_win", None)
            path = getattr(self, "_cpr_last_path", "") or ""
            if w is not None and path and hasattr(w, "vid_for_path"):
                vid = w.vid_for_path(path) or ""
        if vid and shell is not None and hasattr(shell, "coronary_resume_edit"):
            shell.coronary_resume_edit(vid, state=st)
        self._cpr_show_resume_point()
        self._coronary_sync_ui()
        return True

    def _cpr_resume_mark(self, pts3d, endpoint_vi) -> None:
        """トレース再開 (user 2026-12-03): remember the end point the trace
        was resumed from — the first SaveEdit afterwards opens the line on
        that section (the points beyond it are the ones to check)."""
        try:
            if pts3d is None or not len(pts3d):
                self._cpr_resume_show = None
                return
            k = 0 if int(endpoint_vi) == 0 else len(pts3d) - 1
            self._cpr_resume_show = [float(c) for c in pts3d[k]]
        except Exception:                                # noqa: BLE001
            self._cpr_resume_show = None

    #: after SaveEdit of points added at an end (端点の追加 / トレース再開):
    #: the long-axis pane centred on the end point too (2026-12-18). Off
    #: for now (user 2026-12-21: 「移動オフ」 — try the image staying where
    #: it is; the short axis still goes to the point).
    _CPR_RESUME_RECENTER = False

    def _cpr_show_resume_point(self) -> bool:
        """After SaveEdit: the short-axis on the remembered トレース再開
        point (once); the long axis centred on it only with
        _CPR_RESUME_RECENTER (off: the image stays). True when moved
        there."""
        P = getattr(self, "_cpr_resume_show", None)
        self._cpr_resume_show = None
        c = getattr(self, "_cpr", None)
        if P is None or c is None:
            return False
        try:
            P = np.asarray(P, float)
            p3 = self._cpr_ctrl_pts3d() or []
            idxs = self._cpr_ctrl_indices()
            if p3 and idxs and len(idxs) == len(p3):
                k = int(np.argmin(np.linalg.norm(
                    np.asarray(p3, float) - P, axis=1)))
                c["idx"] = int(idxs[k])
            else:
                return False
            self._cpr_sync_bar()
            # the right long axis on it too — the green (selected) point at
            # the image centre (user 2026-12-18: only the short axis moved);
            # off for now (user 2026-12-21: 「移動オフ」)
            if self._CPR_RESUME_RECENTER:
                self._cpr_center_map_on_current()
            self._refresh()
            return True
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return False

    def _cpr_line_is_target(self, m) -> bool:
        """The CPR line being operated on (user 2026-12-03): the one open in
        the short-axis, or just confirmed with the right-click (parked) —
        drawn orange like the line selected in the list."""
        if not getattr(self, "_coronary_mode", False):
            return False
        c = getattr(self, "_cpr", None)
        try:
            if c is not None and c.get("src") in ("A", "B"):
                lst = self._measures.get(c["src"], [])
                i = c.get("src_mi")
                if i is not None and 0 <= i < len(lst) and lst[i] is m:
                    return True
        except Exception:                                # noqa: BLE001
            pass
        pk = getattr(self, "_cpr_parked", None) or {}
        if pk.get("m") is m:
            return True                          # confirmed, not saved yet
        p = m.get("_cpr_saved")
        if not isinstance(p, str) or not p:
            return False
        sp = self._coro_selected_path()
        import os
        return bool(sp) and (os.path.normcase(os.path.abspath(sp))
                             == os.path.normcase(os.path.abspath(p)))

    def _coro_selected_path(self) -> str:
        """The .cpr.json of the line selected in the Coronary Tree ("")."""
        try:
            shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                     else None)
            w = getattr(shell, "_corotree_win", None)
            vid = w.selected_vid() if w is not None else None
            if not vid:
                return ""
            for b in w._by_uid.values():
                if vid in b["tree"].vessels:
                    return b["paths"].get(vid, "") or ""
        except Exception:                                # noqa: BLE001
            pass
        return ""

    def _cpr_save_and_exit(self) -> None:
        """「Save&Exit」button: save + register the short-axis, then — only if the
        save completed (not cancelled) — leave coronary MPR / short-axis mode
        automatically, so Exit need not be pressed separately. Shared by both
        viewers; _coronary_exit is each viewer's own."""
        if self._cpr_register_to_tree(rearm=False, fin=True):   # (状況 kept)
            self._cpr_resume_auto_restore()      # Auto back on after a Resume
            self._coronary_exit()
            self._coro_deselect_all()            # no line selected (12-02)

    # ---- a set CPR line stays saveable after its short-axis is left ----------
    def _cpr_park(self) -> None:
        """Remember the built short-axis (its source line + display state +
        tree-vessel name) before Draw / VR表示 leaves it, so Save can rebuild it
        exactly. Called by each viewer's _coronary_draw before _exit_cpr."""
        c = self._cpr
        if c is None:
            return
        src, mi = c.get("src"), c.get("src_mi")
        lst = self._measures.get(src, []) if src in ("A", "B") else []
        if mi is None or not (0 <= mi < len(lst)):
            return
        self._cpr_parked = {
            "m": lst[mi],
            "data": self._cpr_state_dict(),
            "vid": getattr(self, "_coro_edit_vid", "") or "",
            "sug": getattr(self, "_cpr_suggested_name", "") or "",
        }

    def _cpr_find_measure(self, m):
        """(pane, index) of measure object *m*, or None."""
        for k in ("A", "B"):
            for i, mm in enumerate(self._measures.get(k, [])):
                if mm is m:
                    return k, i
        return None

    def _cpr_parked_target(self):
        """(pane, index) of the parked CPR line if it is still there with ≥2 3-D
        points, else None."""
        pk = getattr(self, "_cpr_parked", None)
        if not pk:
            return None
        hit = self._cpr_find_measure(pk.get("m"))
        if hit is None:
            return None
        p3 = self._measures[hit[0]][hit[1]].get("pts3d")
        return hit if p3 and len(p3) >= 2 else None

    def _cpr_restore_guard(self, pane, snap):
        """Before a measure-list undo / redo step on *pane* (Ctrl+Z /
        Ctrl+Y): the CPR line open there (its short-axis, or the parked
        line) must be in *snap* — a step from before the line was opened is
        refused (user 2026-12-17: Ctrl+Z hid every point of the line and
        Save&Exit then found no line). Returns a function to call right
        after the restore (the line re-pointed at its copy), or None =
        refuse."""
        c = getattr(self, "_cpr", None)
        pk = getattr(self, "_cpr_parked", None)
        m = None
        if c is not None:
            if c.get("src") != pane:
                return lambda: None
            m = self._cpr_source_measure()
        elif pk:
            tgt = self._cpr_parked_target()
            if tgt is None or tgt[0] != pane:
                return lambda: None
            m = self._measures[tgt[0]][tgt[1]]
        mid = None if m is None else m.get("id")
        if mid is None:
            return lambda: None
        i = next((j for j, q in enumerate(snap or [])
                  if q.get("id") == mid), None)
        if i is None or len(snap[i].get("pts3d") or []) < 2:
            try:
                self._cpr_autotrack_hint(t(
                    "これ以上戻せません（ここから前は、今のCPR線を開く前の"
                    "操作です）。"))
            except Exception:                            # noqa: BLE001
                pass
            return None

        def after():
            if c is not None:
                c["src_mi"] = i
            elif pk:
                pk["m"] = self._measures[pane][i]
        return after

    def _cpr_line_deleting(self, which, mi) -> None:
        """A line's menu 「CPR線を削除」 / 削除 is about to remove measure *mi*
        of *which* (user 2026-12-19: the short axis stayed open on the
        deleted line — Save said there was no short axis): the short axis
        open on it is closed (as Exit, nothing saved), its parked copy
        forgotten; a line before the open one in the same pane deleted →
        the short axis keeps pointing at its own line."""
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return
        pk = getattr(self, "_cpr_parked", None)
        if pk and pk.get("m") is m:
            self._cpr_parked = None
        c = getattr(self, "_cpr", None)
        if c is None or c.get("src") != which:
            return
        smi = c.get("src_mi")
        if smi == mi:
            self._exit_cpr(keep_view=True)
            self._cpr_parked = None
        elif isinstance(smi, int) and mi < smi:
            c["src_mi"] = smi - 1

    def _cpr_line_deleted(self, which, m) -> None:
        """After 「CPR線を削除」: *m* gone for good (the short axis' Exit
        may already have taken it); the buttons follow."""
        hit = self._cpr_find_measure(m)
        if hit is not None:
            del self._measures[hit[0]][hit[1]]
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass

    def _coro_lines_deleted(self, vids) -> bool:
        """「元ファイルごと削除」 in the Coronary Tree of vessels *vids*
        (user 2026-12-30: the line being edited stayed on the image until
        Save…): the line open for editing among them is gone at once — its
        short axis closed (nothing saved), the line off the pane, an add
        being drawn on it dropped. True when one was."""
        vids = set(vids or ())
        vid = getattr(self, "_coro_edit_vid", "") or ""
        rvid = self._coro_resume_hidden_vid()    # 端点の追加 / トレース再開
        if not ((vid and vid in vids) or (rvid and rvid in vids)):
            return False
        org = getattr(self, "_cpr_resume_origin", None) or {}
        d = getattr(self, "_draft", None)
        if isinstance(d, dict) and (
                d.get("_end_add") or (rvid in vids and org.get("id")
                                      is not None
                                      and d.get("resume_id") == org["id"])):
            self._draft = None                   # being added on: dropped
            if d.get("pane") in ("A", "B"):
                self._redraw_meas(d.get("pane"))
        if rvid in vids:
            self._cpr_resume_origin = None
        m = self._cpr_src_measure() if getattr(self, "_cpr", None) else None
        if m is None:
            pk = getattr(self, "_cpr_parked", None)
            m = pk.get("m") if pk else None
        hit = self._cpr_find_measure(m) if m is not None else None
        if hit is not None:
            which, mi = hit
            sig = getattr(self, "measurement_removed", None)
            if m.get("id") is not None and sig is not None:
                try:
                    sig.emit(int(m["id"]))
                except Exception:                        # noqa: BLE001
                    pass
            self._cpr_line_deleting(which, mi)   # its short axis closed
            self._cpr_line_deleted(which, m)
            self._redraw_meas(which)
        elif getattr(self, "_cpr", None) is not None:
            self._exit_cpr(keep_view=True)
        self._cpr_parked = None
        self._coro_edit_vid = ""
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _cpr_draft_right(self, which) -> bool:
        """A right-click on the pane where a Coronary Tree line is being set
        (ManualTrack, 端点の追加(Manual), Draw): it confirms the line —
        before the menus of the CPR lines near it (user 2026-12-30: by the
        line being extended its own tree line's menu answered, so only
        Save… confirmed). True when confirmed."""
        d = getattr(self, "_draft", None)
        if not (isinstance(d, dict) and d.get("pane") == which
                and d.get("type") == "polyline"):
            return False
        if not (d.get("_end_add")
                or getattr(self, "_coronary_mpr_pending", False)):
            return False
        self._measure_finish_draft()
        return True

    def _cpr_empty_right_save_next(self, which) -> bool:
        """A right-click on an EMPTY spot of the map pane (no line, point or
        mark under it: every menu before it has passed) while a Coronary
        Tree line is open on the short axis to be checked = the SaveNext
        button (user 2027-01-02). Not on the short-axis pane A (its point
        menu), nor while a step is under way (Draw / ManualTrack / Draw
        Point armed, Auto-Track waiting, 自動延長 / 中心点補正 running), a
        line being set (its right-click confirms it first), a draw type
        chosen (the 複数点の削除 lasso …), 側枝候補 or VR表示. Deferred
        out of the mouse handler (the first SaveNext of a CT asks for its
        folder). True when taken."""
        c = getattr(self, "_cpr", None)
        if c is None or which == "A" or which != c.get("src"):
            return False
        d = getattr(self, "_draft", None)
        if (getattr(self, "_mode", "3D") != "3D"
                or not getattr(self, "_meas_on", False)
                or getattr(self, "_meas_type", None)
                or not self._coro_work_on()
                or self._cpr_src_measure() is None
                or (isinstance(d, dict) and d.get("pts"))
                or getattr(self, "_cpr_headless", None) is not None
                or self._coro_exit_blocked()
                or self._cpr_branch_on()
                or self._cpr_vr_active()
                or not self._cpr_can_save()):
            return False
        from PyQt6.QtCore import QTimer
        cpr = c
        QTimer.singleShot(0, lambda: self._cpr_empty_right_fire(cpr))
        return True

    def _cpr_empty_right_fire(self, cpr) -> None:
        """The deferred SaveNext of _cpr_empty_right_save_next — only if the
        same short axis is still open (not closed / saved meanwhile)."""
        if getattr(self, "_cpr", None) is not cpr \
                or self._coro_exit_blocked():
            return
        self._cpr_register_to_tree(fin=True)     # = the SaveNext button

    def _cpr_nothing_to_save(self) -> bool:
        """Save / SaveEdit / SaveNext / SaveExit with the short axis left
        open on a line that is gone (deleted): told 「保存する CPR 線が
        ありません」, the short axis closed. True when so (other saves —
        the parked line, VR表示, a line menu's 上書き保存 — untouched)."""
        c = getattr(self, "_cpr", None)
        if c is None or self._cpr_src_measure() is not None \
                or getattr(self, "_cpr_headless", None) is not None:
            return False
        self._exit_cpr(keep_view=True)
        if self._cpr_can_save():
            return False                         # a parked line: saved
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(
            self.window(), t("CoronaryTree"),
            t("保存する CPR 線がありません（削除された線は保存されません）。"))
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _cpr_can_save(self) -> bool:
        """Save / Save&Exit enabled: a short-axis is built, or a set CPR line
        whose short-axis was left (VR表示 / Draw) is still there."""
        return (self._cpr is not None
                or self._cpr_parked_target() is not None
                or self._cpr_end_add_draft())    # 端点の追加 (12-19)

    def _cpr_ensure_built(self, target=None) -> bool:
        """Make sure a short-axis is built for CPR line *target* (pane, index) —
        default the parked line — so it can be saved. Rebuilds it (the parked
        rotation / flip / FOV / position / vessel name restored) when needed.
        A trace being drawn is dropped after asking. False = cancelled / none."""
        c = self._cpr
        if target is None:
            if c is not None:
                return True
            target = self._cpr_parked_target()
            if target is None:
                return False
        k, i = target
        if (c is not None and c.get("src") == k and c.get("src_mi") == i):
            return True
        # VR表示 open: keep the VR — save the line WITHOUT building its short-axis
        # (the short-axis is built when the VR is closed, or from the line's
        # right-click 「この線で短軸CPRを作成」).
        if c is None and (self._cpr_vr_active()
                          or self._measures[k][i].get("_cpr_pending")):
            m = self._measures[k][i]
            pk = getattr(self, "_cpr_parked", None)
            if not pk or pk.get("m") is not m:
                self._cpr_parked = pk = {"m": m, "data": {}, "vid": "", "sug": ""}
            hl = self._cpr_headless_state(k, m)
            # A short-axis that was built before VR表示 keeps its display state
            # (rotation / flip / FOV / position / RMF seed) and tree-vessel name.
            pd = pk.get("data") or {}
            if hl is not None and pd.get("state"):
                hl["state"] = dict(pd["state"])
                if pd.get("ref_up") is not None:
                    hl["ref_up"] = list(pd["ref_up"])
                self._coro_edit_vid = pk.get("vid", "")
                self._cpr_suggested_name = pk.get("sug", "")
            self._cpr_headless = hl
            return hl is not None
        d = getattr(self, "_draft", None)
        if d is not None and d.get("pts"):
            from PyQt6.QtWidgets import QMessageBox
            r = QMessageBox.question(
                self.window(), t("Short-axis"),
                t("描画中のトレースを破棄して、設定済みのCPR線を保存しますか？"))
            if r != QMessageBox.StandardButton.Yes:
                return False
        self._draft = None
        m = self._measures[k][i]
        pk = getattr(self, "_cpr_parked", None) or {}
        parked = pk.get("m") is m
        data = (pk.get("data") or {}) if parked else {}
        if c is not None:
            self._exit_cpr(keep_view=True)
        self._cpr_vr_stop()
        self._enter_cpr(k, i, ref_up=data.get("ref_up"), keep_view=True)
        c = self._cpr
        if c is None:
            return False
        st = data.get("state") or {}
        if st:
            T = st.get("T")
            if T:
                c["T"] = np.array([[float(T[0][0]), float(T[0][1])],
                                   [float(T[1][0]), float(T[1][1])]], float)
            c["rot"] = float(st.get("rot", 0.0))
            c["reversed"] = False                  # (逆順 swaps the line now)
            c["half"] = float(st.get("half", c.get("half", 25.0)))
            c["idx"] = int(min(max(int(st.get("idx", c["idx"])), 0),
                               c["cl"].n - 1))
            if getattr(self, "_cpr_rev_btn", None) is not None:
                self._cpr_rev_btn.setChecked(c["reversed"])
            self._cpr_apply_xform()
            self._cpr_sync_bar()
        if parked:
            self._coro_edit_vid = pk.get("vid", "")
            self._cpr_suggested_name = pk.get("sug", "")
        for kk in ("A", "B"):
            self._redraw_meas(kk)
        self._refresh(reset_cam=False)
        if getattr(self, "_cpr", None) is not None:
            self._cpr.pop("fit_a", None)         # pane A fitted (VTK); done
        return True

    # ---- VR表示 kept open: confirm / save without the short-axis -------------
    def _cpr_headless_state(self, pane, m):
        """The .cpr.json state dict of trace *m* as a FRESH short-axis would save
        it (default display state), without building the short-axis — so a
        line confirmed while the VR is open can be saved and the VR kept."""
        p3 = m.get("pts3d")
        if not p3 or len(p3) < 2:
            return None
        try:
            ctrl = [np.asarray(P, float) for P in p3]
            step = max(1e-3, float(min(self._dims)))
            n = CenterLine.from_points(ctrl, step_mm=step).n
            _u, _v, nrm = self._axes_for(pane)
        except Exception:                        # noqa: BLE001
            return None
        if n < 2:
            return None
        return {
            "ctrl": [list(map(float, P)) for P in ctrl],
            "ref_up": list(map(float, np.asarray(nrm, float))),
            "state": {"T": [[1.0, 0.0], [0.0, 1.0]], "rot": 0.0,
                      "reversed": False, "half": 25.0, "idx": int(n // 2),
                      "src": pane},
        }

    def _cpr_source_measure(self):
        """The trace measure being saved: the built short-axis's source, else
        the parked (confirmed) line. None if neither."""
        c = self._cpr
        if c is not None:
            lst = self._measures.get(c.get("src"), [])
            mi = c.get("src_mi")
            if mi is not None and 0 <= mi < len(lst):
                return lst[mi]
            return None
        tgt = self._cpr_parked_target()
        return self._measures[tgt[0]][tgt[1]] if tgt is not None else None

    def _cpr_save_meta(self, ctrl=None) -> dict:
        """Extra .cpr.json fields: auto_traced (the line was auto-traced) and the
        hand-placed points it came from (ctrl_manual, for undoing an auto trace),
        plus the Coronary Tree names (detail_name / fix_name) when known."""
        m = self._cpr_source_measure()
        out = {"auto_traced": bool(m is not None and m.get("_cpr_auto"))}
        if m is not None and m.get("_cpr_mode") in self._CPR_DRAW_MODES:
            out["draw_mode"] = m["_cpr_mode"]
            if m.get("_cpr_pending"):
                out["batch_pending"] = True      # 側枝抽出 not run on it yet
        if m is not None and m.get("_cpr_manual"):
            out["ctrl_manual"] = [list(map(float, q)) for q in m["_cpr_manual"]]
        if m is not None:
            gp = self._cpr_gap_pts_left(m, ctrl)
            if gp:
                out["gap_pts"] = gp
            mp = self._cpr_man_pts_left(m, ctrl)
            if mp:
                out["manual_pts"] = mp           # 手動補正 (12-15)
            if m.get("_cpr_excl"):
                out["territory_excluded"] = True
        for key in ("detail_name", "fix_name"):
            val = ((m.get("_cpr_names") or {}) if m is not None else {}).get(key)
            if val:
                out[key] = val
        # FinTrace ◯ survives a re-save only while the line is unchanged; a
        # corrected line (points moved / added / removed) goes back to ×.
        if (m is not None and m.get("_cpr_fin")
                and self._cpr_same_ctrl(ctrl, m.get("_cpr_fin_ctrl"))):
            out["fin_traced"] = True
        if m is not None and m.get("_cpr_autoext") \
                and not out.get("fin_traced"):
            out["auto_ext"] = True               # 状況 △ (user 2026-12-03)
        if m is not None and m.get("_cpr_rc"):   # 中心点補正 record
            try:
                fl = self._cpr_rc_flags(m)
                n_ctrl = len(ctrl) if ctrl is not None else len(fl)
                if any(fl) and len(fl) == n_ctrl:
                    out["recentred"] = [bool(x) for x in fl]
            except Exception:                    # noqa: BLE001
                pass
        return out

    @staticmethod
    def _cpr_same_ctrl(a, b, tol_mm: float = 0.05) -> bool:
        """The two control-point lists are the same line (within *tol_mm*)."""
        if a is None or b is None:
            return False
        try:
            a = np.asarray(a, float).reshape(-1, 3)
            b = np.asarray(b, float).reshape(-1, 3)
        except (TypeError, ValueError):
            return False
        return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol_mm))

    def _cpr_adopt_file_meta(self, data) -> None:
        """apply_cpr_data: carry a loaded / resumed .cpr.json's auto_traced,
        ctrl_manual and names onto the rebuilt CPR line, so re-saving it keeps
        them (the AutoTrace column must not fall back to 未 after an edit)."""
        if not isinstance(data, dict):
            return
        m = self._cpr_source_measure()
        if m is None:
            return
        if data.get("auto_traced"):
            m["_cpr_auto"] = True
        if data.get("draw_mode") in self._CPR_DRAW_MODES:
            m["_cpr_mode"] = data["draw_mode"]
            m["_cpr_pending"] = bool(data.get("batch_pending"))
        if data.get("ctrl_manual"):
            m["_cpr_manual"] = [list(map(float, q)) for q in data["ctrl_manual"]]
        if data.get("gap_pts"):
            m["_cpr_gap_pts"] = [list(map(float, q)) for q in data["gap_pts"]]
        if data.get("manual_pts"):
            m["_cpr_man_pts"] = [list(map(float, q))
                                 for q in data["manual_pts"]]
        if data.get("territory_excluded"):
            m["_cpr_excl"] = True
        names = {k: data[k] for k in ("detail_name", "fix_name")
                 if isinstance(data.get(k), str) and data[k].strip()}
        if names:
            m["_cpr_names"] = names
        if data.get("fin_traced"):
            m["_cpr_fin"] = True
            m["_cpr_fin_ctrl"] = data.get("ctrl")    # the line as it was marked
        if data.get("auto_ext"):
            m["_cpr_autoext"] = True             # 状況 △
        rc, ctrl = data.get("recentred"), data.get("ctrl")
        if isinstance(rc, list) and isinstance(ctrl, list) \
                and len(rc) == len(ctrl) and rc:
            m["_cpr_rc"] = {"ref": [list(map(float, q)) for q in ctrl],
                            "done": [bool(x) for x in rc]}

    def _cpr_plan_confirm(self, pane, m) -> None:
        """A Draw(範囲内) / (延長) line finished (user 2026-11-29: no waiting
        between lines): it is confirmed AS PLACED — no auto trace, no
        short-axis built (the centreline between the points, its centring
        and the short-axis come with 側枝抽出 / when the line is opened) —
        and Draw stays armed. SaveNext saves it without a short-axis."""
        m["smooth"] = True                       # a CPR line is always splined
        m["_cpr_src"] = True                     # a CPR line (Exit removes it)
        # (the commit has disarmed Draw already: the ManualTrack mark only)
        if getattr(self, "_coro_manual_live", False):
            m["_manual_track"] = True            # connected once saved
            self._coro_manual_live = False
        ea = getattr(self, "_end_add_done", None)
        self._end_add_done = None
        if ea and ea.get("start"):               # 端点の追加 at the first point
            m["_manual_track"] = True            # → connected again once saved
            if ea.get("P") is not None:
                m["_reconnect_P"] = ea["P"]
        self._cpr_parked = {"m": m, "data": {}, "vid": "", "sug": ""}
        self._cpr_plan_precompute(m)
        # the right-click confirm = SaveEdit (user 2026-12-02): saved +
        # registered, then the line opened for editing (short axis, selected)
        # — after this click is done. VR表示 open: confirmed only, as before
        # (the VR stays; Save stores it).
        # (SaveEdit / SaveNext / SaveExit confirming a 「端点の追加」: the
        # button's own save follows — no SaveEdit / Draw here)
        hold = bool(getattr(self, "_cpr_confirm_hold", False))
        save_edit = not self._cpr_vr_active() and not hold
        if (not save_edit and not hold
                and not getattr(self, "_coronary_mpr_pending", False)):
            self._coronary_draw()                # re-arm Draw for the next one
        self._redraw_meas(pane)
        self._coronary_sync_ui()
        if self._cpr_vr_active() and hasattr(self, "_cpr_vr_line_update"):
            self._cpr_vr_line_update()
        if save_edit:
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, lambda: self._cpr_confirm_save_edit(m))

    def _cpr_confirm_save_edit(self, m) -> None:
        """SaveEdit of the line just confirmed by its right-click, when it is
        still the one waiting (not deleted / Exited meanwhile)."""
        try:
            if self._cpr_find_measure(m) is None:
                return
            pk = getattr(self, "_cpr_parked", None) or {}
            if pk.get("m") is not m:
                return
            ok = self._cpr_save_edit()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            ok = False
        if ok and m.pop("_manual_track", False):
            self._manual_connect(m)              # ManualTrack: 接続 (3 mm)
        if not ok and getattr(self, "_cpr", None) is None \
                and not getattr(self, "_coronary_mpr_pending", False):
            # not saved (folder not chosen …): the line stays confirmed
            # (SaveNext stores it) and Draw is armed for the next one
            self._coronary_draw()

    def _cpr_plan_precompute(self, m) -> None:
        """Queue the line through the confirmed points for 側枝抽出 in the
        background worker process (core.bg_precompute) — the screen is not
        slowed and nobody waits; 側枝抽出 takes the finished line."""
        p3 = m.get("pts3d")
        vol = getattr(self, "_vol", None)
        if vol is None or not p3 or len(p3) < 2 or m.get("_cpr_auto"):
            return
        try:
            from multi_dicomviewer.core.bg_precompute import get_precompute
            get_precompute().submit(vol, tuple(float(d) for d in self._dims),
                                    [list(map(float, q)) for q in p3])
        except Exception:                        # noqa: BLE001
            pass

    def _cpr_vr_confirm(self, pane, m) -> None:
        """A trace finished (right-click) while VR表示 is open: keep the VR and
        don't build the short-axis — the line is confirmed (orange on the VR)
        and Save / Save&Exit / the line's right-click Save store it. Draw stays
        armed so the next vessel can be traced right away."""
        m["smooth"] = True                       # a CPR line is always splined
        m["_cpr_src"] = True                     # a CPR line (Exit removes it)
        # Same as the short-axis route's auto-Fit for a hand-clicked trace: snap
        # each point to the lumen centre of its cross-section (no short-axis
        # needed for that part).
        p3 = m.get("pts3d")
        if not m.get("_cpr_auto") and p3 and len(p3) >= 2:
            try:
                p3f = [np.asarray(q, float) for q in p3]
                sn = [self._cpr_snap_ctrl_to_lumen(P, self._cpr_fit_tangent(p3f, i))
                      for i, P in enumerate(p3f)]
                m["pts3d"] = [list(map(float, q)) for q in sn]
                m["pts"] = [self._world3d_to_out(pane, q) for q in sn]
            except Exception:                    # noqa: BLE001
                pass
        self._cpr_parked = {"m": m, "data": {}, "vid": "", "sug": ""}
        if not getattr(self, "_coronary_mpr_pending", False):
            self._coronary_draw()                # re-arm Draw (VR stays open)
        for k in ("A", "B"):
            self._redraw_meas(k)
        self._coronary_sync_ui()
        if hasattr(self, "_cpr_vr_line_update"):
            self._cpr_vr_line_update()
        # the right-click is the line's 確定 (user 2026-12-03): saved and
        # added to the list now, and selected (orange) — the VR stays
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._cpr_vr_confirm_save(m))

    def _cpr_vr_confirm_save(self, m) -> bool:
        """VR表示's right-click confirm: the line saved + registered (as
        SaveEdit, without a short-axis) and selected in the list."""
        try:
            pk = getattr(self, "_cpr_parked", None) or {}
            if pk.get("m") is not m or self._cpr_find_measure(m) is None:
                return False
            if not self._cpr_ensure_built():
                return False
            if not self._cpr_register_to_tree(rearm=False):
                return False
            shell = self.window()
            w = getattr(shell, "_corotree_win", None)
            path = getattr(self, "_cpr_last_path", "") or ""
            vid = (w.vid_for_path(path) if w is not None and path
                   and hasattr(w, "vid_for_path") else "") or ""
            if vid and hasattr(w, "select_row"):
                w.select_row(vid)
            for k in ("A", "B"):
                self._redraw_meas(k)
            return True
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return False

    def _cpr_vr_saved_lines(self):
        """Saved CPR lines for the VR overlay (light blue): the Coronary Tree
        vessels of this CT plus lines saved in this session — so the next
        vessel can be set while seeing the ones already done. [] if VR off."""
        if not self._cpr_vr_active():
            return []
        out = []
        spec = (getattr(self, "_coro_overlay_vr", None)
                or getattr(self, "_coro_overlay", None) or [])
        for ves in spec:
            p3 = ves.get("points")
            if p3 is not None and len(p3) >= 2:
                out.append(np.asarray(p3, float))
        tgt = self._cpr_parked_target()
        cur = self._measures[tgt[0]][tgt[1]] if tgt is not None else None
        cache = getattr(self, "_cpr_vr_saved_cache", None)
        if cache is None:
            cache = self._cpr_vr_saved_cache = {}
        for k in ("A", "B"):
            for m in self._measures.get(k, []):
                if m is cur or not m.get("_cpr_saved"):
                    continue
                p3 = m.get("pts3d")
                if not p3 or len(p3) < 2:
                    continue
                ctrl = np.asarray(p3, float)
                key = (id(m), ctrl.tobytes())
                pts = cache.get(key)
                if pts is None:
                    try:
                        step = max(0.5, float(min(self._dims)))
                        pts = np.asarray(
                            CenterLine.from_points(ctrl, step_mm=step).points,
                            float)
                    except Exception:            # noqa: BLE001
                        pts = ctrl
                    if len(pts) > 400:
                        pts = pts[np.linspace(0, len(pts) - 1, 400)
                                  .round().astype(int)]
                    cache[key] = pts
                out.append(pts)
        return out

    # ---- CPR line right-click: 編集 / 血管名 first, then the edit menu ---------
    # Every CPR line of the tree (the Coronary Tree overlay line, or a CPR line
    # of this session that is not the one being edited) gets the SAME short
    # menu — 編集 (Edit) / この血管名 / 全血管名 — whether Measure is on or off.
    # 編集 opens the full edit menu (_outline_right) on that line; a tree vessel
    # is resumed first (its short-axis rebuilt) so the menu acts on the live line.
    def _cpr_is_cpr_line(self, m) -> bool:
        return (m.get("type") == "polyline" and m.get("_lv") is None
                and bool(m.get("_cpr_src") or m.get("_cpr_saved")))

    # ---- CPRのPolyline番号 (user 2026-12-21): the Measure polyline's number
    # drawn by a CPR line's first point — NOT the vessel's name, so hidden by
    # default (it was taken for the name); shown / hidden from the line's
    # right-click menu for every CPR line, remembered between sessions. The
    # vessel's name (血管名) has its own toggle right above it.
    _CPR_NUM_KEY = "cpr_polyline_number_shown"

    def _cpr_num_shown(self) -> bool:
        v = getattr(self, "_cpr_num_on", None)
        if v is None:
            try:
                from multi_dicomviewer.core import settings as _st
                v = bool(_st.load_ui_state(self._CPR_NUM_KEY, False))
            except Exception:                            # noqa: BLE001
                v = False
            self._cpr_num_on = v
        return bool(v)

    def _cpr_num_hidden_for(self, m) -> bool:
        """Measure *m*'s number label is left out: numbers hidden and *m*
        a CPR line (a plain Measure polyline keeps its number)."""
        if self._cpr_num_shown():
            return False
        if m.get("type") != "polyline" or m.get("_lv") is not None:
            return False
        if self._cpr_is_cpr_line(m) or m.get("_cpr_file"):
            return True
        try:                                     # the line open in the short axis
            return (getattr(self, "_cpr", None) is not None
                    and self._cpr_src_measure() is m)
        except Exception:                                # noqa: BLE001
            return False

    def _cpr_num_set(self, on: bool) -> None:
        self._cpr_num_on = bool(on)
        try:
            from multi_dicomviewer.core import settings as _st
            _st.save_ui_state(self._CPR_NUM_KEY, bool(on))
        except Exception:                                # noqa: BLE001
            pass
        for k in ("A", "B"):
            try:
                self._redraw_meas(k)
            except Exception:                            # noqa: BLE001
                pass

    def _cpr_num_act(self, menu):
        """「CPRのPolyline番号」 (checkable) for a CPR line's menu — toggles
        the numbers when chosen (its own signal: the menus' dispatch is not
        touched)."""
        a = menu.addAction(t("CPRのPolyline番号"))
        try:
            a.setCheckable(True)
            a.setChecked(self._cpr_num_shown())
            a.setToolTip(t("CPR線の最初の点の横に出る Polyline（計測線）の番号"
                           "を表示します。血管名ではありません（すべての CPR "
                           "線に効きます。既定はオフ）"))
            a.triggered.connect(lambda on: self._cpr_num_set(bool(on)))
        except Exception:                                # noqa: BLE001
            pass
        return a

    # ---- この血管名 / 全血管名 (user 2026-12-21): the Coronary Tree
    # vessel's name by the line's first point (hidden by default), shown /
    # hidden for this line or for every line — from the CPR line's menus
    # (above CPRのPolyline番号) and the tree line's short menu (_coro_names;
    # "what is this line?" was looked up one line at a time).
    def _cpr_name_vid(self, which, mi):
        """The Coronary Tree vessel of the CPR line *mi* on *which* (the
        line being edited), or None."""
        try:
            if self._cpr_is_src(which, mi):
                return getattr(self, "_coro_edit_vid", "") or None
        except Exception:                                # noqa: BLE001
            pass
        return None

    def _cpr_name_text_for(self, m):
        """The vessel name drawn by the line being edited (*m* = the open
        short axis' line) when its 血管名 is on — its tree line (which
        carries the name otherwise) is hidden while it is edited — or None."""
        vid = getattr(self, "_coro_edit_vid", "") or ""
        if not vid or vid not in (getattr(self, "_coro_names", None) or ()):
            return None
        try:
            if getattr(self, "_cpr", None) is None \
                    or self._cpr_src_measure() is not m:
                return None
            tw = self._coro_tree_win()
            if tw is None or not hasattr(tw, "vessel_name"):
                return None
            return tw.vessel_name(vid) or None
        except Exception:                                # noqa: BLE001
            return None

    def _cpr_label_text(self, m, idle: bool = False):
        """The label by measure *m*'s anchor: its number (unless *idle* or
        CPRのPolyline番号 hides it) and, on the line being edited, its vessel
        name (血管名) — joined, or None for no label."""
        parts = []
        if not idle and not self._cpr_num_hidden_for(m):
            parts.append(str(m.get("id", "")))
        nm = self._cpr_name_text_for(m)
        if nm:
            parts.append(nm)
        return "  ".join(p for p in parts if p) or None

    def _cpr_name_set(self, vid, on: bool) -> None:
        names = getattr(self, "_coro_names", None)
        if names is None or not vid:
            return
        if on:
            names.add(vid)
        else:
            names.discard(vid)
        for k in ("A", "B"):
            for f in ("_redraw_geom", "_redraw_meas"):
                try:
                    getattr(self, f)(k)
                except Exception:                        # noqa: BLE001
                    pass

    def _cpr_all_name_vids(self, extra=None) -> set:
        """Every tree line that can show its name: the drawn ones, the one
        being edited (its tree line hidden meanwhile) and *extra*."""
        vids = {e.get("vid") for e in (getattr(self, "_coro_overlay", None)
                                       or []) if isinstance(e, dict)}
        vids.add(getattr(self, "_coro_edit_vid", "") or "")
        if extra:
            vids.add(extra)
        vids.discard("")
        vids.discard(None)
        return vids

    def _cpr_all_names_shown(self, extra=None) -> bool:
        vids = self._cpr_all_name_vids(extra)
        names = getattr(self, "_coro_names", None) or set()
        return bool(vids) and vids <= set(names)

    def _cpr_all_names_set(self, on: bool, extra=None) -> None:
        """全血管名: every line's name shown (*on*) / all hidden."""
        names = getattr(self, "_coro_names", None)
        if names is None:
            return
        if on:
            names.update(self._cpr_all_name_vids(extra))
        else:
            names.clear()
        for k in ("A", "B"):
            for f in ("_redraw_geom", "_redraw_meas"):
                try:
                    getattr(self, f)(k)
                except Exception:                        # noqa: BLE001
                    pass

    def _cpr_name_acts(self, menu, vid, signals: bool = True):
        """「この血管名」 and 「全血管名」 (checkable) added to *menu* for
        tree line *vid* (None: this one greyed). *signals*: they act when
        chosen (the CPR line menus); else the caller dispatches (the short
        menu)."""
        names = getattr(self, "_coro_names", None) or set()
        one = menu.addAction(t("この血管名"))
        allv = menu.addAction(t("全血管名"))
        try:
            one.setCheckable(True)
            one.setChecked(bool(vid) and vid in names)
            one.setEnabled(bool(vid))
            one.setToolTip(t("この CPR 線の血管名（Coronary Tree の名前）を"
                             "最初の点の横に表示します（既定は非表示）"))
            allv.setCheckable(True)
            allv.setChecked(self._cpr_all_names_shown(vid))
            allv.setEnabled(bool(self._cpr_all_name_vids(vid)))
            allv.setToolTip(t("すべての CPR 線の血管名を表示します（もう一度"
                              "選ぶとすべて非表示）"))
            if signals:
                one.triggered.connect(
                    lambda on, _v=vid: self._cpr_name_set(_v, bool(on)))
                allv.triggered.connect(
                    lambda on, _v=vid: self._cpr_all_names_set(bool(on), _v))
        except Exception:                                # noqa: BLE001
            pass
        return one, allv

    def _cpr_tree_hit(self, which, sx, sy):
        """(mi or None, vid or None) of a tree CPR line under the cursor that
        should get the short 編集 menu, or None (normal right-click flow: no
        such line, a trace being drawn, or the line being edited now)."""
        if getattr(self, "_mode", "") != "3D":
            return None
        d = getattr(self, "_draft", None)
        if d is not None and d.get("pane") == which:
            return None
        if (getattr(self, "_vr_on", {}) or {}).get(which):
            return None                          # VR pane: its own routing
        if which == "A" and getattr(self, "_cpr", None) is not None:
            return None                          # CPR short axis: Add/Delete Point
        live = self._cpr_source_measure()
        mi = None
        hit = self._pick_handle(which, sx, sy)
        cand = hit[0] if hit is not None else self._pick_measure(which, sx, sy)
        if cand is not None:
            m = self._measures[which][cand]
            if m is live and (getattr(self, "_cpr", None) is not None
                              or hit is not None):
                return None                      # being edited → its menus
            # (the confirmed line only parked — no short-axis open — is
            # viewed, not edited: its body gets 編集 like any tree line,
            # user 2026-11-29; its points keep their Add / Delete menu)
            if self._cpr_is_cpr_line(m):
                mi = cand
            else:
                return None                      # another measure → its menu
        vid = (self._coronary_pick(which, sx, sy)
               if hasattr(self, "_coronary_pick") else None)
        if vid is None and mi is None:
            vid = self._coronary_pick_selected(which, sx, sy)
        if mi is None and vid is None:
            return None
        return mi, vid

    def _coronary_pick_selected(self, which, sx, sy, tol=12.0):
        """The SELECTED (orange) tree line's vid when the right-click is near
        it (*tol* px, wider than a plain pick: the user aims at the line
        they selected — user 2026-11-29: 右クリック ▸ 編集 on it), else
        None."""
        spec = [e for e in (getattr(self, "_coro_overlay", None) or [])
                if e.get("selected")]
        if not spec or not hasattr(self, "_coronary_pick"):
            return None
        keep = self._coro_overlay
        try:
            self._coro_overlay = spec
            return self._coronary_pick(which, sx, sy, tol=tol)
        except Exception:                        # noqa: BLE001
            return None
        finally:
            self._coro_overlay = keep

    def _coro_tree_win(self):
        """The Coronary Tree panel (the shell's), or None."""
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is None and hasattr(self, "window"):
            try:
                shell = self.window()
            except Exception:                            # noqa: BLE001
                shell = None
        return getattr(shell, "_corotree_win", None) if shell is not None \
            else None

    def _cpr_tree_menu(self, which, sx, sy, mi, vid,
                       with_target: bool = False) -> None:
        """The short CPR-line menu: 編集 (Edit) / Auto-Track ─ 選択を解除
        (Deselect) ─ この血管名 / 全血管名 (and the Territory 「ここにター
        ゲット設定」 first where the viewer offers it)."""
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QMenu
        menu = QMenu(self)
        tgt_act = None
        if with_target and vid is not None \
                and getattr(self, "_coro_target_cb", None) is not None:
            tgt_act = menu.addAction(t("ここにターゲット設定"))
            menu.addSeparator()
        can_edit = mi is not None or (
            vid is not None and getattr(self, "_coro_resume_cb", None) is not None)
        tw = self._coro_tree_win()
        refused = bool(can_edit and vid is not None and tw is not None
                       and hasattr(tw, "can_edit_vid")
                       and not tw.can_edit_vid(vid))
        if refused:
            can_edit = False             # only the selected line (one)
        edit_act = menu.addAction(t("編集 (Edit)"))
        edit_act.setEnabled(can_edit)
        if refused:
            info = menu.addAction(t("（選択中の線だけ編集できます）"))
            info.setEnabled(False)
        # (「ここで separate」 moved into 編集: 「ここでCPR線を分割する」 on
        # the line being edited, user 2026-11-30)
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        auto_act = None
        if (vid is not None and shell is not None
                and hasattr(shell, "coronary_auto_extend")):
            auto_act = menu.addAction(t("Auto-Track"))
            auto_act.setEnabled(
                vid != (getattr(self, "_coro_edit_vid", "") or ""))
        names = getattr(self, "_coro_names", set())
        # 選択を解除: drop the Coronary Tree selection so the orange highlight
        # goes away (a click on a line selects it; nothing un-selected it).
        # Below 編集 / Auto-Track between two separators (user 2026-12-21:
        # last in the menu it was easily missed; not the very top either).
        desel_act = None
        sel_cb = getattr(self, "_coro_select_cb", None)
        if vid is not None and sel_cb is not None:
            menu.addSeparator()
            desel_act = menu.addAction(t("選択を解除 (Deselect)"))
            desel_act.setEnabled(any(
                e.get("selected") for e in (getattr(self, "_coro_overlay", None)
                                            or []))
                and not (tw is not None and hasattr(tw, "editing_vid")
                         and tw.editing_vid()))
        show_act = all_act = None
        if vid is not None:                      # この血管名 / 全血管名
            menu.addSeparator()
            show_act, all_act = self._cpr_name_acts(menu, vid, signals=False)
        gpos = self.pane[which].canvas.mapToGlobal(QPoint(int(sx), int(sy)))
        try:
            chosen = menu.exec(gpos)
        finally:
            if hasattr(self, "_reset_pointer_state"):
                self._reset_pointer_state()
        if chosen is None:
            return
        if tgt_act is not None and chosen is tgt_act:
            if (getattr(self, "_vr_on", {}) or {}).get(which) \
                    and hasattr(self, "_coronary_pick_sample_vr"):
                tvid, tidx = self._coronary_pick_sample_vr(which, sx, sy)
            else:
                tvid, tidx = self._coronary_pick_sample(which, sx, sy)
            if tvid is None:
                tvid, tidx = vid, 0
            try:
                self._coro_target_cb(tvid, int(tidx))
            except Exception:                    # noqa: BLE001
                pass
            return
        if chosen is edit_act:
            self._cpr_tree_edit(which, sx, sy, mi, vid, gpos)
            return
        if auto_act is not None and chosen is auto_act:
            self._coro_auto_extend(vid)
            return
        if desel_act is not None and chosen is desel_act:
            try:
                sel_cb("")                       # "" = clear the selection
            except Exception:                    # noqa: BLE001
                pass
            return
        if show_act is not None and chosen is show_act:
            names.discard(vid) if vid in names else names.add(vid)
        elif all_act is not None and chosen is all_act:
            self._cpr_all_names_set(not self._cpr_all_names_shown(vid), vid)
            return
        for k in ("A", "B"):
            self._redraw_geom(k)

    def _cpr_tree_edit(self, which, sx, sy, mi, vid, gpos) -> None:
        """編集: the full edit menu on the line. A Coronary Tree vessel is
        resumed first (short-axis rebuilt, the vessel remembered for Save)."""
        tw = self._coro_tree_win()
        if (vid is not None and tw is not None and hasattr(tw, "can_edit_vid")
                and not tw.can_edit_vid(vid)):
            if hasattr(tw, "_tell"):     # only the selected line (one)
                tw._tell(t(tw._EDIT_LOCK_MSG) if tw.editing_vid()
                         else t(tw._EDIT_ONLY_SEL_MSG))
            return
        # The tree is view-only in LVモード: editing a line → CoronaryTreeモード.
        if hasattr(self, "_ct_mode_auto"):
            self._ct_mode_auto("coronary")
        if vid is not None and getattr(self, "_coro_resume_cb", None) is not None:
            try:
                self._coro_resume_cb(vid)
            except Exception:                    # noqa: BLE001
                return
            m = self._cpr_source_measure()
            hit = self._cpr_find_measure(m) if m is not None else None
            if hit is None:
                return
            pane, mi = hit
            lp = self.pane[pane].canvas.mapFromGlobal(gpos)
            self._outline_right(pane, mi, float(lp.x()), float(lp.y()))
            return
        if mi is not None and 0 <= mi < len(self._measures.get(which, [])):
            self._outline_right(which, mi, sx, sy)

    # ---- CPR line edit menu: Resume trace / Save (overwrite) / Save as… ------
    def _cpr_line_menu_add(self, menu, which, mi) -> dict:
        """Add 「Resume trace」「上書き保存」「名前を付けて保存…」 to a polyline's
        outline right-click menu (after the CPR item). Auto-Trace / lumen snap
        are not offered here: with Auto on, every trace is auto-traced and
        snapped already. Returns {name: QAction}."""
        m = self._measures[which][mi]
        acts = {}
        if m.get("type") != "polyline" or m.get("_lv") is not None:
            return acts
        if len(m.get("pts") or []) >= 2:
            acts["resume"] = menu.addAction(t("Resume trace"))
        p3 = m.get("pts3d")
        coronary = (getattr(self, "_coronary_mode", False)
                    or self._cpr is not None or self._cpr_is_cpr_line(m))
        if self._mode == "3D" and coronary and p3 and len(p3) >= 2:
            acts["save"] = menu.addAction(t("上書き保存 (Save)"))
            acts["save_as"] = menu.addAction(t("名前を付けて保存…"))
        return acts

    def _cpr_line_menu_hide_ok(self, which, mi) -> bool:
        """Hide / Show is offered on the edit menu except for CPR lines (their
        visibility is the Coronary Tree tab's check box)."""
        m = self._measures[which][mi]
        return not (self._cpr_is_cpr_line(m) or self._cpr_is_src(which, mi))

    def _cpr_line_menu_run(self, chosen, acts, which, mi, sx, sy) -> bool:
        """Run a 「Resume trace / Auto-Trace / Save」 pick. True = handled."""
        if chosen is None or not acts:
            return False
        if chosen is acts.get("resume"):
            vi = self._cpr_line_near_end(which, mi, sx, sy)
            self._cpr_resume_capture(which, mi)  # before _exit_cpr forgets it
            c = self._cpr
            if c is not None and c.get("src") == which and c.get("src_mi") == mi:
                self._exit_cpr(keep_view=True)
            self._resume_trace(which, mi, vi)
            # the tree overlay now: the resumed line in place of its saved
            # one on every pane (user 2026-12-16)
            try:
                sh = self.window()
                if hasattr(sh, "coronary_overlay_refresh"):
                    sh.coronary_overlay_refresh()
            except Exception:                            # noqa: BLE001
                pass
            return True
        if chosen is acts.get("save"):
            # Overwrite: the line's own file (a loaded / resumed / saved line),
            # a new serial name the first time — no dialog, like Next.
            if self._cpr_ensure_built((which, mi)):
                self._cpr_register_to_tree(save_as=False, rearm=False)
            return True
        if chosen is acts.get("save_as"):
            if self._cpr_ensure_built((which, mi)):
                self._cpr_register_to_tree(save_as=True)
            return True
        return False

    def _cpr_line_near_end(self, which, mi, sx, sy) -> int:
        """Vertex index of the polyline end (0 or last) nearer the click."""
        m = self._measures[which][mi]
        p3 = m.get("pts3d")
        if (p3 and len(p3) == len(m["pts"]) and self._mode == "3D"
                and hasattr(self, "_world3d_to_out")):
            ends = [self._world3d_to_out(which, np.asarray(p3[j], float))
                    for j in (0, -1)]
        else:
            ends = [m["pts"][0], m["pts"][-1]]
        try:
            wx, wy = self._disp_to_world(which, sx, sy)
        except Exception:                        # noqa: BLE001
            return len(m["pts"]) - 1
        d0 = math.hypot(ends[0][0] - wx, ends[0][1] - wy)
        d1 = math.hypot(ends[1][0] - wx, ends[1][1] - wy)
        return 0 if d0 < d1 else len(m["pts"]) - 1

    def _cpr_line_auto(self, which, mi) -> None:
        """Right-click 「Auto-Trace」: trace this line's points (start / via /
        end) through the lumen now — even when it was drawn with Auto off —
        then (re)build its short-axis."""
        m = self._measures[which][mi]
        c = self._cpr
        was_src = (c is not None and c.get("src") == which
                   and c.get("src_mi") == mi)
        vid = getattr(self, "_coro_edit_vid", "") if was_src else ""
        sug = getattr(self, "_cpr_suggested_name", "") if was_src else ""

        def build():
            hit = self._cpr_find_measure(m)
            if hit is None:
                return
            if self._cpr is None and self._cpr_vr_active():
                self._cpr_vr_confirm(hit[0], m)  # VR表示 kept: re-confirm only
                return
            if self._cpr is not None:
                self._exit_cpr(keep_view=True)
            self._enter_cpr(hit[0], hit[1], keep_view=True)
            if self._cpr is not None:
                if was_src:
                    self._coro_edit_vid = vid
                    self._cpr_suggested_name = sug
                self._cpr_jump_ctrl_end(False)
        self._cpr_auto_run(m, build, force=True)

    def _coronary_trace_ctrl(self):
        """3-D control points of the drawn coronary centreline polyline when no
        short-axis is built yet — the most recent polyline trace with pts3d
        (prefer one tagged as a CPR source). None if there is no such trace."""
        best = None
        for k in ("A", "B"):
            for m in (self._measures.get(k, []) if isinstance(self._measures, dict)
                      else []):
                if m.get("type") == "polyline":
                    p3 = m.get("pts3d")
                    if p3 and len(p3) >= 2:
                        best = p3
                        if m.get("_cpr_src"):
                            return p3        # the canonical CPR-source trace
        return best

    # ---- Auto-tracking (core.cpr_autotrack) ------------------------------
    def _cpr_auto_on(self) -> bool:
        """Auto toggle (Draw row). Default ON: the clicked trace points become
        start / via / end of a lumen-following centreline."""
        return bool(getattr(self, "_cpr_auto", True))

    def _cpr_set_auto(self, on: bool) -> None:
        """Set the Auto toggle (state + Draw-row button)."""
        self._cpr_auto = bool(on)
        b = getattr(self, "_cpr_auto_btn", None)
        if b is not None and b.isChecked() != bool(on):
            b.blockSignals(True)
            b.setChecked(bool(on))
            b.blockSignals(False)

    def _cpr_auto_user_toggle(self, on) -> None:
        """Auto button clicked by the user: their choice wins (a Resume's
        automatic OFF is no longer undone on SaveNext / Save&Exit)."""
        self._cpr_auto = bool(on)
        self._cpr_auto_resume_off = False

    def _cpr_resume_auto_off(self) -> None:
        """Resume trace of an existing CPR line: Auto goes OFF, so finishing the
        resumed trace does not re-trace (or auto-Fit) the whole line and wipe
        the hand corrections made to it. SaveNext / Save&Exit turn it back on
        (_cpr_resume_auto_restore)."""
        if self._cpr_auto_on():
            self._cpr_set_auto(False)
            self._cpr_auto_resume_off = True

    def _cpr_resume_auto_restore(self) -> None:
        """Turn Auto back on if a Resume trace turned it off."""
        if getattr(self, "_cpr_auto_resume_off", False):
            self._cpr_auto_resume_off = False
            self._cpr_set_auto(True)

    _CPR_AUTO_STAGE = {
        "enhance": "血管を強調中",
        "path": "経路を探索中",
        "center": "中心を補正中",
        "ctrl": "編集点を配置中",
    }

    # ---- Draw(範囲内) / Draw(延長) (user 2026-11-29) ---------------------
    #: the two Draw modes: 範囲内 = the line between its points (start = the
    #: first point, end = the last), 延長 = the same, then 側枝抽出 traces it
    #: on FROM THE END in the drawn direction until it meets another line
    _CPR_DRAW_MODES = ("range", "extend")

    def _cpr_draw_mode_get(self) -> str:
        # one Draw since user 2026-11-30: every new line is 延長 (自動延長
        # draws it between its points, then on from its end)
        md = getattr(self, "_cpr_draw_mode", "extend")
        return md if md in self._CPR_DRAW_MODES else "extend"

    def _coronary_draw_mode(self, mode) -> None:
        """Draw(範囲内) / Draw(延長) clicked: arm Draw in that mode; the same
        button again disarms; the other one switches the mode (Draw stays
        armed). Each finished line keeps the mode it was drawn in."""
        mode = mode if mode in self._CPR_DRAW_MODES else "extend"
        armed = bool(getattr(self, "_coronary_mpr_pending", False))
        # 側枝候補 (user 2026-11-30): Draw while a short-axis is open
        # does not leave it — side-branch candidates are clicked ON the
        # short axis (the same button again ends it)
        if mode == "extend" and self._cpr is not None and not armed:
            if self._cpr_branch_on():
                self._cpr_branch_cancel()
            else:
                self._cpr_branch_start()
            self._coronary_sync_ui()
            return
        if self._cpr_branch_on():
            self._cpr_branch_cancel()
        same = self._cpr_draw_mode_get() == mode
        self._cpr_draw_mode = mode
        if armed and not same:
            self._coronary_sync_ui()             # switch only, stay armed
            return
        self._coronary_draw()                    # arm / disarm

    # ---- every other CPR line on the short axis (user 2026-11-30) ------------
    #: a line within this distance (mm) of the section shows as a stub
    _CPR_OTHER_STUB_MM = 2.0

    @staticmethod
    def _cpr_hex_rgb(col, default=(120, 200, 255)):
        try:
            h = str(col).lstrip("#")
            if len(h) == 3:
                h = "".join(c * 2 for c in h)
            return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        except (TypeError, ValueError):
            return tuple(default)

    def _cpr_other_lines(self) -> list:
        """[(rgb, (N, 3) dense points)] of the CPR lines CHECKED in the
        Coronary Tree tab (user 2026-11-30: 表示CPR線 = チェックが入っている
        線; incl. 側枝抽出 pending ones) — the tree overlay, which leaves out
        the unchecked lines / CT groups — except the line being edited."""
        out = []
        evid = getattr(self, "_coro_edit_vid", "") or ""
        for ves in (getattr(self, "_coro_overlay", None) or []):
            if evid and ves.get("vid") == evid:
                continue                         # the line being edited
            p3 = ves.get("points")
            if p3 is not None and len(p3) >= 2:
                out.append((self._cpr_hex_rgb(ves.get("color")),
                            np.asarray(p3, float).reshape(-1, 3)))
        return out

    def _cpr_other_section_2d(self) -> list:
        """Every other CPR line on the current short-axis section (pane A
        in-plane mm), so a branch already set is seen (no second
        extraction): [(rgb, crossings [(du, dv)], stubs [[(du, dv)…]])] —
        where the line crosses the section, and its stretches within
        _CPR_OTHER_STUB_MM of it, projected."""
        c = self._cpr
        if c is None:
            return []
        try:
            o, u, vv, n = (np.asarray(a, float) for a in self._cpr_frame())
        except Exception:                                # noqa: BLE001
            return []
        lim = float(c.get("half", 25.0)) * 1.5
        out = []
        for rgb, P in self._cpr_other_lines():
            D = P - o
            dn = D @ n
            du, dv = D @ u, D @ vv
            inside = (np.abs(du) <= lim) & (np.abs(dv) <= lim)
            cross = []
            sgn = np.sign(dn)
            for i in np.nonzero(sgn[:-1] * sgn[1:] < 0)[0]:
                if not (inside[i] or inside[i + 1]):
                    continue
                tt = dn[i] / (dn[i] - dn[i + 1])
                cross.append((float(du[i] + tt * (du[i + 1] - du[i])),
                              float(dv[i] + tt * (dv[i + 1] - dv[i]))))
            for i in np.nonzero(dn == 0.0)[0]:
                if inside[i]:
                    cross.append((float(du[i]), float(dv[i])))
            near = (np.abs(dn) <= self._CPR_OTHER_STUB_MM) & inside
            stubs = []
            i, m = 0, len(near)
            while i < m:
                if near[i]:
                    j = i
                    while j + 1 < m and near[j + 1]:
                        j += 1
                    if j > i:
                        stubs.append([(float(du[q]), float(dv[q]))
                                      for q in range(i, j + 1)])
                    i = j + 1
                else:
                    i += 1
            if cross or stubs:
                out.append((tuple(rgb), cross, stubs))
        return out

    # ---- 側枝候補 on the short axis (user 2026-11-30) -------------------------
    #: colour of the side-branch candidate's points / line
    _CPR_BRANCH_RGB = (255, 70, 200)
    #: a candidate point this close (mm) to the shown section is "on" it
    _CPR_BRANCH_NEAR_MM = 1.0

    def _coro_draw_line_may_arm(self) -> bool:
        """The old Draw Line (clicked points → a line → its short axis) is
        part of Draw Line/Point now (user 2026-12-16): _coronary_draw no
        longer arms it — except for the VR始点 trace (on the VR)."""
        return bool(getattr(self, "_coro_draw_vr_arm", False)
                    or getattr(self, "_coro_manual_arm", False)
                    or self._cpr_vr_active())

    # ---- ManualTrack (user 2026-12-19): a CPR line of the points as clicked
    # — no Auto-Track; Center Correction (on) centres each as it is set; the
    # view free (橙枠: Rotation / Paging with Alt); Shift+ is nothing special
    # (points one after another by plain clicks); the right-click confirms
    # (saved + registered, the short axis opened — SaveEdit) and the line is
    # connected to its parent (接続, 3 mm). Its first point with no other
    # line within 3 mm → 「接続先がありません」 (OK / 位置調整: placed again).
    def _coro_manual_make_btn(self, row):
        from multi_dicomviewer.ui.study_browser import FitButton
        b = FitButton(t("ManualTrack"))
        b.setCheckable(True)
        b.setHelpToolTip(t(
            "ManualTrack：押してから冠動脈の上を近位から順にクリックして点を"
            "置きます（Auto-Track はしません。Center Correction がオンなら、置いた"
            "点を内腔の中心へ寄せます）。Rotation・Paging は Alt+ドラッグで使え"
            "ます。右クリックで確定すると保存・登録して短軸を開き、近くの線"
            "（3 mm 以内）に接続します。最初の点の 3 mm 以内に他の線がないときは"
            "確認が出ます（位置調整で置き直せます）。もう一度押すと終了します"
            "（2点以上あれば確定）。短軸で確認したあとは、右ペインの何もない所"
            "の右クリックで SaveNext と同じく保存して次の線へ進みます"))
        b.clicked.connect(lambda _=False: self._coro_manual_clicked())
        row.addWidget(b)
        return b

    def _coro_manual_on(self) -> bool:
        """ManualTrack is armed (its line being clicked)."""
        return bool(getattr(self, "_coro_manual_live", False)
                    and getattr(self, "_coronary_mpr_pending", False))

    def _coro_manual_clicked(self) -> None:
        """The ManualTrack button: arm it; armed → off (a line of 2 points
        or more is confirmed first, as by the right-click). After 「端点の
        追加」: the line opened for adding by ManualTrack."""
        if self._end_add_picking():
            self._end_add_start("manual")
            return
        if self._cpr_branch_on():
            self._cpr_branch_cancel()
        if getattr(self, "_coronary_mpr_pending", False):
            d = getattr(self, "_draft", None)
            if (isinstance(d, dict) and d.get("type") == "polyline"
                    and len(d.get("pts") or []) >= 2):
                self._measure_finish_draft()     # confirmed (right-click)
                return
            if isinstance(d, dict) and d.get("type") == "polyline":
                pane = d.get("pane")
                self._draft = None               # a lone point: dropped
                if pane in ("A", "B"):
                    self._redraw_meas(pane)
            self._coro_manual_live = False
            self._coronary_draw()                # disarm
            return
        self._coro_manual_arm = True
        try:
            self._coronary_draw()                # arms Measure + Polyline
        finally:
            self._coro_manual_arm = False
        self._coro_manual_live = bool(
            getattr(self, "_coronary_mpr_pending", False))
        if self._coro_manual_live:
            self._cpr_autotrack_hint(t(
                "ManualTrack：冠動脈の上を近位から順にクリックして点を置き、"
                "右クリックで確定します（Rotation・Paging は Alt+ドラッグ）"))
        self._coronary_sync_ui()

    #: ManualTrack: no other line this near (mm) its first point → asked
    #: (the 接続 tolerance, coronary_tree_window.CONNECT_TOL_MM)
    _MANUAL_PARENT_MM = 3.0

    def _manual_first_point_check(self, d) -> None:
        """After a click added a point to draft *d*: ManualTrack's FIRST point
        of a new line with no other line within 3 mm → asked (after this
        click), 「接続先がありませんがいいですか？」 OK / 位置調整."""
        if not (isinstance(d, dict) and self._coro_manual_on()
                and d.get("type") == "polyline" and not d.get("resume_id")
                and not d.get("_end_add")
                and len(d.get("pts3d") or []) == 1):
            return
        P = np.asarray(d["pts3d"][0], float)
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is None or not hasattr(shell, "coronary_line_near"):
            return
        try:
            hit = shell.coronary_line_near(self, P)
        except Exception:                                # noqa: BLE001
            hit = None
        if hit and hit[0] is not None \
                and float(hit[0]) <= self._MANUAL_PARENT_MM:
            return                               # a line to connect to
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, lambda _d=d: self._manual_no_parent_run(_d))

    def _manual_no_parent_run(self, d) -> None:
        if getattr(self, "_draft", None) is not d \
                or len(d.get("pts3d") or []) != 1:
            return                               # changed meanwhile
        if self._manual_ask_no_parent():
            return                               # OK: kept (unconnected)
        pane = d.get("pane")
        self._draft = None                       # 位置調整: placed again
        if pane in ("A", "B"):
            self._redraw_meas(pane)
        self._cpr_autotrack_hint(t(
            "ManualTrack：最初の点を、接続する線（3 mm 以内）の上に置き直して"
            "ください"))

    def _manual_ask_no_parent(self) -> bool:
        """「接続先がありませんがいいですか？」 → True = OK (as it is), False =
        位置調整 (the point dropped, placed again)."""
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(
            QMessageBox.Icon.Question, t("ManualTrack"),
            t("接続先がありませんがいいですか？（最初の点の {mm:g} mm 以内に"
              "他の線がありません。このままでは確定後に接続されません）",
              mm=self._MANUAL_PARENT_MM),
            QMessageBox.StandardButton.NoButton, self.window())
        b_ok = box.addButton(QMessageBox.StandardButton.Ok)
        box.addButton(t("位置調整"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_ok)
        box.exec()
        return box.clickedButton() is b_ok

    def _manual_connect(self, m=None) -> str:
        """A ManualTrack line saved: the Coronary Tree's 接続 (3 mm, no
        window); a line extended at its first point (端点の追加, *m* marked)
        lets go of its parent first (connected again). The message on the
        hint line."""
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        P = m.pop("_reconnect_P", None) if isinstance(m, dict) else None
        msg = ""
        try:
            if P is not None and shell is not None \
                    and hasattr(shell, "coronary_reconnect_at"):
                msg = shell.coronary_reconnect_at(self, P) or ""
            elif shell is not None and hasattr(shell, "coronary_connect_quiet"):
                msg = shell.coronary_connect_quiet(self) or ""
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        if msg:
            try:
                self._cpr_autotrack_hint(msg)
            except Exception:                            # noqa: BLE001
                pass
        return msg

    def _cpr_branch_on(self) -> bool:
        """側枝候補 is armed on the short-axis open now."""
        b = getattr(self, "_cpr_branch", None)
        return bool(b) and self._cpr is not None and b.get("cpr") is self._cpr

    def _cpr_branch_start(self) -> None:
        self._cpr_branch = {"cpr": self._cpr, "pts3d": [], "redo": [],
                            "saved": []}
        self._cpr_autotrack_hint(t(
            "側枝候補：短軸で側枝の起始部をクリックし、短軸を送って側枝の断面を"
            "クリック（2点以上）→ 右クリックで確定・保存。もう一度 側枝候補"
            " で終了"))

    def _cpr_branch_cancel(self) -> None:
        """側枝候補 off; the points not confirmed are dropped."""
        self._cpr_branch_draft_drop()
        self._cpr_branch = None
        self._cpr_branch_redraw()

    def _cpr_branch_tidy(self) -> None:
        """The short-axis it was armed on is gone → drop it quietly."""
        b = getattr(self, "_cpr_branch", None)
        if b and not self._cpr_branch_on():
            self._cpr_branch_draft_drop()
            self._cpr_branch = None

    def _cpr_branch_map_pane(self):
        c = self._cpr or {}
        k = c.get("src")
        return k if k in ("A", "B") and k != "A" else "B"

    def _cpr_branch_draft_drop(self) -> None:
        for k in ("A", "B"):
            lst = (getattr(self, "_measures", None) or {}).get(k)
            if lst and any(m.get("_cpr_branch_draft") for m in lst):
                lst[:] = [m for m in lst if not m.get("_cpr_branch_draft")]
                try:
                    self._redraw_meas(k)
                except Exception:                        # noqa: BLE001
                    pass

    def _cpr_branch_draft_show(self) -> None:
        """The unconfirmed candidate is shown on the short axis only (a
        plain polyline put among the measures crashed the redraw - a
        measure needs id / color / hidden …, user 2026-11-30); once saved
        it is a tree line on both panes. Leftovers are cleared."""
        self._cpr_branch_draft_drop()

    def _cpr_branch_redraw(self) -> None:
        if self._cpr is None:
            return
        try:
            self._cpr_ctrl_markers_redraw()      # short axis (+ map trace)
        except Exception:                                # noqa: BLE001
            pass

    def _cpr_branch_section_2d(self):
        """The candidate on the current short-axis section, pane A in-plane
        mm: (polyline [(du, dv)…] (the points projected, [] for < 2), the
        points ON this section, the others). Empty when off."""
        if not self._cpr_branch_on():
            return [], [], []
        p3 = self._cpr_branch.get("pts3d") or []
        if not p3:
            return [], [], []
        try:
            o, u, vv, n = self._cpr_frame()
        except Exception:                                # noqa: BLE001
            return [], [], []
        o, u, vv, n = (np.asarray(a, float) for a in (o, u, vv, n))
        poly, near, far = [], [], []
        for q in p3:
            d = np.asarray(q, float) - o
            xy = (float(d @ u), float(d @ vv))
            poly.append(xy)
            (near if abs(float(d @ n)) <= self._CPR_BRANCH_NEAR_MM
             else far).append(xy)
        return (poly if len(poly) >= 2 else []), near, far

    #: a left press that moves more than this (px) is a drag (Paging …),
    #: not a candidate point
    _CPR_BRANCH_CLICK_PX = 5.0

    def _cpr_branch_click_begin(self, sx, sy) -> None:
        """側枝候補: a left press on the short axis — a point only if it is
        released without moving (else the selected tool drags: Paging
        pages, user 2026-11-30)."""
        self._cpr_branch_click = (float(sx), float(sy))

    def _cpr_branch_click_move(self, sx, sy) -> str:
        """"" = no pending click; "hold" = still a click (the tool waits);
        "drag" = it became a drag just now (the tool takes over)."""
        bc = getattr(self, "_cpr_branch_click", None)
        if bc is None:
            return ""
        if (float(sx) - bc[0]) ** 2 + (float(sy) - bc[1]) ** 2 \
                < self._CPR_BRANCH_CLICK_PX ** 2:
            return "hold"
        self._cpr_branch_click = None
        return "drag"

    def _cpr_branch_click_end(self):
        """The pending click's press position (released without a drag) or
        None; cleared."""
        bc = getattr(self, "_cpr_branch_click", None)
        self._cpr_branch_click = None
        return bc if bc is not None and self._cpr_branch_on() else None

    def _cpr_branch_press(self, left, right, du, dv) -> bool:
        """A press on the short axis while 側枝候補 is on. Left = a point at
        the clicked spot of this section; right = confirm + save (≥ 2
        points). True = handled (the usual short-axis action skipped)."""
        if not self._cpr_branch_on():
            return False
        p3 = self._cpr_branch["pts3d"]
        if left:
            p3.append(np.asarray(self._cpr_offset_to_world3d(du, dv), float))
            self._cpr_branch.setdefault("redo", []).clear()  # a new step
            self._cpr_branch_draft_show()
            self._cpr_branch_redraw()
            self._cpr_autotrack_hint(t(
                "側枝候補：{n} 点（短軸を送って次の点・右クリックで確定）",
                n=len(p3)))
            return True
        if right:
            if not p3:
                return False                     # the usual menu
            if len(p3) < 2:
                self._cpr_autotrack_hint(t(
                    "側枝候補：短軸を送って側枝の断面をもう1点クリックしてから"
                    "右クリックで確定してください"))
                return True
            self._cpr_branch_confirm()
            return True
        return False

    def _cpr_branch_confirm(self):
        """The candidate confirmed: saved at once as a Draw(延長) line (=
        SaveNext of it; 側枝抽出 draws it, connected where its start lies on
        a line, extended from its end). The short-axis stays as it is;
        側枝候補 stays on for the next one. Returns the path or None."""
        p3 = [np.asarray(q, float) for q in self._cpr_branch["pts3d"]]
        path = self._cpr_branch_save(p3)
        if not path:
            return None                          # kept: confirm again
        import os
        # Ctrl+Z takes it back (user 2026-12-01): off the list, its file to
        # _deleted, its points back to edit
        self._cpr_branch.setdefault("saved", []).append((path, p3))
        self._cpr_branch.setdefault("redo", []).clear()
        self._cpr_branch["pts3d"] = []
        self._cpr_branch_draft_drop()
        self._cpr_branch_redraw()
        self._cpr_autotrack_hint(t(
            "側枝候補を保存しました（{f}）。続けて次の側枝を設定できます",
            f=os.path.basename(path)))
        return path

    def _cpr_branch_undo(self) -> bool:
        """Ctrl+Z while 側枝候補 is on (user 2026-12-01): the steps of the
        side branch only — the main line's edits are left alone until
        側枝候補 is ended (Draw again). The last point placed goes; with
        none, the branch confirmed last is taken back (off the list, its
        file moved to _deleted, its points to edit again). True = handled
        (also when there is nothing left to take back)."""
        if not self._cpr_branch_on():
            return False
        b = self._cpr_branch
        p3 = b["pts3d"]
        redo = b.setdefault("redo", [])
        if p3:
            redo.append(("pt", p3.pop()))
            self._cpr_branch_draft_show()
            self._cpr_branch_redraw()
            self._cpr_autotrack_hint(t(
                "側枝候補：1 点戻しました（{n} 点・Ctrl+Y でやり直し）",
                n=len(p3)))
            return True
        saved = b.setdefault("saved", [])
        if saved:
            import os
            path, pts = saved.pop()
            if self._cpr_branch_unsave(path):
                b["pts3d"] = [np.asarray(q, float) for q in pts]
                redo.append(("confirm", None))
                self._cpr_branch_redraw()
                self._cpr_autotrack_hint(t(
                    "側枝候補：確定を戻しました（{f} をリストから外し、"
                    "_deleted へ移しました・Ctrl+Y でやり直し）",
                    f=os.path.basename(path)))
            else:
                saved.append((path, pts))
            return True
        self._cpr_autotrack_hint(t(
            "側枝候補：戻せる操作はありません（メインの線を戻すには 側枝候補"
            " ボタンで側枝候補を終えてから Ctrl+Z）"))
        return True

    def _cpr_branch_redo(self) -> bool:
        """Ctrl+Y while 側枝候補 is on: the step Ctrl+Z took back again."""
        if not self._cpr_branch_on():
            return False
        b = self._cpr_branch
        redo = b.setdefault("redo", [])
        if not redo:
            return True
        kind, q = redo.pop()
        keep = list(redo)
        if kind == "pt":
            b["pts3d"].append(q)
            self._cpr_branch_draft_show()
            self._cpr_branch_redraw()
            self._cpr_autotrack_hint(t(
                "側枝候補：{n} 点（短軸を送って次の点・右クリックで確定）",
                n=len(b["pts3d"])))
        elif kind == "confirm":
            if self._cpr_branch_confirm() is None:
                keep.append((kind, q))
        b["redo"] = keep
        return True

    def _cpr_branch_unsave(self, path) -> bool:
        """A confirmed side branch taken back: removed from the Coronary
        Tree list and its file moved to _deleted (as 元ファイルごと削除)."""
        tw = self._coro_tree_win()
        if tw is not None and hasattr(tw, "remove_saved_path"):
            try:
                return bool(tw.remove_saved_path(path))
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
                return False
        return False

    def _cpr_branch_save(self, p3):
        """Write the candidate *p3* as a new serial .cpr.json (Draw(延長),
        側枝抽出 pending) and register it in the Coronary Tree — WITHOUT
        touching the short-axis open now (the line being edited, its file,
        its unsaved changes). Returns the path or None."""
        import os
        if len(p3) < 2:
            return None
        k = self._cpr_branch_map_pane()
        hl = self._cpr_headless_state(k, {"pts3d": p3})
        if hl is None:
            return None
        last = getattr(self, "_cpr_last_path", "") or ""
        d = self._cpr_next_dir()
        if not d and last and os.path.isdir(os.path.dirname(last)):
            d = os.path.dirname(last)            # the edited line's folder
        if not d:
            d = self._cpr_next_pick_dir()
        if not d:
            return None
        data = {
            "format": "MDV-CPR", "version": 1, "type": "cpr",
            "series": (self._lv_series_meta()
                       if hasattr(self, "_lv_series_meta") else {}),
            "src_dir": (self._lv_series_dir()
                        if hasattr(self, "_lv_series_dir") else ""),
            **hl,
            "auto_traced": False, "draw_mode": "extend",
            "batch_pending": True,
        }
        path = os.path.join(d, self._cpr_next_serial(d) + ".cpr.json")
        try:
            ok = self._cpr_write(path, data, quiet=True)
        finally:
            self._cpr_last_path = last           # the edited line's file stays
        if not ok:
            return None
        self._cpr_plan_precompute({"pts3d": [list(map(float, q))
                                             for q in p3]})
        name = os.path.basename(path)[:-len(".cpr.json")]
        shell = self.window() if hasattr(self, "window") else None
        if shell is not None and hasattr(shell, "coronary_register_cpr"):
            try:
                shell.coronary_register_cpr(data, name, path)
            except Exception:                            # noqa: BLE001
                pass
        try:
            self.window().statusBar().showMessage(
                t("保存：{p}", p=os.path.basename(path)), 6000)
        except Exception:                                # noqa: BLE001
            pass
        return path

    def _cpr_scrub_sync(self, on, cpr) -> None:
        """The seek row (slider, its label, ◀ ▶ …): visible with the CPR
        rows (*on*), usable only with a short axis open (*cpr*)."""
        for w in getattr(self, "_cpr_scrub_widgets", ()):
            if w.isHidden() == bool(on):
                w.setVisible(bool(on))
            w.setEnabled(bool(cpr))
        if not cpr:
            lbl = getattr(self, "_cpr_lbl", None)
            if lbl is not None and lbl.text():
                lbl.setText("")
            sl = getattr(self, "_cpr_slider", None)
            if sl is not None:
                sl.blockSignals(True)
                sl.setMaximum(0)
                sl.setValue(0)
                sl.blockSignals(False)

    def _cpr_draw_btns_sync(self, pend, off_sty) -> None:
        """Draw Line (the one Draw, user 2026-11-30): checked + red while it
        is armed or 側枝候補 is on. Greyed while a line is open in the short
        axis for editing (user 2026-12-03: a left-click there does not
        draw — Save&Exit / Exit closes it first), except with 側枝候補 on
        (Draw turns it off). Draw Line / Draw Point (user 2026-12-11): both
        greyed until the AoRoute点 is set; the one in use red (Draw Point
        green while its 'go?' question is up); the other one greyed while
        Draw Point is in use."""
        self._cpr_branch_tidy()                  # its short-axis was left
        sty = getattr(self, "_LV_STY", None) or {}
        ao_fn = getattr(self, "_coro_ao_root", None)
        try:
            have_ao = True if ao_fn is None else ao_fn() is not None
        except Exception:                                # noqa: BLE001
            have_ao = True
        seed = getattr(self, "_seed_state", None)
        editing = (getattr(self, "_cpr", None) is not None
                   and not self._cpr_branch_on())
        # 「端点の追加」 (user 2026-12-19): an end chosen → both usable (the
        # choice); AutoTrack lit while it extends the line
        pick = self._end_add_picking()
        ea = self._end_add_how()
        for b in (getattr(self, "_cpr_draw_btn", None),):
            if b is None:
                continue
            on = (bool(pend) and ea != "auto") or self._cpr_branch_on()
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
            b.setStyleSheet(sty.get("trace", "") if on else off_sty)
            b.setEnabled(pick or (not editing
                                  and (on or (have_ao and seed is None))))
            # Draw Line is part of Draw Line/Point now (user 2026-12-16):
            # this button is shown only as 側枝候補 (a short axis open) —
            # or while a trace it armed is still under way
            # ManualTrack (user 2026-12-19; 側枝候補 removed): always shown
            b.setText(t("ManualTrack"))
            b.setVisible(True)
        b = getattr(self, "_cpr_pt_btn", None)
        if b is not None:
            on = seed is not None or ea == "auto"
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
            b.setStyleSheet(self._SEED_BTN_GO if seed == "confirm"
                            else sty.get("trace", "") if on else off_sty)
            b.setEnabled(pick or on or self._cpr_autotrack_end_ok()
                         or (have_ao and not editing
                             and not self._cpr_branch_on()))
        gbs = getattr(self, "_seed_grp_btns", None) or {}
        bg = getattr(self, "_seed_grp_bg", None)
        cur = getattr(self, "_seed_group", None)
        if bg is not None:
            bg.setExclusive(False)               # (none checked allowed)
        for g, gb in gbs.items():
            gb.blockSignals(True)
            gb.setChecked(seed is not None and g == cur)
            gb.blockSignals(False)
            gb.setVisible(seed is not None)
            gb.setEnabled(seed == "placing")
        if bg is not None:
            bg.setExclusive(True)

    def _cpr_plans_done(self, out) -> None:
        """側枝抽出 drew these Draw(範囲内) / (延長) lines: the session's
        copies of their files no longer wait for it (a re-save would mark
        them 未描出 again)."""
        import os
        ok = {os.path.normcase(os.path.abspath(p))
              for d in (out or {}).get("done") or []
              if d.get("kind") in ("range", "extend")
              for p in [((out.get("changed") or {}).get(d.get("vid")) or "")]
              if p}
        for k in ("A", "B"):
            for m in self._measures.get(k, []):
                p = m.get("_cpr_saved")
                if (m.get("_cpr_pending") and isinstance(p, str) and p
                        and os.path.normcase(os.path.abspath(p)) in ok):
                    m["_cpr_pending"] = False

    def _cpr_mark_mode(self, m) -> None:
        """A NEW line (not a resumed / saved one) keeps the Draw mode it was
        drawn in and waits for 側枝抽出 (pending)."""
        if m.get("_cpr_src") or m.get("_cpr_saved") or m.get("_cpr_mode"):
            return
        m["_cpr_mode"] = self._cpr_draw_mode_get()
        m["_cpr_pending"] = True

    def _cpr_se_menu_add(self, menu, which, mi, vi) -> dict:
        """Right-click on an END point of a CPR line: 「始点にする」/「終点に
        する」 (start = the first point, end = the last by default; making
        the other end the start reverses the line)."""
        m = self._measures[which][mi]
        acts = {}
        p3 = m.get("pts3d")
        if (m.get("type") != "polyline" or m.get("_lv") is not None
                or not p3 or len(p3) < 2 or len(m.get("pts") or []) < 2
                or not (getattr(self, "_coronary_mode", False)
                        or self._cpr is not None
                        or self._cpr_is_cpr_line(m))):
            return acts
        last = len(m["pts"]) - 1
        if 0 <= vi < len(p3):                    # 手動補正 (user 2026-12-15)
            man = vi in self._cpr_man_idx(m)
            acts["_vi"] = int(vi)
            acts["manual"] = menu.addAction(
                t("手動補正を解除（Center Correction の対象に戻す）") if man
                else t("手動補正（この点は Center Correction で補正しない）"))
        if vi not in (0, last):
            return acts
        a_s = menu.addAction(t("始点（現在）") if vi == 0 else t("始点にする"))
        a_e = menu.addAction(t("終点（現在）") if vi == last
                             else t("終点にする"))
        a_s.setEnabled(vi == last)               # the end → start (reverse)
        a_e.setEnabled(vi == 0)                  # the start → end (reverse)
        acts["start"], acts["end"] = a_s, a_e
        return acts

    def _cpr_se_menu_run(self, chosen, acts, which, mi, vi=None) -> bool:
        if chosen is not None and acts and chosen is acts.get("manual"):
            m = self._measures[which][mi]
            k = acts.get("_vi") if vi is None else vi
            if k is not None:
                self._cpr_man_toggle(m, int(k), which)
            return True
        if chosen is None or not acts or chosen not in (acts.get("start"),
                                                        acts.get("end")):
            return False
        if self._cpr_line_connected(which, mi)[1]:
            # the question once the menu has gone (a modal from the menu's
            # press swallows its release on the Mac)
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, lambda: self._cpr_reverse_ask(which, mi))
        else:
            self._cpr_reverse_ask(which, mi)
        return True

    def _cpr_line_connected(self, which, mi):
        """(vid, connected) of CPR line *mi* on *which*: its Coronary Tree
        vessel while it is edited (None) and whether it hangs on a parent."""
        vid = self._cpr_name_vid(which, mi)
        if not vid:
            return None, False
        tw = self._coro_tree_win()
        f = getattr(tw, "vessel_connected", None) if tw is not None else None
        try:
            return vid, bool(f(vid)) if callable(f) else False
        except Exception:                                # noqa: BLE001
            return vid, False

    def _cpr_reverse_ask(self, which, mi) -> bool:
        """逆順 / 始点にする / 終点にする (user 2026-12-30): swap the start
        and the end of CPR line *mi* on *which*. Connected on the tree →
        「このCPR線はすでに接続済みです。接続を解除して逆順にしますか？」;
        Yes → it lets go of its parent and is swapped. The tree vessel is
        swapped too, so the save keeps the new direction (the save keeps
        the tree's direction — it turned a swapped line back before). True
        when swapped."""
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return False
        if m.get("type") != "polyline" or len(m.get("pts") or []) < 2:
            return False
        vid, conn = self._cpr_line_connected(which, mi)
        if conn:
            from PyQt6.QtWidgets import QMessageBox
            yes = QMessageBox.StandardButton.Yes
            if QMessageBox.question(
                    self.window(), t("Reverse"),
                    t("このCPR線はすでに接続済みです。接続を解除して逆順に"
                      "しますか？"),
                    yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != yes:
                return False
        self._cpr_reverse_line(which, mi)
        if vid:
            tw = self._coro_tree_win()
            f = (getattr(tw, "reverse_vessel_line", None)
                 if tw is not None else None)
            if callable(f):
                try:
                    f(vid)
                except Exception:                        # noqa: BLE001
                    pass
        try:
            self._cpr_autotrack_hint(
                t("逆順：始点と終点を入れ替えました（接続を解除しました）")
                if conn else t("逆順：始点と終点を入れ替えました"))
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _cpr_reverse_line(self, which, mi) -> None:
        """Swap the start and the end of CPR line *mi* (the point order is
        reversed; its short-axis follows)."""
        m = self._measures[which][mi]
        before = (self._meas_pane_snap(which)
                  if hasattr(self, "_meas_pane_snap") else None)
        for key in ("pts", "pts3d"):
            if m.get(key):
                m[key] = list(m[key])[::-1]
        if m.get("_cpr_manual"):
            m["_cpr_manual"] = list(m["_cpr_manual"])[::-1]
        if before is not None and hasattr(self, "_meas_record"):
            self._meas_record(which, before)
        if self._cpr_is_src(which, mi):
            self._cpr_edit_rebuild()             # the short-axis follows
        self._redraw_meas(which)

    def _cpr_finish_trace(self, pane, m) -> None:
        """A Draw trace was finished: (Auto) trace it through the lumen in the
        background, then build the short-axis from it. Shared by both viewers'
        _commit_draft. With Auto off this runs synchronously, as before.
        A Draw(範囲内) / (延長) line is only confirmed (_cpr_plan_confirm):
        no waiting before the next line — 側枝抽出 does the rest."""
        self._cpr_mark_mode(m)
        if m.get("_cpr_pending"):
            self._cpr_plan_confirm(pane, m)
            return
        def build():
            lst = self._measures.get(pane, [])
            mi = next((i for i, mm in enumerate(lst) if mm is m), None)
            if mi is None:                     # trace deleted / Exit meanwhile
                return
            if self._cpr_vr_active():          # VR表示: keep it, confirm only
                self._cpr_vr_confirm(pane, m)
                return
            self._enter_cpr(pane, mi)
            if self._cpr is not None:
                # No auto-Fit (user 2026-11-16, Fit removed): it re-centres EVERY
                # point (HU 200–700 disc) and can move a hand-placed / hand-
                # corrected point unintentionally; the auto trace is centred
                # already and hand points are checked on the short axis.
                self._cpr_jump_ctrl_end(False)   # most proximal edit point (|◀)
        self._cpr_auto_run(m, build)

    def _cpr_auto_run(self, m, on_done, force: bool = False) -> None:
        """Run the auto trace for trace measure *m* in a worker thread with a
        small non-modal "Auto-Trace中…" progress window (stage + bar + Cancel),
        then apply it to *m* and call *on_done* on the GUI thread. Calls
        *on_done* right away when Auto is off / not applicable. Non-modal on
        purpose: a modal shown from the finishing click swallows its release on
        macOS (the dead-mouse bug). *force* (right-click 「Auto-Trace」) runs it
        even with the Auto toggle off, and says so when tracking fails."""
        self._cpr_auto_gaps = []
        vol = getattr(self, "_vol", None)
        p3 = m.get("pts3d")
        if ((not force and not self._cpr_auto_on()) or vol is None
                or not p3 or len(p3) < 2):
            on_done()
            return
        if getattr(self, "_cpr_auto_busy", False):
            return                                   # one trace at a time
        import threading
        from PyQt6.QtCore import QTimer, Qt
        from PyQt6.QtWidgets import QProgressDialog
        from multi_dicomviewer.core.cpr_autotrack import (TraceCancelled,
                                                          trace_vessel)
        self._cpr_auto_busy = True
        st = {"stage": "enhance", "i": 1, "n": max(1, len(p3) - 1),
              "frac": 0.0, "res": None, "done": False, "cancel": False}

        def prog(stage, i, n, frac):
            st.update(stage=stage, i=i, n=n, frac=frac)
            return not st["cancel"]

        dims = tuple(float(d) for d in self._dims)
        clicks = [np.asarray(q, float) for q in p3]

        def work():
            try:
                st["res"] = trace_vessel(vol, dims, clicks, progress=prog)
            except TraceCancelled:
                st["res"] = None
            except Exception as e:                           # noqa: BLE001
                import traceback
                st["res"] = None
                st["error"] = "".join(traceback.format_exception(e))
            finally:
                st["done"] = True
        dlg = QProgressDialog(self)
        dlg.setWindowTitle(t("Auto-Trace"))
        dlg.setWindowModality(Qt.WindowModality.NonModal)
        dlg.setRange(0, 100)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False); dlg.setAutoReset(False)
        dlg.setCancelButtonText(t("Cancel"))
        dlg.setMinimumWidth(320)

        def label():
            stage = t(self._CPR_AUTO_STAGE.get(st["stage"], ""))
            seg = (t("区間 {i}/{n}").format(i=st["i"], n=st["n"]) + "　"
                   if st["n"] > 1 and st["stage"] in ("enhance", "path") else "")
            return t("Auto-Trace中…") + "\n" + seg + stage
        dlg.setLabelText(label())
        dlg.canceled.connect(lambda: st.update(cancel=True))
        dlg.show()
        threading.Thread(target=work, daemon=True).start()
        timer = QTimer(self)

        def poll():
            if not st["done"] and dlg.wasCanceled():
                st["cancel"] = True              # worker stops at its next stage
            if not st["done"]:
                dlg.setValue(int(round(100 * st["frac"])))
                dlg.setLabelText(label())
                return
            timer.stop()
            cancelled = bool(st["cancel"])       # read BEFORE closing: closing a
            try:                                 # QProgressDialog emits canceled()
                dlg.canceled.disconnect()
            except TypeError:
                pass
            dlg.close(); dlg.deleteLater()
            st["cancel"] = cancelled
            self._cpr_auto_busy = False
            res = st["res"]
            if st.get("error"):
                import sys
                print("Auto-Trace failed:", st["error"], file=sys.stderr)
            if st["cancel"]:
                return                  # cancelled: leave the clicked trace as is
            if res is not None and res.ok and len(res.ctrl_mm) >= 2:
                self._cpr_auto_store(m, res)
            elif force:
                from PyQt6.QtWidgets import QMessageBox
                QTimer.singleShot(0, lambda: QMessageBox.information(
                    self, t("Auto-Trace"),
                    t("自動トレースで血管を追跡できませんでした。点はそのままです。")))
            on_done()
        timer.timeout.connect(poll)
        timer.start(60)

    def _cpr_auto_apply(self, m) -> None:
        """Synchronous variant of the auto trace (headless tests / scripts):
        replace *m*'s clicked ``pts3d`` with the lumen-following centreline.
        Leaves *m* unchanged when Auto is off, there is no volume, or tracking
        fails. Stores the low-contrast gaps in ``self._cpr_auto_gaps``."""
        self._cpr_auto_gaps = []
        if not self._cpr_auto_on():
            return
        vol = getattr(self, "_vol", None)
        p3 = m.get("pts3d")
        if vol is None or not p3 or len(p3) < 2:
            return
        from multi_dicomviewer.core.cpr_autotrack import trace_vessel
        try:
            res = trace_vessel(vol, tuple(float(d) for d in self._dims),
                               [np.asarray(q, float) for q in p3])
        except Exception:                                    # noqa: BLE001
            res = None
        if res is None or not res.ok or len(res.ctrl_mm) < 2:
            return
        self._cpr_auto_store(m, res)

    def _cpr_auto_store(self, m, res) -> None:
        """Write a successful TraceResult into trace measure *m*."""
        src = None
        for k in ("A", "B"):
            if any(mm is m for mm in self._measures.get(k, [])):
                src = k
        ctrl = np.asarray(res.ctrl_mm, float)
        # 自動CPR編集点距離 (Settings): thin the auto edit points to that spacing,
        # always keeping the hand-clicked start / via / end (m's pts3d are still
        # the clicks here).
        try:
            from multi_dicomviewer.core import settings
            from multi_dicomviewer.core.cpr_autotrack import thin_ctrl
            sp = float(settings.load_coronary_params().get("cpr_ctrl_mm", 3))
            clicks = [np.asarray(q, float) for q in (m.get("pts3d") or [])]
            th = thin_ctrl(res.path_mm, ctrl, clicks, sp)
            if len(th) >= 2:
                ctrl = th
        except Exception:                        # noqa: BLE001
            pass
        # Keep the hand-placed points (start / via / end) so 一括AutoTrace can be
        # undone back to them (saved in the .cpr.json as ctrl_manual).
        if not m.get("_cpr_manual") and m.get("pts3d"):
            m["_cpr_manual"] = [list(map(float, q)) for q in m["pts3d"]]
        m["pts3d"] = [list(map(float, q)) for q in ctrl]
        if src is not None and hasattr(self, "_world3d_to_out"):
            m["pts"] = [self._world3d_to_out(src, q) for q in ctrl]
        m["_cpr_auto"] = True
        self._cpr_auto_gaps = list(res.gaps)
        # The edit points in a low-contrast stretch are drawn as gap points
        # (orange-red ring) until they are moved.
        try:
            from multi_dicomviewer.core.cpr_autotrack import gap_ctrl_pts
            m["_cpr_gap_pts"] = gap_ctrl_pts(res.path_mm, ctrl, res.gaps)
        except Exception:                        # noqa: BLE001
            m["_cpr_gap_pts"] = []
        # With an Epi border of this CT, those gap points (where the lumen
        # trace could not follow) go onto the Epi surface.
        try:
            self._cpr_epi_snap_gaps(m, m.get("_cpr_manual"))
        except Exception:                        # noqa: BLE001
            pass

    # ---- Epi surface for CPR (gap points, short-axis Epi line) ---------------
    #: The Epi border drawn on the short axis (CPR row → Epi).
    _CPR_EPI_RGB = (0, 220, 120)

    def _cpr_epi_surface(self):
        """The Epi surface (LVSurface) the CoronaryTree tools use — the
        _coro_epi pick (FullLv.json > EpiLv.json > LV-mode Epi), built once from
        its dict when needed — else None."""
        _k, md, surf = self._coro_epi()
        if surf is not None:
            return surf
        if not isinstance(md, dict):
            return None
        cache = getattr(self, "_cpr_epi_surf_cache", None)
        if cache is not None and cache[0] is md:
            return cache[1]
        surf = None
        try:
            from multi_dicomviewer.core.lv_measure import LVModel
            mm = LVModel.from_dict(md.get("model") if isinstance(
                md.get("model"), dict) else md)
            mm.build()
            surf = mm.epi
        except Exception:                        # noqa: BLE001
            surf = None
        self._cpr_epi_surf_cache = (md, surf)
        return surf

    def _cpr_epi_snap_gaps(self, m, clicks=None) -> int:
        """Gap edit points of an auto trace (the hollow-ring points: the lumen
        trace could not follow the contrast there — e.g. the most distal
        vessel added from the angiogram) → onto the NEAREST point of the Epi
        surface (a distal coronary lies on the myocardium). Only those points:
        wherever the lumen trace works it always wins; the user's own clicks
        are never moved. Returns how many moved (0 without an Epi)."""
        gidx = self._cpr_gap_idx(m)
        if not gidx:
            return 0
        surf = self._cpr_epi_surface()
        if surf is None:
            return 0
        p3 = [np.asarray(q, float) for q in (m.get("pts3d") or [])]
        C = [np.asarray(q, float) for q in (clicks or [])]
        moved, new_gap = 0, []
        for k in gidx:
            P = p3[k]
            if any(float(np.linalg.norm(P - q)) < 0.5 for q in C):
                new_gap.append(P)                # a hand click: kept
                continue
            try:
                Q = np.asarray(surf.nearest_point(P), float)
            except Exception:                    # noqa: BLE001
                new_gap.append(P)
                continue
            p3[k] = Q
            new_gap.append(Q)
            moved += 1
        if not moved:
            return 0
        m["pts3d"] = [list(map(float, q)) for q in p3]
        src = None
        for kk in ("A", "B"):
            if any(mm is m for mm in self._measures.get(kk, [])):
                src = kk
        if src is not None and hasattr(self, "_world3d_to_out"):
            m["pts"] = [self._world3d_to_out(src, q) for q in p3]
        # Still marked (hollow ring) — they were placed, not traced: check them.
        m["_cpr_gap_pts"] = [list(map(float, q)) for q in new_gap]
        m["_cpr_epi_snapped"] = int(moved)
        return moved

    def _cpr_epi_show_toggle(self, on) -> None:
        """CPR row → Epi: show / hide the Epi border on the short axis."""
        on = bool(on)
        if on and self._cpr_epi_surface() is None:
            on = False
            self._cpr_epi_show_sync(False)
            try:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.information(
                    self.window(), t("Epi"),
                    t("このCTには Epi 境界がありません（LV モードで Epi を設定するか、"
                      "EpiLv / FullLv を読み込んでください）。"))
            except Exception:                    # noqa: BLE001
                pass
        self._cpr_epi_show = on
        self._guides_redraw()

    def _cpr_epi_btn_refresh(self) -> None:
        """CPR row → Epi greyed out while this CT has no Epi border (user
        2026-11-25); turned off if the Epi went away while it was on."""
        b = getattr(self, "_cpr_epi_show_btn", None)
        if b is None:
            return
        try:
            _k, md, surf = self._coro_epi()
            has = surf is not None or isinstance(md, dict)
        except Exception:                        # noqa: BLE001
            has = False
        if b.isEnabled() != has:
            b.setEnabled(has)
        if not has and getattr(self, "_cpr_epi_show", False):
            self._cpr_epi_show = False
            self._cpr_epi_show_sync(False)

    def _cpr_epi_show_sync(self, on) -> None:
        b = getattr(self, "_cpr_epi_show_btn", None)
        if b is not None:
            b.blockSignals(True)
            b.setChecked(bool(on))
            b.blockSignals(False)

    # ---- Epi line + RCA 想定空間 on the MPR panes too (user 2026-11-29) ------
    #: the RCA space outline (dotted)
    _RCA_SPACE_RGB = (255, 120, 210)

    def _guides_redraw(self) -> None:
        """Repaint both panes after a guide (Epi / RCA space) was toggled."""
        try:
            self._refresh()
        except Exception:                        # noqa: BLE001
            pass
        for k in ("A", "B"):
            try:
                if hasattr(self, "_redraw_guides"):
                    self._redraw_guides(k)
                p = getattr(self, "pane", {}).get(k)
                if p is not None and hasattr(p, "render"):
                    p.render()
                elif p is not None and hasattr(p, "update"):
                    p.update()
            except Exception:                    # noqa: BLE001
                pass

    def _guide_mpr_plane(self, key):
        """(o, u, v, n) of MPR pane *key*, or None (not a 3-D MPR plane: 2-D
        mode, the CPR short axis on A, a VR pane)."""
        if getattr(self, "_mode", "3D") != "3D":
            return None
        if self._cpr is not None and key == "A":
            return None
        if (getattr(self, "_vr_on", None) or {}).get(key):
            return None
        try:
            u, v, n = (np.asarray(x, float) for x in self._axes_for(key))
            o = np.asarray(self._pc[key], float)
        except Exception:                        # noqa: BLE001
            return None
        return o, u, v, n

    def _mpr_epi_section_out(self, key) -> list:
        """The Epi border on MPR pane *key* as 2-point segments in its output
        (x, y) mm — [] when 心外膜 is off / no Epi / not an MPR plane."""
        if not getattr(self, "_cpr_epi_show", False):
            return []
        pl = self._guide_mpr_plane(key)
        if pl is None:
            return []
        surf = self._cpr_epi_surface()
        if surf is None:
            return []
        o, u, v, n = pl
        try:
            segs = surf.plane_section(o, n)
        except Exception:                        # noqa: BLE001
            return []
        return [((float((a - o) @ u), float((a - o) @ v)),
                 (float((b - o) @ u), float((b - o) @ v))) for a, b in segs]

    #: LCA想定空間 outline colour (light blue)
    _LCA_SPACE_RGB = (90, 200, 255)

    # ---- the RCA / LCA spaces (which = "rca" | "lca") -------------------
    def _space_obj(self, which):
        """The *which* space of THIS CT (set by 全自動抽出 / its button),
        None when there is none or it belongs to another volume."""
        sp = getattr(self, f"_{which}_space", None)
        if sp is None:
            return None
        if getattr(self, f"_{which}_space_vol_id", None) != id(
                getattr(self, "_vol", None)):
            return None
        return sp

    def _space_set(self, which, sp) -> None:
        setattr(self, f"_{which}_space", sp)
        setattr(self, f"_{which}_space_vol_id", id(getattr(self, "_vol", None)))
        setattr(self, f"_{which}_space_cache", {})

    def _space_polys(self, which, o, u, v, n) -> list:
        """The *which* space outline on the plane (o; u, v) as polylines of
        (a, b) mm along u / v (cached per plane)."""
        sp = self._space_obj(which)
        if sp is None:
            return []
        key = tuple(np.round(np.r_[o, u, v], 2).tolist())
        cache = getattr(self, f"_{which}_space_cache", None)
        if cache is None:
            cache = {}
            setattr(self, f"_{which}_space_cache", cache)
        if key not in cache:
            try:
                cache[key] = sp.section(o, u, v, n)
            except Exception:                    # noqa: BLE001
                cache[key] = []
            if len(cache) > 16:
                cache.pop(next(iter(cache)))
        return cache[key]

    def _mpr_space_out(self, key, which) -> list:
        """The *which* space on MPR pane *key*: polylines in out (x, y) mm."""
        if not getattr(self, f"_{which}_space_show", False):
            return []
        pl = self._guide_mpr_plane(key)
        if pl is None:
            return []
        return self._space_polys(which, *pl)

    def _cpr_space_2d(self, which) -> list:
        """The *which* space on the CPR short axis: polylines in (du, dv)."""
        if not getattr(self, f"_{which}_space_show", False)                 or self._cpr is None:
            return []
        try:
            o, u, vv, n = (np.asarray(x, float) for x in self._cpr_frame())
        except Exception:                        # noqa: BLE001
            return []
        return self._space_polys(which, o, u, vv, n)

    def _space_show_toggle(self, which, on) -> None:
        """RCA想定空間 / LCA想定空間: show / hide that space (dotted) on the
        short axis and the MPR panes — both may be on at once; built on
        first use by the main window (rca_space_for / lca_space_for)."""
        on = bool(on)
        if on and self._space_obj(which) is None:
            sp = None
            fn = f"{which}_space_for"
            try:
                win = self.window()
                shell = win if hasattr(win, fn) else None
                if shell is None:
                    from PyQt6.QtWidgets import QApplication
                    for w in QApplication.topLevelWidgets():
                        if hasattr(w, fn):
                            shell = w
                            break
                if shell is not None:
                    sp = getattr(shell, fn)(self)
            except Exception:                    # noqa: BLE001
                import traceback
                traceback.print_exc()
                sp = None
            if sp is None:
                on = False
            else:
                self._space_set(which, sp)
        setattr(self, f"_{which}_space_show", on)
        b = getattr(self, f"_{which}_space_btn", None)
        if b is not None and b.isChecked() != on:
            b.blockSignals(True)
            b.setChecked(on)
            b.blockSignals(False)
        self._guides_redraw()

    def _rca_space_obj(self):
        return self._space_obj("rca")

    def _rca_space_set(self, sp) -> None:
        self._space_set("rca", sp)

    def _lca_space_obj(self):
        return self._space_obj("lca")

    def _lca_space_set(self, sp) -> None:
        self._space_set("lca", sp)

    def _mpr_rca_section_out(self, key) -> list:
        """RCA想定空間 on MPR pane *key*: polylines in its output (x, y) mm."""
        return self._mpr_space_out(key, "rca")

    def _mpr_lca_section_out(self, key) -> list:
        """LCA想定空間 on MPR pane *key*: polylines in its output (x, y) mm."""
        return self._mpr_space_out(key, "lca")

    def _cpr_rca_section_2d(self) -> list:
        return self._cpr_space_2d("rca")

    def _cpr_lca_section_2d(self) -> list:
        return self._cpr_space_2d("lca")

    def _rca_space_show_toggle(self, on) -> None:
        self._space_show_toggle("rca", on)

    def _lca_space_show_toggle(self, on) -> None:
        self._space_show_toggle("lca", on)

    def _cpr_epi_section_2d(self) -> list:
        """The Epi border on the current short-axis section as 2-point
        segments [(du, dv), (du, dv)] (pane A in-plane mm) — [] when off."""
        if not getattr(self, "_cpr_epi_show", False) or self._cpr is None:
            return []
        surf = self._cpr_epi_surface()
        if surf is None:
            return []
        try:
            o, u, vv, n = self._cpr_frame()
            segs = surf.plane_section(o, n)
        except Exception:                        # noqa: BLE001
            return []
        o, u, vv = (np.asarray(x, float) for x in (o, u, vv))
        out = []
        for a, b in segs:
            out.append([(float((a - o) @ u), float((a - o) @ vv)),
                        (float((b - o) @ u), float((b - o) @ vv))])
        return out

    #: Auto-Track search range on the stop section (light orange)
    _CPR_SEARCH_RGB = (255, 190, 120)

    # ---- what Auto-Track looks at, live on the short axis (user 2026-11-30)
    #: a lumen region taken as a candidate but not chosen / rejected
    _CPR_AT_CAND_RGB = (235, 235, 235)
    _CPR_AT_REJ_RGB = (150, 150, 150)
    #: the lumen circle chosen (its centre = the new point)
    _CPR_AT_PICK_RGB = (60, 255, 120)

    @staticmethod
    def _cpr_at_look_from(log):
        """The last trunk step of an Auto-Track *log*: {"Q", "R" (the
        section searched: centre, disc radius), "cands" / "rej" [(c, r)]
        (the lumen regions' largest inscribed circles: candidates /
        rejected), "pick" (c, r) — the circle taken, its centre the new
        point} or None."""
        for rec in reversed(log or []):
            if not isinstance(rec, dict) or rec.get("line", 0) != 0 \
                    or "pick" not in rec or "Q" not in rec:
                continue
            pk = rec["pick"]
            pc = np.asarray(pk["c"], float)

            def _cr(lst):
                out = []
                for c in lst or []:
                    try:
                        q = np.asarray(c["c"], float)
                        if float(np.linalg.norm(q - pc)) > 1e-3:
                            out.append((q, float(c["r"])))
                    except (KeyError, TypeError, ValueError):
                        pass
                return out
            return {"Q": np.asarray(rec["Q"], float),
                    "R": float(rec.get("R", 5.0)),
                    "cands": _cr(rec.get("cands")),
                    "rej": _cr(rec.get("rejected")),
                    "pick": (pc, float(pk["r"]))}
        return None

    def _cpr_at_look_2d(self):
        """The Auto-Track step on the short axis now shown (pane A in-plane
        mm): {"search": ((du, dv), R), "pick": ((du, dv), r), "cands" /
        "rej": [((du, dv), r)]} — only while the section shown is the one
        through the point just taken; else None."""
        lk = getattr(self, "_cpr_at_look", None)
        if not lk or getattr(self, "_cpr", None) is None:
            return None
        try:
            o, u, vv, n = (np.asarray(x, float) for x in self._cpr_frame())
        except Exception:                                # noqa: BLE001
            return None
        pk = lk.get("pick")              # None: no lumen found (中心点補正)
        if lk.get("idx") is not None:
            # 中心点補正 (user 2026-11-30): its own section was paged to; the
            # point / lumen are found on the line's own spline, which may
            # lie a little off this one on a curve — shown projected
            if int(self._cpr.get("idx", -1)) != int(lk["idx"]):
                return None              # paged elsewhere by the user
        else:
            anc = np.asarray(pk[0] if pk else lk["Q"], float)
            if abs(float((anc - o) @ n)) > 1.0 or \
                    float(np.linalg.norm(anc - o)) > 3.0:
                return None              # another section on screen

        def uv(q):
            d3 = np.asarray(q, float) - o
            return (float(d3 @ u), float(d3 @ vv))
        ln = lk.get("line")
        return {"search": (None if ln is not None
                           else (uv(lk["Q"]), float(lk["R"]))),
                # 中心点補正 along the right pane's depth: that line
                "line": ([uv(ln[0]), uv(ln[1])] if ln is not None else None),
                "pick": (uv(pk[0]), float(pk[1])) if pk else None,
                # 中心点補正: the + is hidden once the yellow point sits on it
                "cross": lk.get("moved_to") is None,
                "cands": [(uv(q), r) for q, r in lk["cands"]],
                "rej": [(uv(q), r) for q, r in lk["rej"]]}

    # ---- 中心点補正 live view (user 2026-11-30) ------------------------
    #: the section FOV (half width, mm) of a line shown by 中心点補正
    _CPR_LOOK_HALF_MM = 10.0

    def _cpr_look_begin(self) -> bool:
        """Before 中心点補正 shows its lines: False (no live view) when a
        line with unsaved edits is open in the short-axis — it is left as
        it is. Else the open short-axis is left (its tree line comes back)
        and the view remembered for _cpr_look_end."""
        if self._image is None or getattr(self, "_mode", "3D") != "3D" \
                or not hasattr(self, "_cpr_apply_saved"):
            return False
        if self._cpr is not None:
            m = self._cpr_src_measure() if hasattr(
                self, "_cpr_src_measure") else None
            orig = (m or {}).get("_cpr_orig_ctrl")
            if m is not None and orig is not None and not self._cpr_same_ctrl(
                    m.get("pts3d"), orig):
                try:                             # never silent
                    self._cpr_autotrack_hint(t(
                        "中心点補正：短軸に未保存の編集がある線を開いているため、"
                        "探索領域・内腔候補の表示はしません（保存してから押すと"
                        "表示します）"))
                except Exception:                        # noqa: BLE001
                    pass
                return False
        self._cpr_look_state = {
            "view": (self._view_snapshot() if hasattr(self, "_view_snapshot")
                     else None),
            "pending": bool(getattr(self, "_coronary_mpr_pending", False)),
            "keep": [(k, m) for k in ("A", "B")
                     for m in self._measures.get(k, [])
                     if m.get("_cpr_src")],
            "vid": None}
        if self._cpr is not None:
            self._exit_cpr(keep_view=True)
            if hasattr(self, "_coro_edit_end"):
                self._coro_edit_end()
        return True

    def _cpr_look_show(self, vid, ctrl, rec) -> None:
        """One point of 中心点補正 (lumen_centre.centre_points' *rec*): its
        line's short-axis (opened when the line changes), paged to the
        point, with the search range (orange), the lumen's inscribed circle
        and its centre (green + cross) — as Auto-Track's look."""
        st = getattr(self, "_cpr_look_state", None)
        if st is None:
            return
        from PyQt6.QtWidgets import QApplication
        if st["vid"] != vid or self._cpr is None:
            self._cpr_at_look = None
            st["vid"] = None
            ok = self._cpr_apply_saved(
                [list(map(float, q)) for q in np.asarray(ctrl, float)], None,
                {"half": self._CPR_LOOK_HALF_MM}, keep_view=True)
            if not ok or self._cpr is None:
                return
            m = self._cpr_src_measure()
            if m is not None:
                m["_cpr_look"] = True
            st["vid"] = vid
        c = self._cpr
        P = np.asarray(rec["P"], float)
        i = int(np.argmin(np.linalg.norm(c["cl"].points - P, axis=1)))
        c["idx"] = i
        self._cpr_sync_bar()
        lu = rec.get("lumen")
        RR = float(rec.get("R", 1.5))
        # the lumen candidates (user 2026-11-30, as Auto-Track): a region
        # within reach of the search range = candidate, farther = rejected
        cands, rej = [], []
        for q, r in (rec.get("cands") or []):
            q = np.asarray(q, float)
            if lu is not None and float(np.linalg.norm(
                    q - np.asarray(lu[0], float))) < 0.3:
                continue                 # the lumen taken (drawn as pick)
            (cands if float(np.linalg.norm(q - P)) <= RR + float(r)
             else rej).append((q, float(r)))
        self._cpr_at_look = {
            "Q": P, "R": RR, "cands": cands, "rej": rej, "idx": i,
            "pick": ((np.asarray(lu[0], float), float(lu[1]))
                     if lu is not None else None)}
        self._refresh()
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

    def _cpr_look_end(self) -> None:
        """中心点補正 done: its short-axis closed, its temporary lines gone,
        the session's loaded lines and the view as before, Draw armed again
        when it was."""
        st = getattr(self, "_cpr_look_state", None)
        self._cpr_look_state = None
        self._cpr_at_look = None
        if st is None:
            return
        try:
            if self._cpr is not None:
                self._exit_cpr(keep_view=True)
            pk = getattr(self, "_cpr_parked", None)
            if pk and (pk.get("m") or {}).get("_cpr_look"):
                self._cpr_parked = None
            for k in ("A", "B"):
                lst = [m for m in self._measures.get(k, [])
                       if not m.get("_cpr_look")]
                for kk, m in st["keep"]:
                    if kk == k and not any(x is m for x in lst):
                        lst.append(m)
                self._measures[k] = lst
                self._redraw_meas(k)
            if st.get("view") is not None and hasattr(self, "_view_restore"):
                self._view_restore(st["view"])
            if st.get("pending") and getattr(self, "_coronary_mode", False) \
                    and not getattr(self, "_coronary_mpr_pending", False):
                self._coro_draw_vr_arm = True    # armed before: armed again
                try:
                    self._coronary_draw()
                finally:
                    self._coro_draw_vr_arm = False
            self._refresh()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    def _cpr_search_ring_2d(self):
        """The Auto-Track search range on the short axis (user 2026-11-25):
        ((du, dv), radius mm) of the disc searched for the lumen 3 mm ahead
        — shown while the stop section is on the left pane (the result
        dialog, then 「中心を指定して続ける」), so a lumen just outside it is
        seen at once. None when the section shown is not that one."""
        sr = getattr(self, "_cpr_search_ring", None)
        if not sr or getattr(self, "_cpr", None) is None:
            return None
        try:
            o, u, vv, _n = (np.asarray(x, float) for x in self._cpr_frame())
            q = np.asarray(sr["q"], float)
        except Exception:                                # noqa: BLE001
            return None
        if float(np.linalg.norm(q - o)) > 0.3:    # another section on screen
            return None
        d3 = q - o
        return (float(d3 @ u), float(d3 @ vv)), float(sr["r"])

    #: fork candidate numbers (Auto-Track stopped at a fork)
    _CPR_FORK_RGB = (255, 140, 0)

    def _cpr_fork_label_pts(self, key) -> list:
        """While Auto-Track waits at a fork (user 2026-11-25): the candidate
        numbers 1, 2, … on pane *key* — [(text, (x, y))] in that pane's 2-D
        coords (A = the short-axis section's in-plane mm, the map pane = its
        output plane). Taken from each candidate's 3-D lumen centre on every
        redraw, so they stay on the branch when the right pane is rotated."""
        marks = getattr(self, "_cpr_fork_marks", None) or []
        c = getattr(self, "_cpr", None)
        if not marks or c is None:
            return []
        if (getattr(self, "_vr_on", None) or {}).get(key):
            return []
        out = []
        try:
            if key == "A":
                o, u, vv, _n = (np.asarray(x, float)
                                for x in self._cpr_frame())
                for mk in marks:
                    d3 = np.asarray(mk["c"], float) - o
                    out.append((str(mk["n"]),
                                (float(d3 @ u), float(d3 @ vv))))
            elif key == c.get("src"):
                for mk in marks:
                    out.append((str(mk["n"]), tuple(map(float, (
                        self._world3d_to_out(key, np.asarray(mk["c"],
                                                             float)))))))
        except Exception:                                # noqa: BLE001
            return []
        return out

    @staticmethod
    def _cpr_spread_px(scr, gap: float = 14.0) -> list:
        """Sideways pixel offsets for labels at screen points *scr* that
        would overlap (candidates one behind the other along the right
        pane's view): each overlapping group is spread *gap* px apart."""
        n = len(scr)
        off = [0.0] * n
        done = [False] * n
        for i in range(n):
            if done[i]:
                continue
            grp = [j for j in range(n) if not done[j]
                   and abs(scr[j][0] - scr[i][0]) < gap
                   and abs(scr[j][1] - scr[i][1]) < gap]
            for k, j in enumerate(grp):
                off[j] = (k - (len(grp) - 1) / 2.0) * gap
                done[j] = True
        return off

    def _cpr_fork_marks_set(self, fork) -> None:
        """Show (fork list) / hide (None) the candidate numbers on both panes."""
        self._cpr_fork_marks = ([{"n": k + 1, "c": list(map(float, f["c"]))}
                                 for k, f in enumerate(fork)]
                                if fork else [])
        try:
            self._refresh()
        except Exception:                                # noqa: BLE001
            pass

    def _cpr_offset_to_world3d(self, du, dv):
        """A short-axis in-plane offset (du, dv mm along the section's u, v)
        → the 3-D volume point ON that section (user 2026-11-26: the point
        probe's HU on the short axis was read from the MPR plane instead)."""
        o, u, vv, _n = self._cpr_frame()
        return (np.asarray(o, float) + float(du) * np.asarray(u, float)
                + float(dv) * np.asarray(vv, float))

    #: colour of the right-pane (long-axis) plane line on the short axis
    _CPR_MAP_LINE_RGB = (0, 200, 255)
    #: alpha of its slab-face 点線 (25 % — 50 % stood out too much, user
    #: 2026-11-26)
    _CPR_SLAB_ALPHA = 64

    def _cpr_map_plane_section_2d(self) -> list:
        """The right (long-axis / map) pane's cutting plane as a line on the
        current short-axis section (user 2026-11-25): a point set or moved on
        the right pane moves within that plane, so the line shows on the left
        pane which way it goes. One 2-point segment [(du, dv), (du, dv)] in
        pane A in-plane mm, through the section; [] when there is no map MPR
        (VR on the right, or the planes are parallel)."""
        return self._cpr_map_plane_lines_2d(0.0)

    def _cpr_map_slab_section_2d(self) -> list:
        """The right pane's SLAB (its thickness > 0) on the short-axis
        section (user 2026-11-26): its two faces as lines parallel to the
        plane line, ± half the thickness away — drawn dotted at 50 %."""
        try:
            th = float((getattr(self, "_thick", None) or {}).get("B", 0.0)
                       or 0.0)
        except (TypeError, ValueError):
            th = 0.0
        if th <= 0.05:
            return []
        return (self._cpr_map_plane_lines_2d(-th / 2.0)
                + self._cpr_map_plane_lines_2d(th / 2.0))

    # ---- drag the right pane's plane line on the short axis (user 2026-11-26)
    _CPR_MAPLINE_PX = 6.0             # grab distance to the line (px)
    _cpr_mapline_prev = None          # cursor angle while turning (rad)
    _cpr_mapline_piv = (0.0, 0.0)     # the pivot: the line's foot (du, dv)

    def _cpr_scr_off(self, sx, sy):
        """Pane-A screen px → the section's in-plane offset (du, dv mm)."""
        if hasattr(self, "_cpr_screen_to_offset"):
            return self._cpr_screen_to_offset(sx, sy)
        return self._disp_to_world("A", sx, sy)

    def _cpr_mapline_hit(self, sx, sy) -> bool:
        """The press is ON the right pane's plane line (within a few px)."""
        segs = self._cpr_map_plane_section_2d()
        if not segs:
            return False
        try:
            x, y = (float(q) for q in self._cpr_scr_off(sx, sy))
            x2, y2 = (float(q) for q in self._cpr_scr_off(
                sx + self._CPR_MAPLINE_PX, sy))
        except Exception:                        # noqa: BLE001
            return False
        tol = math.hypot(x2 - x, y2 - y)
        (ax, ay), (bx, by) = segs[0]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        f = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, (
            (x - ax) * dx + (y - ay) * dy) / L2))
        return math.hypot(x - (ax + f * dx), y - (ay + f * dy)) <= tol

    def _cpr_mapline_grab(self, sx, sy, alt: bool = False) -> bool:
        """A left-press on the plane line starts turning it (橙 = Measure on:
        only with Alt). True = grabbed."""
        if getattr(self, "_cpr", None) is None:
            return False
        if getattr(self, "_meas_on", False) and not alt:
            return False
        if not self._cpr_mapline_hit(sx, sy):
            return False
        # the pivot: the line's point nearest the section centre (it turns
        # where it is shown — paged / an edit point moved: off the centre)
        (ax, ay), (bx, by) = self._cpr_map_plane_section_2d()[0]
        self._cpr_mapline_piv = ((ax + bx) / 2.0, (ay + by) / 2.0)
        x, y = (float(q) for q in self._cpr_scr_off(sx, sy))
        px, py = self._cpr_mapline_piv
        self._cpr_mapline_prev = math.atan2(y - py, x - px)
        return True

    def _cpr_mapline_move(self, sx, sy) -> None:
        """Dragging the line: it turns round the section centre with the
        cursor and the right pane turns with it (round the course)."""
        prev = self._cpr_mapline_prev
        if prev is None or getattr(self, "_cpr", None) is None:
            return
        x, y = (float(q) for q in self._cpr_scr_off(sx, sy))
        px, py = self._cpr_mapline_piv
        if math.hypot(x - px, y - py) < 0.3:        # too near the pivot
            return
        a = math.atan2(y - py, x - px)
        d = (a - prev + math.pi) % (2.0 * math.pi) - math.pi
        self._cpr_mapline_prev = a
        if abs(d) > 1e-6:
            self._cpr_map_turn(d, self._cpr_mapline_piv)
            self._cpr_mapline_hint_draw()    # the arcs turn with the line

    def _cpr_mapline_end(self) -> None:
        self._cpr_mapline_prev = None
        self._cpr_mapline_hint_draw()

    # ---- its rotate hint (user 2026-12-01): the cyan line turns, but did
    # not look like it — on hover, the centreline's short rotate arcs -------
    _cpr_mapline_hov = False

    def _cpr_mapline_hint_draw(self) -> None:
        """Draw / clear the arcs (each viewer draws them)."""

    def _cpr_marker_near(self, sx, sy) -> bool:
        """A press here would grab an edit-point marker (each viewer)."""
        return False

    def _cpr_mapline_hover(self, sx, sy, alt: bool = False) -> None:
        """No button down on the short axis: the cursor ON the cyan plane
        line shows the rotate arcs, off it hides them — exactly where a
        left-press turns the line (user 2026-12-01: arcs ⇔ it turns), in the
        press's own order: not while 除外 seeding, not on 側枝候補 without
        Alt, not near an edit point (the press grabs the point), and with
        Measure on (橙) only with Alt."""
        on = bool(getattr(self, "_cpr", None) is not None
                  and not getattr(self, "_cpr_exclude_seeding", False)
                  and not (self._cpr_branch_on() and not alt)
                  and (not getattr(self, "_meas_on", False) or alt)
                  and not self._cpr_marker_near(sx, sy)
                  and self._cpr_mapline_hit(sx, sy))
        if on != bool(self._cpr_mapline_hov):
            self._cpr_mapline_hov = on
            self._cpr_mapline_hint_draw()

    def _cpr_mapline_arcs(self) -> list:
        """The rotate hint as polylines in section mm (du, dv): two short
        double-headed arcs round the line's foot, beside both outer ends of
        the line — the centreline rotate hint's shape. [] = none."""
        if getattr(self, "_cpr", None) is None or not (
                self._cpr_mapline_hov or self._cpr_mapline_prev is not None):
            return []
        segs = self._cpr_map_plane_section_2d()
        if not segs:
            return []
        (ax, ay), (bx, by) = segs[0]
        cx, cy = (ax + bx) / 2.0, (ay + by) / 2.0
        L = math.hypot(bx - ax, by - ay)
        if L < 1e-6:
            return []
        try:
            ps = float(self._cpr_a_half_mm())
        except Exception:                        # noqa: BLE001
            ps = float(self._cpr.get("half", 10.0) or 10.0)
        r = min(0.60 * ps, 0.5 * L)
        base = math.atan2(by - ay, bx - ax)
        span = math.radians(11.0 * 2.0 / 3.0)    # as the centreline's arcs
        steps = 10
        hs = 0.019 * ps * 2.0

        def barbs(tip, nxt):
            tx, ty = tip[0] - nxt[0], tip[1] - nxt[1]
            tl = math.hypot(tx, ty) or 1.0
            tx, ty = tx / tl, ty / tl
            out = []
            for deg in (28.0, -28.0):
                ca, sa = math.cos(math.radians(deg)), math.sin(math.radians(deg))
                qx = (-tx) * ca - (-ty) * sa
                qy = (-tx) * sa + (-ty) * ca
                out.append([tip, (tip[0] + qx * hs, tip[1] + qy * hs)])
            return out
        polys = []
        for side in (0.0, math.pi):
            a0 = base + side
            arc = [(cx + r * math.cos(a0 - span + 2.0 * span * i / steps),
                    cy + r * math.sin(a0 - span + 2.0 * span * i / steps))
                   for i in range(steps + 1)]
            polys.append(arc)
            polys += barbs(arc[-1], arc[-2]) + barbs(arc[0], arc[1])
        return polys

    def _cpr_map_turn(self, dang: float, piv=(0.0, 0.0)) -> bool:
        """Turn the right (long-axis) pane by *dang* rad round the course at
        the current section: its plane holds the section normal (the course)
        and the plane line, turned by *dang* in the section round *piv* (du,
        dv; the line's foot); the pane passes through / is centred there."""
        c = getattr(self, "_cpr", None)
        if c is None or c.get("src") != "B" or not hasattr(self, "_frame"):
            return False
        try:
            o, u, vv, n = (np.asarray(q, float) for q in self._cpr_frame())
            u0, _v0, nb = (np.asarray(q, float) for q in self._axes_for("B"))
        except Exception:                        # noqa: BLE001
            return False
        n = n / (float(np.linalg.norm(n)) or 1.0)
        w2 = np.array([float(nb @ u), float(nb @ vv)])
        s = float(np.hypot(*w2))
        if s < 0.05:
            return False
        lx, ly = -w2[1] / s, w2[0] / s           # along the line (section)
        ca, sa = math.cos(dang), math.sin(dang)
        lx, ly = lx * ca - ly * sa, lx * sa + ly * ca
        L = lx * u + ly * vv
        nb1 = np.cross(n, L)
        nn = float(np.linalg.norm(nb1))
        if nn < 1e-9:
            return False
        nb1 = nb1 / nn
        if float(nb1 @ nb) < 0.0:
            nb1 = -nb1
        u1 = n if float(n @ u0) >= 0.0 else -n
        v1 = np.cross(nb1, u1)
        self._frame["B"] = self._ortho(u1, v1)
        if hasattr(self, "_cross_ang"):
            self._cross_ang["B"] = 0.0
        F = o + float(piv[0]) * u + float(piv[1]) * vv
        self._center = F.copy()
        if hasattr(self, "_cpr_recenter_map_pane"):
            self._cpr_recenter_map_pane("B", F)
        else:
            self._pc["B"] = F.copy()
        for k in ("A", "B"):
            try:
                self._redraw_meas(k)
            except Exception:                    # noqa: BLE001
                pass
        self._refresh()
        return True

    def _cpr_map_plane_lines_2d(self, off_mm: float) -> list:
        """The plane of the right pane shifted *off_mm* along its normal, as
        a segment on the current short-axis section ([] if none)."""
        c = getattr(self, "_cpr", None)
        if c is None or c.get("src") != "B":
            return []
        if (getattr(self, "_vr_on", None) or {}).get("B"):
            return []
        try:
            o, u, vv, n = (np.asarray(x, float) for x in self._cpr_frame())
            nb = np.asarray(self._axes_for("B")[2], float)
            pb = np.asarray(self._pc["B"], float)
        except Exception:                        # noqa: BLE001
            return []
        nb_n = float(np.linalg.norm(nb))
        if nb_n < 1e-9:
            return []
        nb = nb / nb_n
        # the plane's normal projected into the section: across the line
        w2 = np.array([float(nb @ u), float(nb @ vv)])
        s = float(np.hypot(*w2))
        if s < 0.05:                             # (nearly) parallel planes
            return []
        w2 = w2 / s
        d = (float(nb @ (pb - o)) + float(off_mm)) / s   # offset (mm)
        cx, cy = d * w2[0], d * w2[1]
        lx, ly = -w2[1], w2[0]                   # along the line
        half = float(c.get("half", 20.0) or 20.0) * 1.5
        return [[(cx - half * lx, cy - half * ly),
                 (cx + half * lx, cy + half * ly)]]

    # (No low-contrast popup after an auto trace: the edit points in those
    # stretches are already marked on the short axis — the orange-red gap
    # ring — so the shape of the edit points tells the user where to check.)

    #: Fit lumen-snap parameters (contrast CTA): a control point is moved to the
    #: HU-weighted centroid of voxels in [LO, HI] HU within a RADIUS-mm disc of the
    #: vessel's SHORT-AXIS cross-section; if there is NO in-range voxel within the
    #: disc the point is left where it is.
    _CPR_FIT_HU_LO = 200.0
    _CPR_FIT_HU_HI = 700.0
    _CPR_FIT_RADIUS_MM = 2.5

    def _cpr_fit_tangent(self, p3, i):
        """Local vessel tangent at control point i (finite difference of the
        neighbours; the adjacent segment at the ends)."""
        n = len(p3)
        if n < 2:
            return np.array([0.0, 0.0, 1.0])
        if i <= 0:
            d = np.asarray(p3[1], float) - np.asarray(p3[0], float)
        elif i >= n - 1:
            d = np.asarray(p3[-1], float) - np.asarray(p3[-2], float)
        else:
            d = np.asarray(p3[i + 1], float) - np.asarray(p3[i - 1], float)
        nd = float(np.linalg.norm(d))
        return d / nd if nd > 1e-9 else np.array([0.0, 0.0, 1.0])

    def _cpr_snap_ctrl_to_lumen(self, P, tangent):
        """Move control point *P* (world mm) to the HU-weighted centroid of the
        contrast lumen in its SHORT-AXIS cross-section (⟂ *tangent*): sample a
        RADIUS-mm disc, keep voxels in [HU_LO, HU_HI], return their HU-weighted
        centroid — or P unchanged when no in-range voxel is within the disc."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return np.asarray(P, float)
        tn = np.asarray(tangent, float)
        tl = float(np.linalg.norm(tn))
        if tl < 1e-9:
            return np.asarray(P, float)
        tn = tn / tl
        # Two orthonormal in-plane axes ⟂ the tangent.
        ref = np.array([0.0, 0.0, 1.0]) if abs(tn[2]) < 0.9 \
            else np.array([1.0, 0.0, 0.0])
        u = np.cross(tn, ref)
        u /= (np.linalg.norm(u) or 1.0)
        v = np.cross(tn, u)
        sx, sy, sz = self._dims
        zmax, ymax, xmax = vol.shape
        r = float(self._CPR_FIT_RADIUS_MM)
        step = max(0.25, min(sx, sy, sz) * 0.5)
        lo, hi = self._CPR_FIT_HU_LO, self._CPR_FIT_HU_HI
        P0 = np.asarray(P, float)
        acc = np.zeros(3)
        wsum = 0.0
        a = -r
        while a <= r + 1e-9:
            b = -r
            while b <= r + 1e-9:
                if a * a + b * b <= r * r:
                    Q = P0 + a * u + b * v
                    vx = int(round(Q[0] / sx))
                    vy = int(round(Q[1] / sy))
                    vz = int(round(Q[2] / sz))
                    if 0 <= vz < zmax and 0 <= vy < ymax and 0 <= vx < xmax:
                        huv = float(vol[vz, vy, vx])
                        if lo <= huv <= hi:
                            acc += huv * Q
                            wsum += huv
                b += step
            a += step
        if wsum <= 1e-9:                 # no contrast lumen within the disc
            return P0
        return acc / wsum

    def _cpr_fit(self):
        """Fit: snap EVERY editable control point to the contrast-lumen centre in
        its short-axis cross-section (HU 200–700, 2.5 mm radius; a point with no
        in-range voxel is left alone), then rebuild the short-axis centreline from
        the snapped points KEEPING the display state (rotation / flip / reverse /
        FOV / arc-length position). Shared by both viewers."""
        from PyQt6.QtWidgets import QMessageBox
        c = self._cpr
        if c is None:
            QMessageBox.information(self, t("Short-axis"),
                                   t("短軸(CPR)を作成してからFitしてください。"))
            return
        src, mi = c.get("src"), c.get("src_mi")
        if (src not in ("A", "B") or mi is None
                or not (0 <= mi < len(self._measures.get(src, [])))):
            QMessageBox.information(self, t("Short-axis"),
                                   t("中心線トレースが見つかりません。"))
            return
        m = self._measures[src][mi]
        p3 = m.get("pts3d")
        if not p3 or len(p3) < 2:
            QMessageBox.information(self, t("Short-axis"),
                                   t("中心線の点が不足しています。"))
            return
        # Snap every control point to the lumen centre in its cross-section.
        p3f = [np.asarray(q, float) for q in p3]
        snapped = [self._cpr_snap_ctrl_to_lumen(P, self._cpr_fit_tangent(p3f, i))
                   for i, P in enumerate(p3f)]
        m["pts3d"] = [list(map(float, q)) for q in snapped]
        m["pts"] = [self._world3d_to_out(src, q) for q in snapped]
        old_n = c["cl"].n
        frac = (c["idx"] / (old_n - 1)) if old_n > 1 else 0.0
        saved = {"T": np.asarray(c["T"], float).copy(),
                 "rot": float(c.get("rot", 0.0)),
                 "reversed": bool(c.get("reversed", False)),
                 "half": float(c.get("half", 25.0)),
                 "ref_up": np.asarray(c.get("ref_up", (0.0, 0.0, 1.0)), float)}
        # Rebuild from the edited trace (resets the display state), then restore.
        self._enter_cpr(src, mi, ref_up=saved["ref_up"])
        c2 = self._cpr
        if c2 is None:
            return
        c2["T"] = saved["T"]
        c2["rot"] = saved["rot"]
        c2["reversed"] = saved["reversed"]
        c2["half"] = saved["half"]
        n2 = c2["cl"].n
        c2["idx"] = int(min(max(round(frac * (n2 - 1)), 0), n2 - 1))
        self._cpr_apply_xform()          # rebuild u,v from u0,v0 + T + rot
        self._cpr_sync_bar()
        self._refresh(reset_cam=True)

    def _cpr_frame(self):
        """(origin, u, v, tangent) of the current cross-section."""
        c = self._cpr
        i = c["idx"]
        return (np.asarray(c["cl"].points[i], float), c["u"][i], c["v"][i],
                np.asarray(c["cl"].tangents[i], float))

    # ---- edit-point (control-point) navigation & editing -----------------
    def _cpr_ctrl_indices(self):
        """Dense-centreline index of EACH control point, aligned to the trace's
        pts3d. Cached on _cpr; invalidated on rebuild/Fit so it always matches
        the current centreline. Empty when there's no short-axis."""
        c = self._cpr
        if c is None:
            return []
        p3 = self._cpr_ctrl_pts3d()
        n = len(p3) if p3 else 0
        cached = c.get("_ctrl_idx")
        # Use the cache only when it still matches the control-point COUNT — an
        # edit/move that changed pts3d without invalidating it would otherwise
        # leave a too-long cache (→ IndexError on p3[k]).
        if cached is not None and len(cached) == n:
            return cached
        out = []
        if p3:
            pts = np.asarray(c["cl"].points, float)
            for P in p3:
                out.append(int(np.argmin(
                    np.linalg.norm(pts - np.asarray(P, float), axis=1))))
        c["_ctrl_idx"] = out
        return out

    def _cpr_at_ctrl(self):
        """Index (into pts3d) of the control point the CURRENT cross-section sits
        exactly on, or None between control points (an interpolated section)."""
        c = self._cpr
        if c is None:
            return None
        cur = c["idx"]
        for k, di in enumerate(self._cpr_ctrl_indices()):
            if di == cur:
                return k
        return None

    def _cpr_jump_ctrl(self, direction: int) -> None:
        """Alt+F / Alt+A in the short-axis: move the cross-section to the NEXT /
        PREVIOUS control (edit) point so it can be adjusted."""
        c = self._cpr
        if c is None:
            return
        idxs = sorted(set(self._cpr_ctrl_indices()))
        if not idxs:
            return
        cur = c["idx"]
        if direction > 0:
            nxt = next((i for i in idxs if i > cur), idxs[-1])
        else:
            nxt = next((i for i in reversed(idxs) if i < cur), idxs[0])
        c["idx"] = int(nxt)
        self._cpr_sync_bar()
        self._cpr_center_map_on_current()        # map pane follows the edit point
        self._refresh()

    def _cpr_jump_ctrl_end(self, to_last: bool) -> None:
        """|◀ / ▶| : jump the cross-section to the FIRST (一番手前 / proximal) or
        LAST (一番奥 / distal) control (edit) point in one click."""
        c = self._cpr
        if c is None:
            return
        idxs = sorted(set(self._cpr_ctrl_indices()))
        if not idxs:
            return
        c["idx"] = int(idxs[-1] if to_last else idxs[0])
        self._cpr_sync_bar()
        self._cpr_center_map_on_current()        # map pane follows the edit point
        self._refresh()

    # The ◀ ▶ / |◀ ▶| buttons (and A / F / Shift+A / Shift+F) move along the
    # SEEK BAR as drawn: ◀ = leftwards. After Reverse (distal→proximal, IVUS
    # pull-back) the bar runs backwards along the vessel, so the anatomical
    # direction is flipped for them.
    def _cpr_bar_flipped(self) -> bool:
        c = self._cpr
        return bool(c is not None and c.get("reversed"))

    def _cpr_bar_step_ctrl(self, direction: int) -> None:
        """Step to the edit point to the LEFT (-1) / RIGHT (+1) on the seek bar."""
        self._cpr_jump_ctrl(-direction if self._cpr_bar_flipped() else direction)

    def _cpr_bar_ctrl_end(self, right: bool) -> None:
        """Jump to the LEFTMOST (False) / RIGHTMOST (True) edit point on the bar."""
        self._cpr_jump_ctrl_end((not right) if self._cpr_bar_flipped() else right)

    def _cpr_arrow_step(self, direction: str) -> bool:
        """← / → while a short-axis is open: the seek bar one step left /
        right = one section along the centreline (user 2026-12-01; a fast
        move is a drag). True when claimed (the arrow's tool action is
        skipped); ↑ / ↓ and no short-axis → False."""
        if self._cpr is None or direction not in ("left", "right"):
            return False
        sl = getattr(self, "_cpr_slider", None)
        if sl is None:
            return False
        sl.setValue(int(sl.value()) + (1 if direction == "right" else -1))
        return True

    def cpr_key_nav(self, where: str) -> bool:
        """Shell nav keys while a CPR short-axis is open: A / F step the PREVIOUS /
        NEXT edit point, Shift+A / Shift+F jump to the FIRST / LAST — instead of
        changing the series. *where* ∈ prev/next/first/last. Returns True if claimed
        (i.e. a CPR is open), so the shell skips series navigation."""
        if self._cpr is None:
            return False
        if where == "prev":
            self._cpr_bar_step_ctrl(-1)
        elif where == "next":
            self._cpr_bar_step_ctrl(+1)
        elif where == "first":
            self._cpr_bar_ctrl_end(False)
        elif where == "last":
            self._cpr_bar_ctrl_end(True)
        else:
            return False
        return True

    def _cpr_center_map_on_current(self) -> None:
        """Pan the MAP (long-axis) pane so the CURRENT control/scroll point sits at
        the view centre — so stepping edit points moves BOTH panes (short-axis +
        map), making the selected point obvious. Per-viewer camera recentre is done
        by _cpr_recenter_map_pane (VTK / pygfx); no-op if the map pane is unknown."""
        c = self._cpr
        if c is None:
            return
        mapkey = c.get("src")
        if mapkey not in ("A", "B") or mapkey == "A":
            return                                # map is pane B; A = cross-section
        pts = getattr(c.get("cl"), "points", None)
        if pts is None or len(pts) == 0:
            return
        i = int(min(max(int(c["idx"]), 0), len(pts) - 1))
        P = np.asarray(pts[i], float)
        k = self._cpr_at_ctrl()               # on an edit point: exactly it
        p3 = self._cpr_ctrl_pts3d() if k is not None else None
        if p3 and 0 <= k < len(p3):
            P = np.asarray(p3[k], float)
        # the crossing (the yellow crosshair centre) on the point too, so the
        # selected edit point is the centre of the right pane as well (user
        # 2026-11-25)
        self._center = P.copy()
        if hasattr(self, "_cpr_recenter_map_pane"):
            self._cpr_recenter_map_pane(mapkey, P)

    def _style_measure_btn(self, on: bool) -> None:
        """Make the Measure toolbar button unmistakable while ON — the interaction
        model changes (view ops then need Alt), so plain blue isn't enough. ON =
        bold white on amber with a border and a label that spells out the Alt
        change; OFF restores the plain look. Shared by both viewers (VTK + pygfx)."""
        b = getattr(self, "_meas_btn", None)
        if b is None:
            return
        if on:
            b.setText(t("📏 計測中（視点操作は Alt）"))
            b.setStyleSheet(
                "QPushButton{background:#ff8c00;color:white;font-weight:bold;"
                "border:2px solid #b35900;border-radius:4px;padding:2px 10px;}")
        else:
            b.setText("📏 Measure")
            b.setStyleSheet(
                "QPushButton:checked{background:#1f77b4;color:white;}")

    def _cpr_set_ctrl(self, m, src, p3) -> None:
        """Write a new control-point list back onto the trace measure (both the
        3-D points and their 2-D projection on the src/map pane)."""
        m["pts3d"] = [list(map(float, np.asarray(q, float))) for q in p3]
        m["pts"] = [self._world3d_to_out(src, np.asarray(q, float)) for q in p3]

    def _cpr_edit_rebuild(self) -> None:
        """Rebuild after an Add/Delete, re-mapping the scroll index by arc-length
        fraction so the view stays at ~the same place along the vessel (P2)."""
        c = self._cpr
        old_n = c["cl"].n
        frac = (c["idx"] / (old_n - 1)) if old_n > 1 else 0.0
        self._cpr_rebuild()
        n2 = self._cpr["cl"].n
        self._cpr["idx"] = int(min(max(round(frac * (n2 - 1)), 0), n2 - 1))
        self._cpr_sync_bar()
        self._refresh()

    def _cpr_add_ctrl_at(self, P) -> None:
        """Insert a new control (edit) point at 3-D world point *P*, keeping the
        proximal→distal order, then rebuild. Used by the cross-section right-click
        Add Point (long-axis edits are made by adding points)."""
        c = self._cpr
        if c is None:
            return
        if self._cpr_at_ctrl() is not None:     # on an edit point: nothing to add
            return
        src, mi = c.get("src"), c.get("src_mi")
        if src not in ("A", "B") or mi is None \
                or not (0 <= mi < len(self._measures.get(src, []))):
            return
        m = self._measures[src][mi]
        p3 = [np.asarray(q, float) for q in (m.get("pts3d") or [])]
        if len(p3) < 2:
            return
        # Insert just after the control points that precede the current section.
        ci = self._cpr_ctrl_indices()
        k = int(min(max(sum(1 for di in ci if di <= c["idx"]), 1), len(p3)))
        p3.insert(k, np.asarray(P, float))
        self._cpr_set_ctrl(m, src, p3)
        self._cpr_rebuild()
        idxs = self._cpr_ctrl_indices()            # land ON the new point (edit)
        if 0 <= k < len(idxs):
            self._cpr["idx"] = int(idxs[k])
            self._cpr_sync_bar()
            self._refresh()

    # ---- 選択を解除 (Deselect): leave the edit of a CPR line ------------------
    def _cpr_desel_light_ok(self, which, mi) -> bool:
        """A CPR line showing ALL its edit points with no short-axis open on it
        (e.g. just set / saved, Draw still on) — Deselect hides them (user
        2026-11-26: turning Draw off was the only way out)."""
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return False
        if not isinstance(m, dict) or m.get("type") != "polyline":
            return False
        if self._cpr is not None and self._cpr_is_src(which, mi):
            return False                     # the full (short-axis) Deselect
        cpr_line = bool(m.get("_cpr_src")) or self._cpr_is_cpr_line(m)
        return (cpr_line and bool(getattr(self, "_meas_on", False))
                and not m.get("_cpr_desel"))

    def _cpr_edit_deselect_add(self, menu, which, mi):
        """Put 「選択を解除 (Deselect)」 at the TOP of the right-click menu of the
        CPR line being edited (its short-axis is open) — or of a CPR line that
        shows all its edit points without a short-axis. Returns the action or
        None."""
        if not ((self._cpr is not None and self._cpr_is_src(which, mi))
                or self._cpr_desel_light_ok(which, mi)):
            return None
        from PyQt6.QtGui import QAction
        a = QAction(t("選択を解除 (Deselect)"), menu)
        acts = menu.actions()
        if acts:
            menu.insertAction(acts[0], a)
            menu.insertSeparator(acts[0])
        else:
            menu.addAction(a)
        return a

    def _cpr_edit_deselect(self, which=None, mi=None) -> bool:
        """Leave the edit of the CPR line now open in the short-axis. A Coronary
        Tree vessel goes straight back to its tree line (white before connect,
        its territory's branch colour after) — the editing copy is dropped and
        the tree overlay is pushed AT ONCE, so the line never vanishes. Unsaved
        changes are confirmed first. A line not in the tree yet stays as it is
        (kept for Save). Draw is armed again for the next line. False =
        cancelled / nothing to leave. *which* / *mi*: the right-clicked line —
        one with no short-axis open only drops its edit points (marked
        _cpr_desel until it is edited again)."""
        if which is not None and mi is not None \
                and self._cpr_desel_light_ok(which, mi):
            self._measures[which][mi]["_cpr_desel"] = True
            self._cpr_sel = set()
            self._redraw_meas(which)
            return True
        c = self._cpr
        m = self._cpr_src_measure()
        if c is None or m is None:
            return False
        vid = getattr(self, "_coro_edit_vid", "") or ""
        if vid:
            orig = m.get("_cpr_orig_ctrl")
            if orig is not None and not self._cpr_same_ctrl(m.get("pts3d"), orig):
                from PyQt6.QtWidgets import QMessageBox
                r = QMessageBox.question(
                    self.window(), t("Coronary Tree"),
                    t("編集中の変更は保存されていません。変更を破棄して編集を終了しますか？"))
                if r != QMessageBox.StandardButton.Yes:
                    return False
            if hasattr(self, "_view_snapshot"):
                self._cpr_prev_view = self._view_snapshot()
            self._exit_cpr(keep_view=True)
            for k in ("A", "B"):
                lst = self._measures.get(k, [])
                for i in range(len(lst) - 1, -1, -1):
                    if lst[i] is m:
                        del lst[i]
            pk = getattr(self, "_cpr_parked", None)
            if pk and pk.get("m") is m:
                self._cpr_parked = None
        self._coronary_mpr_pending = False
        self._coronary_draw()          # leaves a non-tree line's short-axis (parked)
        sel_cb = getattr(self, "_coro_select_cb", None)
        if sel_cb is not None:
            try:
                sel_cb("")             # nothing stays highlighted
            except Exception:                    # noqa: BLE001
                pass
        shell = self.window() if hasattr(self, "window") else None
        if shell is not None and hasattr(shell, "coronary_overlay_refresh"):
            try:
                shell.coronary_overlay_refresh()   # the tree line is back now
            except Exception:                    # noqa: BLE001
                pass
        self._cpr_vr_saved_cache = None
        for k in ("A", "B"):
            self._redraw_meas(k)
        if hasattr(self, "_cpr_vr_line_update") and self._cpr_vr_active():
            try:
                self._cpr_vr_line_update()
            except Exception:                    # noqa: BLE001
                pass
        return True

    def _cpr_delete_ctrl_near(self) -> None:
        """Delete the control (edit) point the current cross-section sits ON,
        keeping AT LEAST TWO (a centreline needs two), then rebuild. Between
        edit points (an interpolated section) nothing is deleted."""
        from PyQt6.QtWidgets import QMessageBox
        c = self._cpr
        if c is None:
            return
        k_on = self._cpr_at_ctrl()
        if k_on is None:                  # not on an edit point → no delete
            return
        src, mi = c.get("src"), c.get("src_mi")
        if src not in ("A", "B") or mi is None \
                or not (0 <= mi < len(self._measures.get(src, []))):
            return
        m = self._measures[src][mi]
        p3 = [np.asarray(q, float) for q in (m.get("pts3d") or [])]
        if len(p3) <= 2:
            QMessageBox.information(
                self, t("Short-axis"),
                t("At least 2 edit points are required "
                  "(cannot delete any more)."))
            return
        k = int(k_on)
        if not (0 <= k < len(p3)):
            return
        gone = np.asarray(p3[k], float)
        del p3[k]
        self._cpr_set_ctrl(m, src, p3)
        self._cpr_edit_rebuild()
        self._cpr_goto_nearest_ctrl(gone)

    def _cpr_goto_nearest_ctrl(self, P) -> None:
        """Move the short-axis section (and the map pane's point) to the edit
        point nearest — along the vessel — to 3-D point *P* (e.g. the point just
        deleted)."""
        c = self._cpr
        if c is None:
            return
        idxs = self._cpr_ctrl_indices()
        if not idxs:
            return
        pts = np.asarray(c["cl"].points, float)
        at = int(np.argmin(np.linalg.norm(pts - np.asarray(P, float), axis=1)))
        c["idx"] = int(min(idxs, key=lambda i: abs(int(i) - at)))
        self._cpr_sync_bar()
        self._cpr_center_map_on_current()        # long-axis point follows
        self._refresh()
        try:
            self.cpr_index_changed.emit(self._cpr_disp(c["idx"]))
        except Exception:                        # noqa: BLE001
            pass

    # ---- MAP-pane edit points: click → show its section, Shift+drag select,
    #      bulk Delete / Fit / Smooth (shared by both viewers) ----------------
    def _cpr_src_measure(self):
        """The active CPR's source trace measure on the map pane, or None."""
        c = self._cpr
        if c is None:
            return None
        src, mi = c.get("src"), c.get("src_mi")
        if src not in ("A", "B") or mi is None \
                or not (0 <= mi < len(self._measures.get(src, []))):
            return None
        return self._measures[src][mi]

    def _cpr_is_src(self, which, mi) -> bool:
        c = self._cpr
        return (c is not None and which == c.get("src")
                and mi == c.get("src_mi"))

    def _cpr_map_edit_ok(self, which) -> bool:
        """Map-pane bulk editing is live: a CPR is open, *which* is its map
        (long-axis) pane, Measure is ON (handles shown) with no draw type."""
        c = self._cpr
        return (c is not None and which == c.get("src") and which != "A"
                and bool(getattr(self, "_meas_on", False))
                and not getattr(self, "_meas_type", None)
                and getattr(self, "_mode", "3D") == "3D"
                and self._cpr_src_measure() is not None)

    # ---- the long-axis image kept as shown across 編集 (user 2026-12-21:
    # 「画像位置・角度・表示内容は変えない」): the CPR rows appearing shrink
    # the pane, which rescaled / shifted the picture. A snapshot of where a
    # few points of the pane's plane are on the SCREEN, then — after the
    # layout settled — the zoom and pan put them back (viewer hooks
    # _map_scale_get / _map_scale_set / _map_shift_out).
    def _map_keep_snap(self, key):
        try:
            cv = self.pane[key].canvas
            if not cv.isVisible() or cv.height() <= 0:
                return None
            u, v, _n = self._axes_for(key)
            pc = np.asarray(self._pc[key], float).copy()
            P = [pc, pc + 10.0 * np.asarray(u, float),
                 pc + 10.0 * np.asarray(v, float)]
            g = [self._map_global(key, X) for X in P]
            if any(x is None for x in g):
                return None
            return {"key": key, "h": int(cv.height()), "P": P, "g": g,
                    "frame": [np.asarray(a, float).copy()
                              for a in self._frame[key]], "pc": pc}
        except Exception:                                # noqa: BLE001
            return None

    def _map_global(self, key, X):
        from PyQt6.QtCore import QPoint
        try:
            sx, sy = self._cpr_screen_xy(key, self._world3d_to_out(key, X))
            gp = self.pane[key].canvas.mapToGlobal(QPoint(0, 0))
            return np.array([gp.x() + float(sx), gp.y() + float(sy)])
        except Exception:                                # noqa: BLE001
            return None

    def _map_keep_restore(self, snap) -> bool:
        """Put pane snap["key"]'s picture back where it was on the screen
        (same plane only). True when the view was corrected."""
        if not snap:
            return False
        key = snap["key"]
        try:
            same = (all(np.allclose(a, b, atol=1e-6) for a, b in
                        zip(snap["frame"], self._frame[key]))
                    and np.allclose(snap["pc"], self._pc[key], atol=1e-6))
            cv = self.pane[key].canvas
            if not same or cv.height() <= 0:
                return False
            done = False
            h1 = int(cv.height())
            if h1 != snap["h"]:                  # the same mm per pixel
                ps = float(self._map_scale_get(key))
                self._map_scale_set(key, ps * h1 / float(snap["h"]))
                done = True
            for _ in range(2):                   # the same place
                now = [self._map_global(key, X) for X in snap["P"]]
                if any(x is None for x in now):
                    break
                d = np.asarray(snap["g"][0]) - now[0]
                if float(np.hypot(*d)) < 0.5:
                    break
                J = np.column_stack([(now[1] - now[0]) / 10.0,
                                     (now[2] - now[0]) / 10.0])
                if abs(float(np.linalg.det(J))) < 1e-9:
                    break
                self._map_shift_out(key, -np.linalg.solve(J, d))
                done = True
            if done:
                self._refresh()
            return done
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return False

    def _cpr_pick_end_near_view(self) -> bool:
        """編集 opened (user 2026-12-21): the selected point (green) is the
        line's first or last edit point — the one nearer the centre of the
        long-axis pane as it is shown; the image is NOT moved (no pan,
        angle or content change — only the short axis shows that point).
        True when set."""
        c = self._cpr
        if c is None:
            return False
        p3 = self._cpr_ctrl_pts3d() or []
        idxs = self._cpr_ctrl_indices()
        if not p3 or len(idxs) != len(p3):
            return False
        which = c.get("src") or "B"
        try:
            cv = self.pane[which].canvas
            cx, cy = 0.5 * float(cv.width()), 0.5 * float(cv.height())
        except Exception:                                # noqa: BLE001
            return False
        best = None
        for k in (0, len(p3) - 1):
            try:
                q = self._world3d_to_out(which, np.asarray(p3[k], float))
                sx, sy = self._cpr_screen_xy(which, q)
            except Exception:                            # noqa: BLE001
                continue
            d = math.hypot(float(sx) - cx, float(sy) - cy)
            if best is None or d < best[0]:
                best = (d, k)
        if best is None:
            return False
        c["idx"] = int(idxs[best[1]])
        self._cpr_sync_bar()
        self._refresh()
        try:
            self.cpr_index_changed.emit(self._cpr_disp(c["idx"]))
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _cpr_goto_ctrl(self, k) -> None:
        """Show control point *k*'s short-axis section in the left pane (a
        click on that edit point on the map pane — no ◀ ▶ stepping needed).
        The map is NOT panned, so the point stays under the cursor."""
        c = self._cpr
        if c is None:
            return
        idxs = self._cpr_ctrl_indices()
        if not (0 <= k < len(idxs)):
            return
        if c["idx"] != int(idxs[k]):
            c["idx"] = int(idxs[k])
            self._cpr_sync_bar()
            self._refresh()
            try:
                self.cpr_index_changed.emit(self._cpr_disp(c["idx"]))
            except Exception:                            # noqa: BLE001
                pass

    def _cpr_map_point_moved(self, k) -> None:
        """A map-pane drag of edit point *k* finished: rebuild the centreline
        from the edited points and land the short-axis ON that point."""
        if self._cpr is None:
            return
        self._cpr_rebuild()
        self._cpr_goto_ctrl(k)

    def _cpr_map_added_point(self, which, sx, sy) -> None:
        """A map-pane 'Add point' on the CPR line: rebuild, then show the new
        point's section (the edit point nearest the click)."""
        if self._cpr is None:
            return
        self._cpr_rebuild()
        m = self._cpr_src_measure()
        if m is None:
            return
        best, bk = float("inf"), None
        for k, q in enumerate(m.get("pts") or []):
            qx, qy = self._cpr_screen_xy(which, q)
            d = math.hypot(qx - sx, qy - sy)
            if d < best:
                best, bk = d, k
        if bk is not None:
            self._cpr_goto_ctrl(bk)

    def _cpr_screen_xy(self, which, q):
        """Screen px of output-plane point *q* on pane *which* (either viewer)."""
        f = getattr(self, "_world_to_screen", None) or self._world_to_qt
        return f(which, q[0], q[1])

    def _cpr_sel_get(self):
        """Selected map edit-point indices, dropped if the point count changed
        since they were picked (an Add/Delete/rebuild elsewhere)."""
        sel = getattr(self, "_cpr_sel", None) or set()
        m = self._cpr_src_measure()
        n = len(m.get("pts3d") or []) if m is not None else 0
        if not sel or n != getattr(self, "_cpr_sel_n", -1):
            self._cpr_sel = set()
            return set()
        return {k for k in sel if 0 <= k < n}

    def _cpr_sel_set(self, sel) -> None:
        m = self._cpr_src_measure()
        self._cpr_sel = set(sel)
        self._cpr_sel_n = len(m.get("pts3d") or []) if m is not None else 0

    def _cpr_sel_clear(self) -> bool:
        """Clear the selection; True if there was one (caller redraws)."""
        had = bool(getattr(self, "_cpr_sel", None))
        self._cpr_sel = set()
        if had and self._cpr is not None:
            self._redraw_geom(self._cpr.get("src"))
        return had

    def _cpr_band_start(self, which, sx, sy, ends: bool = False) -> None:
        """Shift+drag start: a freehand POLYGON (lasso) is drawn while
        dragging (user 2026-11-26 — was a rectangle). *ends*: select tree
        line ENDS (for connect) instead of the open line's edit points."""
        self._cpr_band = [which, [(float(sx), float(sy))]]
        self._cpr_band_ends = bool(ends)

    def _cpr_band_move(self, sx, sy) -> None:
        b = getattr(self, "_cpr_band", None)
        if b is None:
            return
        q = (float(sx), float(sy))
        lx, ly = b[1][-1]
        if math.hypot(q[0] - lx, q[1] - ly) < 2.0:
            return                               # thin the lasso path
        b[1].append(q)
        self._redraw_geom(b[0])

    @staticmethod
    def _cpr_band_click(path) -> bool:
        """A Shift+CLICK (no real drag): the path stays within 4 px."""
        x0, y0 = path[0]
        return all(abs(x - x0) < 4 and abs(y - y0) < 4 for x, y in path)

    @staticmethod
    def _cpr_in_poly(path, x, y) -> bool:
        """(x, y) inside the closed polygon *path* (even-odd rule)."""
        n = len(path)
        if n < 3:
            return False
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = path[i]
            xj, yj = path[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside

    def _cpr_band_end(self) -> None:
        """Shift+drag released: select the edit points inside the polygon
        (replacing the selection). A Shift+CLICK (no real drag) toggles the
        single point under the cursor instead."""
        b = getattr(self, "_cpr_band", None)
        self._cpr_band = None
        if b is None:
            return
        which, path = b
        click = self._cpr_band_click(path)
        x1, y1 = path[-1]
        if getattr(self, "_cpr_band_ends", False):
            self._cpr_band_ends = False
            if click:
                self._coro_ends_select(which, click=(x1, y1), toggle=True)
            else:
                self._coro_ends_select(
                    which, inside=lambda x, y: self._cpr_in_poly(path, x, y))
            for k in ("A", "B"):
                self._redraw_geom(k)
            return
        m = self._cpr_src_measure()
        if m is None:
            self._redraw_geom(which)
            return
        pts = m.get("pts") or []
        sel = set(self._cpr_sel_get())
        if click:
            best, bk = 12.0, None
            for k, q in enumerate(pts):
                qx, qy = self._cpr_screen_xy(which, q)
                d = math.hypot(qx - x1, qy - y1)
                if d < best:
                    best, bk = d, k
            if bk is not None:
                sel ^= {bk}
        else:
            sel = set()
            for k, q in enumerate(pts):
                qx, qy = self._cpr_screen_xy(which, q)
                if self._cpr_in_poly(path, qx, qy):
                    sel.add(k)
        self._cpr_sel_set(sel)
        self._redraw_geom(which)

    def _cpr_band_world_rect(self, key):
        """The lasso polygon as a closed output-plane polyline on pane *key*
        (for drawing), or None."""
        b = getattr(self, "_cpr_band", None)
        if b is None or b[0] != key or len(b[1]) < 2:
            return None
        cs = list(b[1]) + [b[1][0]]
        return [tuple(self._disp_to_world(key, x, y)) for x, y in cs]

    #: Edit points in a low-contrast stretch of an AutoTrace (stenosis /
    #: occlusion / calcium?): an orange-red ring until the point is moved.
    _CPR_GAP_RGB = (255, 90, 40)

    @staticmethod
    def _cpr_gap_idx(m, p3=None, tol_mm: float = 0.05) -> list:
        """Indices of *m*'s edit points (or of *p3*) that are still gap points
        (at a stored gap position — a moved point is no longer one)."""
        gp = (m or {}).get("_cpr_gap_pts") or []
        p3 = (m or {}).get("pts3d") if p3 is None else p3
        if not gp or not p3:
            return []
        try:
            G = np.asarray(gp, float).reshape(-1, 3)
            P = np.asarray(p3, float).reshape(-1, 3)
        except (TypeError, ValueError):
            return []
        d = np.abs(P[:, None, :] - G[None, :, :]).max(axis=2)
        return [int(k) for k in np.nonzero((d <= tol_mm).any(axis=1))[0]]

    def _cpr_gap_pts_left(self, m, ctrl=None) -> list:
        """The gap points still unmoved on the saved line (for .cpr.json)."""
        p3 = ctrl if ctrl is not None else m.get("pts3d")
        idx = self._cpr_gap_idx(m, p3)
        return [list(map(float, np.asarray(p3[k], float))) for k in idx]

    def _cpr_gap_world_pts(self, key):
        """Output-plane positions of the gap edit points on the CPR map pane."""
        c = self._cpr
        if c is None or key != c.get("src"):
            return []
        m = self._cpr_src_measure()
        if m is None:
            return []
        pts = m.get("pts") or []
        return [pts[k] for k in self._cpr_gap_idx(m) if k < len(pts)]

    def _cpr_at_gap(self) -> bool:
        """The short-axis sits on an edit point that is a gap point."""
        if self._cpr is None:
            return False
        k = self._cpr_at_ctrl()
        m = self._cpr_src_measure()
        return k is not None and m is not None and k in self._cpr_gap_idx(m)

    def _cpr_sel_world_pts(self, key):
        """Output-plane positions of the selected edit points on pane *key*
        (+ the selected tree line ends, drawn the same way)."""
        ends = self._coro_end_sel_world_pts(key)
        c = self._cpr
        if c is None or key != c.get("src"):
            return ends
        m = self._cpr_src_measure()
        sel = self._cpr_sel_get()
        if m is None or not sel:
            return ends
        pts = m.get("pts") or []
        return [pts[k] for k in sorted(sel) if k < len(pts)] + ends

    @staticmethod
    def _cpr_smooth_pts(p3, sel, iters: int = 3, lam: float = 0.5):
        """Smooth the selected control points: each moves *lam* of the way to
        its neighbours' chord (at its own arc fraction, so points slide toward
        a straighter course rather than along it). Unselected points and the
        two vessel ends stay fixed, so the section blends into its neighbours."""
        P = np.array([np.asarray(q, float) for q in p3])
        n = len(P)
        idx = sorted(k for k in sel if 0 < k < n - 1)
        for _ in range(int(iters)):
            Q = P.copy()
            for k in idx:
                a, b = P[k - 1], P[k + 1]
                d1 = float(np.linalg.norm(P[k] - a))
                d2 = float(np.linalg.norm(b - P[k]))
                f = d1 / (d1 + d2) if (d1 + d2) > 1e-9 else 0.5
                Q[k] = P[k] + lam * ((a + f * (b - a)) - P[k])
            P = Q
        return [P[k] for k in range(n)]

    def _cpr_sel_apply(self, op: str) -> None:
        """Bulk edit of the selected map edit points — 'delete' / 'fit' (snap
        to the contrast-lumen centre) / 'smooth' — as ONE Ctrl+Z step, then
        rebuild the short-axis (display state kept)."""
        from PyQt6.QtWidgets import QMessageBox
        c = self._cpr
        m = self._cpr_src_measure()
        sel = self._cpr_sel_get()
        if c is None or m is None or not sel:
            return
        src = c["src"]
        p3 = [np.asarray(q, float) for q in (m.get("pts3d") or [])]
        n = len(p3)
        before = self._meas_pane_snap(src)
        keep_sel = True
        if op == "delete":
            new = [q for k, q in enumerate(p3) if k not in sel]
            if len(new) < 2:
                QMessageBox.information(
                    self, t("Short-axis"),
                    t("At least 2 edit points are required "
                      "(cannot delete any more)."))
                return
            keep_sel = False
        elif op == "fit":
            new = list(p3)
            for k in sel:
                new[k] = self._cpr_snap_ctrl_to_lumen(
                    p3[k], self._cpr_fit_tangent(p3, k))
        elif op == "smooth":
            new = self._cpr_smooth_pts(p3, sel)
        else:
            return
        self._cpr_set_ctrl(m, src, new)
        self._cpr_edit_rebuild()
        if keep_sel and len(new) == n:
            self._cpr_sel_set(sel)          # keep it: Smooth / Fit can repeat
        else:
            self._cpr_sel = set()
        self._meas_record(src, before)
        self._redraw_meas(src)

    def _cpr_sel_menu(self, which, sx, sy) -> None:
        """Right-click on the map pane while edit points are selected."""
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QMenu
        sel = self._cpr_sel_get()
        if not sel:
            return
        menu = QMenu(self)
        a_del = menu.addAction(t("選択した編集点を削除 ({n}点)", n=len(sel)))
        a_fit = menu.addAction(t("選択した編集点を内腔中心へ補正 (Fit)"))
        a_smo = menu.addAction(t("選択区間をスムージング"))
        menu.addSeparator()
        a_clr = menu.addAction(t("選択解除"))
        chosen = menu.exec(self.pane[which].canvas.mapToGlobal(
            QPoint(int(sx), int(sy))))
        if hasattr(self, "_reset_pointer_state"):
            self._reset_pointer_state()
        if chosen is a_del:
            self._cpr_sel_apply("delete")
        elif chosen is a_fit:
            self._cpr_sel_apply("fit")
        elif chosen is a_smo:
            self._cpr_sel_apply("smooth")
        elif chosen is a_clr:
            self._cpr_sel_clear()

    # ---- CoronaryTree line ENDS: Shift / Polygon select → connect ----------
    # (user 2026-11-18) Shift+click an end of a drawn tree line (toggle),
    # Shift+drag a rectangle, or draw a Polygon around ends; a right-click
    # with two ends selected offers 「connect」 (two lines → one).
    _CORO_END_PX = 12.0

    def _coro_click_busy(self):
        """What is under way that a left click belongs to (a short reason),
        or None — then a click on a Coronary Tree line may select it.
        User 2026-12-21: while setting a CPR line a click near an existing
        line selected that line (orange); a click there is the job's own."""
        def g(name, default=None):
            return getattr(self, name, default)
        if g("_coronary_mode", False):
            return "coronary"                    # the CPR-line row (Draw …)
        if g("_coronary_mpr_pending", False) or g("_coro_manual_live", False):
            return "draw"                        # ManualTrack / Draw armed
        if g("_draft") is not None:
            return "draft"                       # a line being clicked
        if g("_seed_state") is not None:
            return "autotrack"                   # AutoTrack points / confirm
        try:
            if self._end_add_picking():
                return "end_add"                 # 端点の追加: the end chosen
        except Exception:                                # noqa: BLE001
            pass
        if g("_cpr") is not None:
            return "cpr"                         # a line open (編集 / short axis)
        if g("_cpr_at_pending") is not None or g("_cpr_fork_marks"):
            return "auto_track"                  # Auto-Track stopped / a fork
        if g("_meas_on", False) and g("_meas_type"):
            return "measure"                     # a Measure tool armed
        if g("_coro_target_mode", False):
            return "target"                      # Territory: setting a target
        if (g("_lv_valve_edit") is not None
                or g("_center_angle_target") is not None
                or g("_lv_apex_drag") is not None):
            return "lv"
        return None

    def _coro_click_select_ok(self) -> bool:
        """A left click on a Coronary Tree line selects it (orange) — only
        when no other job is under way (_coro_click_busy)."""
        return self._coro_click_busy() is None

    def _coro_work_on(self) -> bool:
        """CoronaryTree work: the CPR session or CoronaryTreeモード."""
        if getattr(self, "_coronary_mode", False):
            return True
        f = getattr(self, "_ct_current_mode", None)
        try:
            return callable(f) and f() == "coronary"
        except Exception:                                # noqa: BLE001
            return False

    def _coro_line_ends(self):
        """[(vid, "first" | "last", P3)] of the tree lines drawn now."""
        spec = getattr(self, "_coro_overlay", None) \
            if getattr(self, "_mode", "3D") == "3D" else None
        out = []
        for ves in spec or []:
            pts = ves.get("points")
            vid = ves.get("vid")
            if vid is None or pts is None or len(pts) < 2:
                continue
            out.append((vid, "first", np.asarray(pts[0], float)))
            out.append((vid, "last", np.asarray(pts[-1], float)))
        return out

    def _coro_end_sel_ok(self, which) -> bool:
        if getattr(self, "_mode", "3D") != "3D":
            return False
        if (getattr(self, "_vr_on", {}) or {}).get(which):
            return False
        return self._coro_work_on() and bool(self._coro_line_ends())

    def _coro_end_lasso_ok(self, which, sx, sy) -> bool:
        """A Shift+press starts the line-ends lasso / toggle: with Measure
        on (橙枠 — the view tools need Alt then anyway), or — 赤枠 — only
        when pressed ON a line end (user 2026-12-19: 赤枠なのに Alt+ — a
        Shift+drag for both panes drew the lasso once the LM line was
        there). Elsewhere a red-frame Shift+drag is the view tool."""
        if not self._coro_end_sel_ok(which):
            return False
        if getattr(self, "_meas_on", False) or self._seed_on():
            return True
        for _v, _e, P in self._coro_line_ends():
            try:
                qx, qy = self._coro_end_screen(which, P)
            except Exception:                            # noqa: BLE001
                continue
            if math.hypot(qx - sx, qy - sy) <= self._CORO_END_PX:
                return True
        return False

    def _coro_end_sel_get(self) -> set:
        """Selected line ends {(vid, end)} still drawn now."""
        sel = getattr(self, "_coro_end_sel", None) or set()
        live = {(v, e) for v, e, _ in self._coro_line_ends()}
        sel = {x for x in sel if x in live}
        self._coro_end_sel = sel
        return set(sel)

    def _coro_end_screen(self, which, P):
        return self._cpr_screen_xy(which, self._world3d_to_out(which, P))

    def _coro_ends_select(self, which, inside=None, click=None,
                          toggle=False) -> None:
        """Select ends: those *inside* (screen-point predicate) or the one
        nearest *click* (toggled)."""
        ends = self._coro_line_ends()
        sel = self._coro_end_sel_get() if toggle else set()
        if click is not None:
            best, hit = self._CORO_END_PX, None
            for vid, e, P in ends:
                qx, qy = self._coro_end_screen(which, P)
                dd = math.hypot(qx - click[0], qy - click[1])
                if dd < best:
                    best, hit = dd, (vid, e)
            if hit is not None:
                sel ^= {hit}
        elif inside is not None:
            for vid, e, P in ends:
                if inside(*self._coro_end_screen(which, P)):
                    sel.add((vid, e))
        self._coro_end_sel = sel

    def _coro_end_sel_clear(self) -> bool:
        had = bool(getattr(self, "_coro_end_sel", None))
        self._coro_end_sel = set()
        if had:
            for k in ("A", "B"):
                self._redraw_geom(k)
        return had

    def _coro_end_sel_world_pts(self, key):
        sel = self._coro_end_sel_get()
        if not sel or (getattr(self, "_vr_on", {}) or {}).get(key):
            return []
        return [self._world3d_to_out(key, P)
                for vid, e, P in self._coro_line_ends() if (vid, e) in sel]

    def _coro_connect_pair(self):
        """The two selected ends when they can be connected: ((vid, end),
        (vid, end)) of two different lines, else None."""
        sel = sorted(self._coro_end_sel_get())
        if len(sel) != 2 or sel[0][0] == sel[1][0]:
            return None
        return sel[0], sel[1]

    def _coro_end_menu(self, which, sx, sy) -> None:
        """Right-click with line ends selected: 「connect」 / 選択解除."""
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QMenu
        sel = self._coro_end_sel_get()
        if not sel:
            return
        pair = self._coro_connect_pair()
        menu = QMenu(self)
        a_con = menu.addAction(t("connect（2つの端をつないで1本にする）"))
        a_con.setEnabled(pair is not None)
        if pair is None:
            a_con.setToolTip(t("別々の 2 本の線の端を 2 つ選んでください。"))
        menu.addSeparator()
        a_clr = menu.addAction(t("選択解除"))
        chosen = menu.exec(self.pane[which].canvas.mapToGlobal(
            QPoint(int(sx), int(sy))))
        if hasattr(self, "_reset_pointer_state"):
            self._reset_pointer_state()
        if chosen is a_con and pair is not None:
            self._coro_connect(*pair)
        elif chosen is a_clr:
            self._coro_end_sel_clear()

    def _coro_connect(self, ea, eb) -> bool:
        shell = self._ct_mode_shell() if hasattr(self, "_ct_mode_shell") \
            else None
        if shell is None or not hasattr(shell, "coronary_connect_vessels"):
            return False
        ok = bool(shell.coronary_connect_vessels(self, ea[0], ea[1],
                                                 eb[0], eb[1]))
        if ok:
            self._coro_end_sel_clear()
        return ok

    def _coro_split_at(self, which, sx, sy, vid) -> bool:
        """「ここで separate」 on a tree line: cut it at the clicked sample."""
        shell = self._ct_mode_shell() if hasattr(self, "_ct_mode_shell") \
            else None
        if shell is None or not hasattr(shell, "coronary_split_vessel"):
            return False
        pick = getattr(self, "_coronary_pick_sample", None)
        if (getattr(self, "_vr_on", {}) or {}).get(which) \
                and hasattr(self, "_coronary_pick_sample_vr"):
            pick = self._coronary_pick_sample_vr
        svid, idx = pick(which, sx, sy) if pick is not None else (None, None)
        if svid is None or idx is None:
            return False
        return bool(shell.coronary_split_vessel(self, svid, int(idx)))

    # ---- 自動追跡 (user 2026-11-18) -------------------------------------------
    def _coro_auto_extend(self, vid) -> bool:
        """A registered tree line → extend it distally + add its branches."""
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is None or not hasattr(shell, "coronary_auto_extend"):
            return False
        return bool(shell.coronary_auto_extend(self, vid))

    def _coro_batch_extend(self):
        """「側枝抽出」 (Draw ▸ 側枝抽出 ▸ Auto, user 2026-11-25): every
        unconnected branch line (a few points set at a branch's distal end)
        is traced PROXIMALLY by Auto-Track until it meets the tree, one after
        another; FinTrace ◯ = reached its branch point, × = stopped."""
        if getattr(self, "_coronary_mpr_pending", False):
            self._cpr_autotrack_hint(t("描画中です。右クリックで線を確定してから"
                                       "「側枝抽出」を押してください。"))
            return None
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is None or not hasattr(shell, "coronary_batch_extend"):
            return None
        return shell.coronary_batch_extend(self)

    # ---- Center Correction (user 2026-12-15) ------------------------------
    # The 「中心点補正」 (Center Correction) button is an on / off switch
    # (green = on, the default; user 2026-12-16: ON at every app start and
    # every new CT loaded — not remembered): on → every point set by hand
    # — a Draw Line click, a Draw Point, the LMend — is put on its lumen
    # centre when it is set (core.coronary_seedtrace.centre_click / the
    # Draw Point run's centre_seed); off → as clicked. A point the user
    # moves (dragged on the MPR or the short axis) or marks 「手動補正」 (its
    # right-click) is a MANUAL point: never corrected afterwards, drawn
    # with a cyan diamond (◇), kept in the .cpr.json ("manual_pts") —
    # e.g. a big attenuation plaque whose middle is the true centre. The
    # button's right-click still corrects the open line's points now (as
    # the button did before; manual points stay).

    _CC_STATE_KEY = "center_correction"
    _CPR_MAN_RGB = (0, 225, 255)

    def _cc_on(self) -> bool:
        v = getattr(self, "_cc_state", None)
        if v is None:                    # a new viewer (app start): ON
            v = self._cc_state = True
        return bool(v)

    def _cc_reset(self) -> None:
        """A new CT loaded (user 2026-12-16): Center Correction back ON."""
        self._cc_state = True
        self._cc_sync_btn()

    def _cc_set(self, on: bool) -> None:
        # this session / this CT only (user 2026-12-16: not saved)
        self._cc_state = bool(on)
        self._cc_sync_btn()
        try:
            self._cpr_autotrack_hint(
                t("Center Correction：オン（手で置く点を内腔の中心へ寄せます）")
                if on else
                t("Center Correction：オフ（クリックした位置のまま置きます）"))
        except Exception:                                # noqa: BLE001
            pass

    def _cc_sync_btn(self) -> None:
        b = getattr(self, "_cpr_recentre_btn", None)
        if b is None:
            return
        try:
            b.blockSignals(True)
            b.setChecked(self._cc_on())
            b.blockSignals(False)
        except RuntimeError:
            pass

    def _cc_btn_setup(self, b) -> None:
        """The 「中心点補正」 button as the Center Correction switch."""
        from PyQt6.QtCore import Qt
        b.setCheckable(True)
        b.setChecked(self._cc_on())
        # no keyboard focus: Space / Enter never toggle it unseen (it is
        # switched off by a click on it only — user 2026-12-16)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setStyleSheet("QPushButton:checked{background:#2e8b57;color:white;}")
        b.setHelpToolTip(t(
            "Center Correction（中心点補正）：オン（緑）の間、手で置く点"
            "（ManualTrack のクリック・AutoTrack・LMend）を置いたときに内腔の"
            "中心へ寄せます。視線上で 250 HU（なければ 150 HU）を超える最も"
            "長い区間の真ん中をとり、さらにその断面の内腔の中心へ寄せます"
            "（最大 2 mm）。オフではクリックした位置のまま置きます。ドラッグで"
            "動かした点・右クリックで「手動補正」にした点は手動補正点（水色の"
            "ひし形）になり、以後補正しません。ボタンの右クリックで、短軸で"
            "開いている線の点を今すぐ補正できます（手動補正点はそのまま）"))
        b.toggled.connect(lambda on: self._cc_set(bool(on)))
        try:
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(
                lambda pos, bb=b: self._cc_btn_menu(bb.mapToGlobal(pos)))
        except Exception:                                # noqa: BLE001
            pass

    def _cc_btn_menu(self, gpos=None) -> None:
        from PyQt6.QtWidgets import QMenu
        menu = QMenu(self)
        a1 = menu.addAction(t("開いている線の未補正点を今すぐ補正"))
        a2 = menu.addAction(t("開いている線の全点を今すぐ補正"))
        if gpos is None:
            from PyQt6.QtGui import QCursor
            gpos = QCursor.pos()
        hit = menu.exec(gpos)
        if hit is a1:
            self._coro_recentre(all_pts=False)
        elif hit is a2:
            self._coro_recentre(all_pts=True)

    def _cc_draw_line_on(self) -> bool:
        """A Draw Line click is Center-Corrected now: the switch on and
        Draw Line armed (CoronaryTree's CPR trace, not a plain polyline)."""
        return (self._cc_on()
                and bool(getattr(self, "_coronary_mpr_pending", False)))

    def _cc_point(self, P, which=None):
        """*P* (world mm) Center-Corrected when the switch is on (a click
        on pane *which*: along its line of sight within its slab first),
        else as it is."""
        P = np.asarray(P, float).reshape(3)
        if not self._cc_on():
            return P
        vol = getattr(self, "_vol", None)
        dims = getattr(self, "_dims", None)
        if vol is None or dims is None:
            return P
        n = None
        depth = 0.5
        if which in ("A", "B"):
            try:
                n = np.asarray(self._axes_for(which)[2], float)
                th = float((getattr(self, "_thick", None) or {}).get(
                    which, 0.0) or 0.0)
                depth = max(0.5, 0.5 * th)
            except Exception:                            # noqa: BLE001
                n = None
        try:
            from multi_dicomviewer.core.coronary_seedtrace import (
                centre_click)
            return np.asarray(centre_click(
                vol, tuple(float(d) for d in dims), P, n, depth), float)
        except Exception:                                # noqa: BLE001
            return P

    # manual points: m["_cpr_man_pts"] = their positions (a point still
    # there is manual; as the gap points)
    @staticmethod
    def _cpr_man_idx(m, p3=None, tol_mm: float = 0.05) -> list:
        mp = (m or {}).get("_cpr_man_pts") or []
        p3 = (m or {}).get("pts3d") if p3 is None else p3
        if not mp or p3 is None or len(p3) == 0:
            return []
        try:
            G = np.asarray(mp, float).reshape(-1, 3)
            P = np.asarray(p3, float).reshape(-1, 3)
        except (TypeError, ValueError):
            return []
        d = np.abs(P[:, None, :] - G[None, :, :]).max(axis=2)
        return [int(k) for k in np.nonzero((d <= tol_mm).any(axis=1))[0]]

    def _cpr_man_pts_left(self, m, ctrl=None) -> list:
        """The manual points still on the line (for the .cpr.json)."""
        p3 = ctrl if ctrl is not None else (m or {}).get("pts3d")
        idx = self._cpr_man_idx(m, p3)
        return [list(map(float, np.asarray(p3[k], float))) for k in idx]

    def _cpr_man_set(self, m, P, on: bool = True, old=None) -> None:
        """Point *P* of line *m* manual (on) / not; *old*: where it was
        (its mark dropped)."""
        if not isinstance(m, dict) or P is None:
            return
        P = [float(x) for x in np.asarray(P, float).reshape(3)]
        keep = []
        for q in m.get("_cpr_man_pts") or []:
            try:
                Q = np.asarray(q, float).reshape(3)
            except (TypeError, ValueError):
                continue
            if float(np.abs(Q - np.asarray(P)).max()) <= 0.05:
                continue
            if old is not None and float(np.abs(
                    Q - np.asarray(old, float).reshape(3)).max()) <= 0.05:
                continue
            keep.append([float(x) for x in Q])
        if on:
            keep.append(P)
        m["_cpr_man_pts"] = keep

    def _cpr_man_world_pts(self, key):
        """Output-plane positions of the manual edit points on the CPR map
        pane (drawn with a diamond)."""
        c = self._cpr
        if c is None or key != c.get("src"):
            return []
        m = self._cpr_src_measure()
        if m is None:
            return []
        pts = m.get("pts") or []
        return [pts[k] for k in self._cpr_man_idx(m) if k < len(pts)]

    def _cpr_at_manual(self) -> bool:
        """The short-axis sits on a manual edit point."""
        if self._cpr is None:
            return False
        k = self._cpr_at_ctrl()
        m = self._cpr_src_measure()
        return k is not None and m is not None and k in self._cpr_man_idx(m)

    def _cpr_man_menu_add(self, menu, k):
        """The short-axis right-click on edit point *k*: 「手動補正」 /
        「手動補正を解除」 (None between edit points)."""
        if k is None:
            return None
        m = self._cpr_src_measure()
        if m is None:
            return None
        menu.addSeparator()
        man = int(k) in self._cpr_man_idx(m)
        return menu.addAction(
            t("手動補正を解除（Center Correction の対象に戻す）") if man
            else t("手動補正（この点は Center Correction で補正しない）"))

    def _cpr_man_toggle(self, m, vi, which=None) -> None:
        """Right-click 「手動補正」 / 「手動補正を解除」 on edit point *vi*."""
        p3 = (m or {}).get("pts3d") or []
        if not (0 <= vi < len(p3)):
            return
        on = vi not in self._cpr_man_idx(m)
        self._cpr_man_set(m, p3[vi], on)
        try:
            self._cpr_autotrack_hint(
                t("この点を手動補正点にしました（以後 Center Correction で"
                  "補正しません）。") if on else
                t("この点の手動補正を解除しました。"))
        except Exception:                                # noqa: BLE001
            pass
        try:
            if which in ("A", "B"):
                self._redraw_meas(which)
            self._refresh()
        except Exception:                                # noqa: BLE001
            pass

    def _coro_recentre(self, all_pts=None):
        """「中心点補正」 (user 2026-12-01): the line open in the short-axis
        (a Draw confirmed with a right-click, not saved yet — or a line
        opened with 編集) — its hand-placed points onto their lumen centre,
        shown point by point (_cpr_recentre_open). The lines of the list
        (状況 ×) are no longer corrected in one go. A click corrects only the
        points not corrected yet; Shift+click (or *all_pts*) every point
        (user 2026-12-05)."""
        if all_pts is None:
            try:
                from PyQt6.QtCore import Qt as _Qt
                from PyQt6.QtWidgets import QApplication as _QA
                all_pts = bool(_QA.keyboardModifiers()
                               & _Qt.KeyboardModifier.ShiftModifier)
            except Exception:                            # noqa: BLE001
                all_pts = False
        if getattr(self, "_coronary_mpr_pending", False):
            d = getattr(self, "_draft", None)
            if isinstance(d, dict) and len(d.get("pts") or []) >= 1:
                self._cpr_autotrack_hint(t("描画中です。右クリックで線を確定して"
                                           "から「中心点補正」を押してください。"))
                return None
        if getattr(self, "_cpr_recentre_busy", False):
            return None
        if self._cpr is None or self._cpr_src_measure() is None:
            self._cpr_autotrack_hint(t(
                "中心点補正：Draw で線を右クリック確定するか、線を「編集」で"
                "開いてから押してください（短軸で開いている線を補正します）。"))
            return None
        return self._cpr_recentre_open(all_pts=bool(all_pts))

    # ---- 中心点補正 record (user 2026-12-05): which edit points were
    # corrected. Kept on the line as m["_cpr_rc"] = {"ref": the points as
    # last seen, "done": a flag per point}; matched again to the points as
    # they are now (_cpr_rc_flags) — a point moved by hand afterwards stays
    # corrected, an added point is not, a deleted one drops out. Undo /
    # redo restore it with the line (it is part of the measure).
    @staticmethod
    def _cpr_rc_key(q):
        return tuple(round(float(c), 3) for c in q)

    def _cpr_rc_flags(self, m) -> list:
        """A corrected-flag per edit point of line *m* (as it is now)."""
        import difflib
        cur = (m.get("pts3d") or []) if isinstance(m, dict) else []
        rc = m.get("_cpr_rc") if isinstance(m, dict) else None
        if not isinstance(rc, dict) or not rc.get("ref"):
            return [False] * len(cur)
        ref = rc["ref"]
        done = [bool(x) for x in (rc.get("done") or [])]
        if len(done) != len(ref):
            return [False] * len(cur)
        a = [self._cpr_rc_key(q) for q in ref]
        b = [self._cpr_rc_key(q) for q in cur]
        if a == b:
            return done
        if a[::-1] == b:                         # the line turned round
            out = done[::-1]
        else:
            out = [False] * len(cur)
            sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                # unchanged, or the same number of points moved (by hand)
                if tag == "equal" or (tag == "replace"
                                      and i2 - i1 == j2 - j1):
                    out[j1:j2] = done[i1:i2]
        self._cpr_rc_store(m, out)
        return out

    @staticmethod
    def _cpr_rc_store(m, done) -> None:
        m["_cpr_rc"] = {"ref": [list(map(float, q))
                                for q in (m.get("pts3d") or [])],
                        "done": [bool(x) for x in done]}

    #: 中心点補正: each point's search shown this long (s) — the yellow point
    #: and the cyan + apart — before it is put on the lumen centre (user
    #: 2026-12-02: 0.2 + 0.2 s a point)
    RECENTRE_STEP_S = 0.2

    #: 中心点補正: seconds the yellow point is shown on the lumen centre
    #: (user 2026-12-02: no glide — it is put there and held, then the next)
    RECENTRE_HOLD_S = 0.2

    def _cpr_marker_P(self, k, P):
        """Where the short-axis draws edit point *k* (world *P*): during
        中心点補正 the point being corrected is shown on its lumen centre (the
        cyan +, then hidden under it) before the line is changed (user
        2026-12-02: so it is seen that the correction was applied)."""
        lk = getattr(self, "_cpr_at_look", None)
        c = getattr(self, "_cpr", None)
        if not lk or lk.get("ci") is None or c is None:
            return P
        # the marker of the SECTION being corrected is the point being
        # corrected — also when two points share that section (the last two
        # close together: _cpr_at_ctrl names the first, user 2026-12-02 the
        # last one's point did not move)
        if int(k) != int(lk["ci"]) and int(c.get("idx", -1)) != int(
                lk.get("idx", -2)):
            return P
        if lk.get("moved_to") is not None:
            return np.asarray(lk["moved_to"], float)
        return np.asarray(lk["Q"], float) if lk.get("Q") is not None else P

    def _cpr_recentre_open(self, all_pts=False):
        """中心点補正 of the short-axis open now (user 2026-12-01): for each
        hand-placed point in turn the short-axis is paged to it and shows
        Auto-Track's search circle (orange, 5 mm), the lumen candidates in
        it (white) and the one taken (green — the point goes to its
        centre: lumen_centre.centre_in_search), then the next; no stop
        needed. The result is an unsaved edit of the line (one Ctrl+Z;
        saved with Save). Returns {"n", "moved", "max_mm"} or None."""
        from PyQt6.QtCore import QEventLoop, QTimer

        from multi_dicomviewer.core.lumen_centre import (CAP_TIERS,
                                                         centre_in_search)
        c = self._cpr
        m = self._cpr_src_measure()
        vol = getattr(self, "_vol", None)
        dims = getattr(self, "_dims", None)
        if c is None or m is None or vol is None or dims is None:
            return None
        p3 = [np.asarray(q, float) for q in (m.get("pts3d") or [])]
        if not p3:
            return None
        # only the points not corrected yet (user 2026-12-05); Shift: all
        done = self._cpr_rc_flags(m)
        man = set(self._cpr_man_idx(m))          # 手動補正: never (12-15)
        todo = [k for k in range(len(p3))
                if k not in man and (all_pts or not done[k])]
        skipped = len(p3) - len(todo)
        if not todo:
            self._cpr_autotrack_hint(t(
                "中心点補正：{n} 点ともすでに補正済みです（Shift+クリックで"
                "全点を補正し直します）", n=len(p3)))
            return {"n": 0, "moved": 0, "max_mm": 0.0, "skipped": skipped}
        cl = c["cl"]
        pts = np.asarray(cl.points, float)
        tans = np.asarray(cl.tangents, float)
        idx_of = [int(np.argmin(np.linalg.norm(pts - q, axis=1)))
                  for q in p3]
        T = [tans[i] for i in idx_of]
        src = c["src"]
        before = self._meas_pane_snap(src)
        n = len(todo)
        ms = max(1, int(round(float(self.RECENTRE_STEP_S) * 1000)))

        class _Gone(Exception):
            pass

        def show(i, rec):
            if self._cpr is not c:
                raise _Gone()
            j = todo[i]                  # the edit point (i: of those done now)
            k = idx_of[j]
            c["idx"] = k
            self._cpr_sync_bar()
            lu = rec.get("lumen")
            cands = [(np.asarray(q, float), float(r))
                     for q, r in (rec.get("cands") or [])
                     if lu is None or float(np.linalg.norm(
                         np.asarray(q, float) - np.asarray(lu[0], float)))
                     > 0.3]
            look = {
                "Q": np.asarray(rec["P"], float), "R": float(rec["R"]),
                "cands": cands, "rej": [], "idx": k, "ci": j,
                "pick": ((np.asarray(lu[0], float), float(lu[1]))
                         if lu is not None else None),
                # the right pane's depth line searched (user 2026-12-03:
                # shown instead of the search circle)
                "line": rec.get("line")}
            self._cpr_at_look = look
            if rec.get("circle"):
                self._cpr_autotrack_hint(t(
                    "中心点補正 {k} / {n}：点線幅内の垂直線上で最も HU の高い点を"
                    "含む内腔候補円の中心へ（{mv:.1f} mm 移動）",
                    k=i + 1, n=n, mv=float(rec["moved"])))
            elif rec.get("mode") == "depth":
                self._cpr_autotrack_hint(t(
                    "中心点補正 {k} / {n}：右ペインの線に垂直な線上で最も HU の"
                    "高い点へ（{mv:.1f} mm 移動）",
                    k=i + 1, n=n, mv=float(rec["moved"])))
            else:
                self._cpr_autotrack_hint(t(
                    "中心点補正 {k} / {n}：探索円（半径 {r:.0f} mm）の内腔候補 {c} 個"
                    "から、点のある内腔の中心へ（{mv:.1f} mm 移動）",
                    k=i + 1, n=n, r=float(rec["R"]),
                    c=len(rec.get("cands") or []), mv=float(rec["moved"])))
            self._refresh()
            wait(ms)
            # the yellow point put onto the lumen centre (the cyan +, hidden
            # under it) and held there, then the next point (no glide)
            out = rec.get("out")
            if out is not None and float(rec.get("moved") or 0.0) > 0.05:
                look["moved_to"] = np.asarray(out, float)
                self._refresh()
                self._cpr_autotrack_hint(t(
                    "中心点補正 {k} / {n}：最も HU の高い点へ移動しました"
                    "（{mv:.1f} mm）", k=i + 1, n=n, mv=float(rec["moved"]))
                    if (rec.get("mode") == "depth"
                        and not rec.get("circle")) else t(
                    "中心点補正 {k} / {n}：内腔の中心へ移動しました（{mv:.1f} mm）",
                    k=i + 1, n=n, mv=float(rec["moved"])))
                wait(max(1, int(round(float(self.RECENTRE_HOLD_S) * 1000))))

        def wait(t_ms):
            loop = QEventLoop()
            QTimer.singleShot(int(t_ms), loop.quit)
            loop.exec()
            if self._cpr is not c:
                raise _Gone()

        # the right pane's plane normal: each point moves along its
        # viewing depth to the brightest point (user 2026-12-03)
        depth = d_org = d_half = None
        try:
            if c.get("src") == "B" and not (
                    getattr(self, "_vr_on", None) or {}).get("B"):
                depth = np.asarray(self._axes_for("B")[2], float)
                if float(np.linalg.norm(depth)) < 1e-9:
                    depth = None
                else:
                    # the search width = the right pane's slab (between
                    # the dotted lines; user 2026-12-04); no slab: ± 1 mm
                    d_org = np.asarray(self._pc["B"], float)
                    th = float((getattr(self, "_thick", None) or {}).get(
                        "B", 0.0) or 0.0)
                    d_half = th / 2.0 if th > 0.05 else 1.0
        except Exception:                        # noqa: BLE001
            depth = d_org = d_half = None
        self._cpr_recentre_busy = True
        try:
            # HU over 250 (else 150) all counted as that tier: the
            # middle of the bright stretch on the slab's line, not a
            # calcification's brightest point (user 2026-12-14)
            sub = centre_in_search(vol, tuple(float(d) for d in dims),
                                   np.array([p3[j] for j in todo]),
                                   np.array([T[j] for j in todo]),
                                   on_point=show, depth=depth,
                                   depth_origin=d_org, depth_half=d_half,
                                   cap_tiers=CAP_TIERS)
        except _Gone:
            return None                          # the short-axis was left
        finally:
            self._cpr_recentre_busy = False
            self._cpr_at_look = None
        new = [np.asarray(q, float) for q in p3]
        for i, j in enumerate(todo):
            new[j] = np.asarray(sub[i], float)
        mv = [float(np.linalg.norm(new[j] - p3[j])) for j in todo]
        moved = sum(1 for x in mv if x > 0.05)
        for j in todo:
            done[j] = True
        if moved:
            self._cpr_set_ctrl(m, src, new)
        self._cpr_rc_store(m, done)              # these points: corrected
        if moved:
            self._cpr_edit_rebuild()
            self._meas_record(src, before)
            self._redraw_meas(src)
        # stays at the last (most distal) point's section — no jump back to
        # where it started (user 2026-12-01)
        c2 = self._cpr
        if c2 is not None:
            c2["idx"] = int(np.argmin(np.linalg.norm(
                np.asarray(c2["cl"].points, float) - new[-1], axis=1)))
        self._cpr_sync_bar()
        self._refresh()
        res = {"n": n, "moved": moved, "max_mm": max(mv) if mv else 0.0,
               "skipped": skipped}
        msg = (t("中心点補正：{n} 点中 {m} 点を内腔の中心へ補正しました（最大 "
                 "{mm:.1f} mm・未保存：Save で保存、Ctrl+Z で戻せます）",
                 n=n, m=moved, mm=res["max_mm"]) if moved else
               t("中心点補正：{n} 点とも補正するずれはありませんでした", n=n))
        if skipped:
            msg += t("（補正済みの {s} 点はそのまま）", s=skipped)
        self._cpr_autotrack_hint(msg)
        return res

    def _coro_auto_tree(self):
        """「全自動抽出」 (user 2026-11-28): set the ostia, then extract the
        whole coronary tree (see MainWindow.coronary_auto_tree)."""
        import sys
        import traceback

        from PyQt6.QtWidgets import QMessageBox

        def stop(msg):
            # never silent (user 2026-11-28: the click did nothing): the
            # reason in a box, the status bar and the console
            print("[autotree] " + msg, file=sys.stderr, flush=True)
            self._cpr_autotrack_hint(msg)
            QMessageBox.information(self.window(), t("全自動抽出"), msg)
            return None

        print("[autotree] clicked", file=sys.stderr, flush=True)
        if getattr(self, "_coronary_mpr_pending", False):
            d = getattr(self, "_draft", None)
            if isinstance(d, dict) and len(d.get("pts") or []) >= 1:
                return stop(t("描画中です。右クリックで線を確定してから"
                              "「全自動抽出」を押してください。"))
            # Draw armed but nothing traced yet (CoronaryTreeモード arms it
            # on entry) → disarm it and go on
            self._coronary_mpr_pending = False
            try:
                self._cpr_vr_stop()
            except Exception:                            # noqa: BLE001
                pass
            self._coronary_sync_ui()
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is None or not hasattr(shell, "coronary_auto_tree"):
            return stop(t("全自動抽出を開始できません（メイン画面が見つかりません）。"))
        try:
            dlg = shell.coronary_auto_tree(self)
        except Exception as e:                           # noqa: BLE001
            traceback.print_exc()
            return stop(t("全自動抽出でエラーが発生しました: {e}", e=e))
        if dlg is None:
            return stop(t("全自動抽出を開始できません（CT 画像が読み込まれていません）。"))
        print("[autotree] ostium window at "
              f"{dlg.geometry().getRect()} visible={dlg.isVisible()}",
              file=sys.stderr, flush=True)
        return dlg

    def _cpr_autotrack_ok(self, which, mi, vi) -> bool:
        """Auto-Track on an END edit point of a CPR line — either end (user
        2026-12-02: the order the points were placed in no longer decides;
        Auto-Track stops at another line anyway)."""
        if getattr(self, "_mode", "3D") != "3D" or not self._coro_work_on():
            return False
        if getattr(self, "_vol", None) is None:
            return False
        m = self._measures[which][mi]
        p3 = m.get("pts3d")
        return (m.get("type") == "polyline" and m.get("_lv") is None
                and bool(p3) and len(p3) >= 2
                and len(p3) == len(m.get("pts") or [])
                and vi in (0, len(p3) - 1))

    def _cpr_autotrack(self, which, mi, guided=False,
                       from_start=False) -> dict | None:
        """Auto-Track: extend the line from its distal edit point through the
        lumen (one undo step). Shown LIVE, one step at a time (user
        2026-11-18): each new edit point is appended, the right (long-axis)
        pane turns to contain the course and centres on it, the left pane
        shows its short-axis — 停止 stops at once and keeps what was traced
        so far. Branches met on the way are registered as their own lines
        hung on this one (the line itself is saved / registered for that,
        like 上書き保存). The result — also "nothing found" with its reason,
        or an error — is always shown in a dialog."""
        import time
        import traceback
        from PyQt6.QtWidgets import QApplication
        from multi_dicomviewer.core.cpr_autoextend import (LineStops,
                                                           end_on_line,
                                                           extend_vessel,
                                                           save_log,
                                                           stop_detail)
        from multi_dicomviewer.ui.autotrack_progress import (
            AutoTrackProgress, show_result)
        if getattr(self, "_cpr_fork_marks", None):
            return None                  # a fork choice is still open
        if from_start and not guided:
            # from the FIRST point: the line's order is turned round (its own
            # Ctrl+Z step) so that end is the one tracked from — the trunks'
            # proximal end is the one nearer the Ao 基部点 anyway
            self._cpr_reverse_line(which, mi)
        self._cpr_search_ring = None
        self._cpr_at_pending = None      # (resumed: no 「Auto-Track 終了」)
        m = self._measures[which][mi]
        p3 = np.asarray(m.get("pts3d") or [], float)
        if len(p3) < 2:
            return None
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        # open this line's short-axis (left pane) so each step can be shown
        live = False
        try:
            hit = self._cpr_find_measure(m)
            live = bool(hit is not None and self._cpr_ensure_built(hit)
                        and self._cpr is not None
                        and self._cpr_find_measure(m) is not None
                        and self._cpr_is_src(*self._cpr_find_measure(m)))
            if live:
                which, mi = self._cpr_find_measure(m)
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
            live = False
        # the automatic retry from the stop section (see below): its one undo
        # step starts from BEFORE the stop-section point was added
        prev = (getattr(self, "_cpr_at_prev", None)
                if getattr(self, "_cpr_at_retrying", False) else None)
        before = (prev["before"] if prev and prev.get("before") is not None
                  else self._meas_pane_snap(which))
        base = [list(map(float, q)) for q in p3]
        # existing CPR lines of this CT's tree (hidden ones too): the trace
        # stops when the lumen centre 3 mm ahead comes within 3 mm of one
        # and ends ON it (user 2026-11-26 — it ran past a parent line)
        stops = None
        try:
            if shell is not None and hasattr(shell, "coronary_stop_lines"):
                stops = LineStops(shell.coronary_stop_lines(self), base=p3)
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
            stops = None
        met = {}

        def _apply(extra):
            pts = base + [list(map(float, q)) for q in extra]
            self._cpr_set_ctrl(m, which, pts)

        pg_ref = {}
        drawn = {"t": 0.0}
        at_log = []                     # the trace's log, watched live
        # 端点の追加(Auto) (user 2026-12-31): no step is drawn — the trace runs
        # at full speed to where it stops, and only that is shown
        quiet = bool(getattr(self, "_cpr_at_quiet", False))

        def on_step(line_id, depth, path, course):
            pg = pg_ref.get("pg")
            if line_id != 0:                   # branches: progress only
                return not (pg is not None and pg.cancelled())
            if stops and not met:
                h = stops.hit(np.asarray(path, float)[-1])
                if h is not None:
                    met["Q"] = h[1]            # stop: end on that line
                    return False
            if quiet or (pg is not None and pg.draw_off()):
                # 「AutoTrack描画停止・計算継続」 (user 2026-12-04): no drawing,
                # no pause — only a look at the 停止 now and then
                now = time.monotonic()
                if now - drawn["t"] >= 0.25:
                    drawn["t"] = now
                    QApplication.processEvents()
                return not pg.cancelled()
            # full speed (user 2026-11-26): no pause per step, and the live
            # view is redrawn at most every _AUTOTRACK_DRAW_S (the trace runs
            # on meanwhile); the final line is applied after the trace anyway
            now = time.monotonic()
            if now - drawn["t"] < self._AUTOTRACK_DRAW_S:
                QApplication.processEvents()
                return not (pg is not None and pg.cancelled())
            drawn["t"] = now
            try:
                # what this step looked at (search disc, lumen circles, the
                # one taken) — drawn on the short axis (user 2026-11-30)
                self._cpr_at_look = self._cpr_at_look_from(at_log)
                _apply(np.asarray(path, float)[1:])
                if live and self._cpr is not None:
                    self._cpr_rebuild()
                    idxs = self._cpr_ctrl_indices()
                    if idxs:
                        self._cpr["idx"] = int(idxs[-1])
                    self._cpr_sync_bar()
                self._cpr_autotrack_view(which, path[-1], course)
                self._redraw_meas(which)
                self._refresh()
            except Exception:                            # noqa: BLE001
                traceback.print_exc()
            QApplication.processEvents()       # draw + let 停止 be pressed
            t_end = time.monotonic() + self._AUTOTRACK_STEP_S
            while time.monotonic() < t_end:    # (0 = no pause: full speed)
                QApplication.processEvents()
                if pg is not None and pg.cancelled():
                    break
                time.sleep(0.01)
            return not (pg is not None and pg.cancelled())

        try:
            panes = getattr(self, "pane", None) or {}
            anchor = ([getattr(panes[k], "canvas", None) for k in ("A", "B")
                       if k in panes] or self)
            with AutoTrackProgress(self.window(), anchor=anchor,
                                   draw_toggle=not quiet) as pg:
                pg_ref["pg"] = pg
                from multi_dicomviewer.core.cpr_autoextend import (
                    manual_params)
                try:
                    from multi_dicomviewer.core import settings as _st
                    _sp = float(_st.load_coronary_params().get(
                        "cpr_ctrl_mm", 5))
                except Exception:                        # noqa: BLE001
                    _sp = 5.0
                # 点数の上限 (user 2026-12-03): 50 points a run — the retry
                # from the stop section only what is left of them
                from multi_dicomviewer.core.cpr_autoextend import (
                    AUTOTRACK_MAX_PTS)
                _cap = max(1, int(AUTOTRACK_MAX_PTS) - int(
                    (prev or {}).get("pts", 0)))
                try:
                    # new edit points 自動CPR編集点距離 apart (user
                    # 2026-11-30: 5 mm)
                    # toward the Ao 基部点: stops at the aorta (a 20 mm
                    # lumen round the centre, user 2026-12-02)
                    _ao = None
                    try:
                        _a = self._coro_ao_root()
                        _ao = (None if _a is None
                               else tuple(map(float, _a)))
                    except Exception:            # noqa: BLE001
                        _ao = None
                    self._coro_lm_register()     # LMend / Graft
                    res = extend_vessel(self._vol, self._dims, p3,
                                        prm=manual_params(ctrl_mm=_sp,
                                                          ao_root=_ao,
                                                          max_pts=_cap),
                                        cancel=pg.cancelled,
                                        progress=pg.update,
                                        on_step=on_step, guided=guided,
                                        log=at_log)
                finally:
                    self._cpr_at_look = None     # live only
            trunk_mm = 0.0
            n_add = 0
            if res.trunk is not None and len(res.trunk.ctrl) > 1:
                add = np.asarray(res.trunk.ctrl, float)[1:]
                if len(add) >= _cap:             # 点数の上限
                    add = add[:_cap]
                    if met.get("Q") is None:
                        res.stop = "points"
                n_add = len(add)
                trunk_mm = float(np.linalg.norm(
                    np.diff(res.trunk.path, axis=0), axis=1).sum())
                if met.get("Q") is not None:
                    add = end_on_line(add, met["Q"])
                _apply(add)
                m["_auto_traced"] = True
            elif met.get("Q") is not None:
                _apply(end_on_line([], met["Q"]))
            else:
                _apply([])
            if met.get("Q") is not None:
                res.stop = "existing"          # reached an existing line
            if prev is not None and trunk_mm <= 0.0 and met.get("Q") is None \
                    and not res.branches \
                    and not list(getattr(res, "fork", []) or []):
                # the retry got no further either: no undo step, the caller
                # takes the stop-section point back and asks the user
                return {"retry_nothing": True}
            self._meas_record(which, before)
            if self._cpr_is_src(which, mi):
                self._cpr_rebuild()
                idxs = self._cpr_ctrl_indices()
                if idxs:
                    self._cpr["idx"] = int(idxs[-1])
                self._cpr_sync_bar()
                self._cpr_center_map_on_current()
            self._redraw_meas(which)
            self._refresh()
            made = []
            lost = 0
            from multi_dicomviewer.core import cpr_autoextend as _cae
            if not _cae.AUTO_SIDE_BRANCHES:
                res.branches = []                # 自動側枝抽出 なし
            if res.branches:
                lost = len(res.branches)
                if shell is not None and hasattr(shell,
                                                 "coronary_add_auto_branches"):
                    hit = self._cpr_find_measure(m)
                    if (hit is not None and self._cpr_ensure_built(hit)
                            and self._cpr_register_to_tree(save_as=False,
                                                           rearm=False)):
                        made = shell.coronary_add_auto_branches(
                            self, getattr(self, "_cpr_last_path", "") or "",
                            res.branches) or []
                lost -= len(made)
        except Exception as exc:                         # noqa: BLE001
            traceback.print_exc()
            show_result(self.window(), t("Auto-Track でエラーが発生しました: {e}",
                                         e=f"{type(exc).__name__}: {exc}"),
                        ok=False)
            return None
        out = {"trunk_mm": trunk_mm, "branches": made, "stop": res.stop,
               "found": len(res.branches), "lost": lost,
               "log_path": save_log(res.log),
               "detail": stop_detail(res.log)}
        if prev is not None:                     # the retry: report the total
            out["trunk_mm"] = float(prev.get("mm", 0.0)) + trunk_mm
            out["branches"] = list(prev.get("branches") or []) + made
            out["lost"] = int(prev.get("lost", 0)) + lost
            out["retried"] = True
        # 「中心点を再設定」 only when going on from the stop section ONCE
        # also gets nowhere (user 2026-11-30): going on unchanged
        # (中心を指定して続ける → Auto-Track 開始 with nothing moved) often
        # went on — so that is tried once by itself first
        if (prev is None and not list(getattr(res, "fork", []) or [])
                and res.stop not in ("cancel", "existing", "reached",
                                     "length", "aorta", "points",
                                     "ostium", "graft")
                and self._cpr_probe_ok(which, mi, m, out, res.stop)):
            before_retry = self._meas_pane_snap(which)
            keep0 = self._cpr_autotrack_probe(which, mi, m,
                                              {"detail": out["detail"]},
                                              res.stop)
            if keep0 is not None:
                self._cpr_search_ring = None
                self._cpr_at_retrying = True
                self._cpr_at_prev = {"before": before_retry, "mm": trunk_mm,
                                     "branches": made, "lost": lost,
                                     "pts": n_add + 1}
                try:
                    out2 = self._cpr_autotrack(which, mi, guided=True)
                finally:
                    self._cpr_at_retrying = False
                    self._cpr_at_prev = None
                if out2 is not None and not out2.get("retry_nothing"):
                    return out2                  # it went on (its own report)
                # no further: the stop-section point taken back, then asked
                self._cpr_autotrack_probe_end(which, mi, m, keep0)
                if out2 is None:
                    return None                  # (an error was shown)
        # while the result is read: the LEFT pane shows the section where it
        # stopped (3 mm beyond the last point) — a temporary end point, not
        # saved / not in undo, removed when the dialog is closed
        before_probe = self._meas_pane_snap(which)
        fork = list(getattr(res, "fork", []) or [])
        # A fork: the stop section (with the numbered candidates) is shown
        # while the choice waits. Any other stop (user 2026-11-25): both
        # panes stay centred on the FINAL traced point; the stop section
        # (with the search range) only comes with 「中心を指定して続ける」.
        keep = (self._cpr_autotrack_probe(which, mi, m, out, res.stop)
                if fork else None)
        can_probe = keep is not None or (
            not fork and self._cpr_probe_ok(which, mi, m, out, res.stop))
        if keep is None and can_probe:
            self._cpr_center_on_last(which, mi)
        extras = []
        if fork and keep is not None:
            out["fork"] = fork
            out["fork_view"] = self._cpr_autotrack_fork_view(fork)
            extras = [t("候補 {k} へ進む", k=k + 1) for k in range(len(fork))]
        if can_probe:
            extras.append(t("中心を指定して続ける"))
        out["extras"] = extras
        if fork and keep is not None:
            self._cpr_fork_marks_set(fork)       # 1, 2, … on both panes
        try:
            if shell is not None and hasattr(shell,
                                             "coronary_auto_extend_report"):
                shell.coronary_auto_extend_report(self, out)
            else:
                from multi_dicomviewer.ui.coronary_tree_window import (
                    CoronaryTreeWindow)
                out["chosen"] = show_result(
                    self.window(),
                    CoronaryTreeWindow.auto_extend_text(t("CPR線"), out),
                    ok=res.stop != "fork", extra=extras,
                    modeless=bool(out.get("fork")))
        except Exception:                                # noqa: BLE001
            traceback.print_exc()
        if getattr(self, "_cpr_fork_marks", None):
            self._cpr_fork_marks_set(None)
        ch = out.get("chosen", -1)
        ch = ch if isinstance(ch, int) and not isinstance(ch, bool) else -1
        if keep is not None and 0 <= ch < len(fork):
            # 候補 k へ進む: the probe point becomes the edit point (undo),
            # moved onto that lumen's centre, and Auto-Track goes on
            self._meas_record(which, before_probe)
            out["next"] = self._cpr_autotrack_from_section(fork[ch]["c"])
            return out
        out["chosen_extra"] = can_probe and ch == len(extras) - 1 \
            and ch >= 0
        if out.get("chosen_extra") and keep is None:
            # the stop section comes now: its point is the new distal edit
            # point, the left pane shows it with the search range
            keep = self._cpr_autotrack_probe(which, mi, m, out, res.stop)
        if keep is not None:
            if out.get("chosen_extra"):
                # 中心を指定して続ける: the stop-section point stays as the line's
                # new distal edit point (its own undo step); a right-click on
                # the true lumen centre in the left pane moves it there and
                # Auto-Track goes on
                self._meas_record(which, before_probe)
                self._cpr_at_pending = {"which": which, "mi": mi,
                                        "keep": keep}
                self._cpr_autotrack_hint(t(
                    "左ペインで内腔の中心を左クリックで調整 → 右クリック「Auto-Track 開始」"))
            else:
                self._cpr_autotrack_probe_end(which, mi, m, keep)
        return out

    def _cpr_autotrack_fork_view(self, fork) -> list:
        """Where each fork candidate sits in the LEFT pane (the stop section
        is shown there): a direction word + distance from the centre."""
        out = []
        try:
            o, u, vv, _n = self._cpr_frame()
        except Exception:                                # noqa: BLE001
            o = None
        for f in fork:
            pos, dist = "", 0.0
            if o is not None:
                d3 = np.asarray(f["c"], float) - np.asarray(o, float)
                du, dv = float(d3 @ np.asarray(u)), float(d3 @ np.asarray(vv))
                dist = float(np.hypot(du, dv))
                if dist < 0.7:
                    pos = t("中央")
                else:
                    a = np.degrees(np.arctan2(dv, du)) % 360.0
                    names = [t("右"), t("右上"), t("上"), t("左上"), t("左"),
                             t("左下"), t("下"), t("右下")]
                    pos = names[int(((a + 22.5) % 360.0) // 45.0)]
            out.append({**f, "pos": pos, "dist": dist})
        return out

    def _cpr_autotrack_hint(self, text) -> None:
        try:
            sb = self.window().statusBar()
            sb.showMessage(text, 60000)
        except Exception:                                # noqa: BLE001
            pass

    def _cpr_autotrack_center_ok(self) -> bool:
        """The short-axis sits on an END edit point of the line — either end
        (user 2026-12-02: after Auto-Track from one end, the other end too,
        before SaveNext / SaveEdit) — and Auto-Track is available →
        「Auto-Track 開始」 in the left pane menu."""
        c = self._cpr
        if c is None or getattr(self, "_vol", None) is None:
            return False
        if not self._coro_work_on():
            return False
        m = self._cpr_src_measure()
        if m is None or len(m.get("pts3d") or []) < 2:
            return False
        k = self._cpr_at_ctrl()
        return k is not None and k in (0, len(m["pts3d"]) - 1)

    def _cpr_autotrack_end_ok(self) -> bool:
        """「中心を指定して続ける」 is waiting (the stop-section point is the
        line's temporary distal edit point) → 「Auto-Track 終了」."""
        return (getattr(self, "_cpr_at_pending", None) is not None
                and getattr(self, "_cpr", None) is not None)

    def _cpr_autotrack_end(self) -> bool:
        """Right-click ▸ 「Auto-Track 終了」 (user 2026-11-26): no lumen centre
        to set on the stop section → end Auto-Track there. The temporary
        stop-section point is removed (one undo step) — unless the line was
        edited since, then only the search range goes — and the hint too."""
        pd = getattr(self, "_cpr_at_pending", None)
        self._cpr_at_pending = None
        if pd is None:
            return False
        self._cpr_search_ring = None
        which, mi, keep = pd["which"], pd["mi"], pd["keep"]
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            m = None
        p3 = [list(map(float, q)) for q in ((m or {}).get("pts3d") or [])]
        untouched = (keep and len(p3) == len(keep) + 1 and np.allclose(
            np.asarray(p3[:-1], float), np.asarray(keep, float), atol=1e-6))
        if m is not None and untouched:
            before = self._meas_pane_snap(which)
            self._cpr_autotrack_probe_end(which, mi, m, keep)
            self._meas_record(which, before)
        else:
            try:
                self._refresh()
            except Exception:                            # noqa: BLE001
                pass
        try:
            self.window().statusBar().clearMessage()
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _cpr_autotrack_resume(self) -> dict | None:
        """Right-click ▸ 「Auto-Track 開始」: Auto-Track goes on from the
        line's distal edit point where it is now (set beforehand with a
        left-click) — the right-click no longer moves it (user 2026-11-25).
        On the FIRST edit point it runs from that end (the line turned round
        first, as the handle menu's Auto-Track there — user 2026-12-02)."""
        c = self._cpr
        m = self._cpr_src_measure() if c is not None else None
        if m is None:
            return None
        if (self._cpr_at_ctrl() == 0 and len(m.get("pts3d") or []) >= 2
                and getattr(self, "_cpr_at_pending", None) is None):
            return self._cpr_autotrack(c.get("src"), c.get("src_mi"),
                                       from_start=True)
        return self._cpr_autotrack(c.get("src"), c.get("src_mi"), guided=True)

    def _cpr_autotrack_from_section(self, P) -> dict | None:
        """「候補 k へ進む」 at a fork: move the distal edit point to *P* (that
        candidate's lumen centre on the stop section — one undo step) and
        run Auto-Track on from there."""
        c = self._cpr
        m = self._cpr_src_measure()
        if c is None or m is None:
            return None
        src, mi = c.get("src"), c.get("src_mi")
        before = self._meas_pane_snap(src)
        p3 = [list(map(float, q)) for q in m["pts3d"]]
        p3[-1] = list(map(float, np.asarray(P, float)))
        self._cpr_set_ctrl(m, src, p3)
        self._meas_record(src, before)
        self._cpr_rebuild()
        idxs = self._cpr_ctrl_indices()
        if idxs:
            self._cpr["idx"] = int(idxs[-1])
        self._cpr_sync_bar()
        self._redraw_meas(src)
        self._refresh()
        return self._cpr_autotrack(src, mi, guided=True)

    def _cpr_probe_ok(self, which, mi, m, out, stop) -> bool:
        """The stop section can be shown (see _cpr_autotrack_probe)."""
        q = (out.get("detail") or {}).get("q")
        return bool(q is not None
                    and stop not in ("cancel", "existing", "aorta",
                                     "ostium", "graft")
                    and self._cpr is not None
                    and self._cpr_is_src(which, mi)
                    and len(m.get("pts3d") or []) >= 2)

    def _cpr_center_on_last(self, which, mi) -> None:
        """Both panes centred on the line's final (distal) edit point: the
        short axis on it, the long-axis pane and the crossing there."""
        try:
            if self._cpr is None or not self._cpr_is_src(which, mi):
                return
            idxs = self._cpr_ctrl_indices()
            if idxs:
                self._cpr["idx"] = int(idxs[-1])
            p3 = self._cpr_ctrl_pts3d()
            if p3:
                self._center = np.asarray(p3[-1], float).copy()
            self._cpr_sync_bar()
            self._cpr_center_map_on_current()
            self._redraw_meas(which)
            self._refresh()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    def _cpr_autotrack_probe(self, which, mi, m, out, stop):
        """Show the stop section in the left pane: the line gets a TEMPORARY
        end point there and its short-axis lands on it. Returns the points
        to restore, or None when not shown."""
        q = (out.get("detail") or {}).get("q")
        if (q is None or stop == "cancel" or self._cpr is None
                or not self._cpr_is_src(which, mi)):
            return None
        try:
            keep = [list(map(float, p)) for p in (m.get("pts3d") or [])]
            if len(keep) < 2:
                return None
            self._cpr_set_ctrl(m, which, keep + [list(map(float, q))])
            from multi_dicomviewer.core.cpr_autoextend import ExtendParams
            self._cpr_search_ring = {"q": list(map(float, q)),
                                     "r": float(ExtendParams().search_mm)}
            self._center = np.asarray(q, float).copy()   # the new centre
            self._cpr_rebuild()
            idxs = self._cpr_ctrl_indices()
            if idxs:
                self._cpr["idx"] = int(idxs[-1])
            self._cpr_sync_bar()
            self._cpr_center_map_on_current()
            self._redraw_meas(which)
            self._refresh()
            out["probe_shown"] = True
            return keep
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return None

    def _cpr_autotrack_probe_end(self, which, mi, m, keep) -> None:
        self._cpr_search_ring = None
        try:
            self._cpr_set_ctrl(m, which, keep)
            if keep:
                self._center = np.asarray(keep[-1], float).copy()
            if self._cpr is not None and self._cpr_is_src(which, mi):
                self._cpr_rebuild()
                idxs = self._cpr_ctrl_indices()
                if idxs:
                    self._cpr["idx"] = int(idxs[-1])
                self._cpr_sync_bar()
                self._cpr_center_map_on_current()
            self._redraw_meas(which)
            self._refresh()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    _AUTOTRACK_STEP_S = 0.0           # pause per Auto-Track step (full speed)
    _AUTOTRACK_DRAW_S = 0.15          # live view redrawn at most this often

    def _cpr_autotrack_view(self, which, P, course) -> None:
        """Auto-Track live view: the long-axis pane (the line's map pane,
        normally the right pane B) turns to CONTAIN the current course (its
        normal kept as close as possible to the current one, the vessel
        running left → right as before) and centres on the new point *P*
        (user 2026-11-19: back to following the last edit point — a fixed
        orientation was harder to follow)."""
        key = which
        c = getattr(self, "_cpr", None)
        if c is not None and c.get("src") in ("A", "B"):
            key = c.get("src")
        if key != "B" or not hasattr(self, "_frame"):
            return
        d = np.asarray(course, float)
        nd = float(np.linalg.norm(d))
        if nd < 1e-9:
            return
        d = d / nd
        u0, v0, n0 = (np.asarray(x, float) for x in self._frame["B"])
        n1 = n0 - float(n0 @ d) * d
        if float(np.linalg.norm(n1)) < 1e-3:
            n1 = v0 - float(v0 @ d) * d
        n1 = n1 / (float(np.linalg.norm(n1)) or 1.0)
        u1 = d if float(d @ u0) >= 0.0 else -d
        v1 = np.cross(n1, u1)
        self._frame["B"] = self._ortho(u1, v1)
        if hasattr(self, "_cross_ang"):
            self._cross_ang["B"] = 0.0
        P = np.asarray(P, float)
        self._center = P.copy()
        if hasattr(self, "_cpr_recenter_map_pane"):
            self._cpr_recenter_map_pane("B", P)
        else:
            self._pc["B"] = P.copy()

    # ---- Polygon = lasso while setting CPR lines (user 2026-11-18) ----------
    @staticmethod
    def _in_poly(x, y, poly) -> bool:
        inside = False
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            if (y1 > y) != (y2 > y):
                xc = x1 + (y - y1) * (x2 - x1) / ((y2 - y1) or 1e-12)
                if x < xc:
                    inside = not inside
        return inside

    def _cpr_lasso_ctx(self) -> bool:
        return getattr(self, "_mode", "3D") == "3D" and self._coro_work_on()

    def _cpr_lasso_begin(self, key) -> None:
        """_set_measure_type hook: Polygon picked while working on CPR lines
        → it becomes a lasso; Draw stops (its unfinished trace kept and
        restored after the lasso, or by the Draw button)."""
        if getattr(self, "_cpr_lasso_restoring", False):
            return
        if key != "polygon" or not self._cpr_lasso_ctx():
            return
        if getattr(self, "_cpr_lasso_stash", None) is not None:
            return                                   # already in a lasso
        d = getattr(self, "_draft", None)
        self._cpr_lasso_stash = {
            "type": getattr(self, "_meas_type", None),
            "draft": d if (d and d.get("type") == "polyline") else None,
            "pending": bool(getattr(self, "_coronary_mpr_pending", False)),
        }
        self._coronary_mpr_pending = False
        if hasattr(self, "_coronary_sync_ui"):
            try:
                self._coronary_sync_ui()
            except Exception:                            # noqa: BLE001
                pass

    def _cpr_lasso_restore(self) -> bool:
        """Back from the lasso to what was going on (Draw + its unfinished
        trace, or the plain edit). True if there was a lasso."""
        st = getattr(self, "_cpr_lasso_stash", None)
        if st is None:
            return False
        self._cpr_lasso_stash = None
        self._cpr_multi_del = False
        self._cpr_lasso_restoring = True
        try:
            if getattr(self, "_meas_on", False):
                self._set_measure_type(st["type"])
            if st["draft"] is not None:
                self._draft = st["draft"]
            self._coronary_mpr_pending = st["pending"]
        finally:
            self._cpr_lasso_restoring = False
        if hasattr(self, "_coronary_sync_ui"):
            try:
                self._coronary_sync_ui()
            except Exception:                            # noqa: BLE001
                pass
        for k in ("A", "B"):
            self._redraw_meas(k)
        return True

    # ---- 「複数点の削除」 (user 2026-11-26): right-click ▸ below 「点の削除」 →
    # draw a Polygon round the edit points → they are deleted (one Ctrl+Z).
    def _cpr_multi_del_ok(self, which, mi) -> bool:
        """Offered on the CPR line open in the short-axis (its map pane)."""
        c = self._cpr
        return (c is not None and which == c.get("src")
                and self._cpr_is_src(which, mi)
                and getattr(self, "_mode", "3D") == "3D")

    def _cpr_multi_del_add(self, menu, which, mi, after=None):
        """Put 「複数点の削除」 right below *after* (「点の削除」) — or at the
        end. Returns the action or None."""
        if not self._cpr_multi_del_ok(which, mi):
            return None
        from PyQt6.QtGui import QAction
        a = QAction(t("Delete multiple points"), menu)
        a.setToolTip(t("Polygon で囲んだ編集点をまとめて削除します"))
        acts = menu.actions()
        if after is not None and after in acts:
            i = acts.index(after)
            if i + 1 < len(acts):
                menu.insertAction(acts[i + 1], a)
            else:
                menu.addAction(a)
        else:
            menu.addAction(a)
        return a

    def _cpr_mid_add_act(self, menu, which, mi, vi):
        """「途中点の追加」 on an edit point of a CPR line (user 2026-12-20:
        the edit-point menu had 端点の追加 but not 途中点の追加 under it).
        None for anything else (a plain polyline keeps its own menu)."""
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return None
        if (m.get("type") != "polyline" or m.get("_lv") is not None
                or len(m.get("pts") or []) < 2):
            return None
        if not (m.get("_cpr_src") or self._cpr_is_cpr_line(m)
                or self._cpr_is_src(which, mi)):
            return None
        a = menu.addAction(t("途中点の追加"))
        a.setToolTip(t("この点と次の点（最後の点では前の点）の中間に点を"
                       "追加します"))
        a.setData(int(vi))
        return a

    def _cpr_mid_add(self, which, mi, vi) -> None:
        """「途中点の追加」 from edit point *vi*: a point half-way to the next
        point (the last point: to the one before), its 3-D point half-way
        too; the open short axis goes to it (as the outline's 途中点の追加)."""
        m = self._measures[which][mi]
        pts = list(m.get("pts") or [])
        n = len(pts)
        if n < 2:
            return
        i = min(max(int(vi), 0), n - 2)          # the edge i → i + 1
        a, b = pts[i], pts[i + 1]
        pts.insert(i + 1, ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0))
        m["pts"] = pts
        p3 = m.get("pts3d")
        if p3 and len(p3) == n:
            p3 = list(p3)
            q0, q1 = p3[i], p3[i + 1]
            p3.insert(i + 1, [(float(u) + float(w)) / 2.0
                              for u, w in zip(q0, q1)])
            m["pts3d"] = p3
        if self._cpr_is_src(which, mi) and self._cpr is not None:
            self._cpr_rebuild()
            self._cpr_goto_ctrl(i + 1)

    def _cpr_menu_layout(self, menu, which, mi, desel, top, bottom,
                         drop=()):
        """The CPR line's right-click menu (user 2026-12-19):

            選択を解除
            ──
            [CPR線短軸再計算 — only while the line is NOT open]
            端点の追加 / 途中点の追加 / 点の削除 /
            この点含め以降の遠位点全削除 / 複数点の削除 /
            ここでCPR線を分割 / CPR線を削除
            ──
            スプライン解除 / 上書き保存 / 名前を付けて保存… / 色を変更 /
            透明度を変更 / コピー  (+ the rest, as they were)
            ──
            この血管名 (✓) / 全血管名 (✓)
            CPRのPolyline番号 (✓, off by default; user 2026-12-21)

        *top* = {"recalc", "add", "del", "cut", "multi", "split",
        "delete"} and *bottom* = {"spline", "save", "save_as", "copy"}
        (None skipped; the colour / transparency submenus are found in
        the menu); *drop* = actions taken out (トレース再開 — replaced by
        端点の追加). The menu can be moved by dragging its frame. A
        plain polyline's menu is left as it is. Returns the 「端点の
        追加」 actions [(Auto), (Manual)] (None = not a CPR line) — see
        _cpr_end_add_how."""
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return None
        if not (m.get("_cpr_src") or self._cpr_is_cpr_line(m)
                or self._cpr_is_src(which, mi)):
            return None
        try:
            from multi_dicomviewer.ui.menu_drag import make_draggable
            make_draggable(menu)
        except Exception:                                # noqa: BLE001
            pass
        distal = None
        if (m.get("type") == "polyline" and m.get("_lv") is None
                and len(m.get("pts") or []) >= 2):
            # two items, each starting its own way at once (user 2026-12-30:
            # no AutoTrack / ManualTrack press after the menu any more)
            ea_auto = menu.addAction(t("端点の追加(Auto)"))   # (placed below)
            ea_auto.setData("auto")
            ea_auto.setToolTip(t(
                "短軸が今いる端（|◀ / ▶| で選ぶ：最初の点・最後の点）から、"
                "Auto-Track で線を自動延長します。止まったら短軸で中心を直し、"
                "AutoTrack か右クリックの「Auto-Track 開始」で続けます"))
            ea_man = menu.addAction(t("端点の追加(Manual)"))
            ea_man.setData("manual")
            ea_man.setToolTip(t(
                "短軸が今いる端（|◀ / ▶| で選ぶ：最初の点・最後の点）の先に"
                "点を置いて線を延長します（置いた点のまま）。右クリック、"
                "または SaveEdit / SaveNext / SaveExit で確定します"))
            distal = [ea_auto, ea_man]
        recalc = top.get("recalc")
        if recalc is not None and self._cpr_is_src(which, mi):
            recalc = None                        # (open already: not offered)
        add, dele = top.get("add"), top.get("delete")
        if add is not None:
            add.setText(t("途中点の追加"))
        if dele is not None:
            dele.setText(t("CPR線を削除"))
        sub = {}
        for a in menu.actions():
            sm = a.menu() if hasattr(a, "menu") else None
            if sm is not None:
                sub.setdefault(sm.title(), a)
        upper = [recalc, *(distal or ()), add, top.get("del"),
                 top.get("cut"), top.get("multi"), top.get("split"), dele]
        lower = [bottom.get("spline"), bottom.get("save"),
                 bottom.get("save_as"), sub.get(t("Change Color")),
                 sub.get(t("Change Transparency")), bottom.get("copy")]
        upper = [a for a in upper if a is not None]
        lower = [a for a in lower if a is not None]
        vname, vall = self._cpr_name_acts(       # この血管名 / 全血管名
            menu, self._cpr_name_vid(which, mi))
        num = self._cpr_num_act(menu)            # CPRのPolyline番号
        gone = {id(a) for a in drop if a is not None}
        if top.get("recalc") is not None and recalc is None:
            gone.add(id(top["recalc"]))
        placed = ({id(a) for a in upper + lower} | gone
                  | {id(num), id(vname), id(vall)})
        if desel is not None:
            placed.add(id(desel))
        rest = [a for a in menu.actions()
                if not a.isSeparator() and id(a) not in placed]
        for a in list(menu.actions()):
            menu.removeAction(a)
        if desel is not None:
            menu.addAction(desel)
            menu.addSeparator()
        for a in upper:
            menu.addAction(a)
        if lower or rest:
            menu.addSeparator()
        for a in lower + rest:
            menu.addAction(a)
        menu.addSeparator()
        menu.addAction(vname)
        menu.addAction(vall)
        menu.addAction(num)
        return distal

    # ---- 「端点の追加」 (user 2026-12-19; was 遠位点の追加): the end the
    # short axis is at (|◀ / ▶|: the line's first point or its last) is
    # extended; at neither (or no short axis on the line) → guided. Then
    # AutoTrack (user 2026-12-21: Auto-Track from that end, exactly the
    # short axis' 「Auto-Track 開始」 — see _end_add_autotrack) or
    # ManualTrack (the points as placed, the view free — Alt+drag; confirmed
    # with the right-click or SaveEdit / SaveNext / SaveExit; a first-point
    # (proximal) add keeps the line's order (first → last) and, once saved,
    # lets go of its parent and is connected again (接続)).
    def _cpr_end_add_vi(self, which, mi):
        """The end of CPR line *mi* of *which* the short axis is at: 0 (its
        first point) / the last index, or None (no short axis on the line,
        or between its ends)."""
        c = getattr(self, "_cpr", None)
        if c is None or c.get("src") != which or c.get("src_mi") != mi:
            return None
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return None
        n = len(m.get("pts3d") or m.get("pts") or [])
        k = self._cpr_at_ctrl()
        if k is None or n < 2:
            return None
        return 0 if k == 0 else (n - 1 if k == n - 1 else None)

    @staticmethod
    def _cpr_end_add_how(chosen, acts):
        """'auto' / 'manual' when *chosen* is one of the 「端点の追加(Auto)
        / (Manual)」 actions *acts* (from _cpr_menu_layout), else None."""
        if chosen is None or not acts:
            return None
        for a in acts:
            if chosen is a:
                how = a.data()
                return how if how in ("auto", "manual") else None
        return None

    def _cpr_end_add_run(self, which, mi, how=None) -> bool:
        """「端点の追加(Auto) / (Manual)」 picked on CPR line *mi* of
        *which*: the end the short axis is at is chosen and the extension
        starts that way at once (*how* 'auto' / 'manual', just after the
        menu has gone) — True — or the user is guided (False). *how* None:
        the end chosen only, AutoTrack / ManualTrack next (as before
        2026-12-30)."""
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return False
        if m.get("type") != "polyline" or len(m.get("pts") or []) < 2:
            return False
        vi = self._cpr_end_add_vi(which, mi)
        if vi is None:
            self._end_add_pick = None
            self._end_add_guide()
            self._coronary_sync_ui()
            return False
        self._end_add_pick = {"which": which, "id": m.get("id"),
                              "vi": int(vi)}
        if how in ("auto", "manual"):
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, lambda: self._end_add_start(how))
            return True
        self._coronary_sync_ui()
        try:
            self._cpr_autotrack_hint(t(
                "端点の追加：{end}を延長します。AutoTrack（その端から Auto-Track "
                "で自動延長）か ManualTrack（置いた点のまま）を押してください",
                end=(t("近位端（最初の点）") if vi == 0
                     else t("遠位端（最後の点）"))))
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _end_add_guide(self) -> None:
        """The short axis is not at an end of the line: how to choose one."""
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(
            self.window(), t("端点の追加"),
            t("このCPR線を短軸で開き、|◀ か ▶| で延長する端に短軸を移動して"
              "から「端点の追加」を選んでください（短軸が今いる端を延長"
              "します）。"))

    def _end_add_picking(self) -> bool:
        """An end chosen, AutoTrack / ManualTrack not pressed yet."""
        return getattr(self, "_end_add_pick", None) is not None

    def _end_add_how(self):
        """'auto' / 'manual' while a 端点の追加 is being drawn, else None."""
        d = getattr(self, "_draft", None)
        if isinstance(d, dict) and d.get("_end_add"):
            return d.get("_end_add_how")
        return None

    def _end_add_start(self, how) -> bool:
        """AutoTrack (*how* 'auto') / ManualTrack ('manual') pressed after
        「端点の追加」: the line opened for adding from the chosen end."""
        pk = getattr(self, "_end_add_pick", None)
        self._end_add_pick = None
        if not pk:
            return False
        which = pk["which"]
        lst = self._measures.get(which, [])
        mi = next((i for i, mm in enumerate(lst)
                   if mm.get("id") == pk["id"]), None)
        c = getattr(self, "_cpr", None)
        if (mi is None or c is None or c.get("src") != which
                or c.get("src_mi") != mi):
            # the short axis was closed / moved to another line meanwhile
            self._cpr_autotrack_hint(t(
                "端点の追加：短軸が閉じられたため取り消しました。もう一度"
                "「端点の追加」を選んでください"))
            self._coronary_sync_ui()
            return False
        m = lst[mi]
        vi = 0 if int(pk["vi"]) == 0 else len(m["pts"]) - 1
        if how == "auto":
            return self._end_add_autotrack(which, mi, vi)
        rid = m.get("id")
        self._cpr_resume_capture(which, mi)      # before _exit_cpr forgets it
        self._exit_cpr(keep_view=True)
        self._resume_trace(which, mi, vi)
        d = getattr(self, "_draft", None)
        if not (isinstance(d, dict) and d.get("resume_id") == rid):
            return False
        d["_end_add"] = "start" if vi == 0 else "end"
        d["_end_add_how"] = how
        d.pop("_band_n0", None)          # no band: as placed, the view free
        self._coro_manual_live = True
        try:
            sh = self.window()
            if hasattr(sh, "coronary_overlay_refresh"):
                sh.coronary_overlay_refresh()
        except Exception:                                # noqa: BLE001
            pass
        p3 = d.get("pts3d") or []
        if p3:
            self._coro_show_point(np.asarray(p3[-1], float))   # the end
        try:
            self._coronary_sync_ui()             # SaveEdit / Next / Exit on
        except Exception:                                # noqa: BLE001
            pass
        try:
            self._cpr_autotrack_hint(
                t("端点の追加（ManualTrack）：端の先に点を置いてください"
                  "（Rotation・Paging は Alt+ドラッグ）。右クリック、または "
                  "SaveEdit / SaveNext / SaveExit で確定します"))
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _end_add_autotrack(self, which, mi, vi) -> bool:
        """端点の追加 by AutoTrack (user 2026-12-21): Auto-Track from that
        end — exactly the short axis' right-click 「Auto-Track 開始」 there
        (from the first point the line is turned round for the run; the
        tree keeps its proximal → distal on the save). Where it stops, the
        stop section is shown: its centre set with a click, AutoTrack (or
        「Auto-Track 開始」) goes on; 「Auto-Track 終了」 / SaveNext /
        SaveExit when it can go no further."""
        c = getattr(self, "_cpr", None)
        if c is None or not self._cpr_autotrack_ok(which, mi, vi):
            self._cpr_autotrack_hint(t(
                "端点の追加：この線では Auto-Track を開始できません"))
            self._coronary_sync_ui()
            return False
        idxs = self._cpr_ctrl_indices()
        if idxs:                                 # the short axis on that end
            c["idx"] = int(idxs[0] if vi == 0 else idxs[-1])
            try:
                self._cpr_sync_bar()
            except Exception:                            # noqa: BLE001
                pass
        try:
            self._cpr_autotrack_hint(t(
                "端点の追加（AutoTrack）：{end}から Auto-Track で延長します。"
                "止まったら短軸で中心を直し、AutoTrack（または右クリックの"
                "「Auto-Track 開始」）で続けます。延ばせなければ SaveNext / "
                "SaveExit へ進みます",
                end=(t("近位端（最初の点）") if vi == 0
                     else t("遠位端（最後の点）"))))
        except Exception:                                # noqa: BLE001
            pass
        self._coronary_sync_ui()
        # no step-by-step view (user 2026-12-31): it runs to where it stops
        # without redrawing, and only that is shown
        self._cpr_at_quiet = True
        try:
            self._cpr_autotrack_resume()
        finally:
            self._cpr_at_quiet = False
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _track_point_check(self, d) -> None:
        """After a click added a point to draft *d* (Measure): ManualTrack's
        first point — a parent within 3 mm?"""
        self._band_pv_note(d)                    # the image it was set on
        self._manual_first_point_check(d)

    def _end_add_commit(self, d) -> None:
        """_commit_draft of a 端点の追加 line: a first-point add turned back
        (the line keeps its first → last order) and, once saved, connected
        again (its parent let go)."""
        if not (isinstance(d, dict) and d.get("_end_add")):
            return
        start = d.get("_end_add") == "start"
        self._end_add_done = {"start": start, "P": None}
        if start:
            d["pts"] = list(reversed(d["pts"]))
            if d.get("pts3d"):
                d["pts3d"] = list(reversed(d["pts3d"]))
                self._end_add_done["P"] = [float(c) for c in d["pts3d"][0]]

    def _cpr_end_add_draft(self) -> bool:
        """A 「端点の追加」 line is being extended (the draft)."""
        d = getattr(self, "_draft", None)
        return (isinstance(d, dict) and bool(d.get("_end_add"))
                and len(d.get("pts") or []) >= 2)

    def _cpr_end_add_flush(self) -> bool:
        """SaveEdit / SaveNext / SaveExit during 「端点の追加」: the line
        is confirmed first (as the right-click would, without its own
        SaveEdit — the button's save follows). True when confirmed."""
        if not self._cpr_end_add_draft():
            return False
        self._cpr_confirm_hold = True
        try:
            self._measure_finish_draft()
        finally:
            self._cpr_confirm_hold = False
        return True

    # ---- 「この点含め以降の遠位点全削除」 (user 2026-12-05; 12-19: this
    # point goes too, so named): right-click ▸ below 「点の削除」 — this edit
    # point and every one DISTAL to it go (the line runs proximal → distal:
    # AoRoute set). One Ctrl+Z.
    @staticmethod
    def _cpr_cut_ok(vi, n) -> bool:
        """Point *vi* and the ones after it can go: 2 points stay."""
        return vi is not None and 2 <= int(vi) <= n - 1

    def _cpr_cut_distal_add(self, menu, which, mi, vi, after=None):
        """Put 「この点含め以降の遠位点全削除」 right below *after* (「点の
        削除」) on the line open for editing; *vi* = the edit point. Greyed
        when fewer than 2 points would stay."""
        if vi is None or not self._cpr_multi_del_ok(which, mi):
            return None
        n = len(self._measures[which][mi].get("pts3d") or [])
        from PyQt6.QtGui import QAction
        a = QAction(t("この点含め以降の遠位点全削除"), menu)
        a.setToolTip(t("この編集点と、それより遠位（先）の編集点をすべて"
                       "削除します（Ctrl+Z で戻せます）"))
        a.setEnabled(self._cpr_cut_ok(vi, n))
        a.setData(int(vi))
        acts = menu.actions()
        if after is not None and after in acts:
            i = acts.index(after)
            if i + 1 < len(acts):
                menu.insertAction(acts[i + 1], a)
            else:
                menu.addAction(a)
        else:
            menu.addAction(a)
        return a

    def _cpr_cut_distal(self, which, mi, vi) -> bool:
        """Delete edit point *vi* and every one after it (distal) of line
        *mi* on *which*; at least 2 stay. True when deleted."""
        try:
            m = self._measures[which][mi]
        except (KeyError, IndexError, TypeError):
            return False
        p3 = [np.asarray(q, float) for q in (m.get("pts3d") or [])]
        vi = int(vi)
        if not self._cpr_cut_ok(vi, len(p3)):
            return False
        before = self._meas_pane_snap(which)
        gone = len(p3) - vi
        keep = p3[:vi]
        self._cpr_set_ctrl(m, which, keep)
        if self._cpr_is_src(which, mi):              # the short-axis follows
            self._cpr_edit_rebuild()
            self._cpr_goto_nearest_ctrl(keep[-1])
        self._meas_record(which, before)
        self._redraw_meas(which)
        self._cpr_autotrack_hint(t(
            "この点を含め遠位の編集点 {n} 点を削除しました（Ctrl+Z で戻せます）",
            n=gone))
        return True

    def _cpr_cut_distal_here(self) -> bool:
        """The short-axis right-click: from the edit point it sits on."""
        c = self._cpr
        k = self._cpr_at_ctrl() if c is not None else None
        if k is None:
            return False
        return self._cpr_cut_distal(c.get("src"), c.get("src_mi"), int(k))

    # ---- 「ここでCPR線を分割する」 (user 2026-11-30): an EDIT function —
    # right-click on the line being edited ▸ below 「複数点の削除」
    def _cpr_split_add(self, menu, which, mi, after=None, vi=None):
        """Put 「ここでCPR線を分割する」 right below *after* (「複数点の削
        除」) on the line open for editing; *vi* = the right-clicked edit
        point (the cut goes there), else the cut is at the click. Returns
        the action or None."""
        if not self._cpr_multi_del_ok(which, mi):
            return None
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is None or not hasattr(shell, "coronary_split_vessel"):
            return None
        from PyQt6.QtGui import QAction
        a = QAction(t("ここでCPR線を分割"), menu)
        a.setToolTip(t(
            "編集中の CPR 線をここで2本に分けます（編集内容は先に保存されます）。"
            "手前側が元の線のまま編集を続け、先の側は連番の新しい線になります"))
        a.setData(-1 if vi is None else int(vi))
        acts = menu.actions()
        if after is not None and after in acts:
            i = acts.index(after)
            if i + 1 < len(acts):
                menu.insertAction(acts[i + 1], a)
            else:
                menu.addAction(a)
        else:
            menu.addAction(a)
        return a

    def _cpr_split_point(self, which, mi, sx, sy, vi=None):
        """The 3-D point to cut at: edit point *vi*, else the point of the
        line nearest the click (screen px) — or None."""
        m = self._measures[which][mi]
        p3 = m.get("pts3d") or []
        p2 = m.get("pts") or []
        if len(p3) < 2 or len(p2) != len(p3):
            return None
        if vi is not None and 0 <= int(vi) < len(p3):
            return np.asarray(p3[int(vi)], float)
        best, bd = None, np.inf
        S = [np.asarray(self._cpr_screen_xy(which, q), float) for q in p2]
        c = np.array([float(sx), float(sy)])
        for k in range(len(S) - 1):
            a, b = S[k], S[k + 1]
            ab = b - a
            L = float(ab @ ab)
            tt = 0.0 if L <= 0 else min(1.0, max(0.0, float((c - a) @ ab) / L))
            d = float(np.linalg.norm(a + tt * ab - c))
            if d < bd:
                P0, P1 = np.asarray(p3[k], float), np.asarray(p3[k + 1], float)
                best, bd = P0 + tt * (P1 - P0), d
        return best

    def _cpr_split_run(self, act, which, mi, sx, sy) -> bool:
        vi = act.data() if act is not None else None
        vi = None if vi is None or int(vi) < 0 else int(vi)
        return self._cpr_split_here(which, mi, sx, sy, vi)

    def _cpr_split_here(self, which, mi, sx, sy, vi=None) -> bool:
        """「ここでCPR線を分割する」: the edits so far saved (as SaveNext:
        its own file / registered when new), the line cut at the point into
        two lines (CoronaryTreeWindow.split_vessel: the proximal part keeps
        the line, the distal one is a new serial line), then the proximal
        part opened for editing again (the edit goes on). False = nothing
        cut (cancelled / at an end)."""
        P = self._cpr_split_point(which, mi, sx, sy, vi)
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if P is None or shell is None \
                or not hasattr(shell, "coronary_split_vessel"):
            return False
        try:
            st = self._cpr_state_dict()
        except Exception:                                # noqa: BLE001
            st = None
        evid = getattr(self, "_coro_edit_vid", "") or ""
        if not self._cpr_register_to_tree(rearm=False):
            return False                         # not saved: nothing cut
        w = getattr(shell, "_corotree_win", None)
        vid = evid
        if not vid and w is not None and hasattr(w, "vid_for_path"):
            vid = w.vid_for_path(getattr(self, "_cpr_last_path", "") or "")
        uid = (w._bundle_uid(vid) if (vid and w is not None
                                      and hasattr(w, "_bundle_uid")) else None)
        if uid is None:
            return False
        pts = np.asarray(w._by_uid[uid]["tree"].vessels[vid].points, float)
        idx = int(np.argmin(np.linalg.norm(pts - P, axis=1)))
        # leave the edit (the session copy is stale after the cut)
        if self._cpr is not None:
            self._exit_cpr(keep_view=True)
        if hasattr(self, "_coro_edit_end"):
            self._coro_edit_end()
        self._cpr_parked = None
        ok = bool(shell.coronary_split_vessel(self, vid, idx))
        # the edit goes on: the proximal part (= the line) reopened, its
        # short axis at the cut end when cut, else where it was
        if isinstance(st, dict) and isinstance(st.get("state"), dict) and ok:
            st = dict(st)
            st["state"] = {k: v for k, v in st["state"].items()
                           if k != "idx"}
        if hasattr(shell, "coronary_resume_edit"):
            shell.coronary_resume_edit(vid, state=st)
        if ok and self._cpr is not None:
            try:
                self._cpr["idx"] = int(len(self._cpr["cl"].points) - 1)
                self._cpr_sync_bar()
                self._refresh()
            except Exception:                            # noqa: BLE001
                pass
        return ok

    def _cpr_multi_del_start(self) -> None:
        """Arm the Polygon (lasso) for 「複数点の削除」: the points inside the
        polygon the user now draws on the map pane are deleted."""
        if self._cpr is None:
            return
        if not getattr(self, "_meas_on", False) \
                and getattr(self, "_meas_btn", None) is not None:
            self._meas_btn.setChecked(True)          # Measure on for the lasso
            self._toggle_measure()
        self._cpr_sel = set()
        self._set_measure_type("polygon")            # → _cpr_lasso_begin
        self._cpr_multi_del = getattr(self, "_cpr_lasso_stash", None) is not None
        if self._cpr_multi_del:
            self._cpr_autotrack_hint(t(
                "削除する編集点を Polygon で囲んでください（閉じると削除）"))

    def _cpr_lasso_commit(self, which, pts_out) -> bool:
        """A finished Polygon while working on CPR lines: select what lies
        inside (the open line's edit points on its map pane, the tree line
        ends), drop the polygon, open the menu for the selection. True = it
        was a lasso (no Polygon measurement is made)."""
        if getattr(self, "_cpr_lasso_stash", None) is None \
                or not self._cpr_lasso_ctx() or len(pts_out) < 3:
            return False
        poly = [self._cpr_screen_xy(which, q) for q in pts_out]

        def inside(x, y):
            return self._in_poly(x, y, poly)
        c = getattr(self, "_cpr", None)
        n_edit = 0
        m = self._cpr_src_measure() if c is not None else None
        if m is not None and which == c.get("src"):
            sel = {k for k, q in enumerate(m.get("pts") or [])
                   if inside(*self._cpr_screen_xy(which, q))}
            self._cpr_sel_set(sel)
            n_edit = len(sel)
        self._coro_ends_select(which, inside=inside)
        n_end = len(self._coro_end_sel_get())
        sx, sy = poly[-1]
        from PyQt6.QtCore import QTimer
        multi = bool(getattr(self, "_cpr_multi_del", False))
        self._cpr_multi_del = False

        def menu():
            try:
                if multi:                            # 「複数点の削除」
                    self._coro_end_sel_clear() \
                        if hasattr(self, "_coro_end_sel_clear") else None
                    if n_edit:
                        self._cpr_lasso_restore()
                        self._cpr_sel_apply("delete")
                    self._cpr_sel = set()
                elif n_edit:
                    self._cpr_lasso_restore()        # map edit state for it
                    self._cpr_sel_menu(which, sx, sy)
                elif n_end:
                    self._coro_end_menu(which, sx, sy)
            finally:
                self._cpr_lasso_restore()
                for k in ("A", "B"):
                    self._redraw_geom(k)
        QTimer.singleShot(0, menu)                   # out of the pointer handler
        return True

    # ---- VR始点: pick the vessel's PROXIMAL start on a VR pane -------------
    # The left pane A shows a heart VR while Draw is armed; a click (no drag)
    # on it picks the vessel point under the cursor as the trace's FIRST point,
    # the map pane B jumps there (Slab MIP through it) and the user clicks the
    # distal points on B as usual. The trace drawn so far is overlaid on the VR
    # so it stays clear which vessel is being followed. Backends provide
    # _cpr_vr_ray(key, sx, sy, dvr) and the VR line drawing.

    #: Same CTA opacity ramp as the VR transfer function (HU, alpha), so the
    #: pick lands on the surface the user actually SEES.
    _CPR_VR_OP_HU = np.array([-1000.0, 80.0, 150.0, 250.0, 400.0, 600.0,
                              1000.0, 2000.0])
    _CPR_VR_OP_A = np.array([0.0, 0.0, 0.03, 0.12, 0.35, 0.60, 0.85, 0.95])
    #: Heart crop radius (mm) around the map-pane centre for the start VR —
    #: keeps the aortic root / ostia / AV grooves, drops most of the chest wall.
    _CPR_VR_CROP_MM = 70.0

    _CPR_VR_PICK = False

    def _cpr_vr_active(self) -> bool:
        return bool(getattr(self, "_cpr_vr_on", False))

    def _cpr_vr_pick_ok(self, key) -> bool:
        """A plain click on VR pane *key* picks the trace start point — OFF:
        VR表示 is for checking the CPR line's position only; the line is set on
        the map pane B (set _CPR_VR_PICK = True to bring the pick back)."""
        return (self._CPR_VR_PICK and self._cpr_vr_active() and key == "A"
                and bool(getattr(self, "_vr_on", {}).get(key))
                and self._cpr is None)

    def _cpr_vr_crop_mask(self):
        """Crop for the start VR. With the Epi model loaded: only the band near
        the Epi boundary (_cpr_vr_epi_band — where the coronaries run), so the
        chest wall / lungs / far chambers don't hide the vessels. Without Epi:
        a sphere of _CPR_VR_CROP_MM around the start-VR centre (the map pane's
        centre when VR始点 was pressed)."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return None
        if getattr(self, "_cpr_vr_no_epi", False):   # 「なし」: sphere only
            return self._cpr_vr_sphere_mask()
        # The Epi band (two distance transforms — seconds on a full CT) does
        # not depend on the crossing, so it is built ONCE per Epi + volume and
        # reused by every later VR表示, also after leaving / re-entering CPR.
        src = self._cpr_vr_epi_source()
        key = (float(self._CPR_VR_EPI_IN_MM), float(self._CPR_VR_EPI_OUT_MM),
               tuple(float(d) for d in self._dims))
        cache = getattr(self, "_cpr_vr_band_cache", None)
        if (src is not None and cache is not None and cache[0] is src
                and cache[1] is vol and cache[2] == key):
            band = cache[3]
        else:
            band = self._cpr_vr_epi_band()
            if src is not None and band is not None:
                bf = getattr(self, "_cpr_vr_band_file", None)
                ftag = bf[0] if bf is not None and bf[1] is src else None
                self._cpr_vr_band_cache = (src, vol, key, band, ftag)
        if band is not None and band.any():
            return band
        return self._cpr_vr_sphere_mask()

    def _coro_epi(self):
        """The ONE Epi the CoronaryTree tools use — the VR crop, the short-axis
        Epi line (CPR → Epi) and the gap-point snap — by fixed priority:

        1. "fulllv": the FullLv.json loaded for this 3DCT (its Epi is kept
           aside when it is applied, so a later EpiLv load can't replace it);
        2. "epilv":  an EpiLv.json Epi — loaded (drop / LV Load / Blood Load
           Epi) or saved and unchanged since;
        3. "lv":     an Epi made in LV mode and not saved (unsaved edits).

        Returns (kind, dict_or_None, surf_or_None); (None, None, None) when this
        3DCT has no Epi (→ the VR uses the 70 mm sphere)."""
        vol = getattr(self, "_vol", None)
        snap = getattr(self, "_full_lv_epi_snap", None)
        if (snap is not None and vol is not None and snap[0]() is vol
                and (snap[1] is not None or snap[2] is not None)):
            return "fulllv", snap[1], snap[2]
        d = getattr(self, "_lvv_epi_model_dict", None)
        d = d if isinstance(d, dict) else None
        surf = getattr(self, "_lvv_epi_surf", None)
        if d is not None or surf is not None:
            loaded = d is not None and d is getattr(self, "_lvv_epi_file_dict", None)
            return ("epilv" if loaded else "lv"), d, surf
        lv = getattr(self, "_lv", None)
        m = lv.get("model") if isinstance(lv, dict) else None
        s2 = getattr(m, "epi", None) if m is not None else None
        if s2 is not None:
            return "lv", None, s2
        return None, None, None

    def _cpr_vr_epi_source(self):
        """The object the VR Epi crop is derived from (the _coro_epi pick): its
        dict when it has a packed region, else its surface. A new load / trace
        gives a new object, so the band cache keyed on it is rebuilt. None = no
        Epi."""
        _k, d, surf = self._coro_epi()
        if isinstance(d, dict) and isinstance(d.get("region"), dict):
            return d
        return surf

    #: Epi band for the start VR: from _CPR_VR_EPI_IN_MM inside the Epi
    #: boundary to _CPR_VR_EPI_OUT_MM outside it (epicardial fat + coronaries).
    _CPR_VR_EPI_IN_MM = 3.0
    _CPR_VR_EPI_OUT_MM = 8.0

    def _cpr_vr_epi_band(self):
        """Bool [z,y,x] band around the Epi boundary (in/out mm above); None
        when no Epi is available / no scipy."""
        epi = self._cpr_vr_epi_region()
        if epi is None:
            return None
        epi = np.asarray(epi, bool)
        zs, ys, xs = np.where(epi)
        if len(zs) == 0:
            return None
        try:
            from scipy.ndimage import distance_transform_edt
        except Exception:                        # noqa: BLE001
            return None
        sx, sy, sz = (float(d) for d in self._dims)
        out_mm = float(self._CPR_VR_EPI_OUT_MM)
        in_mm = float(self._CPR_VR_EPI_IN_MM)
        mz = int(np.ceil(out_mm / sz)) + 2
        my = int(np.ceil(out_mm / sy)) + 2
        mx = int(np.ceil(out_mm / sx)) + 2
        z0, z1 = max(0, zs.min() - mz), min(epi.shape[0], zs.max() + mz + 1)
        y0, y1 = max(0, ys.min() - my), min(epi.shape[1], ys.max() + my + 1)
        x0, x1 = max(0, xs.min() - mx), min(epi.shape[2], xs.max() + mx + 1)
        sub = epi[z0:z1, y0:y1, x0:x1]
        smp = (sz, sy, sx)
        d_out = distance_transform_edt(~sub, sampling=smp)
        d_in = distance_transform_edt(sub, sampling=smp)
        band = ((~sub) & (d_out <= out_mm)) | (sub & (d_in <= in_mm))
        full = np.zeros(epi.shape, bool)
        full[z0:z1, y0:y1, x0:x1] = band
        return full

    def _cpr_vr_epi_region(self):
        """Full-volume bool [z,y,x] Epi interior for the VR表示 crop, from
        whichever Epi exists: a loaded EpiLv / FullLv with a packed 'region'
        (_vr_epi_full_mask), else the Epi SURFACE — the one kept after the Epi
        pass (traced, or loaded without a region) or the live Epi pass — packed
        on the fly (valve-clipped, coarse grid; cached per surface). Without the
        surface fallback a traced Epi fell back to the 70 mm sphere = the whole
        chest ("Epi があるのに範囲が広すぎる")."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return None
        kind, d, surf = self._coro_epi()
        epi = None
        if kind == "fulllv" and d is not getattr(self, "_lvv_epi_model_dict", None):
            epi = self._cpr_unpack_region(d)     # the kept FullLv Epi
        else:
            f = getattr(self, "_vr_epi_full_mask", None)
            epi = f() if callable(f) else None   # the live Epi slot's region
        if epi is not None and np.asarray(epi).any():
            return epi
        if surf is None:
            return None
        cache = getattr(self, "_cpr_vr_epi_cache", None)
        if cache is not None and cache[0] is surf and cache[1] == vol.shape:
            return cache[2]
        lvv = getattr(self, "_lvv", None) or {}
        valves = getattr(self, "_lv_valves", None) or {}
        mv = valves.get("mitral") or lvv.get("mitral")
        av = valves.get("aortic") or lvv.get("aortic")
        apex = lvv.get("apex")
        for cand in (getattr(self, "_lvv_epi_apex", None),
                     getattr(self, "_lv_apex", None),
                     getattr(getattr(surf, "axis", None), "apex", None)):
            if apex is None and cand is not None:
                apex = cand
        if apex is None:
            mv = av = None                       # no side to keep → no clipping
            apex = np.zeros(3)
        try:
            comp, bb, _v, _vm = surf.inside_mask_volumes(
                tuple(float(d) for d in self._dims), vol.shape,
                None if mv is None else (np.asarray(mv[0], float),
                                         np.asarray(mv[1], float)),
                None if av is None else (np.asarray(av[0], float),
                                         np.asarray(av[1], float)),
                np.asarray(apex, float))
        except Exception:                        # noqa: BLE001
            return None
        if comp is None:
            return None
        z0, z1, y0, y1, x0, x1 = (int(x) for x in bb)
        full = np.zeros(vol.shape, bool)
        full[z0:z1, y0:y1, x0:x1] = comp
        self._cpr_vr_epi_cache = (surf, vol.shape, full)
        return full

    def _cpr_unpack_region(self, d):
        """Full-volume bool [z,y,x] mask from an Epi dict's packed "region"
        (None when it has none / another volume shape)."""
        reg = d.get("region") if isinstance(d, dict) else None
        vol = getattr(self, "_vol", None)
        if not isinstance(reg, dict) or vol is None:
            return None
        try:
            import base64
            import zlib
            if [int(x) for x in reg.get("vol_shape", [])] != [int(x) for x in vol.shape]:
                return None
            shape = tuple(int(x) for x in reg["shape"])
            z0, z1, y0, y1, x0, x1 = (int(x) for x in reg["bbox"])
            raw = zlib.decompress(base64.b64decode(reg["packed"]))
            comp = np.unpackbits(np.frombuffer(raw, np.uint8))[
                :int(np.prod(shape))].reshape(shape).astype(bool)
            full = np.zeros(vol.shape, bool)
            full[z0:z1, y0:y1, x0:x1] = comp
            return full
        except Exception:                        # noqa: BLE001
            return None

    def _cpr_vr_sphere_mask(self):
        """Bool [z,y,x] sphere of _CPR_VR_CROP_MM around the start-VR centre."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return None
        c = getattr(self, "_cpr_vr_center", None)
        if c is None:
            return None
        sx, sy, sz = (float(d) for d in self._dims)
        R = float(self._CPR_VR_CROP_MM)
        nz, ny, nx = vol.shape
        ci = (float(c[2]) / sz, float(c[1]) / sy, float(c[0]) / sx)
        lo = [max(0, int(math.floor(ci[0] - R / sz))),
              max(0, int(math.floor(ci[1] - R / sy))),
              max(0, int(math.floor(ci[2] - R / sx)))]
        hi = [min(nz, int(math.ceil(ci[0] + R / sz)) + 1),
              min(ny, int(math.ceil(ci[1] + R / sy)) + 1),
              min(nx, int(math.ceil(ci[2] + R / sx)) + 1)]
        mask = np.zeros(vol.shape, bool)
        if any(h <= l for l, h in zip(lo, hi)):
            return mask
        zz, yy, xx = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        d2 = (((zz * sz) - float(c[2])) ** 2 + ((yy * sy) - float(c[1])) ** 2
              + ((xx * sx) - float(c[0])) ** 2)
        mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = d2 <= R * R
        return mask

    def _cpr_vr_first_hit(self, O, D, mask=None, shift=0.0, step=0.5):
        """March the ray O + t·D (volume mm) front-to-back through the HU volume
        with the VR opacity ramp (slid by *shift* HU, as the VR W/L does) and
        return the point where the accumulated opacity first reaches 0.25 —
        the visible surface under the cursor — or None if the ray hits nothing.
        Voxels outside *mask* (the VR crop) are transparent."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return None
        O = np.asarray(O, float)
        D = np.asarray(D, float)
        nd = float(np.linalg.norm(D))
        if nd < 1e-9:
            return None
        D = D / nd
        dims = np.asarray(self._dims, float)
        nz, ny, nx = vol.shape
        hi = np.array([nx - 1, ny - 1, nz - 1], float) * dims
        t0, t1 = 0.0, np.inf
        for i in range(3):                       # clip the ray to the volume box
            if abs(D[i]) < 1e-12:
                if O[i] < 0.0 or O[i] > hi[i]:
                    return None
                continue
            ta = (0.0 - O[i]) / D[i]
            tb = (hi[i] - O[i]) / D[i]
            t0 = max(t0, min(ta, tb))
            t1 = min(t1, max(ta, tb))
        if not np.isfinite(t1) or t1 <= t0:
            return None
        ts = np.arange(t0, t1, float(step))
        if len(ts) == 0:
            return None
        P = O[None, :] + ts[:, None] * D[None, :]
        ix = np.clip(np.rint(P[:, 0] / dims[0]).astype(np.intp), 0, nx - 1)
        iy = np.clip(np.rint(P[:, 1] / dims[1]).astype(np.intp), 0, ny - 1)
        iz = np.clip(np.rint(P[:, 2] / dims[2]).astype(np.intp), 0, nz - 1)
        hu = vol[iz, iy, ix].astype(float)
        if mask is not None:
            m = np.asarray(mask)
            if m.shape == vol.shape:
                hu = np.where(m[iz, iy, ix] > 0, hu, -1000.0)
        a = np.interp(hu, self._CPR_VR_OP_HU + float(shift), self._CPR_VR_OP_A)
        a = np.clip(a * (float(step) / 0.8), 0.0, 1.0)
        acc = 1.0 - np.cumprod(1.0 - a)
        k = int(np.argmax(acc >= 0.25))
        if acc[k] < 0.25:
            return None
        return P[k]

    def _cpr_vr_pick_start(self, key, sx, sy, dvr=None) -> bool:
        """VR click → the vessel point under (sx, sy) becomes the trace start.
        The visible surface hit is snapped along the view ray to the centre of
        the vessel-sized lumen there (a chamber-sized run is ignored, so a click
        on a chamber wall stays on the surface for the user to check)."""
        ray = self._cpr_vr_ray(key, sx, sy, dvr)
        if ray is None:
            return False
        O, D, mask, shift = ray
        P0 = self._cpr_vr_first_hit(O, D, mask=mask, shift=shift)
        if P0 is None:
            return False
        P = self._cpr_vr_snap(P0, D)
        self._cpr_vr_set_start(P)
        return True

    def _cpr_vr_snap(self, P0, D, max_lumen_mm=6.0, floor_hu=150.0):
        """Visible-surface hit *P0* → the vessel's lumen centre. First along the
        view ray *D*: the bright run just behind the surface, if it is VESSEL-
        sized (≤ *max_lumen_mm* deep — a chamber / aorta is deeper, then *P0*
        is kept so a chamber click is not dragged inside). Then a local 3-D
        HU-weighted centroid (r 2.5 mm) pulls a click on the vessel's flank
        onto its axis. (Not the MPR _snap_to_lumen: its in-plane cavity guard
        reads a vessel lying ACROSS the view as a cavity.)"""
        P0 = np.asarray(P0, float)
        D = np.asarray(D, float)
        D = D / max(1e-9, float(np.linalg.norm(D)))
        step = 0.25
        ds = np.arange(-1.0, 10.0 + step, step)
        hu = self._hu_along(P0, D, ds)
        if hu is None:
            return P0
        peak = float(hu.max())
        if peak < floor_hu:
            return P0
        thr = max(floor_hu, 0.5 * peak)
        bright = hu >= thr
        i0 = int(np.argmax(ds >= 0.0))
        idx = np.where(bright[i0:])[0]
        if len(idx) == 0:
            return P0
        i = i0 + int(idx[0])
        while i > 0 and bright[i - 1]:
            i -= 1
        j = i
        while j < len(ds) and bright[j]:
            j += 1
        if float(ds[j - 1] - ds[i]) > max_lumen_mm or j >= len(ds):
            return P0                             # chamber-deep → keep the surface
        w = hu[i:j] - thr + 1e-3
        P = P0 + float(np.dot(w, ds[i:j]) / float(w.sum())) * D
        return self._cpr_vr_centroid(P, thr)

    def _cpr_vr_centroid(self, P, thr, r_mm=2.5, iters=2):
        """HU-weighted centroid of the ≥*thr* voxels within *r_mm* of *P*
        (twice) — re-centres a point on a tube's axis. Skipped where the
        neighbourhood is mostly bright (a cavity, not a vessel)."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return np.asarray(P, float)
        dims = np.asarray(self._dims, float)
        nz, ny, nx = vol.shape
        P = np.asarray(P, float)
        for _ in range(int(iters)):
            c = P / dims
            rv = np.ceil(r_mm / dims).astype(int)
            x0, x1 = max(0, int(c[0]) - rv[0]), min(nx, int(c[0]) + rv[0] + 2)
            y0, y1 = max(0, int(c[1]) - rv[1]), min(ny, int(c[1]) + rv[1] + 2)
            z0, z1 = max(0, int(c[2]) - rv[2]), min(nz, int(c[2]) + rv[2] + 2)
            if x1 <= x0 or y1 <= y0 or z1 <= z0:
                break
            sub = vol[z0:z1, y0:y1, x0:x1].astype(float)
            zz, yy, xx = np.mgrid[z0:z1, y0:y1, x0:x1]
            X = xx * dims[0]
            Y = yy * dims[1]
            Z = zz * dims[2]
            inside = ((X - P[0]) ** 2 + (Y - P[1]) ** 2 + (Z - P[2]) ** 2
                      <= r_mm * r_mm)
            br = inside & (sub >= thr)
            n_in = int(inside.sum())
            if n_in == 0 or not br.any() or br.sum() > 0.75 * n_in:
                break
            w = (sub - thr + 1.0)[br]
            P = np.array([float((X[br] * w).sum() / w.sum()),
                          float((Y[br] * w).sum() / w.sum()),
                          float((Z[br] * w).sum() / w.sum())])
        return P

    def _cpr_vr_set_start(self, P) -> None:
        """Make *P* the first point of the trace on the map pane B: B's plane is
        centred on it (Slab MIP through the start) and the draft polyline starts
        there. A trace already in progress keeps its later points and only gets
        its start replaced (re-pick the start without losing the distal clicks)."""
        P = np.asarray(P, float)
        self._cpr_vr_start = P.copy()
        self._cpr_recenter_map_pane("B", P)
        d = getattr(self, "_draft", None)
        if (d is not None and d.get("pane") == "B"
                and d.get("type") == "polyline" and d.get("pts3d")
                and len(d["pts3d"]) == len(d.get("pts", [])) >= 2):
            d["pts3d"][0] = P
        else:
            d = {"type": "polyline", "pane": "B", "pts": [(0.0, 0.0)],
                 "pts3d": [P]}
            self._draft = d
            self._draft_redo = []
        d["pts"] = [self._world3d_to_out("B", Q) for Q in d["pts3d"]]
        self._refresh(reset_cam=False)
        self._redraw_geom("B")
        self._cpr_vr_line_update()
        if hasattr(self, "_set_active"):
            self._set_active("B")
        if hasattr(self, "_flash_active_frame"):
            self._flash_active_frame()

    def _cpr_vr_line_pts(self):
        """(points, start) to overlay on the start VR: the trace being drawn on
        B (3-D clicks) and the picked start point; ([], None) when off."""
        if not self._cpr_vr_active():
            return [], None
        d = getattr(self, "_draft", None)
        pts = []
        if (d is not None and d.get("pane") == "B"
                and d.get("type") == "polyline" and d.get("pts3d")):
            pts = [np.asarray(q, float) for q in d["pts3d"]]
        start = getattr(self, "_cpr_vr_start", None)
        if pts:
            start = pts[0]
        return pts, start

    def _cpr_vr_set_line_pts(self):
        """The CONFIRMED (right-click 確定) CPR line — not saved yet — as smooth
        3-D centreline points for the VR overlay, so it can be checked on the VR
        before Save. [] when the VR is off, there is no such line, or it is
        hidden (after Save the Coronary Tree tube shows it instead)."""
        if not self._cpr_vr_active():
            return []
        tgt = self._cpr_parked_target()
        if tgt is None:
            return []
        m = self._measures[tgt[0]][tgt[1]]
        if m.get("hidden") or m.get("_bulk_hidden"):
            return []
        ctrl = np.asarray(m["pts3d"], float)
        key = (id(m), ctrl.tobytes())
        cache = getattr(self, "_cpr_vr_set_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        try:
            step = max(0.5, float(min(self._dims)))
            cl = CenterLine.from_points(ctrl, step_mm=step)
            pts = np.asarray(cl.points, float)
        except Exception:                        # noqa: BLE001
            pts = ctrl
        if len(pts) > 400:                       # plenty for an on-screen line
            pts = pts[np.linspace(0, len(pts) - 1, 400).round().astype(int)]
        out = [np.asarray(q, float) for q in pts]
        self._cpr_vr_set_cache = (key, out)
        return out

    #: Half length (mm) of the centreline-crossing "+" drawn on the VR.
    _CPR_VR_CROSS_MM = 10.0

    def _cpr_vr_cross_segs(self):
        """The map pane B's centreline crossing for the VR overlay: a list of
        two 3-D segments (P0, P1) in volume mm, each _CPR_VR_CROSS_MM either
        side of the crossing along one of B's two centrelines — so the VR
        shows where the right pane's crossing is, and which way its lines run.
        [] when the VR is off or there is no crossing."""
        if not self._cpr_vr_active():
            return []
        c = getattr(self, "_center", None)
        fr = (getattr(self, "_frame", None) or {}).get("B")
        if c is None or fr is None:
            return []
        c = np.asarray(c, float)
        if not np.all(np.isfinite(c)):
            return []
        u, v = np.asarray(fr[0], float), np.asarray(fr[1], float)
        a = math.radians(float((getattr(self, "_cross_ang", None)
                                or {}).get("B", 0.0)))
        d1 = u * math.cos(a) + v * math.sin(a)
        d2 = -u * math.sin(a) + v * math.cos(a)
        L = float(self._CPR_VR_CROSS_MM)
        segs = []
        for d in (d1, d2):
            n = float(np.linalg.norm(d))
            if n > 1e-9:
                d = d / n
                segs.append((c - L * d, c + L * d))
        return segs

    def _cpr_vr_toggle(self) -> None:
        """VR始点 button: show (or hide) the heart VR on the left pane for
        picking the vessel's proximal start. Arms Draw if needed."""
        if self._cpr_vr_active():
            self._cpr_vr_stop()
            # Close VR with a confirmed (unsaved) line → its short-axis now, on
            # the left pane (the VR kept it un-built while open).
            if self._cpr is None and self._cpr_parked_target() is not None:
                pk = self._cpr_parked or {}
                m = pk.get("m")
                if m is not None and not m.get("_cpr_saved"):
                    self._cpr_ensure_built()
            return
        if getattr(self, "_vol", None) is None or self._mode != "3D":
            self._cpr_vr_sync_btn()
            return
        if not getattr(self, "_coronary_mpr_pending", False):
            self._coro_manual_live = False       # (not a ManualTrack line)
            self._coro_draw_vr_arm = True        # (the VR始点 trace only)
            try:
                self._coronary_draw()            # arms Measure + Polyline
            finally:
                self._coro_draw_vr_arm = False
        if not getattr(self, "_coronary_mpr_pending", False):
            self._cpr_vr_sync_btn()
            return
        # The VR crop: the band around the Epi when this 3DCT has one (the
        # _coro_epi pick: FullLv.json > EpiLv.json > LV-mode Epi), else the 70 mm
        # sphere around the crossing. No question.
        self._cpr_vr_no_epi = self._coro_epi()[0] is None
        self._cpr_vr_group_sync()
        self._cpr_vr_on = True
        self._cpr_vr_start = None
        # Centre the VR on the centreline crossing (as seen on the map pane B),
        # fresh every time: drop the last VR camera pose / pan of pane A.
        ctr = getattr(self, "_center", None)
        if ctr is None or not np.all(np.isfinite(np.asarray(ctr, float))):
            ctr = self._pc["B"]
        self._cpr_vr_center = np.asarray(ctr, float).copy()
        getattr(self, "_vr_view_saved", {}).pop("A", None)
        pan = getattr(self, "_vr_pan", None)
        if isinstance(pan, dict) and "A" in pan:
            pan["A"] = type(pan["A"])((0.0, 0.0)) if isinstance(
                pan["A"], (list, tuple)) else (0.0, 0.0)
        if hasattr(self, "set_side"):
            self.set_side("Bi")
        try:
            self._vr_set("A", True)              # crop: _cpr_vr_crop_mask
        except Exception:                        # noqa: BLE001
            self._cpr_vr_on = False
            raise
        finally:
            self._cpr_vr_sync_btn()
        self._cpr_vr_line_update()

    def _cpr_vr_has_epi(self) -> bool:
        """An Epi is already in memory (a loaded EpiLv / FullLv, or a traced
        Epi) that the VR crop could use."""
        if getattr(self, "_lvv_epi_surf", None) is not None:
            return True
        if getattr(self, "_lvv_epi_model_dict", None) is not None:
            return True
        lv = getattr(self, "_lv", None)
        m = lv.get("model") if isinstance(lv, dict) else None
        return getattr(m, "epi", None) is not None

    def territory_vr_shown(self) -> bool:
        """Coronary Tree ▸ Territory VR: whether that VR's image is on screen
        now (the CPR VR on pane A does not count) — for the 表示/非表示 label."""
        vr = getattr(self, "_vr_on", None) or {}
        keys = [k for k in ("B", "A")
                if vr.get(k) and not (k == "A" and self._cpr_vr_active())]
        if not keys:
            return False
        k = keys[0]
        if (getattr(self, "_vr_img_hidden", None) or {}).get(k):
            return False                         # Mac: image hidden, VR kept
        vol = getattr(self.pane[k], "vr_volume", None)
        if vol is not None and hasattr(vol, "GetVisibility"):
            return bool(vol.GetVisibility())     # Windows: volume hidden
        return True

    # ---- Epi data for the CPR VR: decided once per loaded 3DCT ----------------
    @staticmethod
    def _cpr_ref(obj):
        """A weak reference to *obj* (so the old volume can be freed), or a
        strong one when *obj* does not support weak references."""
        import weakref
        try:
            return weakref.ref(obj)
        except TypeError:
            return lambda: obj

    def _cpr_mark_full_lv(self) -> None:
        """apply_full_lv / Territory entry: a FullLv.json (the upper-level data)
        is loaded for this 3DCT — keep ITS Epi aside, so it stays the first
        choice of the CoronaryTree tools even if an EpiLv is loaded later."""
        self._full_lv_vol_ref = self._cpr_ref(getattr(self, "_vol", None))
        self._full_lv_name = getattr(self, "_lv_file_name", "") or ""
        d = getattr(self, "_lvv_epi_model_dict", None)
        surf = getattr(self, "_lvv_epi_surf", None)
        # Only an Epi that came from the file (apply_full_lv); the Territory
        # light entry with an in-session LV keeps its LV-mode Epi as "lv".
        if isinstance(d, dict) and d is getattr(self, "_lvv_epi_file_dict", None):
            self._full_lv_epi_snap = (self._full_lv_vol_ref, d, surf)
        self._cpr_vr_group_sync()

    def _cpr_full_lv_on(self) -> bool:
        return self._coro_epi()[0] == "fulllv"

    def _cpr_vr_refresh_crop(self) -> None:
        """Re-crop an open CPR VR after the Epi changed (keeps its view)."""
        if not (self._cpr_vr_active()
                and getattr(self, "_vr_on", {}).get("A")):
            return
        self._vr_set("A", False)
        self._vr_set("A", True)
        self._cpr_vr_line_update()
        self._cpr_vr_sync_btn()

    # ---- Ao 基部点 (user 2026-12-02) ------------------------------------
    # Entering CoronaryTreeモード asks for ONE point on the aortic root; a
    # trunk's (LM / LAD / LCX / RCA) end nearer it is proximal — the order
    # the points were placed in no longer matters (an RCA stored distal →
    # proximal gave a wrong territory). Kept with the CT's tree (.corotree).

    def _coro_ao_root(self):
        """The Ao 基部点 of this CT (world mm) or None."""
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is not None and hasattr(shell, "coronary_ao_root"):
            try:
                ao = shell.coronary_ao_root(self)
            except Exception:                            # noqa: BLE001
                ao = None
            if ao is not None:
                return np.asarray(ao, float)
        ao = getattr(self, "_coro_ao_local", None)
        return None if ao is None else np.asarray(ao, float)

    #: how the AoRoute点 is set (user 2026-12-11: like the MV-AoV point —
    #: the centreline crossing onto the aortic root, then the red button;
    #: a click on the image no longer sets it)
    _AO_HOW = ("センターライン交点を大動脈基部（冠動脈入口部の高さの大動脈の中心）"
               "に合わせて、赤い「AoRoute」ボタンを押してください。")

    def _coro_ao_require(self, force: bool = False) -> bool:
        """CoronaryTreeモード: the Ao 基部点 must be set — when it is not (or
        *force*: the 「AoRoute」 button, to set it again) the button turns
        red and waits: the centreline crossing is put on the aortic root,
        then the button pressed again sets it there (user 2026-12-11; the
        click on the image is gone). True when it is set already."""
        if getattr(self, "_mode", "3D") != "3D":
            return self._coro_ao_root() is not None
        if not force and self._coro_ao_root() is not None:
            return True
        first = not getattr(self, "_coro_ao_pick", False)
        resetting = self._coro_ao_root() is not None
        self._coro_ao_pick = True
        if getattr(self, "_coro_lm_pick", None) is not None:
            self._coro_lm_pick = None            # one waits at a time
            self._coro_lm_sync_btn()
            self._coro_lm_redraw()
        self._coro_ao_sync_btn()
        self._coro_ao_redraw_mark()              # the green + hidden (12-03)
        msg = t("AoRoute点を設定してください：") + t(self._AO_HOW)
        try:
            self._cpr_autotrack_hint(msg)
        except Exception:                                # noqa: BLE001
            pass
        if first and not resetting:              # a change: the hint only
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self.window(), t("AoRoute点"), msg)
        return False

    def _coro_ao_redraw_mark(self) -> None:
        """The green + of the AoRoute点 drawn again (shown / hidden)."""
        try:
            if hasattr(self, "_draw_coro_ao_mark"):
                self._draw_coro_ao_mark()        # VTK: just the mark
            else:
                self._refresh()                  # pygfx: a repaint
        except Exception:                                # noqa: BLE001
            pass

    #: the cursor this close (px) to the green + → the change hint
    _AO_HOVER_PX = 14.0

    def _coro_ao_hover(self, which, sx, sy) -> None:
        """The cursor over the green + of the AoRoute点 (user 2026-12-03):
        how to move it is shown (once per visit) — the button first (red),
        then a click on the image."""
        on = False
        try:
            pt = self._coro_ao_mark_pt(which)
            if pt is not None:
                if hasattr(self, "_world_to_qt"):
                    qx, qy = self._world_to_qt(which, pt[0], pt[1])
                else:
                    qx, qy = self._world_to_screen(which, pt[0], pt[1])
                on = (abs(qx - sx) <= self._AO_HOVER_PX
                      and abs(qy - sy) <= self._AO_HOVER_PX)
        except Exception:                                # noqa: BLE001
            on = False
        was = getattr(self, "_coro_ao_hovering", False)
        self._coro_ao_hovering = on
        if not on or was:
            return
        msg = t("AoRoute点の位置を変更するには、AoRouteボタンをクリックして赤にし、センターライン交点を大動脈基部に合わせてから、もう一度ボタンを押してください。")
        try:
            from PyQt6.QtGui import QCursor
            from PyQt6.QtWidgets import QToolTip
            QToolTip.showText(QCursor.pos(), msg)
        except Exception:                                # noqa: BLE001
            pass
        try:
            self._cpr_autotrack_hint(msg)
        except Exception:                                # noqa: BLE001
            pass

    def _coro_ao_pick_click(self, which, sx, sy) -> bool:
        """(A left-click on the image no longer sets the AoRoute点 — user
        2026-12-11: it confused; the crossing + the red button set it.)
        Never consumes the click."""
        return False

    def _coro_ao_set_at_crossing(self) -> bool:
        """The red 「AoRoute」 pressed: the AoRoute点 is set at the
        centreline crossing (as the MV-AoV point). True when set."""
        c = getattr(self, "_center", None)
        if c is None:
            return False
        P = np.asarray(c, float).reshape(-1)
        if P.size != 3 or not np.all(np.isfinite(P)):
            return False
        self._coro_ao_set(P)
        return True

    def _coro_ao_set(self, P) -> None:
        P = np.asarray(P, float).reshape(3)
        try:
            first = self._coro_ao_root() is None
        except Exception:                                # noqa: BLE001
            first = False
        self._coro_ao_local = P.copy()
        self._coro_ao_pick = False
        flipped = None
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is not None and hasattr(shell, "coronary_set_ao_root"):
            try:
                flipped = shell.coronary_set_ao_root(self, P)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        self._coro_lm_hidden_set().discard("AoRoute")   # set = shown
        self._coro_lm_save_file("AoRoute", P)    # red → green: its file
        self._coro_ao_sync_btn()
        try:
            self._coronary_sync_ui()             # Draw Line / Point usable now
        except Exception:                                # noqa: BLE001
            pass
        msg = t("AoRoute点を設定しました。幹はこの点に近い端を近位とします。")
        if flipped:
            msg += " " + t("（{n} 本の幹の向きを近位→遠位に揃えました）",
                           n=len(flipped))
        try:
            self._cpr_autotrack_hint(msg)
        except Exception:                                # noqa: BLE001
            pass
        try:
            self._refresh()
        except Exception:                                # noqa: BLE001
            pass
        # (user 2026-12-15) no 「AoRoute点が設定されました…」 note: the next
        # step is asked at once — the LMend / No-LM window (only while
        # neither is set; _coro_lmend_require returns quietly otherwise)
        from PyQt6.QtCore import QTimer
        ask = getattr(self, "_coro_lmend_require", None)
        then = self.__dict__.pop("_coro_ao_then", None)
        if callable(ask) and then != ask:
            QTimer.singleShot(0, ask)
        if callable(then):                       # 自動延長 waiting (12-03)
            QTimer.singleShot(0, then)

    def _settle_after_layout(self) -> None:
        """Finish the layout change (the CPR rows shown / hidden resize the
        image panes) and redraw both panes NOW, before the next click is
        taken (user 2026-12-02: right after トレース再開 / 編集 a click on the
        not-yet-redrawn picture was mapped with the NEW pane size and camera
        → the yellow point landed off the clicked spot). Clicks already
        queued wait (user input is excluded here)."""
        from PyQt6.QtCore import QEventLoop
        from PyQt6.QtWidgets import QApplication
        ex = QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
        try:
            QApplication.processEvents(ex)       # layout → pane resize
            panes = getattr(self, "pane", None) or {}
            for k in ("A", "B"):
                p = panes.get(k) if hasattr(panes, "get") else None
                if p is not None and hasattr(p, "render"):
                    p.render()                   # VTK: the frame drawn now
            if not any(hasattr(panes.get(k), "render") for k in ("A", "B")
                       if hasattr(panes, "get")):
                self._refresh()                  # pygfx: repaint request
            QApplication.processEvents(ex)       # its paint
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    #: the AoRoute点 mark on the image: a green + (user 2026-12-02)
    _AO_MARK_RGB = (40, 220, 70)

    def _coro_ao_mark_pt(self, key):
        """Where the green + of the AoRoute点 goes on pane *key* — (x, y) in
        that pane's 2-D (output-plane) coords, projected onto the shown
        plane — or None: not set, not CoronaryTreeモード, a VR pane, the
        short-axis pane."""
        try:
            cur = getattr(self, "_ct_current_mode", None)
            if callable(cur) and cur() != "coronary":
                return None
            if (getattr(self, "_vr_on", None) or {}).get(key):
                return None
            if getattr(self, "_cpr", None) is not None and key == "A":
                return None
            if getattr(self, "_mode", "3D") != "3D":
                return None
            if getattr(self, "_coro_ao_pick", False):
                return None              # 赤 = クリック待ち: + hidden (12-03)
            if "AoRoute" in self._coro_lm_hidden_set():
                return None              # 非表示 (right-click, 12-14)
            P = self._coro_ao_root()
            if P is None:
                return None
            x, y = self._world3d_to_out(key, np.asarray(P, float))
            return float(x), float(y)
        except Exception:                                # noqa: BLE001
            return None

    _AO_BTN_PICK = "QPushButton:checked{background:#c0392b;color:white;}"
    _AO_BTN_SET = ("QPushButton{background:#2e8b57;color:white;}"
                   "QPushButton:checked{background:#c0392b;color:white;}")

    def _coro_ao_make_btn(self, row):
        """The 「AoRoute」 button (user 2026-12-02; 2026-12-11 like the
        MV-AoV point): red = waiting — the centreline crossing onto the
        aortic root, then this button again sets it there; green = set
        (pressed: red again, to set it anew)."""
        from multi_dicomviewer.ui.study_browser import FitButton
        b = FitButton(t("AoRoute"))
        b.setCheckable(True)
        b.setStyleSheet(self._AO_BTN_PICK)
        b.setHelpToolTip(t(
            "AoRoute点（大動脈基部）を設定します。赤のときに、センターライン"
            "交点を大動脈基部（冠動脈入口部の高さの大動脈の中心）に合わせて"
            "このボタンを押すと、その位置に設定されます。幹（LM / LAD / LCX / "
            "RCA）は、この点に近い端を近位とします。緑 = 設定済み（押すと赤に"
            "戻り、設定し直せます）・赤 = 設定待ち。") + " "
            + t("ボタンを右クリックすると、表示 / 非表示を切り替えます。"))
        b.clicked.connect(lambda _=False: self._coro_ao_btn_clicked())
        self._coro_lm_btn_ctx(b, "AoRoute")      # right-click: 非表示 / 表示
        row.addWidget(b)
        btns = list(getattr(self, "_coro_ao_btns", []) or [])
        btns.append(b)
        self._coro_ao_btns = btns
        # LMend / Graft right of it (user 2026-12-14; LMend 12-15)
        b.lm_btns = self._coro_lm_make_btns(row)
        return b

    def _coro_ao_btn_clicked(self) -> None:
        if getattr(self, "_coro_ao_pick", False):
            # red: set at the centreline crossing (what waited goes on)
            if not self._coro_ao_set_at_crossing():
                self._coro_ao_sync_btn()
            return
        self.__dict__.pop("_coro_ao_then", None)  # by hand: nothing waits
        self._coro_ao_require(force=True)

    def _coro_ao_sync_btn(self) -> None:
        picking = bool(getattr(self, "_coro_ao_pick", False))
        have = self._coro_ao_root() is not None
        for b in getattr(self, "_coro_ao_btns", []) or []:
            if b is None:
                continue
            b.blockSignals(True)
            b.setChecked(picking)
            b.blockSignals(False)
            b.setText(t("AoRoute"))
            b.setStyleSheet(self._AO_BTN_SET if have else self._AO_BTN_PICK)

    # ---- LMend / Graft (user 2026-12-14; LMend 12-15) --------------------
    # Right of 「AoRoute」: 「LMend」 (the LM's end = its bifurcation, one
    # point; set again = moved; until 12-15 「LADos」「LCXos」, two points)
    # and 「Graft」 (a red ×, several): like AoRoute — pressed (red), the
    # centreline crossing put on the place, pressed again. Set → the LM is
    # traced from it toward the AoRoute点 and registered as 「LM」. 「No-LM」
    # (no LM: LAD / LCX leave the aorta apart) instead of an LMend. Every
    # Auto-Track of an LAD / LCX line stops ON the LMend (an RCA line just
    # before it) and never enters the graft side of an anastomosis near a
    # × (core.cpr_autoextend.set_landmarks). Right-click on a mark →
    # delete; Ctrl+Z undoes a Graft ×. Kept with the .corotree.json and a
    # Landmarks file each. Draw Point needs the LMend or No-LM.

    _LM_KINDS = ("LM", "Graft")
    _LM_LABEL = {"LM": "LMend", "Graft": "Graft"}
    _LM_OS_RGB = {"LM": (229, 57, 53)}
    _LM_GRAFT_RGB = (235, 40, 40)
    _LM_HIT_PX = 10.0

    def _coro_lm_get(self) -> dict:
        """{"ostia": {"LM": xyz}, "grafts": [xyz], "no_lm": bool} of this
        CT (an old LADos / LCXos pair read as one LMend at its middle)."""
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        d = None
        if shell is not None and hasattr(shell, "coronary_landmarks"):
            try:
                d = shell.coronary_landmarks(self)
            except Exception:                            # noqa: BLE001
                d = None
        if d is None:
            d = getattr(self, "_coro_lm_local", None) or {}
        from multi_dicomviewer.core.coronary_landmark_files import (
            normalize_ostia)
        ostia = normalize_ostia(d.get("ostia") or {})
        return {"ostia": ostia,
                "grafts": [np.asarray(p, float).reshape(3).copy()
                           for p in d.get("grafts") or []],
                "no_lm": bool(d.get("no_lm")) and "LM" not in ostia}

    def _coro_lm_put(self, ostia, grafts, no_lm=None) -> None:
        from multi_dicomviewer.core.coronary_landmark_files import (
            normalize_ostia)
        ostia = normalize_ostia(ostia)
        grafts = [np.asarray(p, float).reshape(3).copy() for p in grafts or []]
        if no_lm is None:                        # unchanged
            no_lm = self._coro_lm_get().get("no_lm", False)
        no_lm = bool(no_lm) and "LM" not in ostia
        self._coro_lm_local = {"ostia": ostia, "grafts": grafts,
                               "no_lm": no_lm}
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is not None and hasattr(shell, "coronary_set_landmarks"):
            try:
                shell.coronary_set_landmarks(self, ostia, grafts,
                                             no_lm=no_lm)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        self._coro_lm_register()
        self._coro_lm_sync_btn()
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass
        self._coro_lm_redraw()

    def _coro_lm_register(self) -> None:
        """This CT's ostia / Graft points handed to every Auto-Track on its
        volume."""
        vol = getattr(self, "_vol", None)
        if vol is None:
            return
        try:
            from multi_dicomviewer.core.cpr_autoextend import set_landmarks
            d = self._coro_lm_get()
            set_landmarks(vol, d["ostia"], d["grafts"])
        except Exception:                                # noqa: BLE001
            pass

    def _coro_lm_ostia_ok(self) -> bool:
        """The LMend set, or 「No-LM」 chosen."""
        d = self._coro_lm_get()
        return "LM" in d["ostia"] or bool(d.get("no_lm"))

    def _coro_lm_redraw(self) -> None:
        try:
            if hasattr(self, "_draw_coro_lm_marks"):
                self._draw_coro_lm_marks()       # VTK: just the marks
            else:
                self._refresh()                  # pygfx: a repaint
        except Exception:                                # noqa: BLE001
            pass

    def _coro_lm_make_btns(self, row) -> list:
        from multi_dicomviewer.ui.study_browser import FitButton
        tips = {
            "LM": t("LM の終点（LMend＝LAD と LCX の分岐部）を設定します。押して"
                    "赤にし、センターライン交点を分岐部に合わせて、もう一度"
                    "押します（設定し直すと移動）。設定すると、LMend から "
                    "AoRoute点へ向かって Auto-Track で LM を描き、大動脈で"
                    "止めて役割「LM」で登録します。AutoTrack の LAD・LCX の"
                    "線はこの点で止まり、役割 LAD・LCX で登録されます。LM が"
                    "ない場合は、ボタンの右クリックで「No-LM」を選びます。"
                    "画像上の点の右クリックで削除。"),
            "Graft": t("バイパス吻合部のグラフト側に赤い × を置きます（複数可）。"
                       "押して赤にし、センターライン交点をグラフト側に合わせて、"
                       "もう一度押します。Auto-Track は × の近く（2 mm）へ進まず、"
                       "自己血管を進みます。右クリックで削除、Ctrl+Z で取り消し。"),
        }
        out = []
        for k in self._LM_KINDS:
            b = FitButton(t(self._LM_LABEL[k]))
            b.setCheckable(True)
            b.setStyleSheet(self._AO_BTN_PICK)
            b.setHelpToolTip(tips[k] + " " + t(
                "ボタンを右クリックすると、表示 / 非表示を切り替えます。"))
            b.clicked.connect(lambda _=False, kk=k: self._coro_lm_btn_clicked(kk))
            self._coro_lm_btn_ctx(b, k)          # right-click: 非表示 / 表示
            from PyQt6.QtGui import QFontMetrics
            fm = QFontMetrics(b.font())
            labs = [t(self._LM_LABEL[k])] + ([t("No-LM")] if k == "LM"
                                             else [])
            b.setMinimumWidth(max(fm.horizontalAdvance(s) for s in labs)
                              + 18)              # never elided (Mac)
            row.addWidget(b)
            out.append(b)
        allb = list(getattr(self, "_coro_lm_btns", []) or [])
        allb.extend(out)
        self._coro_lm_btns = allb
        self._coro_lm_sync_btn()
        return out

    def _coro_lm_btn_clicked(self, kind) -> None:
        if getattr(self, "_coro_lm_pick", None) == kind:
            self._coro_lm_pick = None
            self._coro_lm_set_at_crossing(kind)
            self._coro_lm_sync_btn()
            self._coro_lm_redraw()
            return
        self._coro_lm_pick = kind
        if getattr(self, "_coro_ao_pick", False):
            self._coro_ao_pick = False           # one waits at a time
            self._coro_ao_sync_btn()
            self._coro_ao_redraw_mark()
        self._coro_lm_sync_btn()
        self._coro_lm_redraw()
        if kind == "Graft":
            msg = t("Graft：センターライン交点を吻合部のグラフト側に合わせて、"
                    "赤い「Graft」ボタンをもう一度押してください。")
        else:
            msg = t("LMend：センターライン交点を LM の分岐部（LAD と LCX の"
                    "分かれる所）に合わせて、赤い「LMend」ボタンをもう一度"
                    "押してください。")
        try:
            self._cpr_autotrack_hint(msg)
        except Exception:                                # noqa: BLE001
            pass

    def _coro_lm_set_at_crossing(self, kind) -> bool:
        c = getattr(self, "_center", None)
        if c is None:
            return False
        P = np.asarray(c, float).reshape(-1)
        if P.size != 3 or not np.all(np.isfinite(P)):
            return False
        d = self._coro_lm_get()
        if kind == "Graft":
            d["grafts"].append(P.copy())
            hs = self._coro_lm_hidden_set()
            if "Graft" in hs:                    # the new × shown, the rest
                hs.discard("Graft")              # stay hidden
                self._coro_lm_hidden_g = [Q.copy() for Q in d["grafts"][:-1]]
            self._coro_lm_put(d["ostia"], d["grafts"])
            self._coro_lm_undo_rec("add", P.copy(), len(d["grafts"]) - 1)
            self._coro_lm_save_file("Graft", P)  # each × its own file
            msg = t("Graft × を設定しました（{n} 個）。Auto-Track は × の近くへ"
                    "進みません。", n=len(d["grafts"]))
        else:
            P = self._cc_point(P)                # Center Correction (on)
            d["ostia"][kind] = P.copy()
            self._coro_lm_hidden_set().discard(kind)    # set = shown
            self._coro_lm_put(d["ostia"], d["grafts"], no_lm=False)
            self._coro_lm_save_file(kind, P)     # red → green: its file
            msg = t("{os} を設定しました。", os=self._LM_LABEL[kind])
        try:
            self._cpr_autotrack_hint(msg)
        except Exception:                                # noqa: BLE001
            pass
        if kind == "LM":
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, self._coro_lm_trace_lm)   # the LM line
        return True

    def _coro_lm_trace_lm(self):
        """The LMend just set: the LM traced from it toward the AoRoute点
        (MainWindow.coronary_lm_trace) and registered as 「LM」."""
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is None or not hasattr(shell, "coronary_lm_trace"):
            return None
        P = self._coro_lm_get()["ostia"].get("LM")
        if P is None:
            return None
        try:
            return shell.coronary_lm_trace(self, P)
        except Exception as exc:                         # noqa: BLE001
            import traceback
            traceback.print_exc()
            try:                                 # never silent (12-17, Mac)
                from multi_dicomviewer.ui.autotrack_progress import (
                    show_result)
                show_result(self.window(), t(
                    "LM の自動作成でエラーが発生しました: {e}",
                    e=f"{type(exc).__name__}: {exc}"), ok=False)
            except Exception:                            # noqa: BLE001
                pass
            return None

    # ---- CPR線設定 entry: AoRoute点 → LMend / No-LM (user 2026-12-15) ------
    def _coro_entry_landmarks(self) -> None:
        """CPR線設定 entered: the AoRoute点 first (as before), then the
        LMend / No-LM question — each only when not set yet."""
        if self._coro_ao_require():
            self._coro_lmend_require()
            return
        if getattr(self, "_coro_ao_pick", False):
            self._coro_ao_then = self._coro_lmend_require   # after AoRoute

    def _coro_lmend_require(self) -> bool:
        """The LMend or 「No-LM」 for this CT — when neither is set, a
        window asks: 「LMend設定」 → the LMend button waits (red) for the
        centreline crossing; 「No-LM」 → kept as No-LM (nothing waits).
        True when one of them is set already."""
        if getattr(self, "_mode", "3D") != "3D":
            return self._coro_lm_ostia_ok()
        if self._coro_lm_ostia_ok():
            return True
        if getattr(self, "_coro_lm_pick", None) == "LM":
            return False                         # waiting already
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(QMessageBox.Icon.Question, t("LMend点"),
                          t("LMがある場合はLMend点を設定してください。LMが"
                            "ない場合にはNo-LMを選択してください。画像を"
                            "見てLMがないことに気づいた場合はこのボタンの"
                            "右クリックでNo-LMを選択してください"),
                          QMessageBox.StandardButton.NoButton, self.window())
        b_set = box.addButton(t("LMend設定"),
                              QMessageBox.ButtonRole.AcceptRole)
        b_no = box.addButton(t("No-LM"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_set)
        self._coro_lm_box = box
        try:
            box.exec()
        finally:
            self._coro_lm_box = None
        hit = box.clickedButton()
        if hit is b_set:
            self._coro_lm_btn_clicked("LM")      # red: waits for the place
        elif hit is b_no:
            self._coro_lm_set_no_lm(True)
        return False

    def _coro_lm_set_no_lm(self, on: bool) -> None:
        """「No-LM」 on (the LMend removed, its file to _deleted; a NoLM
        file written) / off."""
        d = self._coro_lm_get()
        if on:
            had = d["ostia"].pop("LM", None) is not None
            self._coro_lm_put(d["ostia"], d["grafts"], no_lm=True)
            self._coro_lm_save_file("NoLM", None)
            if had:
                self._coro_lm_delete_file("LM")
            msg = t("No-LM（LM なし）にしました。AutoTrack を使えます。")
        else:
            self._coro_lm_put(d["ostia"], d["grafts"], no_lm=False)
            self._coro_lm_delete_file("NoLM")
            msg = t("No-LM を解除しました。")
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass
        try:
            self._cpr_autotrack_hint(msg)
        except Exception:                                # noqa: BLE001
            pass

    def _coro_lm_undo_rec(self, op, P, idx) -> None:
        """A Graft × added / deleted → the viewer's Ctrl+Z / Ctrl+Y."""
        rec = getattr(self, "_undo_record", None)
        if rec is None:
            return

        def _rm():
            d = self._coro_lm_get()
            for i, Q in enumerate(d["grafts"]):
                if np.allclose(Q, P):
                    del d["grafts"][i]
                    self._coro_lm_put(d["ostia"], d["grafts"])
                    self._coro_lm_delete_file("Graft", P)
                    return True
            return None

        def _add():
            d = self._coro_lm_get()
            d["grafts"].insert(min(idx, len(d["grafts"])), P.copy())
            self._coro_lm_put(d["ostia"], d["grafts"])
            self._coro_lm_save_file("Graft", P)
            return True

        if op == "add":
            rec(_rm, _add)
        else:
            rec(_add, _rm)

    def _coro_lm_sync_btn(self) -> None:
        pick = getattr(self, "_coro_lm_pick", None)
        try:
            d = self._coro_lm_get()
        except Exception:                                # noqa: BLE001
            d = {"ostia": {}, "grafts": []}
        btns = [b for b in getattr(self, "_coro_lm_btns", []) or []
                if b is not None]
        for i, b in enumerate(btns):
            k = self._LM_KINDS[i % len(self._LM_KINDS)]
            have = (bool(d["grafts"]) if k == "Graft"
                    else k in d["ostia"])
            if k == "LM":                        # No-LM: green, so named
                nolm = bool(d.get("no_lm")) and pick != "LM"
                have = have or nolm
                try:
                    b.setText(t("No-LM") if nolm else t("LMend"))
                except RuntimeError:
                    pass
            try:
                b.blockSignals(True)
                b.setChecked(pick == k)
                b.blockSignals(False)
                b.setStyleSheet(self._AO_BTN_SET if have
                                else self._AO_BTN_PICK)
            except RuntimeError:                         # deleted widget
                pass

    def _coro_lm_shown(self, key) -> bool:
        """The ostium / Graft marks are drawn on pane *key*."""
        try:
            cur = getattr(self, "_ct_current_mode", None)
            if callable(cur) and cur() != "coronary":
                return False
            if (getattr(self, "_vr_on", None) or {}).get(key):
                return False
            if getattr(self, "_cpr", None) is not None and key == "A":
                return False
            return getattr(self, "_mode", "3D") == "3D"
        except Exception:                                # noqa: BLE001
            return False

    def _coro_lm_mark_pts(self, key) -> list:
        """[(kind, index, label, rgb, (x, y))] on pane *key*'s 2-D coords:
        the ostia (a circle + label, the role colour) and the Graft ×s."""
        if not self._coro_lm_shown(key):
            return []
        d = self._coro_lm_get()
        self._coro_lm_register()                 # (a loaded tree's too)
        pick = getattr(self, "_coro_lm_pick", None)
        hs = self._coro_lm_hidden_set()
        hg = list(getattr(self, "_coro_lm_hidden_g", None) or [])
        out = []
        for k in ("LM",):
            P = d["ostia"].get(k)
            if P is None or pick == k:           # 赤 = waiting: hidden
                continue
            if k in hs:                          # 非表示 (12-14)
                continue
            try:
                x, y = self._world3d_to_out(key, P)
            except Exception:                            # noqa: BLE001
                continue
            out.append((k, 0, self._LM_LABEL[k], self._LM_OS_RGB[k],
                        (float(x), float(y))))
        for i, P in enumerate(d["grafts"]):
            if "Graft" in hs or any(np.allclose(P, Q) for Q in hg):
                continue                         # 非表示 (12-14)
            try:
                x, y = self._world3d_to_out(key, P)
            except Exception:                            # noqa: BLE001
                continue
            out.append(("Graft", i, "", self._LM_GRAFT_RGB,
                        (float(x), float(y))))
        return out

    #: the LMend label: this much (px) round its text still takes the click
    _LM_LABEL_PAD_PX = 3.0
    #: the AoRoute + : this close (px, either way) to its centre
    _AO_HIT_PX = 12.0

    def _coro_lm_label_box(self, which, qx, qy, label):
        """(x0, y0, x1, y1) in Qt px: the box of a mark's label (LMend) as
        each viewer draws it, the mark at (qx, qy) — VTK a bold billboard
        text of _rfs(13) px centred (22, 12) display px up-right of the
        mark; pygfx bold _rfs(11) pt above-right of it."""
        from PyQt6.QtGui import QFont, QFontMetricsF
        f = QFont()
        f.setBold(True)
        if hasattr(self, "_world_to_qt"):                # VTK
            try:
                dpr = float(self.pane[which].canvas.devicePixelRatioF())
            except Exception:                            # noqa: BLE001
                dpr = 1.0
            f.setPixelSize(max(1, int(self._rfs(13))))
            fm = QFontMetricsF(f)
            w, h = fm.horizontalAdvance(label), fm.height()
            cx, cy = qx + 22.0 / dpr, qy - 12.0 / dpr
            return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        f.setPointSize(max(1, int(self._rfs(11))))       # pygfx
        fm = QFontMetricsF(f)
        w, h = fm.horizontalAdvance(label) + 4.0, fm.height()
        return (qx + 8.0, qy - 8.0 - h, qx + 8.0 + w, qy - 8.0)

    def _coro_lm_hit(self, which, sx, sy):
        """(kind, index) of the mark under the cursor: an ostium (its circle
        or its label — user 2026-12-21: the 「LMend」 text too), a Graft ×,
        or ("AoRoute", 0) — the green + of the AoRoute点 (user 2026-12-21).
        None while a line is being clicked (its right-click confirms it)."""
        try:
            if self._coro_click_busy() in ("draw", "draft"):
                return None
        except Exception:                                # noqa: BLE001
            pass

        def to_qt(x, y):
            if hasattr(self, "_world_to_qt"):
                return self._world_to_qt(which, x, y)
            return self._world_to_screen(which, x, y)
        best = None
        pad = self._LM_LABEL_PAD_PX
        for k, i, lab, _c, (x, y) in self._coro_lm_mark_pts(which):
            try:
                qx, qy = to_qt(x, y)
            except Exception:                            # noqa: BLE001
                continue
            dd = float(np.hypot(qx - sx, qy - sy))
            if dd > self._LM_HIT_PX and lab:
                try:
                    x0, y0, x1, y1 = self._coro_lm_label_box(which, qx, qy,
                                                             lab)
                except Exception:                        # noqa: BLE001
                    continue
                if not (x0 - pad <= sx <= x1 + pad
                        and y0 - pad <= sy <= y1 + pad):
                    continue
                dd = self._LM_HIT_PX                     # (after a mark)
            elif dd > self._LM_HIT_PX:
                continue
            if best is None or dd < best[0]:
                best = (dd, (k, i))
        try:
            pt = self._coro_ao_mark_pt(which)
            if pt is not None:
                qx, qy = to_qt(pt[0], pt[1])
                if (abs(qx - sx) <= self._AO_HIT_PX
                        and abs(qy - sy) <= self._AO_HIT_PX):
                    dd = float(np.hypot(qx - sx, qy - sy))
                    if best is None or dd < best[0]:
                        best = (dd, ("AoRoute", 0))
        except Exception:                                # noqa: BLE001
            pass
        return None if best is None else best[1]

    def _coro_lm_menu(self, which, hit, sx, sy) -> None:
        """Right-click on an ostium / Graft mark: 「削除」「非表示」; on the
        AoRoute + : 「AoRoute を非表示」 (shown again from the AoRoute
        button's right-click, or when set again)."""
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QMenu
        kind, _i = hit
        menu = QMenu(self)
        if kind == "AoRoute":
            a_del = None
            a_hide = menu.addAction(t("{m} を非表示", m="AoRoute"))
        else:
            nm = self._LM_LABEL[kind] if kind != "Graft" else t("Graft ×")
            a_del = menu.addAction(t("{m} を削除", m=nm))
            a_hide = menu.addAction(t("{m} を非表示", m=nm))
        try:
            pos = self.pane[which].canvas.mapToGlobal(QPoint(int(sx), int(sy)))
        except Exception:                                # noqa: BLE001
            from PyQt6.QtGui import QCursor
            pos = QCursor.pos()
        chosen = menu.exec(pos)
        if hasattr(self, "_reset_pointer_state"):
            self._reset_pointer_state()
        if chosen is None:
            return
        if a_del is not None and chosen is a_del:
            self._coro_lm_delete(hit)
        elif chosen is a_hide:
            if kind == "AoRoute":
                self._coro_lm_set_hidden("AoRoute", True)
            else:
                self._coro_lm_hide_mark(hit)

    def _coro_lm_delete(self, hit) -> None:
        kind, i = hit
        d = self._coro_lm_get()
        if kind == "Graft":
            if not (0 <= i < len(d["grafts"])):
                return
            P = d["grafts"].pop(i)
            self._coro_lm_put(d["ostia"], d["grafts"])
            self._coro_lm_undo_rec("del", P, i)
            self._coro_lm_delete_file("Graft", P)
        else:
            if d["ostia"].pop(kind, None) is None:
                return
            self._coro_lm_put(d["ostia"], d["grafts"])
            self._coro_lm_delete_file(kind)
        try:
            self._cpr_autotrack_hint(t("{m} を削除しました。",
                                       m=self._LM_LABEL[kind]))
        except Exception:                                # noqa: BLE001
            pass

    # ---- 非表示 / one JSON file per point (user 2026-12-14) ---------------
    # Right-click on a mark → 「非表示」 (that one); right-click on the
    # AoRoute / LMend / Graft button → all of that kind 非表示 /
    # 表示. Only the drawing: every Auto-Track still uses them. A point set
    # again is shown. Each point is also kept as its own JSON file in
    # 「Landmarks」 beside the CT's CPR lines (core.coronary_landmark_files):
    # AoRoute / LMend (NoLM) when the button turns green, a Graft × when
    # placed; deleted → the file to _deleted. Dropped → the points back.

    def _coro_lm_hidden_set(self) -> set:
        hs = getattr(self, "_coro_lm_hidden", None)
        if hs is None:
            hs = self._coro_lm_hidden = set()
        return hs

    def _coro_lm_is_hidden(self, kind) -> bool:
        """All of *kind* hidden (a Graft: every ×, or the group)."""
        if kind in self._coro_lm_hidden_set():
            return True
        if kind == "Graft":
            hg = list(getattr(self, "_coro_lm_hidden_g", None) or [])
            try:
                g = self._coro_lm_get()["grafts"]
            except Exception:                            # noqa: BLE001
                g = []
            return bool(g) and all(any(np.allclose(P, Q) for Q in hg)
                                   for P in g)
        return False

    def _coro_lm_btn_ctx(self, b, kind) -> None:
        from PyQt6.QtCore import Qt
        try:
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(
                lambda pos, bb=b, kk=kind: self._coro_lm_btn_menu(
                    kk, bb.mapToGlobal(pos)))
        except Exception:                                # noqa: BLE001
            pass

    def _coro_lm_btn_menu(self, kind, gpos=None) -> None:
        """Right-click on the AoRoute / LMend / Graft button: that kind
        非表示 / 表示 (the Graft ×s all at once); on LMend also No-LM."""
        from PyQt6.QtWidgets import QMenu
        hidden = self._coro_lm_is_hidden(kind)
        if kind == "Graft":
            txt = (t("Graft × をすべて表示") if hidden
                   else t("Graft × をすべて非表示"))
        else:
            nm = "AoRoute" if kind == "AoRoute" else self._LM_LABEL[kind]
            txt = (t("{m} を表示", m=nm) if hidden
                   else t("{m} を非表示", m=nm))
        menu = QMenu(self)
        act = menu.addAction(txt)
        # 「AoRoute点削除」「LMend点削除」 (user 2026-12-19: no way to delete
        # them) — only while set
        a_del = None
        if kind == "AoRoute" and self._coro_ao_root() is not None:
            a_del = menu.addAction(t("AoRoute点削除"))
        elif kind == "LM" and "LM" in self._coro_lm_get()["ostia"]:
            a_del = menu.addAction(t("LMend点削除"))
        a_nolm = None
        if kind == "LM":                         # LMend ↔ No-LM (12-15)
            nolm = bool(self._coro_lm_get().get("no_lm"))
            a_nolm = menu.addAction(t("No-LM を解除") if nolm
                                    else t("No-LM（LM なし）にする"))
            a_nolm.setData(not nolm)
        if gpos is None:
            from PyQt6.QtGui import QCursor
            gpos = QCursor.pos()
        hit = menu.exec(gpos)
        if hit is act:
            self._coro_lm_set_hidden(kind, not hidden)
        elif a_del is not None and hit is a_del:
            if kind == "AoRoute":
                self._coro_ao_delete()
            else:
                self._coro_lm_delete(("LM", 0))
        elif a_nolm is not None and hit is a_nolm:
            self._coro_lm_set_no_lm(bool(a_nolm.data()))

    def _coro_lm_set_hidden(self, kind, hide: bool) -> None:
        hs = self._coro_lm_hidden_set()
        if hide:
            hs.add(kind)
        else:
            hs.discard(kind)
            if kind == "Graft":
                self._coro_lm_hidden_g = []
        if kind == "AoRoute":
            self._coro_ao_redraw_mark()
        else:
            self._coro_lm_redraw()

    def _coro_ao_delete(self) -> bool:
        """「AoRoute点削除」: the AoRoute点 gone — from its tree, this
        viewer and the CPR folder (AoRoute.json to _deleted). True when
        there was one."""
        if self._coro_ao_root() is None:
            return False
        self._coro_ao_local = None
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is not None and hasattr(shell, "coronary_set_ao_root"):
            try:
                shell.coronary_set_ao_root(self, None)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        self._coro_lm_delete_file("AoRoute")
        self._coro_ao_after_change()
        try:
            self._cpr_autotrack_hint(t("AoRoute点を削除しました。"))
        except Exception:                                # noqa: BLE001
            pass
        return True

    def _coro_ao_after_change(self) -> None:
        self._coro_ao_sync_btn()
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass
        self._coro_ao_redraw_mark()
        try:
            self._refresh()
        except Exception:                                # noqa: BLE001
            pass

    def _coro_lm_known_dir(self) -> str:
        """The folder this CT's point files are in: the CPR folder, else
        the one noted with its tree ("" = unknown)."""
        d = ""
        try:
            d = self._cpr_next_dir() or ""
        except Exception:                                # noqa: BLE001
            d = ""
        if d:
            return d
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is not None and hasattr(shell, "coronary_lm_dir"):
            try:
                d = shell.coronary_lm_dir(self) or ""
            except Exception:                            # noqa: BLE001
                d = ""
        return d

    def _coro_lm_noted_dir(self) -> str:
        """The CPR folder set / noted for this CT — whether it is still
        there or not ("" = none)."""
        d = ""
        try:
            d = str((getattr(self, "_cpr_next_dirs", None) or {}).get(
                self._cpr_series_uid(), "") or "")
        except Exception:                                # noqa: BLE001
            d = ""
        if d:
            return d
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is not None and hasattr(shell, "coronary_lm_dir"):
            try:
                d = shell.coronary_lm_dir(self) or ""
            except Exception:                            # noqa: BLE001
                d = ""
        return d

    def _cpr_sync_files(self) -> dict:
        """A CT opened (again) / the CPR setting entered: what this session
        kept from files that are no longer where they were saved — moved /
        renamed / deleted by hand (user 2026-12-19: the old CPR@003 moved
        into 「OLD」 and its lines were back on a new start) — is dropped:
        the Coronary Tree's lines of this CT whose .cpr.json is gone (its
        .corotree.json still there → kept), the session's saved lines on
        the image, and the AoRoute / LMend (_coro_lm_sync_files). Lines
        never saved stay. Returns {"tree": [names], "lines": n,
        "points": [kinds]}."""
        import os
        out = {"tree": [], "lines": 0, "points": []}
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if shell is not None and hasattr(shell, "coronary_drop_missing"):
            try:
                out["tree"] = list(shell.coronary_drop_missing(self) or [])
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        ms = getattr(self, "_measures", None)
        if (isinstance(ms, dict) and getattr(self, "_cpr", None) is None
                and getattr(self, "_draft", None) is None):
            for k in ("A", "B"):
                lst = ms.get(k) or []
                keep = []
                for m in lst:
                    p = (m.get("_cpr_saved") or m.get("_cpr_file")
                         if isinstance(m, dict) else None)
                    if isinstance(p, str) and p and not os.path.isfile(p):
                        if m.get("id") is not None and hasattr(
                                self, "measurement_removed"):
                            try:
                                self.measurement_removed.emit(int(m["id"]))
                            except Exception:            # noqa: BLE001
                                pass
                        out["lines"] += 1
                        continue
                    keep.append(m)
                if len(keep) != len(lst):
                    lst[:] = keep
            if out["lines"]:
                pk = getattr(self, "_cpr_parked", None) or {}
                if pk.get("m") is not None and self._cpr_find_measure(
                        pk["m"]) is None:
                    self._cpr_parked = None
                self._cpr_vr_saved_cache = None
                for k in ("A", "B"):
                    try:
                        self._redraw_meas(k)
                    except Exception:                    # noqa: BLE001
                        pass
        try:
            out["points"] = list(self._coro_lm_sync_files() or [])
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        n = len(out["tree"]) + out["lines"] + len(out["points"])
        if n:
            try:
                self._cpr_autotrack_hint(t(
                    "保存先から無くなったファイルのデータ（CPR線 {n} 本・点 {p} "
                    "個）は読み込みません", n=len(out["tree"]) + out["lines"],
                    p=len(out["points"])))
            except Exception:                            # noqa: BLE001
                pass
        return out

    def _coro_lm_note_dir(self, folder) -> None:
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if folder and shell is not None and hasattr(shell,
                                                    "coronary_note_lm_dir"):
            try:
                shell.coronary_note_lm_dir(self, folder)
            except Exception:                            # noqa: BLE001
                pass

    def _coro_lm_sync_files(self) -> list:
        """A CT opened (again): the AoRoute / LMend kept with its tree in
        this session but whose file is no longer in the CPR folder (deleted
        there by hand) goes too (user 2026-12-19: deleted files, the points
        still shown). The folder unknown / gone → nothing changes. Returns
        the kinds dropped."""
        import os
        from multi_dicomviewer.core.coronary_landmark_files import (
            FOLDER_NAME, folder_files, read_file)
        folder = self._coro_lm_known_dir()
        if not folder or not os.path.isdir(folder):
            # the folder they were saved in is gone (moved / renamed by
            # hand — user 2026-12-19: CPR@003 into 「OLD」): they go too
            folder = self._coro_lm_noted_dir()
            if not folder or os.path.isdir(folder):
                return []
        try:
            uid = str(self._cpr_series_uid() or "").split("#", 1)[0]
        except Exception:                                # noqa: BLE001
            uid = ""
        kinds = set()
        for d in (folder, os.path.join(folder, FOLDER_NAME)):
            if not os.path.isdir(d):
                continue
            for p in folder_files(d):
                r = read_file(p) or {}
                ru = str((r.get("series") or {}).get("series_uid", "")
                         or "").split("#", 1)[0]
                if not uid or not ru or ru == uid:
                    kinds.add(str(r.get("kind") or ""))
        dropped = []
        if self._coro_ao_root() is not None and "AoRoute" not in kinds:
            self._coro_ao_local = None
            shell = (self._ct_mode_shell()
                     if hasattr(self, "_ct_mode_shell") else None)
            if shell is not None and hasattr(shell, "coronary_set_ao_root"):
                try:
                    shell.coronary_set_ao_root(self, None)
                except Exception:                        # noqa: BLE001
                    import traceback
                    traceback.print_exc()
            dropped.append("AoRoute")
            self._coro_ao_after_change()
        d = self._coro_lm_get()
        if "LM" in d["ostia"] and not kinds & {"LMend", "LADos", "LCXos"}:
            d["ostia"].pop("LM", None)
            self._coro_lm_put(d["ostia"], d["grafts"])
            dropped.append("LMend")
        return dropped

    def _coro_lm_hide_mark(self, hit) -> None:
        """「非表示」 on a mark: an ostium (its kind), one Graft ×."""
        kind, i = hit
        if kind != "Graft":
            self._coro_lm_set_hidden(kind, True)
            return
        g = self._coro_lm_get()["grafts"]
        if 0 <= i < len(g):
            hg = list(getattr(self, "_coro_lm_hidden_g", None) or [])
            hg.append(np.asarray(g[i], float).copy())
            self._coro_lm_hidden_g = hg
        self._coro_lm_redraw()

    def _coro_lm_default_base(self) -> str:
        """Where the 「Landmarks」 folder goes by default: the CPR lines'
        folder, else the folder above the CT's ("" = unknown)."""
        base = ""
        try:
            base = self._cpr_next_dir() or ""
        except Exception:                                # noqa: BLE001
            base = ""
        if not base and hasattr(self, "_lv_save_dir"):
            try:
                base = self._lv_save_dir() or ""
            except Exception:                            # noqa: BLE001
                base = ""
        return base

    def _coro_lm_file_dir(self, create: bool = False) -> str:
        """The folder this CT's AoRoute / LMend / NoLM / Graft files go
        into ("" = none): the CPR folder itself (user 2026-12-17: CPR@… —
        with LM.cpr.json and the DrawPoint_… folders; no 「Landmarks」
        folder any more). *create* (a file is about to be written) and no
        CPR folder yet → asked ONCE, as the CPR folder (then used for the
        CPR lines, LM and Draw Point too); cancelled → ""."""
        d = self._cpr_next_dir()
        if d or not create:
            return d
        picked = self._coro_lm_ask_dir(self._cpr_dir_start())
        if not picked:
            try:
                self._cpr_autotrack_hint(t(
                    "CPR線の保存先フォルダを選ばなかったため、点はファイルに"
                    "保存していません（点は設定されています。次に点を設定すると"
                    "もう一度確認します）"))
            except Exception:                            # noqa: BLE001
                pass
            return ""
        return self._cpr_next_set(picked)

    def _coro_lm_ask_dir(self, base: str) -> str:
        """The CPR folder (CPR@…), asked when a point is first saved
        ('' = cancelled)."""
        from PyQt6.QtWidgets import QFileDialog
        return QFileDialog.getExistingDirectory(
            self.window(),
            t("CPR線の保存先フォルダを選んでください（AoRoute・LMend・LM と"
              "CPR線、Draw Point のフォルダをこの中に保存します）"),
            base) or ""

    def _coro_lm_file_kind(self, kind) -> str:
        from multi_dicomviewer.core.coronary_landmark_files import OSTIUM_KIND
        return OSTIUM_KIND.get(kind, kind)

    def _coro_lm_save_file(self, kind, P) -> str:
        try:
            from multi_dicomviewer.core.coronary_landmark_files import (
                save_point)
            folder = self._coro_lm_file_dir(create=True)
            if not folder:
                return ""
            self._coro_lm_note_dir(folder)       # checked on a re-open
            series = dict((self._lv_series_meta()
                           if hasattr(self, "_lv_series_meta") else {}) or {})
            # the CT's folder: a dropped point file opens its 3DCT (12-19)
            try:
                series["src_dir"] = (self._lv_series_dir()
                                     if hasattr(self, "_lv_series_dir")
                                     else "") or ""
            except Exception:                            # noqa: BLE001
                series["src_dir"] = ""
            return save_point(folder, self._coro_lm_file_kind(kind), P,
                              series)
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return ""

    def _coro_lm_delete_file(self, kind, P=None) -> list:
        try:
            from multi_dicomviewer.core.coronary_landmark_files import (
                delete_point)
            folder = self._coro_lm_file_dir()
            if not folder:
                return []
            out = delete_point(folder, self._coro_lm_file_kind(kind), P)
            # (the old layout: its 「Landmarks」 folder inside the CPR one)
            import os
            from multi_dicomviewer.core.coronary_landmark_files import (
                FOLDER_NAME)
            old = os.path.join(folder, FOLDER_NAME)
            if os.path.isdir(old):
                out += delete_point(old, self._coro_lm_file_kind(kind), P)
            return out
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return []

    # ---- Draw Point (user 2026-12-11) ------------------------------------
    # Points are clicked on the coronaries (the 5 mm slab MIP: the
    # brightest point on the line of sight); Draw Point again → each point
    # grown into a centreline both ways at once (core.coronary_seedtrace,
    # the point nearest the AoRoute点 first; the question 「これらのPoint
    # から内腔中心線を設定していいですか？」 dropped, user 2026-12-28).
    # A point can be dragged; Ctrl+Z / Ctrl+Y undo / redo the points.

    _SEED_RGB = (255, 170, 0)
    _SEED_HIT_PX = 10.0
    _SEED_BTN_GO = "QPushButton{background:#2e8b57;color:white;}"

    def _seed_on(self) -> bool:
        return getattr(self, "_seed_state", None) == "placing"

    def _seed_pts_get(self) -> list:
        return [np.asarray(p, float) for p in
                (getattr(self, "_seed_pts", None) or [])]

    # Groups (user 2026-12-12): each point belongs to LAD / LCX / RCA — the
    # one chosen with the buttons right of Draw Point (none at first, one
    # at a time); only the chosen group's points are shown (and grabbed);
    # Ctrl+Z / Ctrl+Y undo / redo within the chosen group.
    # (user 2026-12-18) + LM: when the auto LM could not be made, the LM's
    # CPR line is drawn by hand — its line gets the role LM
    _SEED_GROUPS = ("LM", "LAD", "LCX", "RCA")
    _SEED_GRP_RGB = {"LM": (229, 57, 53),
                     "LAD": (111, 168, 220), "LCX": (191, 144, 0),
                     "RCA": (147, 196, 125)}     # = the tree's ROOT_COLORS

    def _seed_grps_get(self) -> list:
        """The group of each point (parallel to _seed_pts_get)."""
        n = len(getattr(self, "_seed_pts", None) or [])
        g = list(getattr(self, "_seed_grps", None) or [])[:n]
        return g + [None] * (n - len(g))

    def _seed_group_cur(self):
        return getattr(self, "_seed_group", None)

    def _seed_vis_idx(self) -> list:
        """Indices of the chosen group's points (the others hidden)."""
        g = self._seed_group_cur()
        return [k for k, gg in enumerate(self._seed_grps_get()) if gg == g]

    def _seed_rgb(self):
        return self._SEED_GRP_RGB.get(self._seed_group_cur(), self._SEED_RGB)

    def _seed_grp_pts(self, g) -> list:
        return [P for P, gg in zip(self._seed_pts_get(),
                                   self._seed_grps_get()) if gg == g]

    def _seed_set_grp_pts(self, g, pts, sers=None) -> None:
        """Group *g*'s points replaced by *pts* (their series ids *sers*)
        IN PLACE — the other groups' points and the set order kept (more
        points: the rest after the group's last one)."""
        pts = [np.asarray(p, float) for p in pts]
        sers = (list(sers) + [None] * len(pts))[:len(pts)] \
            if sers is not None else [None] * len(pts)
        P0, G0, S0 = (self._seed_pts_get(), self._seed_grps_get(),
                      self._seed_sers_get())
        idx = [k for k, gg in enumerate(G0) if gg == g]
        oP, oG, oS = [], [], []
        j = 0
        last = idx[-1] if idx else None
        for k in range(len(P0)):
            if G0[k] != g:
                oP.append(P0[k]); oG.append(G0[k]); oS.append(S0[k])
            elif j < len(pts):
                oP.append(pts[j]); oG.append(g); oS.append(sers[j])
                j += 1
            if k == last:
                while j < len(pts):
                    oP.append(pts[j]); oG.append(g); oS.append(sers[j])
                    j += 1
        while j < len(pts):
            oP.append(pts[j]); oG.append(g); oS.append(sers[j])
            j += 1
        self._seed_pts, self._seed_grps, self._seed_sers = oP, oG, oS

    def _seed_snap(self, g) -> dict:
        """An undo snapshot of group *g*: its points and series ids."""
        return {"pts": [P.copy() for P, gg in zip(self._seed_pts_get(),
                                                  self._seed_grps_get())
                        if gg == g],
                "sers": [s for s, gg in zip(self._seed_sers_get(),
                                            self._seed_grps_get())
                         if gg == g]}

    def _seed_restore(self, g, e) -> None:
        if isinstance(e, dict) and "pts" in e:
            self._seed_set_grp_pts(g, e["pts"], e.get("sers"))
        else:
            self._seed_set_grp_pts(g, e)

    def _seed_clear(self) -> None:
        self._seed_pts, self._seed_grps = [], []
        self._seed_sers, self._seed_series = [], {}
        if getattr(self, "_seed_ser_open", None) is not None:
            self._seed_ser_close(quiet=True)
        self._seed_hist_clear()

    def _seed_hist_clear(self) -> None:
        self._seed_undo, self._seed_redo = {}, {}

    def _seed_hist(self, name) -> list:
        """The chosen group's undo / redo stack."""
        d = getattr(self, name, None)
        if not isinstance(d, dict):
            d = {}
            setattr(self, name, d)
        return d.setdefault(self._seed_group_cur(), [])

    def _seed_menu_hit(self, which, sx, sy):
        """A right press while Draw Point is on: the shown point under the
        cursor (its index), else None (the right-click goes on as before)."""
        if not self._seed_on():
            return None
        if self._seed_picking():                 # 「この点を移動」: cancel
            return ("cancel_move", None)
        sid = getattr(self, "_seed_ser_open", None)
        if sid is not None:                      # a series being set:
            return ("confirm", sid)              # any right-click = 確定
        if not self._seed_pane_ok(which) or self._seed_group_cur() is None:
            return None
        k = self._seed_hit(which, sx, sy)
        if k is not None:
            return k
        sid = self._seed_band_hit(which, sx, sy)   # a series' band (12-16)
        return None if sid is None else ("band", sid)

    def _seed_menu(self, which, k, sx, sy) -> None:
        """Right-click on a point (user 2026-12-12): 「グループを LAD / LCX /
        RCA に変更」 (the point then hidden with its new group), 「この点を
        移動」 (user 2026-12-17: it follows the cursor, a click sets it),
        「この点を削除」 and, for a series' point, 「この一連の点を削除」;
        all undone by Ctrl+Z."""
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QMenu
        if isinstance(k, tuple) and k[0] == "cancel_move":
            self._seed_pick_cancel()
            return
        if isinstance(k, tuple) and k[0] == "confirm":
            self._seed_ser_close()               # 確定 (gap → told)
            return
        if isinstance(k, tuple):                 # a series' band (12-16)
            self._seed_band_menu(which, k[1], sx, sy)
            return
        cur = self._seed_group_cur()
        menu = QMenu(self)
        acts = {}
        for g in self._SEED_GROUPS:
            a = menu.addAction(t("グループを {g} に変更", g=g))
            a.setEnabled(g != cur)
            acts[a] = g
        menu.addSeparator()
        sers = self._seed_sers_get()
        sid = sers[k] if 0 <= k < len(sers) else None
        # a series' point moves on the series' own pane, on any image
        # (Paging / Rotation free — user 2026-12-20: it keeps the image
        # it is set on)
        here = sid is None or (
            self._seed_series_meta().get(sid) or {}).get("which") == which
        a_mv = menu.addAction(t("この点を移動"))
        a_mv.setEnabled(here)
        a_del = menu.addAction(t("この点を削除"))
        a_sdel = (menu.addAction(t("この一連の点を削除"))
                  if sid is not None else None)
        a_go = None
        if sid is not None and not (here and self._seed_ser_on_view(sid)):
            a_go = menu.addAction(t("この一連の点の画面に戻る"))
        try:
            pos = self.pane[which].canvas.mapToGlobal(QPoint(int(sx), int(sy)))
        except Exception:                                # noqa: BLE001
            from PyQt6.QtGui import QCursor
            pos = QCursor.pos()
        chosen = menu.exec(pos)
        if hasattr(self, "_reset_pointer_state"):
            self._reset_pointer_state()
        if chosen is a_del:
            self._seed_delete(k)
        elif chosen is a_mv:
            self._seed_pick_start(which, k)
        elif a_sdel is not None and chosen is a_sdel:
            self._seed_ser_delete(sid)
        elif a_go is not None and chosen is a_go:
            self._seed_ser_goto(sid)
        elif chosen in acts:
            self._seed_regroup(k, acts[chosen])

    def _seed_picking(self) -> bool:
        """「この点を移動」 chosen: the point follows the cursor (no button
        held) until a left click sets it."""
        dr = getattr(self, "_seed_drag", None)
        return bool(dr) and bool(dr.get("pick"))

    def _seed_pick_start(self, which, k) -> None:
        """「この点を移動」 (user 2026-12-17): point *k* follows the cursor
        on pane *which*; a left click sets it there (no lumen there / on a
        line → back where it was, with the warning), a right click or
        Ctrl+Z puts it back."""
        pts = self._seed_pts_get()
        if not (0 <= k < len(pts)):
            return
        self._seed_drag = {"k": k, "which": which,
                           "orig": pts[k].copy(),
                           "moved": False, "bad": False, "pick": True}
        self._seed_hint(t("点の移動：新しい位置でクリックすると点を置きます"
                          "（右クリックで取り消し）。"))

    def _seed_pick_drop(self, which, sx, sy) -> None:
        """The left click of 「この点を移動」: the point set there."""
        dr = getattr(self, "_seed_drag", None)
        if dr is None:
            return
        if which == dr["which"]:
            self._seed_move(which, sx, sy)
        dr["pick"] = False
        self._seed_release()
        self._seed_count_hint()

    def _seed_pick_cancel(self) -> None:
        """「この点を移動」 cancelled: the point back where it was."""
        dr = getattr(self, "_seed_drag", None)
        self._seed_drag = None
        if dr is None:
            return
        pts = self._seed_pts_get()
        if dr.get("moved") and 0 <= dr["k"] < len(pts):
            pts[dr["k"]] = dr["orig"]
            self._seed_pts = pts
            u = self._seed_hist("_seed_undo")
            if u:
                u.pop()
        self._seed_count_hint()
        self._seed_redraw()

    def _seed_ser_delete(self, sid) -> bool:
        """「この一連の点を削除」 (user 2026-12-17): every point of series
        *sid* removed (one undo step)."""
        ids = set(self._seed_ser_idx(sid))
        if sid is None or not ids:
            return False
        self._seed_snap_push()
        pts, grps = self._seed_pts_get(), self._seed_grps_get()
        sers = self._seed_sers_get()
        keep = [j for j in range(len(pts)) if j not in ids]
        self._seed_pts = [pts[j] for j in keep]
        self._seed_grps = [grps[j] for j in keep]
        self._seed_sers = [sers[j] for j in keep]
        self._seed_drag = None
        if getattr(self, "_seed_ser_open", None) == sid:
            self._seed_ser_close(quiet=True)
        self._seed_last_pt_sync()
        self._seed_count_hint()
        self._seed_redraw()
        return True

    def _seed_delete(self, k) -> None:
        pts, grps = self._seed_pts_get(), self._seed_grps_get()
        sers = self._seed_sers_get()
        if not (0 <= k < len(pts)):
            return
        self._seed_snap_push()
        sid = sers[k]
        del pts[k], grps[k], sers[k]
        if sid is not None and sid != getattr(self, "_seed_ser_open", None) \
                and sers.count(sid) < 2:
            sers = [None if s == sid else s for s in sers]   # one left
        self._seed_pts, self._seed_grps, self._seed_sers = pts, grps, sers
        self._seed_count_hint()
        self._seed_redraw()

    def _seed_regroup(self, k, g) -> None:
        """Point *k* into group *g* (undo: back, from the old group's
        Ctrl+Z)."""
        pts, grps = self._seed_pts_get(), self._seed_grps_get()
        if not (0 <= k < len(pts)) or grps[k] == g:
            return
        sid = self._seed_sers_get()[k]
        ks = self._seed_ser_idx(sid) if sid is not None else [k]
        self._seed_hist("_seed_undo").append(
            {"move": pts[k].copy(), "src": grps[k], "dst": g,
             "many": [pts[j].copy() for j in ks if j != k]})
        self._seed_hist("_seed_redo").clear()
        for j in ks:                             # a series: all its points
            grps[j] = g
        self._seed_grps = grps
        self._seed_drag = None
        self._seed_count_hint()
        self._seed_redraw()

    def _seed_move_grp(self, P, frm, to) -> bool:
        """The point at *P* in group *frm* → group *to* (an undone /
        redone group change); False when it is no longer there."""
        grps = self._seed_grps_get()
        for i, (Q, gg) in enumerate(zip(self._seed_pts_get(), grps)):
            if gg == frm and np.allclose(Q, P):
                grps[i] = to
                self._seed_grps = grps
                return True
        return False

    def _seed_group_pick(self, g) -> None:
        """A group button: the points go into *g*; only its points shown."""
        if not self._seed_on():
            self._seed_sync()
            return
        self._seed_drag = None
        self._seed_group = g
        self._seed_count_hint()
        self._seed_sync()

    def _seed_ask_group(self) -> None:
        """A point set with no group chosen (user 2026-12-13): the three
        groups as buttons (one chosen = as its button right of Draw Point)
        and キャンセル. The point clicked is kept and becomes the FIRST
        point of the group chosen (user 2026-12-14: no second click);
        キャンセル drops it."""
        if not self._seed_on() or self._seed_group_cur() is not None \
                or getattr(self, "_seed_grp_box", None) is not None:
            return
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(QMessageBox.Icon.Warning, t("AutoTrack"),
                          t("LM / LAD / LCX / RCA のどれかを選んでください。"
                            "置いた点は、選んだグループの最初の点になります。"),
                          QMessageBox.StandardButton.NoButton, self.window())
        btns = {box.addButton(g, QMessageBox.ButtonRole.ActionRole): g
                for g in self._SEED_GROUPS}
        box.addButton(t("キャンセル"), QMessageBox.ButtonRole.RejectRole)
        self._seed_grp_box = box
        try:
            box.exec()
            c = box.clickedButton()
        finally:
            self._seed_grp_box = None
        g = btns.get(c)
        pend = getattr(self, "_seed_pending", None)
        self._seed_pending = None
        if g is not None and self._seed_on():
            self._seed_group_pick(g)
            if pend is not None:
                self._seed_add_point(pend[0], pend[1])   # its 1st point

    def _seed_count_hint(self) -> None:
        g = self._seed_group_cur()
        sid = getattr(self, "_seed_ser_open", None)
        if g is not None and sid is not None:
            self._seed_hint(t(
                "AutoTrack：一連の点 {n} 点。同じ画像の上で続けて"
                "クリックし、右クリックで確定します（Ctrl+Z で 1 点戻す）。",
                n=len(self._seed_ser_idx(sid))))
            return
        if g is None:
            self._seed_hint(t(
                "AutoTrack：LM / LAD / LCX / RCA のどれかを選んでから、冠動脈の"
                "上をクリックして点を置いてください（Shift+クリックで一連の点を"
                "始め、右クリックで確定・ドラッグで移動・Ctrl+Z で取り消し）。"
                "置き終わったら AutoTrack をもう一度押します。"))
            return
        n = {x: len(self._seed_grp_pts(x)) for x in self._SEED_GROUPS}
        self._seed_hint(t(
            "AutoTrack：{g} {n} 点（LM {d}・LAD {a}・LCX {b}・RCA {c}。Shift+"
            "クリックで一連の点を始め、右クリックで確定。選んでいないグループの"
            "点は非表示。"
            "終わったら AutoTrack をもう一度押してください）",
            g=g, n=n[g], a=n["LAD"], b=n["LCX"], c=n["RCA"], d=n["LM"]))

    def _seed_lm_ok(self) -> bool:
        """Draw Point starts once the LMend is set or 「No-LM」 chosen (user
        2026-12-15; 12-14: LADos and LCXos) — else a note says so."""
        if self._coro_lm_ostia_ok():
            return True
        msg = t("AutoTrack を始める前に LMend を設定するか、No-LM を選んで"
                "ください。「LMend」ボタンを押して赤にし、センターライン交点を"
                "LM の分岐部に合わせて、もう一度押します（LM がない場合は"
                "ボタンの右クリックで「No-LM」）。")
        try:
            self._seed_hint(msg)
        except Exception:                                # noqa: BLE001
            pass
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(self.window(), t("AutoTrack"), msg)
        self._seed_sync()
        return False

    def _seed_make_btn(self, row):
        from multi_dicomviewer.ui.study_browser import FitButton
        b = FitButton(t("AutoTrack"))
        b.setCheckable(True)
        b.setHelpToolTip(t(
            "AutoTrack：右の LM / LAD / LCX / RCA でグループを選び、冠動脈の"
            "上をクリックして点を置きます。1点だけのクリックは、その点から内腔"
            "中心線を両方向に延ばします。Shift+クリックで「一連の点」を始め、"
            "続けてクリックして右クリックで確定します。点を通る"
            "曲線が実線で表示されます（幅 5 mm の帯は表示しませんが、計算は"
            "その帯の中で行います）。点の間で Paging・Rotation・"
            "Spin・Thick も使えます（各点は置いたときの画像を覚え、点の間の帯は"
            "その画像から次の点の画像へ少しずつ移ります）。一連の点の間は 3 mm "
            "ごとに帯の中の内腔中心"
            "点が置かれ、両端から外側へ Auto-Track で延ばします。帯の中に内腔が"
            "ない所はギャップ点になります。一連の点は、置いた側の画面で"
            "動かしたり、線の右クリックで「点を追加」したりできます。"
            "Center Correction がオンなら、置いた点は内腔の中心へ寄せます。"
            "始める前に LMend を設定（または No-LM）します。右クリックで"
            "グループ変更・削除、Ctrl+Z で取り消し。置き終わったらもう一度"
            "押すと確認が出て、Yes で置いた順に計算します（既存の中心線・"
            "大動脈・急に太くなる所・LMend で停止）。LMend で止まった LAD・"
            "LCX の線は役割 LAD・LCX、LM グループの線は役割 LM で登録され、"
            "計算のあと自動で「接続」まで"
            "行います"))
        b.clicked.connect(lambda _=False: self._seed_btn_clicked())
        row.addWidget(b)
        self._cpr_pt_btn = b
        # [LM] [LAD] [LCX] [RCA] right of it, shown while Draw Point is on
        from PyQt6.QtWidgets import QButtonGroup
        self._seed_grp_bg = QButtonGroup(self)
        self._seed_grp_bg.setExclusive(True)
        self._seed_grp_btns = {}
        for g in self._SEED_GROUPS:
            gb = FitButton(g)
            gb.setCheckable(True)
            r, gg, bb = self._SEED_GRP_RGB[g]
            gb.setStyleSheet(
                f"QPushButton:checked{{background:rgb({r},{gg},{bb});"
                "color:black;font-weight:bold;}")
            gb.setHelpToolTip(t(
                "AutoTrack のグループ：選んだグループ（LM / LAD / LCX / RCA）に点を"
                "置きます。同時に選べるのは1つで、選んでいないグループの点は"
                "表示しません"))
            # never elided (Mac squeezed them to 「L」「L」「R」)
            f = gb.font()
            f.setBold(True)
            from PyQt6.QtGui import QFontMetrics
            gb.setMinimumWidth(QFontMetrics(f).horizontalAdvance(g) + 18)
            gb.clicked.connect(lambda _=False, g=g: self._seed_group_pick(g))
            self._seed_grp_bg.addButton(gb)
            row.addWidget(gb)
            gb.setVisible(False)
            self._seed_grp_btns[g] = gb
        return b

    def _coro_exit_blocked(self) -> bool:
        """Exit greyed while a CoronaryTree step is under way (user
        2026-12-11): Draw Line armed, Draw Point (setting points / asked),
        an Auto-Track waiting for 「Auto-Track 終了」, 自動延長 / Centre
        correction running."""
        return bool(getattr(self, "_coronary_mpr_pending", False)
                    or getattr(self, "_seed_state", None) is not None
                    or getattr(self, "_cpr_at_pending", None) is not None
                    or getattr(self, "_cpr_auto_busy", False)
                    or getattr(self, "_cpr_recentre_busy", False))

    def _coro_exit_clicked(self) -> None:
        """The Exit button (user 2026-12-11): leave CoronaryTreeモード and go
        back to Simple View — as Exit did after a first CPR — ending an open
        CPR session first (_coronary_exit, which Save&Exit keeps using to
        stay in the mode)."""
        if self._coro_exit_blocked():
            self._coronary_sync_ui()
            return
        if self._cpr_can_save():
            # a line open (short-axis / parked): Exit Mode would drop it —
            # asked, not greyed, so an unwanted line can still be left
            # without saving (user 2026-12-12)
            from PyQt6.QtWidgets import QMessageBox
            r = QMessageBox.question(
                self, t("Exit Mode"),
                t("保存していない線があります。保存せずに CoronaryTreeモードを"
                  "終了しますか？"))
            if r != QMessageBox.StandardButton.Yes:
                return
        self._coronary_exit()
        if (getattr(self, "_ct_mode_btns", None)
                and hasattr(self, "_ct_switch_inplace")
                and self._ct_current_mode() == "coronary"):
            self._ct_switch_inplace("standard")

    def _coro_meas_off(self) -> None:
        """Measure off (Draw Line turned it on to trace): Exit / Draw Point
        leave it — it stayed on, the frame orange and 「Measuring (view
        control: Alt)」, so Exit seemed to do nothing (user 2026-12-11)."""
        if not getattr(self, "_meas_on", False):
            return
        b = getattr(self, "_meas_btn", None)
        if b is None:
            return
        try:
            b.setChecked(False)
            self._toggle_measure()
        except Exception:                                # noqa: BLE001
            pass

    def _seed_hint(self, text) -> None:
        try:
            self._cpr_autotrack_hint(text)
        except Exception:                                # noqa: BLE001
            pass

    def _seed_sync(self) -> None:
        try:
            self._coronary_sync_ui()
        except Exception:                                # noqa: BLE001
            pass
        try:                                     # Draw Point on: 橙枠 (Alt+)
            self._update_active_frames()
        except Exception:                                # noqa: BLE001
            pass
        self._seed_redraw()

    def _seed_btn_clicked(self) -> None:
        if self._end_add_picking():              # 「端点の追加」 by AutoTrack
            self._end_add_start("auto")
            self._seed_sync()
            return
        if self._cpr_autotrack_end_ok():         # stopped, the centre set:
            self._cpr_autotrack_resume()         # on as 「Auto-Track 開始」
            self._seed_sync()
            return
        st = getattr(self, "_seed_state", None)
        if st is None:
            if self._coro_ao_root() is None:
                self._seed_hint(t("先に AoRoute点を設定してください。"))
                self._seed_sync()
                return
            if getattr(self, "_coronary_mpr_pending", False):
                d = getattr(self, "_draft", None)
                if isinstance(d, dict) and d.get("pts"):
                    self._seed_hint(t("ManualTrack で描画中です。右クリックで線を"
                                      "確定してから AutoTrack を押してください。"))
                    self._seed_sync()
                    return
                self._coronary_mpr_pending = False   # Draw Line off
                try:
                    self._cpr_vr_stop()
                except Exception:                        # noqa: BLE001
                    pass
                self._coro_meas_off()                # (its Measure too)
            if getattr(self, "_cpr", None) is not None:
                self._seed_hint(t("短軸で線を開いています。Save&Exit / Exit で"
                                  "閉じてから AutoTrack を押してください。"))
                self._seed_sync()
                return
            if not self._seed_lm_ok():           # LMend / No-LM (12-15)
                return
            self._seed_state = "placing"
            self._seed_grps = self._seed_grps_get()  # (kept from before)
            self._seed_pts = self._seed_pts_get()
            self._seed_hist_clear()
            self._seed_group = None              # no group chosen at first
            self._seed_count_hint()
            self._seed_sync()
            return
        if st != "placing":
            return
        if getattr(self, "_seed_ser_open", None) is not None:
            self._seed_ser_close()               # not confirmed: 確定 now
        pts = self._seed_pts_get()
        if not pts:                              # nothing set: just off
            self._seed_state = None
            self._seed_hint("")
            self._seed_sync()
            return
        # No 「これらのPointから内腔中心線を設定していいですか？」 any more
        # (user 2026-12-28: not needed) — the centrelines are grown at once.
        self._seed_run()

    def _seed_run(self) -> None:
        """Yes: the centrelines are grown (MainWindow.coronary_seed_trace);
        done → the points are cleared; stopped / failed → kept (red)."""
        pts = self._seed_pts_get()
        grps = self._seed_grps_get()
        series = self._seed_series_for_run()     # Shift series (12-16)
        self._seed_state = None
        self._seed_sync()
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        out = None
        if shell is not None and hasattr(shell, "coronary_seed_trace"):
            kw = {"groups": grps}
            if series:
                kw["series"] = series
            try:
                out = shell.coronary_seed_trace(self, pts, **kw)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
                out = None
        if out is None:
            self._seed_state = "placing"         # the points stay
        else:
            self._seed_clear()
        self._seed_sync()

    def _seed_snap_push(self) -> None:
        g = self._seed_group_cur()
        self._seed_hist("_seed_undo").append(self._seed_snap(g))
        self._seed_hist("_seed_redo").clear()

    def _seed_move_many(self, e, frm, to) -> bool:
        ok = self._seed_move_grp(e["move"], frm, to)
        for P in e.get("many") or []:
            self._seed_move_grp(P, frm, to)
        return ok

    def _seed_undo_step(self) -> bool:
        """Ctrl+Z while Draw Point is on: the last point change undone.
        True (consumed) whenever Draw Point is on."""
        if not self._seed_on():
            return False
        if self._seed_picking():                 # 「この点を移動」: back
            self._seed_pick_cancel()
            return True
        g = self._seed_group_cur()
        u = self._seed_hist("_seed_undo")
        if u:
            e = u.pop()
            if isinstance(e, dict) and "move" in e:  # a group change: back
                if self._seed_move_many(e, e["dst"], e["src"]):
                    self._seed_hist("_seed_redo").append(e)
            else:
                self._seed_hist("_seed_redo").append(self._seed_snap(g))
                self._seed_restore(g, e)
            self._seed_last_pt_sync()
            self._seed_redraw()
            self._seed_count_hint()
        return True

    def _seed_last_pt_sync(self) -> None:
        """After Ctrl+Z / Ctrl+Y: the last point of the list counts as the
        one set last (a Shift-click next may take it, as after a click)."""
        pts = self._seed_pts_get()
        self._seed_last_pt = (np.asarray(pts[-1], float).copy() if pts
                              else None)
        sid = getattr(self, "_seed_ser_open", None)
        if sid is not None and not self._seed_ser_idx(sid):
            self._seed_ser_close(quiet=True)     # all its points undone

    def _seed_redo_step(self) -> bool:
        if not self._seed_on():
            return False
        g = self._seed_group_cur()
        r = self._seed_hist("_seed_redo")
        if r:
            e = r.pop()
            if isinstance(e, dict) and "move" in e:  # a group change: again
                if self._seed_move_many(e, e["src"], e["dst"]):
                    self._seed_hist("_seed_undo").append(e)
            else:
                self._seed_hist("_seed_undo").append(self._seed_snap(g))
                self._seed_restore(g, e)
            self._seed_last_pt_sync()
            self._seed_redraw()
            self._seed_count_hint()
        return True

    def _seed_pane_ok(self, which) -> bool:
        if (getattr(self, "_vr_on", None) or {}).get(which):
            return False
        if getattr(self, "_cpr", None) is not None and which == "A":
            return False
        return getattr(self, "_mode", "3D") == "3D"

    def _seed_screen(self, which, P):
        x, y = self._world3d_to_out(which, np.asarray(P, float))
        if hasattr(self, "_world_to_qt"):
            return self._world_to_qt(which, x, y)
        return self._world_to_screen(which, x, y)

    def _seed_hit(self, which, sx, sy):
        best = None
        pts = self._seed_pts_get()
        for k in self._seed_vis_idx():           # the chosen group only
            P = pts[k]
            try:
                qx, qy = self._seed_screen(which, P)
            except Exception:                            # noqa: BLE001
                continue
            d = float(np.hypot(qx - sx, qy - sy))
            if d <= self._SEED_HIT_PX and (best is None or d < best[0]):
                best = (d, k)
        return None if best is None else best[1]

    def _seed_raw(self, which, sx, sy):
        """The 3-D point under the cursor on the shown plane."""
        try:
            wx, wy = self._disp_to_world(which, sx, sy)
            return np.asarray(self._out_to_world3d(which, wx, wy), float)
        except Exception:                                # noqa: BLE001
            return None

    def _seed_pick(self, which, sx, sy):
        """The Draw Point the click meant (core pick_lumen, user
        2026-12-12): the highest-HU point of the cylinder of radius 0.5 mm
        round the cursor, as deep as the pane's slab MIP (±half its
        thickness; thin: ±0.5 mm). None only for fat / air (≤ 50 HU)."""
        from multi_dicomviewer.core.coronary_seedtrace import pick_lumen
        P = self._seed_raw(which, sx, sy)
        vol = getattr(self, "_vol", None)
        dims = getattr(self, "_dims", None)
        if P is None or vol is None or dims is None:
            return None
        try:
            th = float((getattr(self, "_thick", None) or {}).get(
                which, 0.0) or 0.0)
        except Exception:                                # noqa: BLE001
            th = 0.0
        if not self._cc_on():
            # Center Correction off (user 2026-12-15): the click as it is
            # in the plane (still refused where there is no lumen). On a
            # slab MIP the vessel seen may lie off the plane (up to half the
            # slab), so — the depth was never clicked — the lumen is sought
            # along the line of sight at the clicked pixel only (user
            # 2026-12-16: refused on the slab MIP unless the crosshair was
            # moved onto the vessel first).
            if self._seed_lumen_ok(P):
                return np.asarray(P, float)
            if th <= 0.0:
                return None
            from multi_dicomviewer.core.coronary_seedtrace import (
                depth_on_ray)
            try:
                _u, _v, n = self._axes_for(which)
                Q = depth_on_ray(vol, dims, P, n, 0.5 * th)
            except Exception:                            # noqa: BLE001
                return None
            if Q is None or not self._seed_lumen_ok(Q):
                return None
            return np.asarray(Q, float)
        try:
            _u, _v, n = self._axes_for(which)
            Q = pick_lumen(vol, dims, P, n, radius_mm=0.5,
                           depth_mm=max(0.5, 0.5 * th))
        except Exception:                                # noqa: BLE001
            return None
        if Q is None:
            return None
        # … and on its lumen centre at once (user 2026-12-16: the points
        # looked uncorrected until the run)
        C = self._cc_point(Q, which)
        return np.asarray(C if self._seed_lumen_ok(C) else Q, float)

    def _seed_lumen_ok(self, P) -> bool:
        from multi_dicomviewer.core.coronary_seedtrace import has_lumen
        vol = getattr(self, "_vol", None)
        dims = getattr(self, "_dims", None)
        if vol is None or dims is None or P is None:
            return False
        try:
            return bool(has_lumen(vol, dims, P))
        except Exception:                                # noqa: BLE001
            return False

    _SEED_WARN_MS = 1000

    def _seed_warn_no_lumen(self) -> None:
        """The no-lumen warning; it closes by itself after 1 s as if OK
        was pressed (user 2026-12-11), so the next click can follow."""
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QMessageBox
        box = QMessageBox(QMessageBox.Icon.Warning, t("AutoTrack"),
                          t("この点は内腔が選択されていません。"
                            "再設定してください。"),
                          QMessageBox.StandardButton.Ok, self.window())
        self._seed_warn_box = box
        QTimer.singleShot(self._SEED_WARN_MS, box.accept)
        try:
            box.exec()
        finally:
            self._seed_warn_box = None

    def _seed_on_line(self, P):
        """(mm, name, limit mm) when *P* lies on a CPR line already in the
        tree — within the distance Draw Point skips a point at (user
        2026-12-15: refused when set, not after the run), else None."""
        from multi_dicomviewer.core.coronary_seedtrace import ON_LINE_MM
        shell = (self._ct_mode_shell() if hasattr(self, "_ct_mode_shell")
                 else None)
        if P is None or shell is None \
                or not hasattr(shell, "coronary_line_near"):
            return None
        try:
            hit = shell.coronary_line_near(self, P)
        except Exception:                                # noqa: BLE001
            return None
        lim = float(ON_LINE_MM)                  # (0.5 mm, user 2026-12-30)
        if not hit or hit[0] is None or float(hit[0]) > lim:
            return None
        return float(hit[0]), str(hit[1]), float(lim)

    def _seed_warn_on_line(self, hit) -> None:
        """The point is on an existing line: not set (user 2026-12-15).
        OK, or 「OK（次回以降は1秒表示）」 (user 2026-12-17): from then on
        (this session) it closes by itself after 1 s, as the no-lumen
        warning."""
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QMessageBox
        d, name, lim = hit
        quick = bool(_SEED_SESSION.get("line_quick"))
        box = QMessageBox(
            QMessageBox.Icon.Warning, t("AutoTrack"),
            t("この点は既存の線「{n}」の上です（{d} mm。{lim} mm 以内の点は"
              "計算されません）。点は設定しませんでした。この線を延長・修正"
              "する場合は、線を削除してから点を設定してください。",
              n=name, d=f"{d:.1f}", lim=f"{lim:g}"),
            QMessageBox.StandardButton.NoButton, self.window())
        b_ok = box.addButton(QMessageBox.StandardButton.Ok)
        b_quick = None
        if quick:
            QTimer.singleShot(self._SEED_WARN_MS, box.accept)
        else:
            b_quick = box.addButton(t("OK（次回以降は1秒表示）"),
                                    QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(b_ok)
        self._seed_warn_box = box
        try:
            box.exec()
            if b_quick is not None and box.clickedButton() is b_quick:
                _SEED_SESSION["line_quick"] = True
        finally:
            self._seed_warn_box = None

    def _seed_press(self, which, sx, sy) -> bool:
        """A left press while Draw Point is on: on a point → drag it, else a
        new point (refused, with the warning, where there is no lumen).
        True when consumed."""
        if not self._seed_on() or not self._seed_pane_ok(which):
            return False
        if self._seed_picking():                 # 「この点を移動」: set here
            self._seed_pick_drop(which, sx, sy)
            return True
        shift = self._seed_shift_held()
        if self._seed_group_cur() is None:       # a group first
            self._seed_count_hint()
            # the point is KEPT and becomes the first point of the group
            # chosen next (user 2026-12-14: no second click); no lumen
            # there → the warning, nothing kept
            if getattr(self, "_seed_grp_box", None) is not None:
                return True
            P = self._seed_pick(which, sx, sy)
            if P is None:
                self._seed_warn_no_lumen()
                return True
            hit = self._seed_on_line(P)
            if hit is not None:                  # on a line: not set
                self._seed_warn_on_line(hit)
                return True
            self._seed_pending = (np.asarray(P, float), which)
            # … asked in a window (user 2026-12-13: nothing happened, no
            # word why); after the press, so the mouse is not held
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, self._seed_ask_group)
            return True
        k = self._seed_hit(which, sx, sy)
        if k is not None:
            sid = self._seed_sers_get()[k]
            if sid is not None and (self._seed_series_meta().get(sid)
                                    or {}).get("which") != which:
                # a series is changed on its own pane (any image: 12-20)
                self._seed_ser_refuse(t(
                    "この一連の点は、点を置いた側の画面で動かしてください。"))
                return True
            self._seed_drag = {"k": k, "which": which,
                               "orig": self._seed_pts_get()[k].copy(),
                               "moved": False, "bad": False}
            return True
        P = self._seed_pick(which, sx, sy)
        if P is None:                            # no lumen there
            self._seed_warn_no_lumen()
            return True
        hit = self._seed_on_line(P)
        if hit is not None:                      # on a line: not set
            self._seed_warn_on_line(hit)
            return True
        if shift or getattr(self, "_seed_ser_open", None) is not None:
            # Shift + click begins a series; every click until the
            # right-click 確定 goes into it (user 2026-12-16) — on the pane
            # it began on; Paging / Rotation / Spin / Thick free between
            # the clicks, each keeping its own image (user 2026-12-20)
            sid = getattr(self, "_seed_ser_open", None)
            if sid is not None and (self._seed_series_meta().get(sid)
                                    or {}).get("which") != which:
                self._seed_ser_refuse(t(
                    "一連の点は同じ側の画面に置いてください（右クリックで"
                    "確定すると、次の点からは別になります）。"))
                return True
            new = sid is None
            if new:
                sid = self._seed_ser_open_new(which)
            self._seed_add_point(P, which, sid=sid)
            if new:
                self._seed_ser_adopt_prev(sid)
            return True
        self._seed_add_point(P, which)
        return True

    def _seed_add_point(self, P, which, sid=None) -> None:
        """A new point *P* (set on pane *which*) in the current group
        (one undo step). Nothing else changes (user 2026-12-23: the images
        and the crossline as they were, only the point added — as with a
        Shift series): the other pane showing its section (2026-12-14) is
        kept behind _SEED_SHOW_SECTION. *sid*: the series it belongs to
        (never a section — the next point is clicked on the same image)."""
        self._seed_snap_push()
        grps = self._seed_grps_get()
        sers = self._seed_sers_get()
        pts = self._seed_pts_get()
        # the point set just before this one (_seed_ser_adopt_prev)
        self._seed_prev_pt = getattr(self, "_seed_last_pt", None)
        self._seed_last_pt = np.asarray(P, float).copy()
        pts.append(np.asarray(P, float))
        self._seed_pts = pts
        self._seed_grps = grps + [self._seed_group_cur()]
        self._seed_sers = sers + [sid]
        if sid is not None:
            self._seed_pv_note(sid, P, which)
        self._seed_count_hint()
        if sid is None and self._SEED_SHOW_SECTION:
            self._seed_show_section(which, len(pts) - 1)
        self._seed_redraw()

    def _seed_dragging(self) -> bool:
        return getattr(self, "_seed_drag", None) is not None

    def _seed_move(self, which, sx, sy) -> None:
        dr = getattr(self, "_seed_drag", None)
        if dr is None:
            return
        if dr.get("pick") and which != dr["which"]:
            return                       # (moved over the other pane)
        P = self._seed_pick(dr["which"], sx, sy)
        dr["bad"] = P is None                    # no lumen here (yet)
        if P is None:
            P = self._seed_raw(dr["which"], sx, sy)
            if P is None:
                return
        pts = self._seed_pts_get()
        if not (0 <= dr["k"] < len(pts)):
            return
        if not dr["moved"]:
            self._seed_snap_push()
            dr["moved"] = True
        pts[dr["k"]] = P
        self._seed_pts = pts
        sers = self._seed_sers_get()
        if 0 <= dr["k"] < len(sers) and sers[dr["k"]] is not None:
            self._seed_pv_note(sers[dr["k"]], P, dr["which"])
        self._seed_redraw()

    def _seed_release(self) -> None:
        dr = getattr(self, "_seed_drag", None)
        self._seed_drag = None
        if dr is None or not dr["moved"]:
            return
        pts = self._seed_pts_get()
        hit = (self._seed_on_line(pts[dr["k"]])
               if 0 <= dr["k"] < len(pts) and not dr.get("bad") else None)
        if 0 <= dr["k"] < len(pts) and (dr.get("bad") or hit is not None):
            pts[dr["k"]] = dr["orig"]            # back where it was
            self._seed_pts = pts
            u = self._seed_hist("_seed_undo")
            if u:
                u.pop()
            self._seed_redraw()
            if hit is not None:                  # dropped on a line
                self._seed_warn_on_line(hit)
            else:
                self._seed_warn_no_lumen()
            return
        if 0 <= dr["k"] < len(pts):
            if self._SEED_SHOW_SECTION:          # (off: user 2026-12-23)
                self._seed_show_section(dr["which"], dr["k"])
            self._seed_redraw()

    #: the vessel's course from the neighbouring points is used for the
    #: section only when it lies this much (share of its length) in the
    #: clicked pane's plane (else the section keeps its orientation)
    _SEED_SECT_INPLANE = 0.3
    #: AutoTrack single point (and a dragged point): pan the CLICKED pane so
    #: the point is in its middle (user 2026-12-15). Off (user 2026-12-22:
    #: the image is not moved, as with a Shift series); kept to bring back.
    _SEED_PAN_CLICKED = False
    #: AutoTrack single point (and a dragged point): the crossing moved to
    #: the point and the OTHER pane showing the section through it (user
    #: 2026-12-14). Off (user 2026-12-23: the crossline kept as it was
    #: before the point — the images and the crossline unchanged, only the
    #: point added); True brings it back (_seed_show_section).
    _SEED_SHOW_SECTION = False

    def _seed_show_section(self, which, k) -> bool:
        """Draw Point (user 2026-12-14; not called while _SEED_SHOW_SECTION
        is off — 2026-12-23): the OTHER pane shows the section
        through point *k* (set / moved on pane *which*), centred on it.
        No other point of its group: the section keeps its orientation
        (the lumen axis is not known yet). With others: ⟂ to the vessel's
        course — the line to the nearest point, or, when the point lies
        between its two nearest, the line through those two (taken in
        *which*'s plane: the two panes stay at right angles). The clicked
        pane keeps its plane and its view (not panned — user 2026-12-22);
        its crossline moves to the point. False =
        nothing changed (the other pane a VR / no frames)."""
        other = "A" if which == "B" else "B"
        if (getattr(self, "_vr_on", None) or {}).get(other):
            return False
        fr = getattr(self, "_frame", None)
        pcs = getattr(self, "_pc", None)
        if not fr or not pcs or which not in fr or other not in fr:
            return False
        pts = self._seed_pts_get()
        if not (0 <= k < len(pts)):
            return False
        P = np.asarray(pts[k], float)
        n = np.asarray(fr[which][2], float)
        n = n / max(1e-9, float(np.linalg.norm(n)))
        # the crossing on the clicked plane (the point is at most half the
        # slab off it; the other pane's plane contains n, so it is the
        # same section)
        C = P - float(np.dot(P - np.asarray(pcs[which], float), n)) * n
        self._center = C
        try:
            self._clamp_center()
        except Exception:                                # noqa: BLE001
            pass
        grps = self._seed_grps_get()
        g = grps[k] if k < len(grps) else None
        nb = sorted((float(np.linalg.norm(np.asarray(Q, float) - P)), j)
                    for j, Q in enumerate(pts)
                    if j != k and (j >= len(grps) or grps[j] == g))
        d = None
        if len(nb) >= 2:
            Q1 = np.asarray(pts[nb[0][1]], float)
            Q2 = np.asarray(pts[nb[1][1]], float)
            d = (Q2 - Q1) if float(np.dot(Q1 - P, Q2 - P)) < 0.0 \
                else (Q1 - P)
        elif len(nb) == 1:
            d = np.asarray(pts[nb[0][1]], float) - P
        if d is not None:
            dl = float(np.linalg.norm(d))
            dp = d - float(np.dot(d, n)) * n
            if dl > 1e-6 and float(np.linalg.norm(dp)) \
                    >= self._SEED_SECT_INPLANE * dl:
                dp = dp / float(np.linalg.norm(dp))
                cross = np.cross(n, dp)        # the crossline: ⟂ to dp
                try:
                    self._couple_companion(
                        which, cross / float(np.linalg.norm(cross)))
                except Exception:                        # noqa: BLE001
                    pass
        self._pc[other] = np.asarray(self._center, float).copy()
        self._view_initial = False
        try:
            if hasattr(self, "_center_camera"):
                self._center_camera(other)       # VTK: the pane middle
            pan = getattr(self, "_pan", None)
            if isinstance(pan, dict) and other in pan:
                pan[other] = np.zeros(2)         # pygfx: no pan
            # the clicked pane: not moved (user 2026-12-22: a single
            # AutoTrack point brought the image's centre onto it — a
            # Shift series never did); its crossline moves to the point.
            # _SEED_PAN_CLICKED = True brings back the 2026-12-15 pan (the
            # point in the clicked pane's middle, its plane kept).
            if self._SEED_PAN_CLICKED:
                self._pan_pane_to(which, self._center)
            self._refresh()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
        return True

    def _pan_pane_to(self, which, P) -> None:
        """Pan pane *which* so world *P* (on its plane) is in its middle —
        the plane and the zoom kept (VTK: the camera; pygfx: _pan)."""
        try:
            x, y = self._world3d_to_out(which, np.asarray(P, float))
        except Exception:                                # noqa: BLE001
            return
        pan = getattr(self, "_pan", None)
        if isinstance(pan, dict) and which in pan:
            pan[which] = np.array([float(x), float(y)])  # pygfx
            return
        try:
            cam = self.pane[which].ren.GetActiveCamera()     # VTK
            _fx, _fy, fz = cam.GetFocalPoint()
            _px, _py, pz = cam.GetPosition()
            cam.SetFocalPoint(float(x), float(y), fz)
            cam.SetPosition(float(x), float(y), pz)
        except Exception:                                # noqa: BLE001
            pass

    def _seed_mark_pts(self, key) -> list:
        """[(number, (x, y))] of the Draw Point points on pane *key* (its
        2-D output-plane coords, projected), [] when not shown."""
        if getattr(self, "_seed_state", None) is None:
            return []
        if not self._seed_pane_ok(key):
            return []
        out = []
        pts = self._seed_pts_get()
        for num, k in enumerate(self._seed_vis_idx(), 1):   # chosen group
            try:
                x, y = self._world3d_to_out(key, pts[k])
            except Exception:                            # noqa: BLE001
                continue
            out.append((num, (float(x), float(y))))
        return out

    def _seed_redraw(self) -> None:
        try:
            if hasattr(self, "_draw_coro_seeds"):
                self._draw_coro_seeds()          # VTK: just the marks
            else:
                self._refresh()                  # pygfx: a repaint
        except Exception:                                # noqa: BLE001
            pass

    # ---- Draw Line/Point series (user 2026-12-16) --------------------------
    # Shift + click begins a 「series」 on ONE image, every click until the
    # right-click 確定 goes into it: a spline through its points with a
    # 5 mm band (core.coronary_drawline); until the 確定 the view is locked
    # (Paging / Rotation / Spin / Thick / the crosshair / the wheel; Zoom /
    # Move / WL stay); on the 確定 a stretch with no lumen in its band is
    # told (the red button with one still open confirms it first). A
    # series is shown with its band and can be changed (points dragged, 「点
    # を追加」) only while its own image is shown; elsewhere dotted, with
    # 「この一連の点の画面に戻る」.
    _SEED_LOCK_TOOLS = ("ZOOM", "MOVE", "WL")
    _SEED_SER_POLL_MS = 80
    _SEED_BAND_DASH = (1.5, 1.0)        # band edges: dash / gap (mm)
    _SEED_BAND_DOT = (0.6, 0.9)         # a series off its image (mm)

    def _seed_sers_get(self) -> list:
        """The series id of each point (parallel to _seed_pts_get; None =
        a single point)."""
        n = len(getattr(self, "_seed_pts", None) or [])
        s = list(getattr(self, "_seed_sers", None) or [])[:n]
        return s + [None] * (n - len(s))

    def _seed_series_meta(self) -> dict:
        d = getattr(self, "_seed_series", None)
        if not isinstance(d, dict):
            d = {}
            self._seed_series = d
        return d

    def _seed_ser_idx(self, sid) -> list:
        return [k for k, s in enumerate(self._seed_sers_get()) if s == sid]

    def _seed_shift_held(self) -> bool:
        try:
            from PyQt6.QtCore import Qt
            from PyQt6.QtWidgets import QApplication
            return bool(QApplication.keyboardModifiers()
                        & Qt.KeyboardModifier.ShiftModifier)
        except Exception:                                # noqa: BLE001
            return False

    def _seed_view_sig(self, which) -> dict | None:
        """The image pane *which* shows: its frame (u, v, n), plane point
        and slab thickness."""
        try:
            u, v, n = (np.asarray(a, float).copy()
                       for a in self._frame[which])
            pc = np.asarray(self._pc[which], float).copy()
        except Exception:                                # noqa: BLE001
            return None
        th = float((getattr(self, "_thick", None) or {}).get(which, 0.0)
                   or 0.0)
        return {"which": which, "u": u, "v": v, "n": n, "pc": pc,
                "thick": th}

    @staticmethod
    def _seed_sig_same(a, b) -> bool:
        """Two view signatures are one image (same plane, same slab; zoom /
        pan / Spin do not matter)."""
        n0 = a["n"] / (float(np.linalg.norm(a["n"])) or 1.0)
        n1 = b["n"] / (float(np.linalg.norm(b["n"])) or 1.0)
        if float(abs(n0 @ n1)) < 0.9999:
            return False
        if abs(float((b["pc"] - a["pc"]) @ n0)) > 0.05:
            return False
        return abs(float(b["thick"]) - float(a["thick"])) <= 0.05

    def _seed_ser_on_view(self, sid) -> bool:
        """An image a point of the series was set on is shown on its pane
        now (the series' first image or any point's own)."""
        m = self._seed_series_meta().get(sid)
        if not m:
            return False
        cur = self._seed_view_sig(m["which"])
        if cur is None or not self._seed_pane_ok(m["which"]):
            return False
        if self._seed_sig_same(m, cur):
            return True
        pts = self._seed_pts_get()
        for k in self._seed_ser_idx(sid):
            s = self._seed_pt_sig(sid, pts[k])
            if s is not m and self._seed_sig_same(s, cur):
                return True
        return False

    def _seed_ser_plane(self, sid):
        from multi_dicomviewer.core.coronary_drawline import Plane
        m = self._seed_series_meta().get(sid)
        if not m:
            return None
        return Plane.make(m["pc"], m["n"], m["thick"])

    # Each point of a series keeps the image it was set on (user 2026-12-20:
    # Paging / Rotation / Spin / Thick free while a series is set — a
    # Center-Corrected point lies in its own slab, so between two points
    # the band goes over from the one image to the other: coronary_drawline
    # .seg_plane). Kept by the point's place (an undone / redone point
    # finds its image again); none → the series' first image.
    @staticmethod
    def _seed_pkey(P) -> tuple:
        return tuple(round(float(c), 3)
                     for c in np.asarray(P, float).reshape(3))

    def _seed_pv_note(self, sid, P, which) -> None:
        m = self._seed_series_meta().get(sid)
        sig = self._seed_view_sig(which)
        if not m or sig is None:
            return
        m.setdefault("pv", {})[self._seed_pkey(P)] = sig

    def _seed_pt_sig(self, sid, P):
        m = self._seed_series_meta().get(sid) or {}
        return (m.get("pv") or {}).get(self._seed_pkey(P)) or m

    def _seed_ser_planes(self, sid) -> list:
        """Each point's own image (coronary_drawline.Plane), in the
        series' order."""
        from multi_dicomviewer.core.coronary_drawline import Plane
        pts = self._seed_pts_get()
        out = []
        for k in self._seed_ser_idx(sid):
            s = self._seed_pt_sig(sid, pts[k])
            out.append(Plane.make(s["pc"], s["n"], s["thick"]))
        return out

    def _seed_view_locked(self) -> bool:
        """Paging / Rotation & co. greyed while a series is being set /
        a トレース再開 / 端点の追加 adds band points — never now (user
        2026-12-20): each point keeps the image it is set on and the band
        goes over between them (coronary_drawline.seg_plane)."""
        return False

    def _seed_lock_changed(self) -> None:
        """The view lock came on / went off: the tools re-greyed (the tool
        in use before the lock back afterwards)."""
        locked = self._seed_view_locked()
        try:
            if locked:
                if getattr(self, "_seed_lock_prev_tool", None) is None:
                    self._seed_lock_prev_tool = getattr(self, "_tool", None)
                cur = getattr(self, "_tool", None)
                if cur not in self._SEED_LOCK_TOOLS and hasattr(
                        self, "_set_tool"):
                    self._set_tool("MOVE")
            else:
                prev = getattr(self, "_seed_lock_prev_tool", None)
                self._seed_lock_prev_tool = None
                if prev and prev != getattr(self, "_tool", None) \
                        and hasattr(self, "_set_tool"):
                    self._set_tool(prev)
            if hasattr(self, "_refresh_tool_availability"):
                self._refresh_tool_availability()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()

    def _seed_ser_open_new(self, which) -> int | None:
        """A series begun on pane *which* (its image remembered)."""
        sig = self._seed_view_sig(which)
        if sig is None:
            return None
        sid = int(getattr(self, "_seed_ser_next", 0) or 0) + 1
        self._seed_ser_next = sid
        self._seed_series_meta()[sid] = sig
        self._seed_ser_open = sid
        self._seed_lock_changed()
        self._seed_count_hint()                  # 「右クリックで確定」
        return sid

    def _seed_ser_poll(self) -> None:
        if getattr(self, "_seed_ser_open", None) is None:
            tm = getattr(self, "_seed_ser_timer", None)
            if tm is not None:
                tm.stop()
            return
        # (a series ends with the right-click 確定 now, not on a Shift
        # release — user 2026-12-16)

    def _seed_ser_adopt_prev(self, sid) -> bool:
        """A series just begun (its first point added): the point set just
        before it — a single point of the same group lying on this image
        (within its slab) — becomes its first point (user 2026-12-16: the
        band was missing between 1 and 2 when 1 was clicked without Shift
        or Shift came a moment late). Ctrl+Z of the new point undoes it."""
        pts, sers = self._seed_pts_get(), self._seed_sers_get()
        grps = self._seed_grps_get()
        if len(pts) < 2 or len(sers) != len(pts) or len(grps) != len(pts):
            return False
        if sers[-1] != sid or sers[-2] is not None or grps[-2] != grps[-1]:
            return False
        prev = getattr(self, "_seed_prev_pt", None)   # set just before
        if prev is None or not np.allclose(np.asarray(pts[-2], float), prev,
                                           atol=1e-9):
            return False
        pl = self._seed_ser_plane(sid)
        if pl is None:
            return False
        try:
            if abs(float(pl.depth(pts[-2]))) > float(pl.half) + 0.5:
                return False
        except Exception:                                # noqa: BLE001
            return False
        sers[-2] = sid
        self._seed_sers = sers
        self._seed_redraw()
        self._seed_count_hint()
        return True

    def _seed_ser_close(self, quiet: bool = False) -> None:
        """The right-click 確定: the series ends (the view unlocked). One point
        only → a single point. A stretch with no lumen in the band → told
        (user 2026-12-16)."""
        sid = getattr(self, "_seed_ser_open", None)
        self._seed_ser_open = None
        tm = getattr(self, "_seed_ser_timer", None)
        if tm is not None:
            tm.stop()
        self._seed_lock_changed()
        if sid is None:
            return
        ids = self._seed_ser_idx(sid)
        if len(ids) < 2:
            sers = self._seed_sers_get()
            for k in ids:
                sers[k] = None                   # a single point
            self._seed_sers = sers
            self._seed_series_meta().pop(sid, None)
            self._seed_redraw()
            return
        self._seed_redraw()
        if not quiet and self._seed_ser_has_gap(sid):
            self._seed_warn_band_gap()

    def _seed_ser_has_gap(self, sid) -> bool:
        from multi_dicomviewer.core.coronary_drawline import series_has_gap
        vol = getattr(self, "_vol", None)
        dims = getattr(self, "_dims", None)
        pl = self._seed_ser_plane(sid)
        ids = self._seed_ser_idx(sid)
        if vol is None or dims is None or pl is None or len(ids) < 2:
            return False
        pts = self._seed_pts_get()
        try:
            return bool(series_has_gap(vol, tuple(float(d) for d in dims),
                                       [pts[k] for k in ids], pl,
                                       self._seed_ctrl_mm(),
                                       planes=self._seed_ser_planes(sid)))
        except Exception:                                # noqa: BLE001
            return False

    def _seed_ctrl_mm(self) -> float:
        """The band's lumen-point spacing: the same 3 mm as the Draw Line/
        Point run (SeedTraceParams.ctrl_mm), so a series checked on Shift
        release / a resumed stretch matches what the run makes."""
        try:
            from multi_dicomviewer.core.coronary_seedtrace import (
                SeedTraceParams)
            return float(SeedTraceParams().ctrl_mm)
        except Exception:                                # noqa: BLE001
            return 3.0

    def _seed_warn_band_gap(self) -> None:
        msg = t("範囲内に内腔がない部分があります。設定点の位置変更で修正可能で"
                "あれば位置変更もしくは点追加をして範囲内に内腔が来るように"
                "してください")
        self._seed_hint(msg)
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(self.window(), t("AutoTrack"), msg)

    def _seed_ser_refuse(self, msg) -> None:
        self._seed_hint(msg)

    def _seed_ser_goto(self, sid) -> bool:
        """「この一連の点の画面に戻る」: the series' pane back on its image
        (plane, slab; the other pane re-coupled ⟂ to it)."""
        m = self._seed_series_meta().get(sid)
        if not m:
            return False
        w = m["which"]
        try:
            self._frame[w] = (m["u"].copy(), m["v"].copy(), m["n"].copy())
            self._pc[w] = m["pc"].copy()
            th = getattr(self, "_thick", None)
            if isinstance(th, dict):
                th[w] = float(m["thick"])
            self._center = m["pc"].copy()
            if hasattr(self, "_couple_companion"):
                self._couple_companion(w, m["u"] / (float(
                    np.linalg.norm(m["u"])) or 1.0))
            self._view_initial = False
            if hasattr(self, "_center_camera"):
                for k in ("A", "B"):
                    try:
                        self._center_camera(k)
                    except Exception:                    # noqa: BLE001
                        pass
            self._refresh()
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return False
        self._seed_redraw()
        return True

    def _seed_band_spline(self, sid):
        """(spline, left edge, right edge) of a series in world mm (on its
        image plane), or None."""
        from multi_dicomviewer.core.coronary_drawline import band_edges
        pl = self._seed_ser_plane(sid)
        ids = self._seed_ser_idx(sid)
        if pl is None or len(ids) < 2:
            return None
        pts = self._seed_pts_get()
        P, L, R = band_edges([pts[k] for k in ids], pl,
                             planes=self._seed_ser_planes(sid))
        return (P, L, R) if len(P) >= 2 else None

    @staticmethod
    def _seed_dash(P, on_mm, off_mm) -> list:
        """A polyline (world mm) cut into dashes [(N, 3) …]."""
        P = np.asarray(P, float).reshape(-1, 3)
        if len(P) < 2:
            return []
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        out, a = [], 0.0
        per = on_mm + off_mm
        while a < s[-1]:
            b = min(a + on_mm, s[-1])
            ss = np.r_[a, s[(s > a) & (s < b)], b]
            out.append(np.stack([np.interp(ss, s, P[:, c])
                                 for c in range(3)], axis=1))
            a += per
        return out

    def _seed_band_lines(self, key) -> list:
        """What pane *key* draws of the series (user 2026-12-16):
        [(rgb, width px, [(x, y) …])] in its output-plane coords — on the
        series' own image the spline through its points (solid); elsewhere
        the spline dotted. Only the chosen group's. The 5 mm band's edges
        are not drawn (user 2027-01-02: in the way of the points of another
        branch) — the band itself is unchanged (the run, 「点を追加」)."""
        if getattr(self, "_seed_state", None) is None \
                or not self._seed_pane_ok(key):
            return [o for o in self._band_resume_lines(key)
                    if len(o[2]) >= 2]           # (トレース再開's band)
        g = self._seed_group_cur()
        sers, grps = self._seed_sers_get(), self._seed_grps_get()
        sids = []
        for s, gg in zip(sers, grps):
            if s is not None and gg == g and s not in sids:
                sids.append(s)
        rgb = self._seed_rgb()
        dim = tuple(int(0.55 * c + 0.45 * 128) for c in rgb)
        out = []

        def proj(P):
            q = []
            for X in P:
                try:
                    x, y = self._world3d_to_out(key, X)
                except Exception:                        # noqa: BLE001
                    return []
                q.append((float(x), float(y)))
            return q

        for sid in sids:
            b = self._seed_band_spline(sid)
            if b is None:
                continue
            P = b[0]
            m = self._seed_series_meta().get(sid) or {}
            if m.get("which") == key and (
                    sid == getattr(self, "_seed_ser_open", None)
                    or self._seed_ser_on_view(sid)):
                out.append((rgb, 2.0, proj(P)))
            else:
                for d in self._seed_dash(P, *self._SEED_BAND_DOT):
                    out.append((dim, 1.5, proj(d)))
        out.extend(self._band_resume_lines(key))
        return [o for o in out if len(o[2]) >= 2]

    def _band_resume_lines(self, key) -> list:
        """(トレース再開 band — see _band_resume_*; [] here.)"""
        f = getattr(self, "_band_resume_draw", None)
        if callable(f):
            try:
                return f(key) or []
            except Exception:                            # noqa: BLE001
                return []
        return []

    def _seed_band_hit(self, which, sx, sy):
        """A right press near a series' spline on its image (within its
        band) → its id, else None. Off its image: within 2.5 mm of the
        dotted spline as projected."""
        if not self._seed_on() or not self._seed_pane_ok(which):
            return None
        P0 = self._seed_raw(which, sx, sy)
        if P0 is None:
            return None
        from multi_dicomviewer.core.coronary_drawline import BAND_R_MM
        g = self._seed_group_cur()
        best = None
        n = np.asarray(self._frame[which][2], float)
        n = n / (float(np.linalg.norm(n)) or 1.0)
        for sid in {s for s, gg in zip(self._seed_sers_get(),
                                       self._seed_grps_get())
                    if s is not None and gg == g}:
            b = self._seed_band_spline(sid)
            if b is None:
                continue
            P = b[0]
            D = P - P0[None]
            D = D - (D @ n)[:, None] * n[None]     # in the shown plane
            d = float(np.linalg.norm(D, axis=1).min())
            if d <= BAND_R_MM and (best is None or d < best[0]):
                best = (d, sid)
        return None if best is None else best[1]

    def _seed_band_menu(self, which, sid, sx, sy) -> None:
        """Right-click on a series' band: 「点を追加」 (on its image: a point
        where clicked, into its nearest stretch) / 「この一連の点の画面に
        戻る」 (off its image) / 「この一連の点を削除」."""
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QMenu
        mine = (self._seed_series_meta().get(sid) or {}).get(
            "which") == which
        on = mine and self._seed_ser_on_view(sid)
        menu = QMenu(self)
        a_add = menu.addAction(t("点を追加"))
        a_add.setEnabled(mine)                   # any image (12-20)
        a_go = menu.addAction(t("この一連の点の画面に戻る"))
        a_go.setEnabled(not on)
        menu.addSeparator()
        a_del = menu.addAction(t("この一連の点を削除"))   # (user 2026-12-17)
        try:
            pos = self.pane[which].canvas.mapToGlobal(QPoint(int(sx), int(sy)))
        except Exception:                                # noqa: BLE001
            from PyQt6.QtGui import QCursor
            pos = QCursor.pos()
        chosen = menu.exec(pos)
        if hasattr(self, "_reset_pointer_state"):
            self._reset_pointer_state()
        if chosen is a_add:
            self._seed_ser_insert(which, sid, sx, sy)
        elif chosen is a_go:
            self._seed_ser_goto(sid)
        elif chosen is a_del:
            self._seed_ser_delete(sid)

    def _seed_ser_insert(self, which, sid, sx, sy) -> bool:
        """「点を追加」: a point (the lumen picked as a click) into series
        *sid* between the two points it lies between (else onto the
        nearer end) — one undo step."""
        from multi_dicomviewer.core.coronary_drawline import insert_index
        if (self._seed_series_meta().get(sid) or {}).get("which") != which:
            return False
        P = self._seed_pick(which, sx, sy)
        if P is None:
            self._seed_warn_no_lumen()
            return False
        ids = self._seed_ser_idx(sid)
        pts = self._seed_pts_get()
        j = insert_index([pts[k] for k in ids], P)
        pos = ids[j] if j < len(ids) else ids[-1] + 1
        self._seed_snap_push()
        grps, sers = self._seed_grps_get(), self._seed_sers_get()
        pts.insert(pos, np.asarray(P, float))
        grps.insert(pos, grps[ids[0]])
        sers.insert(pos, sid)
        self._seed_pts, self._seed_grps, self._seed_sers = pts, grps, sers
        self._seed_pv_note(sid, P, which)
        self._seed_count_hint()
        self._seed_redraw()
        return True

    def _seed_series_for_run(self) -> list:
        """The series for coronary_seed_trace: [{"idx", "plane"}] in the
        set order (a series of one point is left out: a single point)."""
        out = []
        seen = []
        for s in self._seed_sers_get():
            if s is not None and s not in seen:
                seen.append(s)
        for sid in seen:
            ids = self._seed_ser_idx(sid)
            m = self._seed_series_meta().get(sid)
            if len(ids) < 2 or not m:
                continue
            pts = self._seed_pts_get()
            pls = []
            for k in ids:
                s = self._seed_pt_sig(sid, pts[k])
                pls.append((np.asarray(s["pc"], float).copy(),
                            np.asarray(s["n"], float).copy(),
                            float(s["thick"])))
            out.append({"idx": ids, "plane": (m["pc"].copy(), m["n"].copy(),
                                              float(m["thick"])),
                        "planes": pls})
        return out


    # ---- トレース再開 with the band (user 2026-12-16) ------------------------
    # Points added to a resumed CPR line (no Shift) form a series from the
    # line's end: the spline + 5 mm band drawn on the image; on the confirm
    # the added stretch becomes the band's 3 mm lumen points. The view is
    # free (user 2026-12-20): each point keeps the image it was set on
    # (d["_band_pv"], by its place; the line's end: the image at the start).
    def _band_resume_begin(self, d) -> None:
        """_resume_trace: the draft remembers where its own points end."""
        if isinstance(d, dict) and getattr(self, "_coronary_mode", False) \
                and d.get("type") == "polyline" and d.get("pts3d"):
            d["_band_n0"] = len(d["pts3d"])
            sig = self._seed_view_sig(d.get("pane"))
            d["_band_sig0"] = sig
            d["_band_pv"] = {}
            if sig is not None:
                d["_band_pv"][self._seed_pkey(d["pts3d"][-1])] = sig

    def _band_pv_note(self, d) -> None:
        """A point just added to draft *d* (band points): the image it was
        set on."""
        if not (isinstance(d, dict) and d.get("_band_n0") is not None
                and d.get("pts3d")):
            return
        sig = self._seed_view_sig(d.get("pane"))
        if sig is not None:
            d.setdefault("_band_pv", {})[
                self._seed_pkey(d["pts3d"][-1])] = sig

    def _band_resume_planes(self, d, pts) -> list | None:
        """Each of *pts*' own image (Plane) — not noted: the image at the
        start, else the one shown now."""
        from multi_dicomviewer.core.coronary_drawline import Plane
        pv = d.get("_band_pv") or {}
        dflt = d.get("_band_sig0") or self._seed_view_sig(d.get("pane"))
        out = []
        for q in pts:
            s = pv.get(self._seed_pkey(q)) or dflt
            if s is None:
                return None
            out.append(Plane.make(s["pc"], s["n"], s["thick"]))
        return out

    def _band_resume_active(self) -> bool:
        d = getattr(self, "_draft", None)
        return (isinstance(d, dict) and d.get("_band_n0") is not None
                and len(d.get("pts") or []) > int(d["_band_n0"]))

    def _band_resume_clicks(self):
        """(pane, [the line's end, the new points …]) or None."""
        if not self._band_resume_active():
            return None
        d = self._draft
        p3 = d.get("pts3d") or []
        n0 = int(d["_band_n0"])
        if len(p3) != len(d.get("pts") or []) or n0 < 1 or len(p3) <= n0:
            return None
        return d["pane"], [np.asarray(q, float) for q in p3[n0 - 1:]]

    def _band_resume_plane(self, pane):
        from multi_dicomviewer.core.coronary_drawline import Plane
        sig = self._seed_view_sig(pane)
        if sig is None:
            return None
        return Plane.make(sig["pc"], sig["n"], sig["thick"])

    def _band_resume_draw(self, key) -> list:
        """The resumed line's band on its pane: [(rgb, width, [(x, y)…])]."""
        from multi_dicomviewer.core.coronary_drawline import band_edges
        bc = self._band_resume_clicks()
        if bc is None or bc[0] != key:
            return []
        pl = self._band_resume_plane(key)
        if pl is None:
            return []
        pls = self._band_resume_planes(self._draft, bc[1])
        P, L, R_ = band_edges(bc[1], pl, planes=pls)
        if len(P) < 2:
            return []
        rgb = (255, 200, 60)

        def proj(Q):
            out = []
            for X in Q:
                try:
                    x, y = self._world3d_to_out(key, X)
                except Exception:                        # noqa: BLE001
                    return []
                out.append((float(x), float(y)))
            return out
        lines = []
        for E in (L, R_):
            for dsh in self._seed_dash(E, *self._SEED_BAND_DASH):
                lines.append((rgb, 1.2, proj(dsh)))
        return lines

    def _band_resume_watch(self) -> bool:
        """Windows: redraw the marks with the draft (the band follows each
        new point; gone once confirmed). Also re-greys the tools when the
        lock flips."""
        on = self._band_resume_active()
        was = bool(getattr(self, "_band_drawn", False))
        self._band_drawn = on
        lk = self._seed_view_locked()
        if lk != bool(getattr(self, "_seed_lock_last", False)):
            self._seed_lock_last = lk
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, self._seed_lock_changed)
        return on or was

    def _band_resume_apply(self, d) -> bool:
        """_commit_draft of a resumed line with points added: the added
        stretch → the band's 3 mm lumen points (gap points kept as such).
        True when replaced."""
        if not isinstance(d, dict):
            return False
        # each point's image: used here, never kept on the line
        bv = {"_band_pv": d.pop("_band_pv", None),
              "_band_sig0": d.pop("_band_sig0", None), "pane": d.get("pane")}
        if d.get("_band_n0") is None:
            return False
        n0 = int(d.pop("_band_n0"))
        p3 = d.get("pts3d") or []
        vol = getattr(self, "_vol", None)
        dims = getattr(self, "_dims", None)
        if (len(p3) != len(d.get("pts") or []) or n0 < 1 or len(p3) <= n0
                or vol is None or dims is None):
            return False
        pane = d["pane"]
        pl = self._band_resume_plane(pane)
        if pl is None:
            return False
        from multi_dicomviewer.core.coronary_drawline import series_line
        seg = [np.asarray(q, float) for q in p3[n0 - 1:]]
        try:
            sl = series_line(vol, tuple(float(x) for x in dims), seg,
                             pl, self._seed_ctrl_mm(),
                             planes=self._band_resume_planes(bv, seg))
        except Exception:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            return False
        new3 = [np.asarray(q, float) for q in p3[:n0 - 1]] + list(sl.ctrl)
        d["pts3d"] = [[float(c) for c in q] for q in new3]
        d["pts"] = [self._world3d_to_out(pane, q) for q in new3]
        if sl.gaps:
            d["_cpr_gap_pts"] = (list(d.get("_cpr_gap_pts") or [])
                                 + [[float(c) for c in g] for g in sl.gaps])
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, self._seed_lock_changed)    # unlocked
        return True

    def _seed_reset(self) -> None:
        """CoronaryTree left: Draw Point off (its points kept for the next
        Draw Point)."""
        self._seed_state = None
        self._seed_drag = None
        if getattr(self, "_seed_ser_open", None) is not None:
            self._seed_ser_close(quiet=True)

    def _cpr_vr_build_group(self, row) -> None:
        """[Open VR] <Epi in use> [回転連動] — CoronaryTree support
        tools placed in the CoronaryTree: row right of CPR (no caption of their
        own). Shown while the CPR mode is on."""
        from PyQt6.QtWidgets import QLabel
        from multi_dicomviewer.ui.study_browser import FitButton
        self._cpr_vr_btn = FitButton(t("Open VR"))
        self._cpr_vr_btn.setCheckable(True)
        self._cpr_vr_btn.setStyleSheet(
            "QPushButton:checked{background:#2e8b57;color:white;}")
        self._cpr_vr_btn.setHelpToolTip(t(
            "左ペインに、右ペインの十字の交点を中心とした心臓のVRを表示します"
            "（ドラッグで回転）。描いているCPR線がVR上にも表示されるので、"
            "位置の確認に使います。CPR線は右ペインで設定します。"))
        self._cpr_vr_btn.clicked.connect(lambda _=False: self._cpr_vr_toggle())
        row.addWidget(self._cpr_vr_btn)
        # 回転連動: when ON, a VR rotation turns the right pane's slab MIP to the
        # VR's viewing direction (on release). The centre always follows.
        # Default ON (2026-11-16); the user's own choice is remembered.
        self._cpr_vr_rot_btn = FitButton(t("回転連動"))
        self._cpr_vr_rot_btn.setCheckable(True)
        self._cpr_vr_rot_btn.setStyleSheet(
            "QPushButton:checked{background:#2e8b57;color:white;}")
        self._cpr_vr_rot_btn.setHelpToolTip(t(
            "ONにすると、VRを回転し終えたときに右ペインのスラブMIPの向きを"
            "VRの見ている方向に合わせます。VRの中心の移動は常に右ペインに反映"
            "されます。"))
        try:
            from multi_dicomviewer.core import settings as _st
            on = bool(_st.load_ui_state("cpr_vr_rot_follow", True))
        except Exception:                        # noqa: BLE001
            on = True
        self._cpr_vr_rot_btn.setChecked(on)
        self._cpr_vr_rot_btn.toggled.connect(self._cpr_vr_rot_toggled)
        row.addWidget(self._cpr_vr_rot_btn)
        # AoRoute点 (user 2026-12-02) — here while the CPR detail row is
        # closed; the same button heads the CPR detail row (Draw's left)
        self._coro_ao_btn = self._coro_ao_make_btn(row)
        self._cpr_vr_group = [self._cpr_vr_btn, self._cpr_vr_rot_btn,
                              self._coro_ao_btn,
                              *getattr(self._coro_ao_btn, "lm_btns", [])]
        for w in self._cpr_vr_group:
            w.setVisible(False)

    def _cpr_vr_rot_toggled(self, on) -> None:
        try:
            from multi_dicomviewer.core import settings as _st
            _st.save_ui_state("cpr_vr_rot_follow", bool(on))
        except Exception:                        # noqa: BLE001
            pass

    def _cpr_vr_rot_follow_on(self) -> bool:
        b = getattr(self, "_cpr_vr_rot_btn", None)
        return bool(b is not None and b.isChecked())

    def _cpr_vr_follow_begin(self) -> None:
        """A drag starts on the CPR VR: remember its view (for _cpr_vr_follow)."""
        try:
            self._cpr_vr_press_view = (self._cpr_vr_view_world()
                                       if self._cpr_vr_active() else None)
        except Exception:                        # noqa: BLE001
            self._cpr_vr_press_view = None

    def _cpr_vr_follow(self) -> None:
        """A VR drag on the CPR VR ended: the right pane's slab MIP follows it —
        its centre (crossing) moves to the VR's centre (always), and with
        回転連動 ON its plane turns to the VR's viewing direction (screen right /
        up of the VR = the slab's right / up). Pane A's frame is re-coupled, so
        closing the VR shows the matching orthogonal plane."""
        if not self._cpr_vr_active() or not getattr(self, "_vr_on", {}).get("A"):
            return
        view = self._cpr_vr_view_world()
        if view is None:
            return
        P, right, up = (np.asarray(x, float) for x in view)
        if not np.all(np.isfinite(P)):
            return
        old_c = np.asarray(getattr(self, "_center", P), float)
        # The crossing moves by how far the VR centre moved during THIS drag
        # (a pure rotation about the centre leaves it where it is, even when the
        # VR frame isn't centred exactly on the crossing).
        v0 = getattr(self, "_cpr_vr_press_view", None)
        self._cpr_vr_press_view = None
        if v0 is not None:
            P = old_c + (P - np.asarray(v0[0], float))
        before = self._view_snapshot() if hasattr(self, "_view_snapshot") else None
        moved = float(np.linalg.norm(P - old_c)) > 1e-3
        turned = False
        if self._cpr_vr_rot_follow_on():
            rn, un = float(np.linalg.norm(right)), float(np.linalg.norm(up))
            if rn > 1e-9 and un > 1e-9:
                u = right / rn
                v = up - float(np.dot(up, u)) * u
                vn = float(np.linalg.norm(v))
                if vn > 1e-9:
                    v = v / vn
                    n = np.cross(u, v)
                    ou, ov, on = (np.asarray(a, float) for a in self._frame["B"])
                    if not (np.allclose(u, ou, atol=1e-4)
                            and np.allclose(v, ov, atol=1e-4)):
                        self._frame["B"] = (u, v, n)
                        turned = True
        if not (moved or turned):
            return
        self._center = P.copy()
        if hasattr(self, "_clamp_center"):
            self._clamp_center()
        if turned:
            a = math.radians(float((getattr(self, "_cross_ang", None)
                                    or {}).get("B", 0.0)))
            u, v, _n = self._frame["B"]
            cdir = np.asarray(u, float) * math.cos(a) + np.asarray(v, float) * math.sin(a)
            try:
                self._couple_companion("B", cdir)
            except Exception:                    # noqa: BLE001
                pass
        self._cpr_vr_follow_apply()
        for k in ("A", "B"):
            self._redraw_meas(k)
        if before is not None and hasattr(self, "_undo_view"):
            try:
                self._undo_view(before, self._view_snapshot())
            except Exception:                    # noqa: BLE001
                pass

    def _coro_load_tree(self) -> None:
        """CoronaryTree: Load — pick a saved .corotree.json and open it like a
        drop (the source CT + the whole tree, CoronaryTreeモード)."""
        from PyQt6.QtWidgets import QFileDialog
        shell = self.window()
        if shell is None or not hasattr(shell, "_open_coronary_tree_file"):
            return
        d = self._lv_series_dir() if hasattr(self, "_lv_series_dir") else ""
        path, _ = QFileDialog.getOpenFileName(
            self.window(), t("冠動脈ツリーを読込"), d,
            t("CoroTree (*.corotree.json)"))
        if path:
            shell._open_coronary_tree_file(path, to_territory=False)

    #: LV: Load — every LV file a drop opens (user 2026-12-24: was FullLv only)
    _LV_LOAD_FILTER = (
        "LV (*.FullLv.json *.MVAoVLv.json *.MVLv.json *.AoVLv.json "
        "*.ApxLv.json *.EpiLv.json *.BldLv.json);;"
        "Full LV (*.FullLv.json);;JSON (*.json)")

    def _lv_load_full_file(self) -> None:
        """LV: Load (right of MV-AoV+Apex, user 2026-11-25) — pick saved LV
        files and open them like a drop: a .FullLv.json (the LV analysis
        restored as an editable LV state; with a docked tree → the Territory
        review), and / or the part files (user 2026-12-24) .MVAoVLv.json (old
        .MVLv.json) / .AoVLv.json / .ApxLv.json / .EpiLv.json / .BldLv.json —
        several at once apply as ONE analysis on their CT, as a drop."""
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        shell = self.window()
        if shell is None or not hasattr(shell, "_open_full_lv_files"):
            return
        d = self._lv_series_dir() if hasattr(self, "_lv_series_dir") else ""
        paths, _ = QFileDialog.getOpenFileNames(
            self.window(), t("LV ファイルを読込"), d, self._LV_LOAD_FILTER)
        if not paths:
            return
        is_full = getattr(shell, "_is_full_lv_json", None) or (
            lambda p: p.lower().endswith(".fulllv.json"))   # (no shell checks)
        is_part = getattr(shell, "_is_lv_analysis_json", None)
        full = [p for p in paths if is_full(p)]
        parts = [p for p in paths if p not in full
                 and is_part is not None and is_part(p)
                 and hasattr(shell, "_open_lv_analysis_files")]
        if not full and not parts:
            QMessageBox.information(self.window(), t("LV ファイルを読込"), t(
                "LV のファイル（FullLv / MV-AoV / AoV / Apex / Epi / "
                "Blood-Endo の .json）ではありません。"))
            return
        if full:
            shell._open_full_lv_files(full)
        if parts:
            shell._open_lv_analysis_files(parts)

    # ---- LV: a crossing dot on the short axis → its plane on the right ----
    _LV_DOT_HIT_PX = 10.0
    #: in SAX the left's dots are caught 1.5× as far (user 2026-12-27)
    _LV_DOT_HIT_SAX_PX = 15.0

    def _lv_dot_planes(self, which, sx, sy):
        """(plane index, side) of the crossing dot under (sx, sy) on the LEFT
        short axis (SAX display or the Epi trace's left), else None. The dots
        are where each plane's border crosses this level; a dot's θ about the
        axis names its plane (side +1 = the θ = φ wall, -1 = φ + 180)."""
        hit = self._lv_dot_hit(which, sx, sy)
        return None if hit is None else hit[:2]

    def _lv_dot_hit(self, which, sx, sy):
        """(plane index, side, border kind, the dot's 3-D point) — see
        _lv_dot_planes."""
        lv = getattr(self, "_lv", None)
        if lv is None or lv.get("phase") != "contour":
            return None
        sax = self._lv_sax_active()
        tl = (not sax) and self._lv_tl_active()
        if not (sax or tl):
            return None
        if which != (lv.get("sax_pane") if sax else lv.get("tl_pane")):
            return None
        model = lv["model"]
        ax = model.axis
        if ax is None:
            return None
        along0 = float(lv["sax"] if sax else lv["tl"])
        kinds = list(self._lv_sax_borders()) if sax else ["epi"]
        to_scr = getattr(self, "_world_to_screen", None) or self._world_to_qt
        best, best_d, best_k = None, (self._LV_DOT_HIT_SAX_PX if sax
                                      else self._LV_DOT_HIT_PX), None
        for k in kinds:
            try:
                pts = model.short_axis_border_pts(along0, k, all_walls=True)
            except Exception:                            # noqa: BLE001
                pts = None
            if pts is None:
                continue
            for Q in pts:
                wx, wy = self._world3d_to_out(which, Q)
                qx, qy = to_scr(which, wx, wy)
                d = math.hypot(float(qx) - sx, float(qy) - sy)
                if d <= best_d:
                    best, best_d, best_k = np.asarray(Q, float), d, k
        if best is None:
            return None
        d = best - np.asarray(ax.apex, float)
        th = math.degrees(math.atan2(float(d @ ax.binormal),
                                     float(d @ ax.radial0))) % 360.0
        angs = model.plane_angles()
        cands = [(i, s, (float(angs[i]) + (0.0 if s > 0 else 180.0)) % 360.0)
                 for i in range(len(angs)) for s in (1, -1)]
        i, s, _m = min(cands, key=lambda c: min(abs(th - c[2]),
                                                360.0 - abs(th - c[2])))
        return i, s, best_k, best

    def _lv_dot_press(self, which, sx, sy) -> bool:
        """A click on a crossing dot of the left short axis (user 2026-12-24)
        → the right shows the plane that dot belongs to (as ◀ ▶ — the level
        stays; in SAX one Ctrl+Z step), to be corrected there; the point of
        that border on the right nearest the dot is selected — drawn green
        (user 2026-12-25). No point is made. True when a dot was clicked
        (the press is used)."""
        hit = self._lv_dot_hit(which, sx, sy)
        if hit is None:
            return False
        idx, _side, kind, Q = hit
        n = len(self._lv["model"].plane_angles())
        cur = self._lv["plane_idx"] % n
        if idx != cur:
            self._lv_step_plane(idx - cur)
        self._lv_dot_select(idx, kind, Q)
        return True

    def _lv_dot_select(self, idx, kind, Q) -> None:
        """Select the point of plane *idx*'s *kind* border on the right
        nearest the 3-D point *Q* (its edit points, as drawn)."""
        lv = self._lv
        pane = lv.get("pane")
        self._lv_dot_sel = None
        q = self._world3d_to_out(pane, np.asarray(Q, float))
        best = None
        for m in self._measures.get(pane, []):
            if m.get("_lv") != (idx, kind) or m.get("hidden"):
                continue
            for vi, h in enumerate(self._handles(m)):
                dd = math.hypot(float(h[0]) - float(q[0]),
                                float(h[1]) - float(q[1]))
                if best is None or dd < best[0]:
                    best = (dd, vi)
        if best is not None:
            self._lv_dot_sel = {"key": pane, "tag": (idx, kind),
                                "vi": best[1], "mu": self._lv_mu_of(Q)}
        self._redraw_geom(pane)
        self._lv_left_refresh()                  # the left's green dot too
        try:
            self.pane[pane].render()
        except Exception:                                # noqa: BLE001
            pass

    def _lv_left_refresh(self) -> None:
        """The left short axis (SAX / the Epi trace's left) redrawn now —
        its crossing dots too, so the selected point's wall shows green at
        once (user 2026-12-31: on Windows the dots are drawn by _redraw_lv,
        which _redraw_geom does not run — the left stayed yellow)."""
        lv = getattr(self, "_lv", None)
        if not lv:
            return
        try:
            sk = (lv.get("sax_pane") if self._lv_sax_active()
                  else lv.get("tl_pane") if self._lv_tl_active() else None)
        except Exception:                                # noqa: BLE001
            return
        if not sk or sk == lv.get("pane"):
            return
        rl = getattr(self, "_redraw_lv", None)
        if callable(rl):
            try:
                rl(sk)
            except Exception:                            # noqa: BLE001
                import traceback
                traceback.print_exc()
        self._redraw_geom(sk)
        try:
            self.pane[sk].render()
        except Exception:                                # noqa: BLE001
            pass

    def _lv_dot_sel_vi(self, key, m) -> int:
        """The selected point's index on measure *m* of pane *key* (drawn
        green), else -1 — while the SAX / the Epi trace's left is shown."""
        sel = getattr(self, "_lv_dot_sel", None)
        if (not sel or sel["key"] != key or m.get("_lv") != sel["tag"]
                or m.get("hidden") or getattr(self, "_lv", None) is None):
            return -1
        try:
            if not (self._lv_sax_active() or self._lv_tl_active()):
                return -1
        except Exception:                                # noqa: BLE001
            return -1
        return int(sel["vi"])

    def _lv_dot_sel_follow(self, key, m, vi) -> None:
        """A point of an LV border grabbed while one is selected → the
        selection moves to it (the last point touched stays green)."""
        if getattr(self, "_lv_dot_sel", None) and m.get("_lv"):
            self._lv_dot_sel = {"key": key, "tag": m["_lv"], "vi": int(vi)}
            self._lv_left_refresh()

    def _lv_mu_of(self, Q) -> float:
        """θ (deg) of the 3-D point *Q* about the LV axis."""
        ax = self._lv["model"].axis
        d = np.asarray(Q, float) - np.asarray(ax.apex, float)
        return math.degrees(math.atan2(float(d @ ax.binormal),
                                       float(d @ ax.radial0))) % 360.0

    def _lv_dot_sel_mu(self):
        """(border kind, θ of its wall) of the selected point (the right's
        green one), for the left short axis to draw that wall's crossing
        green and big as well (user 2026-12-30) — the dot clicked there, or
        the point last grabbed on the right; None when nothing is
        selected."""
        sel = getattr(self, "_lv_dot_sel", None)
        if self._lv_dot_sel_vi(sel["key"] if sel else None,
                               {"_lv": sel["tag"]} if sel else {}) < 0:
            return None
        kind = sel["tag"][1]
        if kind not in ("endo", "epi"):
            return None
        if sel.get("mu") is not None:
            return kind, float(sel["mu"])
        model = self._lv["model"]
        for m in self._measures.get(sel["key"], []):
            if m.get("_lv") != sel["tag"] or m.get("hidden"):
                continue
            p3 = m.get("pts3d") or []
            vi = int(sel["vi"])
            if not 0 <= vi < len(p3):
                return None
            ax = model.axis
            angs = model.plane_angles()
            phi = float(angs[sel["tag"][0] % len(angs)])
            s = float(np.dot(np.asarray(p3[vi], float) - ax.apex,
                             ax.meridian_dir(phi)))
            return kind, (phi if s >= 0 else phi + 180.0) % 360.0
        return None

    def _lv_cross_pick(self, sp, mu) -> int:
        """The index of the crossing in *sp* on the wall of θ *mu* (within
        half a meridian spacing), else -1."""
        if sp is None or mu is None:
            return -1
        bi, bd = -1, 1e9
        for i, P in enumerate(sp):
            th = self._lv_mu_of(P)
            dd = min(abs(th - mu), 360.0 - abs(th - mu))
            if dd < bd:
                bd, bi = dd, i
        return bi if bd <= 90.0 / max(1, self._lv["model"].n_planes) else -1

    # ---- CPR トレース透過度 (user 2027-01-02) ------------------------------
    # One transparency for what is drawn while a CPR line is being set: the
    # AutoTrack points (dots + numbers), a Shift series' spline (dotted off
    # its image), 端点の追加's band, and the line ManualTrack /
    # 端点の追加 draws (the draft, its points too). A slider at the right end
    # of the CPR row; kept for the session. Saved CPR lines keep their own
    # (right-click 透明度を変更).
    def _cpr_trace_transp(self) -> int:
        return int(getattr(self, "_cpr_transp", 0) or 0)

    def _cpr_trace_alpha(self) -> int:
        """0–255 alpha of the CPR trace being set (255 = opaque)."""
        from multi_dicomviewer.ui.measure_style_menu import transp_to_alpha
        return transp_to_alpha(self._cpr_trace_transp())

    def _cpr_transp_slider_build(self, layout) -> None:
        tip = t("CPR 線を設定中の点（AutoTrack の番号付きの点）、Shift+"
                "クリックの一連の点の線、ManualTrack・端点の追加で描いて"
                "いる線と点の透過度（保存した CPR 線は線の右クリックの"
                "「透明度を変更」）")
        lab, sl, val = self._transp_slider_make(
            layout, tip, self._cpr_transp_slider_moved)
        self._cpr_transp_lbl, self._cpr_transp_sl = lab, sl
        self._cpr_transp_val = val

    def _cpr_transp_slider_moved(self, v) -> None:
        v = int(round(int(v) / 5.0)) * 5
        val = getattr(self, "_cpr_transp_val", None)
        if val is not None:
            val.setText(f"{v} %")
        if v == self._cpr_trace_transp():
            return
        self._cpr_transp = v
        self._seed_redraw()                   # the AutoTrack points / bands
        for key in ("A", "B"):                # the ManualTrack line (draft)
            try:
                self._redraw_meas(key)
            except Exception:                            # noqa: BLE001
                pass

    # ---- LV border transparency (user 2026-12-24) ------------------------
    # Endo / Epi: ONE transparency per border kind for every plane's line —
    # kept on a plane step (the LV measures are rebuilt from the model there)
    # — and the Epi HU補正 band's two orange lines follow the Epi line (the
    # three change together; a right-click on a band line changes them too).
    def _lv_transp_of(self, which) -> int:
        lv = getattr(self, "_lv", None)
        if lv is None:
            return 0
        return int((lv.get("transp") or {}).get(which, 0))

    def _lv_transp_set(self, which, val) -> None:
        lv = getattr(self, "_lv", None)
        if lv is None or which not in ("endo", "epi"):
            return
        lv.setdefault("transp", {})[which] = int(val)
        for key, ms in list(getattr(self, "_measures", {}).items()):
            hit = False
            for mm in ms:
                tg = mm.get("_lv")
                if tg is not None and tg[1] == which:
                    mm["transp"] = int(val)
                    hit = True
            if hit or (which == "epi" and key == lv.get("pane")):
                self._redraw_meas(key)
        self._lv_transp_slider_sync()

    # 「トレース透過度」 (user 2027-01-01): a slider right of SAX for the
    # transparency of the trace being drawn — the Endo / Epi line (the
    # candidate line too) and the Epi's HU補正 band — the same value as the
    # line's right-click Change Transparency, kept on a plane step.
    def _lv_transp_kind(self):
        lv = getattr(self, "_lv", None)
        if lv is None:
            return None
        for k in ("target", "pass"):
            if lv.get(k) in ("endo", "epi"):
                return lv.get(k)
        return "epi"

    @staticmethod
    def _transp_slider_make(layout, tip, slot):
        """「トレース透過度」 label + 0–100 % slider (steps of 5) + its value
        into *layout* → (label, slider, value label)."""
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QLabel, QSlider
        lab = QLabel(t("トレース透過度"))
        sl = QSlider(Qt.Orientation.Horizontal)
        sl.setRange(0, 100)
        sl.setSingleStep(5)
        sl.setPageStep(10)
        sl.setFixedWidth(90)
        sl.setValue(0)
        val = QLabel("0 %")
        val.setMinimumWidth(36)
        for w in (lab, sl, val):
            w.setToolTip(tip)
            layout.addWidget(w)
        sl.valueChanged.connect(slot)
        return lab, sl, val

    def _lv_transp_slider_build(self, layout) -> None:
        tip = t("描いているトレース（Epi / Endo 線・候補線）と HU補正範囲の"
                "橙の点線の透過度（線の右クリックの「透明度を変更」と同じ値）")
        lab, sl, val = self._transp_slider_make(
            layout, tip, self._lv_transp_slider_moved)
        self._lv_transp_lbl, self._lv_transp_sl = lab, sl
        self._lv_transp_val = val

    def _lv_transp_slider_moved(self, v) -> None:
        v = int(round(int(v) / 5.0)) * 5
        val = getattr(self, "_lv_transp_val", None)
        if val is not None:
            val.setText(f"{v} %")
        kind = self._lv_transp_kind()
        if kind is None or v == self._lv_transp_of(kind):
            return
        self._lv_transp_set(kind, v)
        for key in ("A", "B"):                # the candidate line (draft)
            try:
                self._redraw_meas(key)
            except Exception:                            # noqa: BLE001
                pass

    def _lv_transp_slider_sync(self) -> None:
        sl = getattr(self, "_lv_transp_sl", None)
        kind = self._lv_transp_kind()
        if sl is None or kind is None:
            return
        v = self._lv_transp_of(kind)
        if sl.value() != v:
            sl.blockSignals(True)
            sl.setValue(v)
            sl.blockSignals(False)
        val = getattr(self, "_lv_transp_val", None)
        if val is not None:
            val.setText(f"{v} %")

    def _lv_transp_follow(self, m) -> None:
        """Change Transparency on an LV border (right-click) → every line of
        that kind (all planes) and, for the Epi, its band."""
        tg = m.get("_lv")
        if tg is not None and tg[1] in ("endo", "epi"):
            self._lv_transp_set(tg[1], m.get("transp", 0))

    def _lv_band_alpha(self, base) -> int:
        """The Epi HU補正 band's alpha: *base* (0-255) at the Epi line's
        transparency."""
        from multi_dicomviewer.ui.measure_style_menu import transp_to_alpha
        return int(round(base * transp_to_alpha(self._lv_transp_of("epi"))
                         / 255.0))

    def _lv_band_hit(self, key, sx, sy) -> bool:
        """A band line of the Epi HU補正 band under the screen point."""
        try:
            bands = self._lv_epi_band_2d(key)
        except Exception:                                # noqa: BLE001
            return False
        if not bands:
            return False
        x0, y0 = self._disp_to_world(key, sx, sy)
        x1, y1 = self._disp_to_world(key, sx + 8.0, sy)
        tol = math.hypot(x1 - x0, y1 - y0)
        for bc in bands:
            for q0, q1 in zip(bc, bc[1:]):
                ax_, ay_ = float(q0[0]), float(q0[1])
                dx, dy = float(q1[0]) - ax_, float(q1[1]) - ay_
                den = dx * dx + dy * dy
                u = 0.0 if den <= 0 else min(max(
                    ((x0 - ax_) * dx + (y0 - ay_) * dy) / den, 0.0), 1.0)
                if math.hypot(x0 - (ax_ + u * dx), y0 - (ay_ + u * dy)) <= tol:
                    return True
        return False

    def _lv_band_right(self, key, sx, sy) -> bool:
        """Right-click on a band line → Change Transparency (the Epi line and
        its band together). False when no band line is there."""
        if not self._lv_band_hit(key, sx, sy):
            return False
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QMenu
        from multi_dicomviewer.ui.measure_style_menu import (
            add_transparency_submenu)
        menu = QMenu(self)
        acts = add_transparency_submenu(menu, self._lv_transp_of("epi"))
        chosen = menu.exec(self.pane[key].canvas.mapToGlobal(
            QPoint(int(sx), int(sy))))
        for a, v in acts:
            if chosen is a:
                self._lv_transp_set("epi", v)
                break
        return True

    def _cpr_vr_group_sync(self) -> None:
        """Visibility / texts of the VR support tools (Open VR / 回転連動)."""
        ws = getattr(self, "_cpr_vr_group", None)
        if not ws:
            return
        # Shown wherever the CoronaryTree: group (CPR button) is — before the
        # CPR detail mode too (2026-11-16): Open VR arms the CPR itself.
        # CoronaryTreeモード only (user 2026-11-17: Simple View shows just the
        # Load / CPR entry; Open VR / 回転連動 are CoronaryTree tools).
        cur = getattr(self, "_ct_current_mode", None)
        mode = cur() if callable(cur) else "coronary"
        cpr_btn = getattr(self, "_coronary_mpr_btn", None)
        show = (mode == "coronary"
                and not getattr(self, "_territory_display", False)
                and (cpr_btn is None or not cpr_btn.isHidden()))
        for w in ws:
            w.setVisible(show)
        self._cpr_vr_sync_btn()
        self._coro_ao_sync_btn()

    def _cpr_vr_stop(self) -> None:
        """Leave the start VR (CPR built / Draw disarmed / Exit / button)."""
        if not self._cpr_vr_active():
            return
        self._cpr_vr_on = False
        self._cpr_vr_start = None
        self._cpr_vr_line_update()               # clears the VR overlay line
        if getattr(self, "_vr_on", {}).get("A"):
            self._vr_set("A", False)
        self._cpr_vr_sync_btn()

    def _cpr_vr_sync_btn(self) -> None:
        b = getattr(self, "_cpr_vr_btn", None)
        if b is None:
            return
        b.blockSignals(True)
        b.setChecked(self._cpr_vr_active())
        b.blockSignals(False)
        txt = t("Close VR") if self._cpr_vr_active() else t("Open VR")
        if getattr(b, "_full_text", b.text()) != txt:
            b.setText(txt)
            if hasattr(b, "refit"):              # re-fit once the row relaid out
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(0, b.refit)

    def _cpr_apply_xform(self):
        """Rebuild the CPR display axes u, v from the base frame (u0, v0), the
        cumulative Rt90/Flip transform T, and the continuous rotation ``rot``
        (applied last, in-plane about the tangent) — the IVUS-style rotation
        used by the CoSync 按分."""
        c = self._cpr
        T = c["T"]
        bu = T[0, 0] * c["u0"] + T[0, 1] * c["v0"]
        bv = T[1, 0] * c["u0"] + T[1, 1] * c["v0"]
        th = math.radians(c.get("rot", 0.0))
        ct, st = math.cos(th), math.sin(th)
        c["u"] = ct * bu + st * bv
        c["v"] = -st * bu + ct * bv

    # ---- numpy volume sampling (live-independent; used by CoSync export) ----
    def _sample_vol_grid(self, P):
        """Trilinear-sample the HU volume at world points *P* (…,3 array).
        Out-of-volume samples read -1000 HU (air). Shared by the CoSync stack
        renderer."""
        sx, sy, sz = self._dims
        fx = P[..., 0] / sx
        fy = P[..., 1] / sy
        fz = P[..., 2] / sz
        nz, ny, nx = self._vol.shape
        inb = ((fx >= 0) & (fx <= nx - 1) & (fy >= 0) & (fy <= ny - 1)
               & (fz >= 0) & (fz <= nz - 1))
        x0 = np.clip(np.floor(fx).astype(int), 0, nx - 2)
        y0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
        z0 = np.clip(np.floor(fz).astype(int), 0, nz - 2)
        tx, ty, tz = fx - x0, fy - y0, fz - z0
        V = self._vol
        out = np.zeros(P.shape[:-1], np.float32)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = ((tx if dx else 1 - tx) * (ty if dy else 1 - ty)
                         * (tz if dz else 1 - tz))
                    out += w * V[z0 + dz, y0 + dy, x0 + dx]
        out[~inb] = -1000.0
        return out

    def _cpr_display_rgb(self, hu, key):
        """HU → the RGB the CT pane *key* shows while the HU colour map is ON
        (its bands over that pane's window / level), uint8 (..., 3). None
        while the colour map is off (MultiReg then windows the HU itself)."""
        if not getattr(self, "_color", False):
            return None
        import sys
        mod = sys.modules.get(type(self).__module__)
        try:
            win, lvl = self._wl_of(key)
        except Exception:                                # noqa: BLE001
            win, lvl = float(self._win), float(self._lvl)
        f = getattr(mod, "_band_lut_rgb", None)
        if f is not None:
            lut = np.asarray(f(self._bands, self._opacity, win, lvl), float)
        else:
            g = getattr(mod, "_band_lut_array", None)
            if g is None:
                return None
            lut = np.asarray(g(self._bands, self._opacity, win, lvl),
                             float)[:, :3]
        lo = float(getattr(mod, "_HU_LO", -1000.0))
        hi = float(getattr(mod, "_HU_HI", 2000.0))
        n = len(lut)
        idx = np.clip(np.rint((np.asarray(hu, float) - lo) / (hi - lo)
                              * (n - 1)), 0, n - 1).astype(np.intp)
        return np.clip(np.rint(lut[idx] * 255.0), 0, 255).astype(np.uint8)

    def cpr_cosync_spec(self, px: int = 96):
        """Render the short-axis stack as a synthetic 'pull-back' for CoSync.

        Returns a dict the shell hands to the CoSync window so the Stretch-MPR
        joins the multi-pane landmark grid exactly like an IVUS pull-back:
          frames  : (n, px, px) float32 HU cross-sections along the vessel
          window/level, spacing_mm (per display pixel), start (current index),
          rotation deg and label.
        None when the short-axis isn't active."""
        c = self._cpr
        if c is None or self._vol is None:
            return None
        half = float(c["half"])
        n = int(c["cl"].n)
        # The zoom / pan of the short-axis pane as shown (user 2026-11-19):
        # the square the pane surely shows (its shorter side), centred where
        # the view is panned to. The pan is along the ROTATED display axes;
        # the stack below is in the un-rotated frame (MultiReg applies the
        # rotation itself, about the image centre) → rotate the pan back.
        pu = pv = 0.0
        try:
            pu, pv, hv = self._cpr_view_window()
            if hv > 0:
                half = float(hv)
        except Exception:                                # noqa: BLE001
            pu = pv = 0.0
        th = math.radians(float(c.get("rot", 0.0)))
        cu = pu * math.cos(th) - pv * math.sin(th)
        cv = pu * math.sin(th) + pv * math.cos(th)
        # Match the CT pane's on-screen orientation: u runs left->right (columns
        # -half->+half); v runs bottom->top in the VTK pane, so as image ROWS
        # (top-down in a QImage) it must go +half->-half — otherwise the CoSync
        # image comes out flipped vs the pane.
        gs_u = np.linspace(-half, half, px) + cu
        gs_v = np.linspace(half, -half, px) + cv
        gu, gv = np.meshgrid(gs_u, gs_v)
        # Bake the Rt90/Flip (T) orientation into the stack, but NOT the
        # continuous rotation — that is carried as the CoSync free-rotation
        # (below) so the rotation 按分 can drive it and it isn't applied twice.
        T = c["T"]
        bu = T[0, 0] * c["u0"] + T[0, 1] * c["v0"]
        bv = T[1, 0] * c["u0"] + T[1, 1] * c["v0"]
        frames = np.empty((n, px, px), np.float32)
        for i in range(n):
            o = np.asarray(c["cl"].points[i], float)
            u = bu[i]
            vv = bv[i]
            P = (o[None, None, :] + gu[..., None] * u[None, None, :]
                 + gv[..., None] * vv[None, None, :])
            frames[i] = self._sample_vol_grid(P)
        if c.get("reversed"):                     # distal->proximal, like IVUS
            frames = frames[::-1].copy()
        # As shown on screen before MultiReg (user 2026-11-19): the short-axis
        # pane's own window / level, and in colour while the HU colour map is on.
        try:
            win, lvl = self._wl_of("A")
        except Exception:                                # noqa: BLE001
            win, lvl = float(self._win), float(self._lvl)
        rgb = self._cpr_display_rgb(frames, "A")
        return {
            "kind": "ct_cpr",
            "reversed": bool(c.get("reversed")),
            "link_id": id(self),                  # pairs it with its guide pane
            "frames": frames if rgb is None else rgb,
            "color": rgb is not None,
            "window": float(win),
            "level": float(lvl),
            "spacing_mm": (2.0 * half) / max(1, px - 1),
            "start": self._cpr_disp(c["idx"]),
            "rotation": float(c.get("rot", 0.0)),
            "label": t("CT short-axis"),
        }

    def cpr_source_record(self):
        """The 3-D CT + CPR line the MultiReg short / long axis are built from
        (user 2026-12-10), kept in the .multireg.json so the CPR can be found
        again: {series_uid, src_dir, cpr (the .cpr.json payload), cpr_path}.
        None when no short axis is open. No dialogs."""
        if getattr(self, "_cpr", None) is None:
            return None
        try:
            cpr = self._cpr_state_dict()
        except Exception:                                # noqa: BLE001
            cpr = None
        if not cpr:
            return None
        meta = (self._lv_series_meta()
                if hasattr(self, "_lv_series_meta") else {}) or {}
        src = (self._lv_series_dir()
               if hasattr(self, "_lv_series_dir") else "") or ""
        data = {"format": "MDV-CPR", "version": 1, "type": "cpr",
                "series": meta, "src_dir": src, **cpr}
        try:
            data.update(self._cpr_save_meta(cpr.get("ctrl")))
        except Exception:                                # noqa: BLE001
            pass
        return {"series_uid": str(meta.get("series_uid")
                                  or getattr(self, "_loaded_uid", "") or ""),
                "src_dir": src, "cpr": data,
                "cpr_path": str(getattr(self, "_cpr_last_path", "") or "")}

    def cpr_cosync_guide_spec(self, px: int = 512):
        """The CT long-axis view (the line's map pane — MPR / slab MIP, as it
        is oriented on screen) as an angio-like GUIDE pane for MultiReg (user
        2026-11-19): a still image with this short-axis' 3-D centreline
        projected onto it as the guide, one curve point per centreline index.
        MultiReg then puts the marker at the short-axis position directly —
        no tracing and no MultiReg points needed between the two.
        None when the short-axis isn't active or the map pane is a VR.

        ``spec["rotator"]`` (user 2026-12-25): a CprGuideRotator that cuts the
        view again from this CT tilted in 3-D (MultiReg's Rotate) while this
        viewer still holds the same volume."""
        c = self._cpr
        if c is None or self._vol is None:
            return None
        key = c.get("src") if c.get("src") in ("A", "B") else "B"
        if getattr(self, "_vr_on", {}).get(key):
            return None
        try:
            focal, ur, vr, hw, hh = self._cpr_guide_view(key)
        except Exception:                                # noqa: BLE001
            return None
        n3 = np.asarray(self._axes_for(key)[2], float)
        pts = np.asarray(c["cl"].points, float)
        d = pts - focal
        xs, ys = d @ ur, d @ vr
        # the on-screen framing, widened to hold the whole centreline
        m = 5.0
        x0 = min(-hw, float(xs.min()) - m)
        x1 = max(hw, float(xs.max()) + m)
        y0 = min(-hh, float(ys.min()) - m)
        y1 = max(hh, float(ys.max()) + m)
        pxmm = max(x1 - x0, y1 - y0) / float(px)
        W = max(8, int(np.ceil((x1 - x0) / pxmm)))
        H = max(8, int(np.ceil((y1 - y0) / pxmm)))
        th = float(getattr(self, "_thick", {}).get(key, 0.0) or 0.0)
        img, rgb, curve = self._cpr_guide_render(
            key, focal, ur, vr, n3, x0, y1, W, H, pxmm, th, pts)
        try:
            ww, wl = self._wl_of(key)
        except Exception:                                # noqa: BLE001
            ww, wl = float(self._win), float(self._lvl)
        return {
            "kind": "ct_guide",
            "image": img.astype(np.float32) if rgb is None else rgb,
            "color": rgb is not None,
            "window": float(ww), "level": float(wl),
            "curve": curve,
            "spacing_mm": pxmm,
            "reversed": bool(c.get("reversed")),
            "link_id": id(self),
            "label": (t("CT long-axis (slab MIP {th:.0f} mm)", th=th)
                      if th > 0 else t("CT long-axis")),
            "rotator": CprGuideRotator(self, key, focal, ur, vr, n3, x0, y1,
                                       W, H, pxmm, th, pts),
        }

    def _cpr_guide_render(self, key, focal, ur, vr, n3, x0, y1, W, H, pxmm,
                          th, pts):
        """The guide image of a (focal, ur = screen-right, vr = screen-up,
        n3 = normal) plane: W × H px of *pxmm* mm from (x0, y1) = the top-left
        corner (mm from *focal*), a slab MIP *th* mm thick (0 = MPR). →
        (HU image, its colour-mapped RGB or None, the centreline *pts*
        projected as the guide curve in image px)."""
        ur, vr, n3 = (np.asarray(a, float) for a in (ur, vr, n3))
        focal = np.asarray(focal, float)
        gx = x0 + (np.arange(W) + 0.5) * pxmm
        gy = y1 - (np.arange(H) + 0.5) * pxmm            # row 0 = top
        GX, GY = np.meshgrid(gx, gy)
        P = (focal[None, None, :] + GX[..., None] * ur[None, None, :]
             + GY[..., None] * vr[None, None, :])
        if th > 0:                                       # slab MIP, as shown
            step = max(0.3, float(min(self._dims)))
            offs = np.linspace(-th / 2.0, th / 2.0,
                               max(2, int(round(th / step)) + 1))
            img = None
            for o in offs:
                s = self._sample_vol_grid(P + o * n3[None, None, :])
                img = s if img is None else np.maximum(img, s)
        else:
            img = self._sample_vol_grid(P)
        d = np.asarray(pts, float) - focal
        xs, ys = d @ ur, d @ vr
        curve = [((float(x) - x0) / pxmm, (y1 - float(y)) / pxmm)
                 for x, y in zip(xs, ys)]
        return img, self._cpr_display_rgb(img, key), curve

    # ==================================================================
    # Control logic — scrub / rotate / reverse / paging / centreline rebuild.
    # These drive the shared state, then call two backend hooks the concrete
    # viewer provides: ``_refresh()`` (redraw both panes) and ``_cpr_sync_bar()``
    # (update the Qt scrubber slider + label). Both viewers already implement
    # those, so the whole control surface is shared.
    # ==================================================================
    def _cpr_set_index(self, d):
        """Scroll to DISPLAY position *d* (from the scrubber); maps to the real
        centreline index via the reverse flag."""
        c = self._cpr
        if c is None:
            return
        d = int(min(max(int(d), 0), c["cl"].n - 1))
        idx = self._cpr_disp(d)                   # display -> real index
        changed = (idx != c["idx"])
        c["idx"] = idx
        self._cpr_sync_bar()
        sl = getattr(self, "_cpr_slider", None)
        if sl is not None and sl.isSliderDown():
            # Dragging the slider (user 2026-11-30: 重い・遅い): every pixel
            # moved used to redraw both panes in turn, so the drag lagged
            # behind. Now only the LATEST position is drawn (coalesced on
            # the event loop) — see _cpr_slide_flush.
            self._cpr_slide_dirty = (getattr(self, "_cpr_slide_dirty", False)
                                     or changed)
            if not getattr(self, "_cpr_slide_pending", False):
                from PyQt6.QtCore import QTimer
                self._cpr_slide_pending = True
                QTimer.singleShot(0, self._cpr_slide_flush)
            return
        if changed:
            # the section paged to (Paging drag / wheel / seek bar) is the
            # centre of the right (long-axis) pane too — as the edit-point
            # ◀ ▶ / |◀ ▶| buttons (user 2026-11-30)
            self._cpr_center_map_on_current()
        self._refresh()
        if changed:
            self.cpr_index_changed.emit(d)        # CoSync: broadcast display pos

    def _cpr_slide_flush(self) -> None:
        """Draw the slider's latest position once (the coalesced part of
        _cpr_set_index): the right pane recentred, both panes redrawn, the
        CoSync position sent."""
        self._cpr_slide_pending = False
        changed = getattr(self, "_cpr_slide_dirty", False)
        self._cpr_slide_dirty = False
        c = self._cpr
        if c is None:
            return
        if changed:
            self._cpr_center_map_on_current()
        self._refresh()
        if changed:
            self.cpr_index_changed.emit(self._cpr_disp(c["idx"]))

    def _cpr_slide_press(self) -> None:
        """Slider grabbed: the right (map) pane is resliced coarse while it is
        dragged (the interactive LOD the view drags use), sharp on release."""
        if self._cpr is not None and hasattr(self, "_lod_drag"):
            self._lod_drag = True
            self._cpr_slide_lod = True

    def _cpr_slide_release(self) -> None:
        """Slider let go: draw any pending position, then once at full
        quality."""
        lod = getattr(self, "_cpr_slide_lod", False)
        self._cpr_slide_lod = False
        if lod:
            self._lod_drag = False
        pend = getattr(self, "_cpr_slide_pending", False)
        if self._cpr is None:
            return
        if getattr(self, "_cpr_slide_dirty", False):
            self._cpr_slide_flush()          # (its own refresh is full now)
        elif lod or pend:
            self._refresh()

    def set_cpr_index(self, d: int, *, silent: bool = False) -> None:
        """CoSync driver: move to DISPLAY position *d* (mapped via the reverse
        flag) without echoing the signal back (silent) to avoid feedback."""
        c = self._cpr
        if c is None:
            return
        d = int(min(max(int(d), 0), c["cl"].n - 1))
        idx = self._cpr_disp(d)
        if idx == c["idx"]:
            return
        c["idx"] = idx
        self._cpr_sync_bar()
        self._refresh()
        if not silent:
            self.cpr_index_changed.emit(d)

    def set_cpr_rotation(self, deg: float, *, silent: bool = False) -> None:
        """Rotate the short-axis cross-section in-plane to *deg* (the CoSync
        rotation 按分 drives this); rebuilds the display frame."""
        c = self._cpr
        if c is None:
            return
        deg = float(deg)
        if abs(deg - c.get("rot", 0.0)) < 1e-6:
            return
        c["rot"] = deg
        self._cpr_apply_xform()
        self._refresh()
        if not silent:
            self.cpr_rotation_changed.emit(deg)

    def _cpr_toggle_reverse(self):
        """逆順 (user 2026-12-30): swap the start and the end of the CPR line
        being edited (proximal ↔ distal) — no longer the short-axis scroll
        direction only (an IVUS pull-back is matched by MultiReg's own 逆順
        per pane). A line connected on the tree is asked first; Yes → it
        lets go of its parent and is swapped (_cpr_reverse_ask)."""
        c = self._cpr
        if c is None:
            return
        if c.get("reversed"):                    # (an older scroll flip)
            c["reversed"] = False
            self._cpr_sync_bar()
        self._cpr_reverse_ask(c.get("src"), c.get("src_mi"))

    def _cpr_rebuild(self):
        """Recompute the centreline / short-axis frames from the (edited)
        control points, keeping the current scroll index."""
        c = self._cpr
        p3 = self._cpr_ctrl_pts3d()
        if not p3 or len(p3) < 2:
            return
        try:                                     # 中心点補正 record follows
            _m = self._cpr_src_measure()
            if _m is not None and _m.get("_cpr_rc"):
                self._cpr_rc_flags(_m)
        except Exception:                        # noqa: BLE001
            pass
        cl = CenterLine.from_points([np.asarray(P, float) for P in p3],
                                    step_mm=max(1e-3, min(self._dims)))
        if cl.n < 2:
            return
        fu, fv = cl.frames(ref_up=c["ref_up"])
        fu = -fu                                  # view first->last (un-mirror)
        c["cl"], c["u0"], c["v0"] = cl, fu, fv
        c["idx"] = min(c["idx"], cl.n - 1)
        c.pop("_ctrl_idx", None)                  # control-point indices changed
        self._cpr_apply_xform()                   # re-apply Rt90/Flip -> u, v
        self._cpr_sync_bar()
        self._refresh()

    # ---- short-axis edit-point move: one Ctrl+Z step (user 2026-12-18: a
    #      point moved on the short axis could not be undone) ----
    def _cpr_drag_snap_once(self) -> None:
        """Before the FIRST move of a short-axis edit-point drag (a grab, or
        the click that jumps the point): the line's pane as it was, for the
        undo step _cpr_drag_end records."""
        c = getattr(self, "_cpr", None)
        ci = getattr(self, "_cpr_drag", None)
        if c is None or ci is None:
            return
        b = getattr(self, "_cpr_drag_before", None)
        if b is not None and b[0] == ci and b[1] == c.get("src"):
            return
        try:
            self._cpr_drag_before = (ci, c.get("src"),
                                     self._meas_pane_snap(c.get("src")))
        except Exception:                                # noqa: BLE001
            self._cpr_drag_before = None

    def _cpr_drag_record(self) -> None:
        """The short-axis drag as one undo step — only when a point moved."""
        b = getattr(self, "_cpr_drag_before", None)
        self._cpr_drag_before = None
        c = getattr(self, "_cpr", None)
        if b is None or c is None or b[1] != c.get("src"):
            return
        _ci, pane, before = b
        try:
            now = self._meas_pane_snap(pane)
        except Exception:                                # noqa: BLE001
            return
        def _same(a, b):
            if len(a) != len(b):
                return False
            for ma, mb in zip(a, b):
                pa, pb = ma.get("pts3d"), mb.get("pts3d")
                if (pa is None) != (pb is None):
                    return False
                if pa is None:
                    continue
                pa = np.asarray(pa, float)
                pb = np.asarray(pb, float)
                if pa.shape != pb.shape or not np.allclose(pa, pb):
                    return False
            return True

        if _same(now, before):
            return                               # a click: nothing moved
        self._meas_record(pane, before)

    # ---- marker-drag release (grab / move stay per-backend: coordinate + actor
    #      coupled) ----
    def _cpr_drag_end(self):
        """Release: rebuild the centreline from the adjusted control points, then
        re-snap the view onto the dragged edit point (its dense index shifts a
        little as arc-length changes) so it stays FILLED / editable."""
        if self._cpr_drag is None:
            return
        ci = self._cpr_drag
        self._cpr_drag = None
        try:                                     # moved by hand → manual
            m_ = self._cpr_src_measure()
            p3_ = (m_ or {}).get("pts3d") or []
            if m_ is not None and 0 <= ci < len(p3_):
                self._cpr_man_set(m_, p3_[ci], True)
        except Exception:                                # noqa: BLE001
            pass
        self._cpr_drag_record()                  # Ctrl+Z puts it back
        self._cpr_rebuild()
        idxs = self._cpr_ctrl_indices()
        if 0 <= ci < len(idxs):
            self._cpr["idx"] = int(idxs[ci])
            self._cpr_sync_bar()
            self._refresh()

    # ---- manual short-axis rotation (drag the section like a dial) ----
    def _cpr_cursor_angle(self, sx, sy) -> float:
        c = self.pane["A"].canvas
        return math.atan2(sy - c.height() / 2.0, sx - c.width() / 2.0)

    def _cpr_rot_start(self, sx, sy):
        self._cpr_rot_prev = self._cpr_cursor_angle(sx, sy)

    def _cpr_rot_move(self, sx, sy):
        if self._cpr is None or self._cpr_rot_prev is None:
            return
        ang = self._cpr_cursor_angle(sx, sy)
        d = math.degrees(ang - self._cpr_rot_prev)
        self._cpr_rot_prev = ang
        self.set_cpr_rotation(self._cpr.get("rot", 0.0) + d)

    def _cpr_rot_end(self):
        self._cpr_rot_prev = None

    def _cpr_page_drag(self, dy):
        """Paging tool on the short-axis: drag up = advance the pull-back
        (~6 px per cross-section), like the 2-D paging drag."""
        if self._cpr is None:
            return
        self._cpr_page_accum = getattr(self, "_cpr_page_accum", 0.0) - dy
        step = 6.0
        d = self._cpr_disp(self._cpr["idx"])     # current display position
        while self._cpr_page_accum >= step:
            self._cpr_page_accum -= step
            d += 1
        while self._cpr_page_accum <= -step:
            self._cpr_page_accum += step
            d -= 1
        self._cpr_set_index(d)
