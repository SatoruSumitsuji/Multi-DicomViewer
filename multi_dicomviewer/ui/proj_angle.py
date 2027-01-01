# -*- coding: utf-8 -*-
"""Copy Proj.Angle / Paste Proj.Angle (user 2027-01-02): the C-arm
projection angle of one image (an angio's PositionerPrimary / Secondary
angle, a CT MPR / slab-MIP / VR pane's bottom-centre readout) copied with
the right-click (export) menu and pasted onto a CT pane, which turns to
look from that angle (the same turn as the readout's angle dialog; Ctrl+Z
undoes it).

- Copy: an angio (not a rotational run — its angle changes frame by frame
  and the header holds the start only) or a CT 3-D pane (not during CPR).
  Greyed on images without a projection angle.
- Paste: a CT 3-D pane only (an angio cannot be turned), with an angle
  copied before.
- Kept in the app for the session; the text (e.g. 「LAO30 CRA20」) also goes
  to the system clipboard."""
from __future__ import annotations

import math

#: the copied (primary LAO+ / RAO−, secondary CRA+ / CAU−) angle, or None
_CUR: tuple[float, float] | None = None

COPY_LABEL = "Copy Proj.Angle"
PASTE_LABEL = "Paste Proj.Angle"


def _num(x: float) -> str:
    r = round(float(x), 1)
    return str(int(r)) if abs(r - round(r)) < 1e-9 else f"{r:.1f}"


def fmt(prim: float, sec: float) -> str:
    """「LAO30 CRA20」 (RAO / CAU for negative angles)."""
    a = f"LAO{_num(prim)}" if prim >= 0 else f"RAO{_num(-prim)}"
    b = f"CRA{_num(sec)}" if sec >= 0 else f"CAU{_num(-sec)}"
    return f"{a} {b}"


def current() -> tuple[float, float] | None:
    return _CUR


def clear() -> None:
    global _CUR
    _CUR = None


def copy(prim: float, sec: float) -> str:
    """Keep the angle (and put its text on the system clipboard)."""
    global _CUR
    _CUR = (float(prim), float(sec))
    text = fmt(*_CUR)
    try:
        from PyQt6.QtWidgets import QApplication
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
    except Exception:                                  # noqa: BLE001
        pass
    return text


def paste_label() -> str:
    """The Paste item's text, with the copied angle when there is one."""
    return (f"{PASTE_LABEL}  ({fmt(*_CUR)})" if _CUR is not None
            else PASTE_LABEL)


def is_rotational(ds) -> bool:
    """A rotational angio run: the C-arm moves during it (per-frame angle
    increments) — the header angle is only the start."""
    if ds is None:
        return False
    for name in ("PositionerPrimaryAngleIncrement",
                 "PositionerSecondaryAngleIncrement"):
        v = getattr(ds, name, None)
        if v is None:
            continue
        try:
            vals = list(v) if not isinstance(v, (int, float, str)) else [v]
            if any(abs(float(x)) > 0.01 for x in vals):
                return True
        except (TypeError, ValueError):
            continue
    return False


def status(widget, text: str) -> None:
    try:
        widget.window().statusBar().showMessage(text, 6000)
    except Exception:                                  # noqa: BLE001
        pass


# ---- CT (the VTK and the pygfx viewer) ---------------------------------------
def ct_vals(viewer, key):
    """The CT pane's projection angle (primary, secondary), or None (not a
    3-D pane, CPR on, degenerate)."""
    try:
        if getattr(viewer, "_mode", None) != "3D":
            return None
        if getattr(viewer, "_cpr", None) is not None:
            return None
        if (getattr(viewer, "_vr_on", {}).get(key)
                and hasattr(viewer, "_vr_angio_angle_vals")):   # (VTK)
            v = viewer._vr_angio_angle_vals(key)
        else:
            v = viewer._angio_angle_vals(key)
        if v is None:
            return None
        p, s = float(v[0]), float(v[1])
        return None if (math.isnan(p) or math.isnan(s)) else (p, s)
    except Exception:                                  # noqa: BLE001
        return None


def ct_menu_state(viewer, key) -> tuple[bool, bool]:
    """(Copy enabled, Paste enabled) for the CT pane *key*."""
    ok = ct_vals(viewer, key) is not None
    return ok, ok and _CUR is not None


def ct_apply(viewer, key, choice: str) -> bool:
    """Run 「proj-copy」 / 「proj-paste」 on the CT pane *key*. True = done."""
    from multi_dicomviewer.i18n import t
    if choice == "proj-copy":
        v = ct_vals(viewer, key)
        if v is None:
            return False
        status(viewer, t("投影角度をコピーしました: {a}", a=copy(*v)))
        return True
    if choice == "proj-paste":
        if _CUR is None or ct_vals(viewer, key) is None:
            return False
        viewer._set_angio_angle(key, _CUR[0], _CUR[1])
        status(viewer, t("投影角度を貼り付けました: {a}", a=fmt(*_CUR)))
        return True
    return False
