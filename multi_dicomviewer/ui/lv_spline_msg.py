"""The スプライン補正 result message (user 2026-12-05): instead of a plain OK
every time, the first answer offers

* OK — keep the correction;
* OK（今後このメッセージは表示しない） — keep it and never show the message
  again (remembered in ui_state.json, key HIDE_KEY);
* キャンセル — undo this correction (the Epi as it was before the click).

Shared by the VTK (Windows) and pygfx (Mac) CT viewers.
"""
from __future__ import annotations

import copy

import numpy as np

from multi_dicomviewer.i18n import t

#: ui_state key: True = the result message is no longer shown
HIDE_KEY = "lv_spline_msg_hidden"


def hidden() -> bool:
    from multi_dicomviewer.core import settings
    return bool(settings.load_ui_state(HIDE_KEY, False))


def set_hidden(on: bool) -> None:
    from multi_dicomviewer.core import settings
    settings.save_ui_state(HIDE_KEY, bool(on))


def epi_snapshot(model) -> dict:
    """What スプライン補正 changes on the model (to undo it)."""
    return {
        "planes": {k: np.array(v, float, copy=True)
                   for k, v in model.epi_planes.items()},
        "contours": {k: np.array(v, float, copy=True)
                     for k, v in model.epi_contours.items()},
        "levels": (None if model.epi_sax_levels is None
                   else list(model.epi_sax_levels)),
        "extra": list(getattr(model, "epi_sax_extra", []) or []),
        "raw": copy.deepcopy(getattr(model, "epi_sax_raw", None)),
    }


def epi_restore(model, snap: dict) -> None:
    """Put the Epi back as it was at :func:`epi_snapshot`."""
    model.epi_planes.clear()
    model.epi_planes.update(snap["planes"])
    model.epi_contours.clear()
    model.epi_contours.update(snap["contours"])
    model.epi_sax_levels = snap["levels"]
    model.epi_sax_extra = list(snap["extra"])
    if "raw" in snap:
        model.epi_sax_raw = copy.deepcopy(snap["raw"])
    try:
        model.build()
    except Exception:                                    # noqa: BLE001
        pass


def ask_keep(parent, title: str, text: str) -> bool:
    """Show the result; True = keep the correction, False = undo it.
    Not shown (True) once 「今後このメッセージは表示しない」 was chosen."""
    if hidden():
        return True
    from PyQt6.QtWidgets import QMessageBox
    box = QMessageBox(parent)
    box.setWindowTitle(title)
    box.setIcon(QMessageBox.Icon.Information)
    box.setText(text)
    box.setInformativeText(t("キャンセル：今回のスプライン補正を取り消して元の"
                             "Epi 線に戻します。"))
    ok = box.addButton(t("OK"), QMessageBox.ButtonRole.AcceptRole)
    never = box.addButton(t("OK（今後このメッセージは表示しない）"),
                          QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton(t("キャンセル"), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(ok)
    box.setEscapeButton(cancel)
    box.exec()
    clicked = box.clickedButton()
    if clicked is never:
        set_hidden(True)
        return True
    return clicked is ok
