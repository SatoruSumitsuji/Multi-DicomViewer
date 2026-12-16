"""JSON匿名化 (Tools ▸ JSON Anonymizer…, user 2026-12-16) — drop .json files
(EpiLv / FullLv / corotree / territory … any JSON) onto the window: they are
LISTED only; the output folder is set (the source file's folder by default,
or one picked here) and 「匿名化実行」 writes each again WITHOUT the
patient's name / IDs, dates, UIDs (optional) and folder paths, under a new
name — the original file is never changed or overwritten. The rules:
core.json_anonymize.

Standalone too:
    python -m multi_dicomviewer.ui.json_anonymizer_window
"""
from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QButtonGroup, QCheckBox, QFileDialog, QFrame,
                             QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QMainWindow, QPlainTextEdit, QPushButton,
                             QRadioButton, QVBoxLayout, QWidget)

from multi_dicomviewer.core import json_anonymize as ja
from multi_dicomviewer.i18n import t

def _action_text(code: str) -> str:
    return {
        "id": t("患者情報を削除"),
        "date": t("日付を削除"),
        "uid": t("UID を削除"),
        "folder": t("フォルダのパスを削除"),
        "path": t("パスをファイル名だけに"),
        "text": t("患者名・日付を文字列から削除"),
    }.get(code, code)


class JsonAnonymizerWindow(QMainWindow):
    def __init__(self, start_dir: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(t("JSON匿名化"))
        self.resize(720, 560)
        self.setAcceptDrops(True)
        self._start_dir = start_dir or ""
        w = QWidget()
        lay = QVBoxLayout(w)

        self._drop = QLabel(t("ここに .json ファイルをドロップ（複数可・フォルダも可）"))
        self._drop.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drop.setMinimumHeight(80)
        self._drop.setFrameShape(QFrame.Shape.StyledPanel)
        self._drop.setStyleSheet(
            "QLabel { border:2px dashed #888; border-radius:8px;"
            " font-size:14px; padding:12px; }")
        lay.addWidget(self._drop)
        prow = QHBoxLayout()
        pick = QPushButton(t("ファイルを選択…"))
        pick.clicked.connect(self._pick_files)
        prow.addWidget(pick)
        clr = QPushButton(t("一覧をクリア"))
        clr.clicked.connect(self.clear_files)
        prow.addWidget(clr)
        prow.addStretch(1)
        lay.addLayout(prow)
        lay.addWidget(QLabel(t("匿名化するファイル:")))
        self._list = QListWidget()
        self._list.setMaximumHeight(120)
        lay.addWidget(self._list)
        self._pending: list = []

        lay.addWidget(QLabel(t("保存先:")))
        self._same_rb = QRadioButton(t("元のファイルと同じフォルダ"))
        self._other_rb = QRadioButton(t("別のフォルダ:"))
        self._same_rb.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self._same_rb)
        grp.addButton(self._other_rb)
        self._grp = grp
        lay.addWidget(self._same_rb)
        row = QHBoxLayout()
        row.addWidget(self._other_rb)
        self._dir_edit = QLineEdit()
        self._dir_edit.setPlaceholderText(t("保存先フォルダ"))
        self._dir_edit.textEdited.connect(
            lambda _s: self._other_rb.setChecked(True))
        row.addWidget(self._dir_edit, 1)
        btn = QPushButton(t("選択…"))
        btn.clicked.connect(self._pick_dir)
        row.addWidget(btn)
        lay.addLayout(row)

        self._uid_cb = QCheckBox(t("UID（シリーズ UID など）も削除する"))
        self._uid_cb.setChecked(True)
        self._uid_cb.setToolTip(t(
            "UID を消すと、読み込み時に「同じ CT か」を確かめる照合は"
            "働きません（テンプレート用途では問題ありません）"))
        lay.addWidget(self._uid_cb)

        note = QLabel(t(
            "患者名・ID・日付・フォルダのパスを除いたコピーを新しい名前で保存します"
            "（元のファイルは変更しません）。線の座標・マスクなどはそのままです。"))
        note.setWordWrap(True)
        lay.addWidget(note)
        self._run_btn = QPushButton(t("匿名化実行"))
        self._run_btn.setStyleSheet(
            "QPushButton { font-weight:bold; padding:6px 18px; }")
        self._run_btn.setEnabled(False)
        self._run_btn.clicked.connect(self.run)
        lay.addWidget(self._run_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        lay.addWidget(self._log, 1)
        self.setCentralWidget(w)

    # ---- input --------------------------------------------------------
    @staticmethod
    def _json_paths(paths) -> list:
        """The .json files among *paths* (a folder → its .json files)."""
        out = []
        for p in paths:
            if os.path.isdir(p):
                for f in sorted(os.listdir(p)):
                    fp = os.path.join(p, f)
                    if f.lower().endswith(".json") and os.path.isfile(fp):
                        out.append(fp)
            elif os.path.isfile(p) and p.lower().endswith(".json"):
                out.append(p)
        return out

    def _pick_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, t("JSON匿名化"), self._start_dir, "JSON (*.json)")
        if paths:
            self.add_files(paths)

    def add_files(self, paths) -> list:
        """Dropped / picked files → the list only (nothing written yet)."""
        files = self._json_paths(paths)
        if not files:
            self._log.appendPlainText(t(".json ファイルがありません。"))
            return []
        added = []
        for f in files:
            if f not in self._pending:
                self._pending.append(f)
                self._list.addItem(f)
                added.append(f)
        if files:
            self._start_dir = os.path.dirname(files[-1])
        self._run_btn.setEnabled(bool(self._pending))
        self._log.appendPlainText(
            t("{n} 件を一覧に追加しました（まだ保存していません）。保存先を確認して"
              "「匿名化実行」を押してください。").format(n=len(added)))
        return added

    def clear_files(self) -> None:
        self._pending = []
        self._list.clear()
        self._run_btn.setEnabled(False)

    def run(self) -> list:
        """「匿名化実行」: anonymize the listed files to the chosen folder; the
        list is emptied when every file was written."""
        if not self._pending:
            return []
        done = self.process(list(self._pending))
        if done and all(o for _s, o in done):
            self.clear_files()
        return done

    def _pick_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self, t("保存先フォルダ"), self._dir_edit.text() or self._start_dir)
        if d:
            self._dir_edit.setText(d)
            self._other_rb.setChecked(True)

    def out_dir(self) -> str | None:
        """None = the source file's own folder."""
        if self._other_rb.isChecked():
            return self._dir_edit.text().strip() or None
        return None

    # ---- run ----------------------------------------------------------
    def process(self, paths) -> list:
        """Anonymize every .json in *paths*; → [(src, out or None)]."""
        files = self._json_paths(paths)
        if not files:
            self._log.appendPlainText(t(".json ファイルがありません。"))
            return []
        od = self.out_dir()
        if od is not None and not os.path.isdir(od):
            self._log.appendPlainText(
                t("保存先フォルダがありません: {d}").format(d=od))
            return []
        done = []
        for src in files:
            self._start_dir = os.path.dirname(src)
            try:
                res = ja.anonymize_file(src, od, self._uid_cb.isChecked())
            except Exception as exc:                     # noqa: BLE001
                self._log.appendPlainText(
                    t("✗ {f}: 読めませんでした（{e}）").format(
                        f=os.path.basename(src), e=exc))
                done.append((src, None))
                continue
            self._log.appendPlainText(
                t("✓ {f} → 匿名化コピーを保存: {o}（元のファイルはそのまま）").format(
                    f=os.path.basename(src), o=res["out"]))
            if not res["report"]:
                self._log.appendPlainText(
                    "    " + t("（患者情報は見つかりませんでした）"))
            else:
                self._log.appendPlainText(
                    "    " + t("コピーで空にした項目:"))
            for path, code in res["report"]:
                self._log.appendPlainText(
                    f"    {path}: {_action_text(code)}")
            done.append((src, res["out"]))
        return done

    # ---- drag & drop --------------------------------------------------
    @staticmethod
    def _dropped(ev) -> list:
        md = ev.mimeData()
        if not md.hasUrls():
            return []
        return [u.toLocalFile() for u in md.urls() if u.toLocalFile()]

    def dragEnterEvent(self, ev):                  # noqa: N802 (Qt override)
        if self._json_paths(self._dropped(ev)):
            ev.acceptProposedAction()

    def dragMoveEvent(self, ev):                   # noqa: N802 (Qt override)
        self.dragEnterEvent(ev)

    def dropEvent(self, ev):                        # noqa: N802 (Qt override)
        paths = self._dropped(ev)
        if paths:
            ev.acceptProposedAction()
            self.add_files(paths)        # listed only; 「匿名化実行」 writes


def main() -> int:
    import sys
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    win = JsonAnonymizerWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
