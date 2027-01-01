"""Side-by-side experiments, local history and sequential prompt batches."""
from __future__ import annotations

import copy
import difflib
import html
import math
import re
import uuid
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMessageBox, QPlainTextEdit, QTextBrowser, QVBoxLayout)

from .storage import new_chat, read_json
from .ui_helpers import button
from .widgets import ShrinkableLabel


def read_experiment(path):
    """Read only records produced in the local comparison directory."""
    if path.is_symlink() or not re.fullmatch(r"[0-9a-f]{32}", path.stem): return
    try:
        if path.stat().st_size > 32 << 20: return
        record = read_json(path, {})
        if not isinstance(record, dict) or record.get("id") != path.stem: return
        if not isinstance(record.get("prompt"), str) or not isinstance(record.get("settings"), dict): return
        for key in ("models", "responses"):
            if not isinstance(record.get(key), list) or len(record[key]) != 2: return
        if not all(isinstance(m, str) for m in record["models"]): return
        for r in record["responses"]:
            if not isinstance(r, dict) or r.get("role") != "assistant": return
            if not all(isinstance(r.get(k, ""), str) for k in ("content", "thinking", "model_name", "note", "status")): return
            if not isinstance(r.get("metrics", {}), dict): return
            if any(k in r for k in ("tools", "activity", "files", "images", "audio", "alternatives")): return
        return record
    except (OSError, ValueError, RecursionError):
        return


def history_entries(directory, cancelled):
    result = []
    for path in directory.glob("*.json"):
        if cancelled.is_set(): break
        record = read_experiment(path)
        if record:
            prompt = " ".join(record["prompt"].split())[:110]
            names = " vs ".join(m.get("model_name") or p.split("/")[-1] for m, p in zip(record["responses"], record["models"]))
            star = "★ " if record.get("preferred") in ("A", "B") else ""
            result.append((f"{str(record.get('created_at', ''))[:19]}   {star}{names}\n{prompt}", path))
    return sorted(result, reverse=True)


def difference_markup(a, b):
    # Switch to line comparison for very long responses.
    split = (lambda s: re.findall(r"\s+|\w+|[^\w\s]", s)) if len(a) + len(b) < 24000 else str.splitlines
    x, y = split(a), split(b)
    sep = "\n" if split is str.splitlines else ""
    out = []
    for op, i, j, k, l in difflib.SequenceMatcher(None, x, y).get_opcodes():
        old, new = html.escape(sep.join(x[i:j])), html.escape(sep.join(y[k:l]))
        if op == "equal": out.append(old)
        if op in ("delete", "replace"): out.append(f'<span style="background:#ffdfdf;color:#702020"><s>{old}</s></span>')
        if op in ("insert", "replace"): out.append(f'<span style="background:#d2f5df;color:#164229">{new}</span>')
    return '<pre style="white-space:pre-wrap">' + sep.join(out) + "</pre>"


class ComparisonMixin:
    def _comparison_toolbar(self, box):
        self._batch = []
        self._batch_total = 0
        self.result_labels = []
        self.result_actions = []
        row = QHBoxLayout()
        self.experiment_actions = []
        for title, action in (("History", self._browse_comparisons), ("Re-run", self._repeat_comparison),
                              ("Differences", self._show_difference), ("Batch…", self._batch_dialog)):
            b = button(title, action)
            b.setProperty("compact", True)
            row.addWidget(b)
            self.experiment_actions.append(b)
        row.addStretch()
        box.addLayout(row)

    def _result_controls(self, layout, side):
        row = QHBoxLayout()
        title = ShrinkableLabel("Response " + "AB"[side])
        title.setObjectName("eyebrow")
        row.addWidget(title, 1)
        preferred = button("☆", lambda: self._prefer(side))
        preferred.setFixedWidth(32)
        preferred.setAccessibleName("Prefer answer " + "AB"[side])
        preferred.setToolTip("Save this as the preferred answer")
        chat = button("Chat", lambda: self._continue_comparison(side))
        chat.setToolTip("Continue this answer in a new chat")
        for b in (preferred, chat):
            b.setProperty("compact", True)
            row.addWidget(b)
        layout.addLayout(row)
        stats = ShrinkableLabel("")
        stats.setObjectName("muted")
        layout.addWidget(stats)
        self.result_labels.append((title, stats))
        self.result_actions.append((preferred, chat))

    def _comparison_state(self, enabled):
        self.swap_models.setEnabled(enabled)
        result = self.comparison
        for index, action in enumerate(self.experiment_actions):
            action.setEnabled(enabled and (index in (0, 3) or bool(result)))
        for side, (star, chat) in enumerate(self.result_actions):
            response = result["responses"][side] if result else {}
            done = response.get("status") == "complete"
            star.setEnabled(enabled and done)
            chat.setEnabled(enabled and done)
            star.setText("★" if result and result.get("preferred") == "AB"[side] else "☆")
            title, stats = self.result_labels[side]
            name = response.get("model_name") or ("Response " + "AB"[side])
            title.setText(name)
            title.setToolTip(name)
            metrics = response.get("metrics", {})
            words = []
            for key, fmt in (("tokens_per_second", "{:.1f} tok/s"), ("generated_tokens", "{:,} tokens"),
                             ("first_token_seconds", "{:.2f}s to first token")):
                value = metrics.get(key)
                if type(value) in (float, int) and abs(value) < 1e15: words.append(fmt.format(value))
            stats.setText(" · ".join(words) or response.get("status", "").capitalize())
            stats.setToolTip(stats.text())

    def _swap_models(self):
        a, b = self.compare_a.currentIndex(), self.compare_b.currentIndex()
        self.compare_a.setCurrentIndex(b)
        self.compare_b.setCurrentIndex(a)

    def _compare_message(self, index):
        if self._busy or self.training_active: return
        prompt = self.current_chat["messages"][index].get("content", "")
        if not prompt.strip(): return
        if self.current_chat.get("temporary") and QMessageBox.question(
                self, "Copy temporary prompt?", "Comparison results are saved locally. Copy the text to Compare?",
                defaultButton=QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes: return
        self._show_page(1)
        self.compare_prompt.setPlainText(prompt)
        self.compare_a.setCurrentIndex(max(0, self.compare_a.findData(self.active_model)))
        self.compare_prompt.setFocus()

    def _browse_comparisons(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Comparison history")
        dialog.resize(740, 480)
        box = QVBoxLayout(dialog)
        search = QLineEdit()
        search.setClearButtonEnabled(True)
        search.setPlaceholderText("Filter by date, model or prompt")
        search.setMaximumHeight(44)
        box.addWidget(search)
        rows = QListWidget()
        box.addWidget(rows)
        hint = QLabel("Reading saved comparisons…")
        box.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        rows.itemDoubleClicked.connect(dialog.accept)
        box.addWidget(buttons)
        def filter_rows():
            needle = search.text().strip().casefold()
            for i in range(rows.count()):
                item = rows.item(i)
                item.setHidden(needle not in item.text().casefold())
            rows.setCurrentRow(next((i for i in range(rows.count()) if not rows.item(i).isHidden()), -1))
        def populate(entries):
            for title, path in entries:
                item = QListWidgetItem(title)
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                rows.addItem(item)
            hint.setText(f"{len(entries)} saved comparisons")
            filter_rows()
        search.textChanged.connect(filter_rows)
        directory = self.chat_dir / "comparisons"
        self.jobs.submit("experiments", lambda cancel: history_entries(directory, cancel), populate, cancellable=True)
        accepted = dialog.exec()
        self.jobs.cancel("experiments")
        item = rows.currentItem()
        dialog.deleteLater()
        if not accepted or not item or self._busy: return
        record = read_experiment(directory / item.data(Qt.ItemDataRole.UserRole))
        if not record:
            self.statusBar().showMessage("This comparison is no longer available.")
            return
        self._open_comparison(record)

    def _open_comparison(self, record):
        self.comparison = record
        self.compare_prompt.setPlainText(record["prompt"])
        for side, combo in enumerate((self.compare_a, self.compare_b)):
            combo.setCurrentIndex(max(0, combo.findData(record["models"][side])))
            self.compare_views[side].render([record["responses"][side]])
        self.compare_hint.setText("History · Re-run uses the recorded sampling values. Compare responses uses current settings.")
        self.export_compare.setEnabled(True)
        self._sync_compare_state()

    def _repeat_comparison(self):
        if not self.comparison or self._busy: return
        record = self.comparison
        if not all(self.compare_a.findData(path) > 0 for path in record["models"]):
            self.statusBar().showMessage("A model from this comparison is unavailable. Choose replacements and click Compare responses.")
            return
        settings = {}
        for key in self.sampling():
            value = record["settings"].get(key)
            control = getattr(self, "max_tokens" if key == "max_new_tokens" else key)
            if (type(value) not in (int, float) or abs(value) > 1e15 or not math.isfinite(value) or
                    not control.minimum() <= value <= control.maximum()):
                self.statusBar().showMessage("Saved sampling values are incompatible. Use Compare responses with current settings.")
                return
            settings[key] = value
        self._open_comparison(record)
        self._start_compare(settings=settings)

    def _prefer(self, side):
        key = "AB"[side]
        previous = self.comparison.get("preferred")
        if previous == key: self.comparison.pop("preferred")
        else: self.comparison["preferred"] = key
        if not self._save_comparison():
            if previous is None: self.comparison.pop("preferred", None)
            else: self.comparison["preferred"] = previous
        self._sync_compare_state()

    def _continue_comparison(self, side):
        record = self.comparison
        if self._busy or not record: return
        path = record["models"][side]
        if self.compare_a.findData(path) < 1:
            self.statusBar().showMessage("This model is no longer available.")
            return
        chat = new_chat(path)
        chat["title"] = " ".join(record["prompt"].split())[:45] or "Comparison"
        chat["messages"] = [{"role": "user", "content": record["prompt"]}, copy.deepcopy(record["responses"][side])]
        self.chats.insert(0, chat)
        if not self._save_chats(chat):
            self.chats.pop(0)
            return
        self._refresh_chats()
        self.current_chat = chat
        self._display_chat()
        self._load_model(path)

    def _show_difference(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Response differences · A removed, B added")
        dialog.resize(780, 550)
        box = QVBoxLayout(dialog)
        view = QTextBrowser()
        box.addWidget(view)
        a, b = [r.get("content", "") for r in self.comparison["responses"]]
        view.setHtml(difference_markup(a, b))
        dialog.exec()
        dialog.deleteLater()

    def _batch_dialog(self):
        if not self.compare_a.currentData():
            self.statusBar().showMessage("Choose Model A as the baseline first.")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Batch comparison")
        box = QVBoxLayout(dialog)
        box.addWidget(QLabel("Choose models to compare with Model A"))
        models = QListWidget()
        for i in range(1, self.compare_b.count()):
            item = QListWidgetItem(self.compare_b.itemText(i))
            item.setCheckState(Qt.CheckState.Checked if i == self.compare_b.currentIndex() else Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, self.compare_b.itemData(i))
            models.addItem(item)
        box.addWidget(models)
        box.addWidget(QLabel("One prompt per line · Results are saved separately in History"))
        prompts = QPlainTextEdit()
        prompts.setPlainText(self.compare_prompt.toPlainText())
        box.addWidget(prompts)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)
        start = buttons.button(QDialogButtonBox.StandardButton.Ok)
        def refresh():
            count = sum(bool(l.strip()) for l in prompts.toPlainText().splitlines())
            count *= sum(models.item(i).checkState() == Qt.CheckState.Checked for i in range(models.count()))
            start.setText(f"Run {count} comparisons")
            start.setEnabled(count > 0)
        models.itemChanged.connect(refresh)
        prompts.textChanged.connect(refresh)
        refresh()
        dialog.resize(620, 510)
        accepted = dialog.exec()
        dialog.deleteLater()
        if not accepted or self._busy or self.training_active: return
        targets = [models.item(i).data(Qt.ItemDataRole.UserRole) for i in range(models.count())
                   if models.item(i).checkState() == Qt.CheckState.Checked]
        self._batch = [(self.compare_a.currentData(), path, line.strip()) for path in targets
                       for line in prompts.toPlainText().splitlines() if line.strip()]
        self.compare_cancelled = False
        self._batch_total = len(self._batch)
        self._batch_settings = self.sampling()
        self._advance_batch()

    def _advance_batch(self):
        if self._closing or self.compare_cancelled or not self._batch: return
        a, b, prompt = self._batch.pop(0)
        for combo, path in ((self.compare_a, a), (self.compare_b, b)):
            if combo.findData(path) < 1:
                self._batch.clear()
                self.operation = None
                self._set_busy(False)
                self.statusBar().showMessage("Batch stopped because a selected model is unavailable.")
                return
            combo.setCurrentIndex(combo.findData(path))
        self.compare_prompt.setPlainText(prompt)
        self._start_compare(settings=self._batch_settings, batch=True)

    def _start_compare(self, *, settings=None, batch=False):
        if self.engine.busy or (self._busy and not batch) or self.training_active: return
        prompt = self.compare_prompt.toPlainText().strip()
        a, b = self.compare_a.currentData(), self.compare_b.currentData()
        if not prompt: return
        if not a or not b:
            self.statusBar().showMessage("Choose both models before comparing")
            return
        if not batch: self._batch.clear()
        self.compare_hint.setText(f"Batch · {self._batch_total - len(self._batch)} of {self._batch_total}" if batch
                                  else "Both models answer the same prompt, one at a time.")
        self.comparison = {"id": uuid.uuid4().hex, "created_at": datetime.now().isoformat(),
                           "prompt": prompt, "settings": settings or self.sampling(), "models": [a, b],
                           "responses": [{"role": "assistant", "content": "", "status": status}
                                         for status in ("generating", "waiting")]}
        self.compare_index = 0
        self.compare_cancelled = False
        self.operation = "compare"
        self.export_compare.setEnabled(False)
        for view in self.compare_views: view.render([], "Waiting for response", "The selected model will answer this prompt.")
        self._set_busy(True)
        self._compare_next()

