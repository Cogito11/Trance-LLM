"""Training editor, run history, progress display and checkpoints."""
from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QFont, QDesktopServices
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QFrame, QListWidgetItem, QFileDialog, QPlainTextEdit,
    QApplication, QDialog, QLabel, QMessageBox, QSystemTrayIcon, QTableWidget,
    QTableWidgetItem, QAbstractItemView, QProgressBar, QSplitter, QGridLayout
)
from . import storage, memory_use
from .training_review import inspect_config, training_bytes, run_metrics
from .storage import read_json, model_info, validate_config
from .training import stop_training, recent_runs
from .widgets import LossChart, NoWheelComboBox, ReflowRow, dot_icon
from .config_builder import parameter_count
from .theme import COLORS as C
from .ui_helpers import fit_combo, label, button, friendly, duration


class TrainingMixin:
    def _build_training(self):
        page, box = self._page("Train Trance")
        row = QHBoxLayout(); self.config_combo = NoWheelComboBox(); fit_combo(self.config_combo)
        for path in sorted((storage.ROOT/"Configs").glob("*.json")):
            self.config_combo.addItem(path.name,str(path))
        row.addWidget(self.config_combo,1); row.addWidget(button("Browse config…",self._browse_config)); row.addWidget(button("Reload",self._load_config)); box.addLayout(row)
        self.config_combo.currentIndexChanged.connect(self._load_config)
        options = QHBoxLayout()
        self.train_preview = button("Check data…", self._review_training)
        self.train_chat = button("Chat with model", lambda: self._use_trained(False))
        self.train_compare = button("Compare model", lambda: self._use_trained(True))
        for control in (button("First run…", self._training_guide), self.train_preview,
                        button("Compare runs", self._compare_runs), self.train_chat, self.train_compare):
            control.setProperty("compact", True)
            options.addWidget(control)
        self.train_chat.hide()
        self.train_compare.hide()
        options.addStretch()
        box.addLayout(options)
        split = QSplitter(); editor_panel = QWidget(); left = QVBoxLayout(editor_panel); left.setContentsMargins(0,0,8,0)
        left.addWidget(label("RUN SUMMARY", "eyebrow")); self._left_layout = left
        self.summary_tiles = {}
        grid = QGridLayout(); grid.setSpacing(8)
        for n, (key, caption) in enumerate((("params","Parameters"),("weights","FP32 weights"),("shape","Layers \u00d7 width"),("context","Token context"),("steps","Steps"),("lr","Learning rate"))):
            tile = QFrame(); tile.setObjectName("statTile"); tile_box = QVBoxLayout(tile); tile_box.setContentsMargins(12,10,12,10); tile_box.setSpacing(2)
            value = label("\u2013","statValue"); name = label(caption,"statLabel"); name.setWordWrap(True)
            tile_box.addWidget(value); tile_box.addWidget(name); grid.addWidget(tile, n // 2, n % 2); self.summary_tiles[key] = (value, name)
        left.addLayout(grid)
        self.config_hint = label("", "configHint"); self.config_hint.setWordWrap(True); left.addWidget(self.config_hint)
        self.memory_hint = label("", "muted")
        self.memory_hint.setWordWrap(True)
        left.addWidget(self.memory_hint)
        self.config_output = label("", "muted"); self.config_output.setWordWrap(True); left.addWidget(self.config_output)
        self.json_toggle = button("Edit JSON \u25b8", self._toggle_json); self.json_toggle.setObjectName("link"); self.json_toggle.setCheckable(True)
        self.json_toggle.setCursor(Qt.CursorShape.PointingHandCursor); left.addWidget(self.json_toggle)
        self.config_editor = QPlainTextEdit(); self.config_editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap); self.config_editor.setFont(QFont("DejaVu Sans Mono",10)); self.config_editor.setVisible(False); left.addWidget(self.config_editor,1)
        self.json_note = label("Edits are saved as a run snapshot when training starts.","muted"); self.json_note.setVisible(False); left.addWidget(self.json_note)
        self._left_spacer = left.count(); left.addStretch(1); split.addWidget(editor_panel)
        metrics = QWidget(); right = QVBoxLayout(metrics); right.setContentsMargins(12,0,0,0)
        right.addWidget(label("TRAINING / VALIDATION LOSS", "eyebrow")); self.chart_legend = label(self._legend_html(), "muted")
        self.chart_legend.setTextFormat(Qt.TextFormat.RichText); right.addWidget(self.chart_legend)
        self.chart = LossChart(); right.addWidget(self.chart,1)
        self.progress = QProgressBar(); self.progress.setRange(0,1000); self.progress.setValue(0); right.addWidget(self.progress)
        self.train_metrics = label("No training run yet", "muted"); self.train_metrics.setWordWrap(True); right.addWidget(self.train_metrics)
        self.train_log = QPlainTextEdit(); self.train_log.setReadOnly(True); self.train_log.setMaximumBlockCount(500); self.train_log.setMaximumHeight(160); self.train_log.setPlaceholderText("Progress and checkpoint locations appear here."); right.addWidget(self.train_log)
        split.addWidget(metrics); split.setSizes([390,600]); box.addWidget(split,1)
        self.train_message = label("Training only starts when you click Start training.","muted"); self.train_message.setWordWrap(True); box.addWidget(self.train_message)
        self.resume_button = button("Resume checkpoint",self._resume_training); self.resume_button.setEnabled(False)
        self.train_stop = button("Stop && save checkpoint", self._stop_training); self.train_stop.setEnabled(False)
        self.train_start = button("Start training",self._start_training,True)
        box.addWidget(ReflowRow([button("Open run folder", self._open_run_folder), self.resume_button], [self.train_stop, self.train_start]))
        self.config_editor.textChanged.connect(self._validate_editor)
        self._load_config()

        if self.training_dir: self._poll_training()
        self.train_start.setEnabled(not self._busy and not self.training_active)
        return page

    def _refresh_runs(self):
        self.run_list.blockSignals(True); self.run_list.clear()
        colors = {"running": C["accent"], "complete": C["accent_2"], "stopped": C["text_muted"], "failed": C["danger"], "unknown": C["text_disabled"]}
        words = {"running": "running", "complete": "done", "stopped": "stopped", "failed": "failed", "unknown": "unknown"}
        runs = recent_runs()
        for run in runs:
            name = friendly(run["model"]) if run["model"] else run["dir"].name
            item = QListWidgetItem(dot_icon(colors[run["state"]]), f"{name}  \u00b7  {words[run['state']]}")
            item.setData(Qt.ItemDataRole.UserRole, str(run["dir"])); item.setToolTip(str(run["dir"])); self.run_list.addItem(item)
            if self.training_dir and run["dir"] == self.training_dir: self.run_list.setCurrentItem(item)
        self.run_list.blockSignals(False)
        self.run_list.setVisible(bool(runs)); self.run_empty.setVisible(not runs)

    def _open_run(self, item):
        directory = Path(item.data(Qt.ItemDataRole.UserRole))
        if directory != self.training_dir:
            if self.training_active:
                self.train_message.setText("A training run is active. Stop it before opening an earlier run.")
                self._show_page(2); return
            self._attach_training(directory)
        self._show_page(2)

    def _browse_config(self):
        path,_=QFileDialog.getOpenFileName(self,"Select training config",str(storage.ROOT/"Configs"),"JSON (*.json)")
        if path:
            index=self.config_combo.findData(path)
            if index<0: self.config_combo.addItem(Path(path).name,path); index=self.config_combo.count()-1
            self.config_combo.setCurrentIndex(index)

    def _use_saved_config(self,path,*,show=True):
        index=self.config_combo.findData(path)
        if index<0:self.config_combo.addItem(Path(path).name,path);index=self.config_combo.count()-1
        if show:
            self.config_combo.setCurrentIndex(index);self._load_config();self._show_page(2)

    def _load_config(self):
        path=self.config_combo.currentData()
        if not path: return
        try: self.config_editor.setPlainText(Path(path).read_text())
        except (OSError, UnicodeError) as error: self.config_hint.setText(str(error))

    def _toggle_json(self, on=False):
        self.config_editor.setVisible(on); self.json_note.setVisible(on)
        self.json_toggle.setText("Edit JSON \u25be" if on else "Edit JSON \u25b8")
        self._left_layout.setStretch(self._left_spacer, 0 if on else 1)

    def _validate_editor(self):
        """Update the summary card; the tiles still show when only data/output checks fail."""
        try: config = validate_config(json.loads(self.config_editor.toPlainText()), check_output=False, check_files=False)
        except (ValueError, OSError, RecursionError) as error: self._show_summary(None, f"Not a valid configuration: {error}"); return
        try: validate_config(config); problem = ""
        except (ValueError, OSError) as error: problem = str(error)
        self._show_summary(config, problem)

    def _show_summary(self, config, problem):
        values = {key: ("\u2013", default) for key, default in (("params","Parameters"),("weights","FP32 weights"),("shape","Layers \u00d7 width"),("context","Token context"),("steps","Steps"),("lr","Learning rate"))}
        if config:
            count = parameter_count(config)
            values = {"params": (f"{count/1e6:.1f}M", "Parameters"), "weights": (f"{count*4/1048576:,.0f} MiB", "FP32 weights"),
                      "shape": (f"{config['layers']} \u00d7 {config['embedding_dim']}", f"Layers \u00d7 width \u00b7 {config['attention_heads']} heads"),
                      "context": (f"{config['context_length']:,}", f"Token context \u00b7 vocab {config['vocab_size']:,}"),
                      "steps": (f"{config['training_steps']:,}", f"Steps \u00b7 batch {config['batch_size']}"),
                      "lr": (f"{config['learning_rate']:g}", f"Learning rate \u00b7 clip {config['gradient_clip']:g}")}
        for key, (value, caption) in values.items():
            self.summary_tiles[key][0].setText(value); self.summary_tiles[key][1].setText(caption)
        if config:
            size = training_bytes(config)
            warning = memory_use.fits(size, gpu_only=True)[1]
            self.memory_hint.setText("Estimated GPU buffers · " + memory_use.rounded(size) + (" · " + warning if warning else ""))
            self.memory_hint.setToolTip("Includes weights, gradients, Adam and training cache. Additional CUDA and library memory is required.")
        else: self.memory_hint.clear()
        self.config_hint.setText(problem or "Ready to train: data files found.")
        self.config_hint.setProperty("bad", bool(problem)); self._repolish(self.config_hint)
        self.config_output.setText(f"Output: {config['output_model']}" if config else "")

    def _render_training(self, status, active):
        events = self.tail.read(max_bytes=64 * 1024)
        last_progress = next((e for e in reversed(events) if e.get("event") == "progress"), None)
        for event in events:
            kind=event.get("event")
            if kind=="training_started": self.training_base_step=event.get("step",0)
            elif kind=="stage": self.train_metrics.setText(event["stage"]); self.train_log.appendPlainText(event["stage"])
            elif kind=="progress":
                self.chart.add(event)
                step = event["step"]
                if event.get("valid_loss") is not None: self.train_log.appendPlainText(f"Step {step:,}: train {event['train_loss']:.4f} · validation {event['valid_loss']:.4f}")
                if event is not last_progress: continue
                end = event["end_step"]
                elapsed = event.get("elapsed_seconds", 0)
                completed=max(0,step-self.training_base_step); total=max(1,end-self.training_base_step)
                self.progress.setValue(int(1000*completed/total))
                eta=(end-step)*elapsed/completed if completed else 0
                remaining="~"+duration(eta) if completed>=25 else "estimating…"
                text=f"Step {step:,} / {end:,} · elapsed {duration(elapsed)} · remaining {remaining}"
                self.train_metrics.setText(text)
            elif kind in ("checkpoint","stopped","complete"):
                if type(event.get("step")) is int: self.chart.checkpoint(event["step"])
                self.train_log.appendPlainText(f"{kind.capitalize()} · step {event.get('step',0):,}\n{event.get('path','')}")
            elif kind=="log": self.train_log.appendPlainText(event.get("message",""))
        self._trained_path = status.get("checkpoint") if status.get("status") == "complete" else None
        for b in (self.train_chat, self.train_compare):
            b.setVisible(bool(self._trained_path))
            b.setEnabled(not self._busy and not self.training_active)
        checkpoint_exists=bool(status.get("checkpoint")) and (storage.ROOT/status["checkpoint"]).is_file()
        if status.get("status") in ("starting","running") and not active:
            self.train_message.setText("The training supervisor is no longer running. Check the run folder for logs and saved checkpoints.")
        elif status.get("status")=="failed": self.train_message.setText("Training failed. " + status.get("error","See the log and run folder for details."))
        elif status.get("status")=="stopped":
            self.train_message.setText("Stopped safely. The saved optimizer checkpoint can be resumed." if checkpoint_exists else
                                       "Stopped, but its saved checkpoint is gone, so this run cannot be resumed.")
        elif status.get("status")=="complete": self.train_message.setText("Training complete. Open the saved model in Chat or Compare.")
        self.train_stop.setEnabled(active and not (self.training_dir/"stop.request").exists())
        self.resume_button.setEnabled(not active and status.get("status")=="stopped" and checkpoint_exists)
        if self.tail.more and not self._closing:
            QTimer.singleShot(0, self, self._poll_training)

    def _stop_training(self):
        if not self.training_dir: return
        try:
            stop_training(self.training_dir); self.train_message.setText("Stop requested. Waiting for the current step and checkpoint save…"); self.train_stop.setEnabled(False)
        except (ValueError,OSError) as error: self.train_message.setText(str(error))

    def _resume_training(self):
        try:
            status=read_json(self.training_dir/"status.json",{}); config=read_json(self.training_dir/"config.json")
            if not isinstance(status, dict) or not isinstance(config, dict):
                raise ValueError("The saved training status or configuration is invalid.")
            # Interrupted checkpoints are replaced on each subsequent stop.
            # Read the immutable run target, not the current contents of the
            # original resume file, to preserve the total budget after multiple stops.
            remaining=status["end_step"]-status["step"]
            if remaining<=0: raise ValueError("The configured step budget is already complete")
            checkpoint=model_info(storage.ROOT/status["checkpoint"])
            config.update(resume_model=str(storage.ROOT/status["checkpoint"]),training_steps=remaining,vocab_size=checkpoint["vocab_size"])
            self.config_editor.setPlainText(json.dumps(config,indent=2))
            self.train_message.setText(f"Resume configuration prepared with {remaining:,} remaining steps. Click Start training to resume.")
        except (ValueError,OSError,KeyError,TypeError,RecursionError) as error: self.train_message.setText(str(error))

    def _open_run_folder(self):
        directory=self.training_dir or storage.TRAINING
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def _training_guide(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Your first training run")
        box = QVBoxLayout(dialog)
        for i, text in enumerate((
            "Prepare UTF-8 examples with <user>, <assistant> and <eot> markers. Keep validation examples separate.",
            "Open Configs, choose a small preset, set dataset paths and choose a new output name. Save and open it in Train.",
            "Check data to preview examples and review GPU memory. Leave space for CUDA overhead.",
            "Click Start training. Chat and comparison pause during training. Stop and save a checkpoint to resume later.",
            "Watch validation loss and test the finished model in Chat or Compare."
        ), 1):
            line = QLabel(f"{i}.  {text}")
            line.setTextFormat(Qt.TextFormat.PlainText)
            line.setWordWrap(True)
            box.addWidget(line)
        sample = QPlainTextEdit("<user>\nWhat is 2 + 2?\n\n<assistant>\n4\n\n<eot>")
        sample.setReadOnly(True)
        sample.setMaximumHeight(145)
        box.addWidget(sample)
        box.addWidget(button("Open Configs", dialog.accept, True))
        dialog.resize(520, 480)
        if dialog.exec(): self._show_page(3)
        dialog.deleteLater()

    def _review_training(self, *, start=False):
        if start and (self._busy or self.training_active or self.engine.busy or self.flow.active): return
        source_page = self.pages.currentIndex()
        original = self.config_editor.toPlainText()
        try:
            config = validate_config(json.loads(original), check_output=start)
        except (ValueError, OSError, RecursionError) as error:
            self.train_message.setText(str(error) if original else "Open First run or select a training config.")
            return
        if self.jobs.pending("training-review"): return
        self.train_message.setText("Checking training examples…")
        self.train_preview.setEnabled(False)
        self.train_start.setEnabled(False)
        def reviewed(result):
            self.train_preview.setEnabled(True)
            self.train_start.setEnabled(not self._busy and not self.training_active)
            if self._closing or not result: return
            if original != self.config_editor.toPlainText():
                self.train_message.setText("Configuration changed. Check the new data before starting.")
                return
            errors, warnings, reports = result
            status = errors or warnings or ["Data checks passed."]
            self.train_message.setText(status[0][:240])
            if start:
                if errors: return
                if self._busy or self.training_active or self.pages.currentIndex() != source_page:
                    self.train_message.setText("Training was not started. Return to Train and try again.")
                    return
                self._launch_checked_training(config)
                if warnings:
                    self.train_log.appendPlainText("Data checks · " + " · ".join(warnings))
                return
            dialog = QDialog(self)
            dialog.setWindowTitle("Dataset preview and checks")
            dialog.resize(740, 560)
            layout = QVBoxLayout(dialog)
            preview = QPlainTextEdit()
            preview.setReadOnly(True)
            preview.setPlainText("\n\n".join([self.memory_hint.text(), *errors, *warnings, *reports]))
            layout.addWidget(preview)
            layout.addWidget(button("Close", dialog.accept))
            dialog.exec()
            dialog.deleteLater()
        self.jobs.submit("training-review", partial(inspect_config, config), reviewed, cancellable=True, grace=.012)

    def _compare_runs(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Compare training runs")
        dialog.resize(1000, 480)
        layout = QVBoxLayout(dialog)
        hint = QLabel("Reading recent training logs…")
        layout.addWidget(hint)
        columns = ["Run", "Model", "State", "Step", "Train loss", "Validation loss", "Seconds",
                   "Layers", "Width", "Batch", "Learning rate", "Validation data"]
        table = QTableWidget(0, len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        layout.addWidget(table)
        def populate(rows):
            hint.setText("Latest recorded metrics · Compare losses on matching validation sets." if rows else "No saved runs yet.")
            table.setRowCount(len(rows))
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    item = QTableWidgetItem()
                    item.setData(Qt.ItemDataRole.DisplayRole, value if isinstance(value, (float, int)) and abs(value) < 1e18 else str(value))
                    table.setItem(i, j, item)
            table.resizeColumnsToContents()
            table.setSortingEnabled(True)
        self.jobs.submit("training-metrics", run_metrics, populate, cancellable=True)
        dialog.exec()
        self.jobs.cancel("training-metrics")
        dialog.deleteLater()

    def _use_trained(self, compare):
        if self._busy or self.training_active: return
        try:
            info = model_info(storage.ROOT / self._trained_path)
        except (OSError, TypeError, ValueError) as error:
            self.train_message.setText(f"Cannot open this model · {error}")
            return
        path = info["path"]
        if not any(m["path"] == path for m in self.models):
            self.models.append(info)
            if "compare_a" in vars(self): self._fill_compare_models()
        if compare:
            self._show_page(1)
            self.compare_a.setCurrentIndex(self.compare_a.findData(path))
        elif self._load_model(path):
            self._show_page(0)

    def _notify_training(self, status):
        state = status.get("status")
        if state not in ("complete", "failed"): return
        text = "Training complete" if state == "complete" else "Training failed · Check the run log"
        self.statusBar().showMessage(text, 10000)
        QApplication.alert(self)
        if QSystemTrayIcon.isSystemTrayAvailable() and QSystemTrayIcon.supportsMessages():
            if not hasattr(self, "training_tray"):
                self.training_tray = QSystemTrayIcon(self.windowIcon(), self)
                self.training_tray.activated.connect(lambda _: self._show_page(2))
            self.training_tray.show()
            self.training_tray.showMessage("Trance LLM", text)
            QTimer.singleShot(12000, self.training_tray, self.training_tray.hide)
