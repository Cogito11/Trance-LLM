"""Model library, loading, deletion, runtime selection and thinking capabilities."""
from __future__ import annotations

import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog

from . import capabilities, memory_use
from .speech_packages import engine_for, model_key
from .load_options import LoadOptions
from .model_catalog import scan_templates, template_info
from .backends.llama_server import NO_RUNTIME
from .backends.router import backend_kind
from .gguf import default_context, default_model_folders, read_chat_template, read_gguf_info
from .library import ModelLocations, delete_files, deletion_plan, format_size, record as library_record
from . import storage
from .storage import read_json, model_info
from .widgets import ThinkButton
from .ui_helpers import human_size, model_label, friendly


class ModelManagementMixin:
    def _gguf_info(self, path):
        key = str(Path(path).resolve())
        return key, next((m for m in self.models if m["path"] == key), None)

    def _chosen_context(self, key, native, *, estimate=False):
        saved = self._model_sampling.get(key, {}).get("context")
        if isinstance(saved, int) and saved > 0 and (not native or saved <= native): return saved
        cached = self._think_cache.get(key)
        thinking = bool(cached and cached.thinking) if estimate else self._thinking_info(key)[0]
        return default_context(native, thinking)

    def _load_options(self, info):
        if not info: return LoadOptions()
        return LoadOptions.from_settings(self._model_sampling.get(info["path"], {}).get("loading"), info)

    def _toggle_loading_prompt(self, enabled):
        self.preferences["show_loading_settings"] = enabled
        self._save_preferences()

    def _select_model(self, path):
        if backend_kind(path) != "gguf" or not self.model_picker.loading_settings.isChecked():
            return self._load_model(path)
        self._show_loading_options(path)

    def _edit_loaded_model(self):
        if not self._can_eject() or backend_kind(self.active_model) != "gguf": return
        self.model_picker.dismiss()
        self._show_loading_options(self.active_model)

    def _show_loading_options(self, path):
        if self._busy or self.training_active: return
        key, info = self._gguf_info(path)
        if not info:
            self.statusBar().showMessage("The selected model is no longer available.")
            return
        native = info.get("context_length") or 0
        context, options = self._chosen_context(key, native), self._load_options(info)
        if key == self.active_model:
            context, options = self.context_spin.value(), self.loading_fields.values()
        self.loading_prompt.choose(info, context, options, default_context(native, self._thinking_info(key)[0]))

    def _load_with_options(self, key, context, options):
        if self._busy or self.training_active or self.engine.busy: return
        self._model_sampling.setdefault(key, {}).update(context=context, loading=asdict(options))
        self._save_preferences()
        self._load_model(key, reload=key == self.active_model)

    def _prepare_gguf(self, path):
        """Tell the llama.cpp backend which context window to start this model with."""
        key, info = self._gguf_info(path)
        llama = getattr(self.engine, "llama", None)
        if llama is not None:
            llama.load_options[key] = self._load_options(info)
            llama.contexts[key] = self._chosen_context(key, (info or {}).get("context_length") or 0)
            llama.projectors[key] = (info or {}).get("projector", "")          # the file that lets the model see pictures or speak, if one sits beside it

    def _models_found(self, result):
        self.models, self._model_records, self.memory_estimates = result
        paths = [m["path"] for m in self.models if m.get("kind") == "gguf"]
        if paths:
            self.jobs.submit("templates", partial(scan_templates, paths, self._think_cache.copy(), read_chat_template),
                             self._templates_found, cancellable=True)
        if self._initial_discovery:
            self._initial_discovery = False
            if self.preferences.get("default_model"):
                QTimer.singleShot(0, self, self._load_default_model)
        if "compare_a" in vars(self): self._fill_compare_models()
        self._refresh_default_card()
        self._refresh_speech_card()
        self._active_model_changed()

    def _templates_found(self, thoughts):
        if not thoughts: return
        self._think_cache.update(thoughts)
        if self.model_picker.isVisible(): self._refresh_model_ui()
        if "my_models_page" in vars(self): self._refresh_library()

    def _fill_compare_models(self):
        for combo in (self.compare_a,self.compare_b):
            previous = combo.currentData(); combo.blockSignals(True); combo.clear(); combo.addItem("Choose a model…","")
            for info in self.models:
                if info.get("architecture") in capabilities.DICTATION_ENGINES: continue
                combo.addItem(model_label(info),info["path"])
            index = combo.findData(previous)
            if index < 1 and combo is not self.compare_b and combo.count() > 1: index = 1
            combo.setCurrentIndex(max(0,index)); combo.blockSignals(False)
            combo.view().setMinimumWidth(combo.view().sizeHintForColumn(0) + 84)   # the closed box is narrow; the list shows full names

    @property
    def download_folder(self):
        """Where Find models saves downloads. Defaults to the Models folder in this home."""
        return Path(self.preferences.get("download_dir") or storage.ROOT / "Models")

    def _set_model_folders(self, paths):
        self.preferences["model_folders"] = paths
        self._save_preferences()
        self.models = [m for m in self.models if not m.get("folder") or m["path"] == self.active_model]
        self.refresh_models()

    def _set_download_folder(self, folder):
        self.preferences["download_dir"] = folder; self._save_preferences()
        self.refresh_models()

    def _refresh_library(self):
        """Rebuild the My models page from the models found (and mark the one that is loaded)."""
        records = []
        locations = ModelLocations(self.speech_packages.root / "Models", self.download_folder)
        self._speech_files = {info["path"]: info for info in self.speech_packages.voices()}
        known = {m["path"] for m in self.models}
        # A new download can be ready before the asynchronous GGUF scan completes.
        for listed, package in self.speech_packages.dictation_files():
            path = str(listed.resolve())
            if path not in known:
                self._speech_files[path] = dict(path=path, listed_path=str(listed), title=package.label, kind="gguf",
                                                architecture="moonshine_streaming" if package.engine == "moonshine" else "whisper",
                                                context_length=0, size_bytes=0)
        for info in [*self.models, *self._speech_files.values()]:
            base = self._model_records.get(info["path"])
            try:
                if base is None:
                    if info["path"] not in self._speech_files: continue
                    base = library_record(info, locations=locations)
                entry = {**base, "facts": list(base["facts"])}
                if info.get("kind") == "piper":
                    entry.update(engine="piper", speech=("read_aloud",))
                elif info.get("architecture") in capabilities.DICTATION_ENGINES:
                    engine = capabilities.DICTATION_ENGINES[info["architecture"]]
                    label = "Moonshine · Live English" if engine == "moonshine" else "Whisper"
                    entry.update(engine=engine, speech=("dictation",), summary=[label, "transcribe.cpp"])
                elif info.get("kind") == "gguf":
                    caps = self.speech.abilities(info)
                    entry["vision"] = bool(caps.get("vision"))
                    entry["chat"] = caps.get("text_out", True)
                    roles = tuple(k for k in ("dictation", "read_aloud") if capabilities.supports_speech(caps, k))
                    if roles: entry.update(engine="llama", speech=roles)
                if entry.get("speech"):
                    engine = entry["engine"]
                    selected = tuple(k for k in entry["speech"] if engine_for(self.preferences, k) == engine
                                     and self.preferences.get(model_key(k, engine)) == entry["path"])
                    entry["selected"] = selected
                    entry["summary"] = [*entry["summary"], *("Selected for " + k.replace("_", " ") for k in selected)]
                    if engine != "llama":
                        records.append(entry)
                        continue
                context = self._chosen_context(info["path"], info["context_length"], estimate=True) if info.get("kind") == "gguf" else info["context_length"]
                memory = self.memory_estimates.short(info, context, self._load_options(info).cache_type)
                entry["summary"] = [memory, *entry["summary"]]
                entry["facts"].append(("Memory when loaded", f"{memory[0].upper()}{memory[1:]}, with a {context:,} token context (an estimate)"))
                records.append(entry)
            except OSError: continue
        self.my_models_page.set_models(records, self.active_model)

    def _library_info(self, path):
        return next((m for m in self.models if m["path"] == path), None) or getattr(self, "_speech_files", {}).get(path)

    def _select_speech_model(self, path, feature):
        info = self._library_info(path)
        if not info or not Path(path).is_file() or info.get("incomplete"): return
        engine = "piper" if info.get("kind") == "piper" else capabilities.DICTATION_ENGINES.get(info.get("architecture"), "llama")
        if engine != "llama" and not self.speech_packages.binary(engine):
            self._show_speech_card()
            self.statusBar().showMessage(f"Install {engine.title()} before selecting this model.")
            return
        self.preferences[feature + "_engine"] = engine
        self.speech.configure(model_key(feature, engine), path)
        self._refresh_speech_card()
        self._refresh_library()
        note = "" if self.preferences.get(feature) else " Enable it in Runtimes → Speech."
        self.statusBar().showMessage(f"Selected {info['title']} for {feature.replace('_', ' ')}.{note}")

    def _models_downloaded(self, paths):
        """A download finished: make sure it is found even if it went somewhere the app does not normally scan."""
        first = str(Path(paths[0]).resolve())
        scanned = [Path(f).resolve() for f in default_model_folders()]
        if not any(Path(first).is_relative_to(folder) for folder in scanned):
            saved = [p for p in self.preferences.get("gguf_paths", []) if p != first]
            self.preferences["gguf_paths"] = saved + [first]; self._save_preferences()
        self.refresh_models()

    @property
    def active_model(self):
        """Path of the model that is loaded right now, or "" when there is none."""
        return self.engine.loaded_model or ""

    def _model_entries(self):
        """Build rows with memory estimates only when the picker needs them."""
        entries = []
        native_available = Path(self.engine.trance.binary).is_file()
        missing = self.runtimes.resolve() is None                     # no llama.cpp runtime: GGUF rows say so
        for info in self.models:
            if info.get("architecture") in capabilities.DICTATION_ENGINES: continue
            if info.get("kind") == "gguf":
                quant = f" {info['quantization']}" if info.get("quantization") else ""
                context = self._chosen_context(info["path"], info["context_length"], estimate=True)
                memory = f"  ·  {self.memory_estimates.short(info, context, self._load_options(info).cache_type)}"
                details = f"GGUF{quant}  \u00b7  {human_size(info['size_bytes'])}{memory}  \u00b7  {info['context_length']:,} token context"
                caps = self._abilities_of(info)
                words = capabilities.describe(caps)
                tags = ["GGUF", "llama.cpp"]
                if info.get("size_label"): tags.append(str(info["size_label"]) + " params")
                for key, tag in (("vision", "Vision"), ("audio_in", "Speech input"), ("audio_out", "Speech output")):
                    if caps.get(key): tags.append(tag)
                template = self._think_cache.get(info["path"])
                if template and template.thinking: tags.append("Reasoning")
                if template and template.mentions_tools: tags.append("Tools")
                if words: details += "  \u00b7  " + ", ".join(words)
                entries.append({"path":info["path"],"title":info["title"],"details":details,"needs_runtime":missing, "tags":tags})
            else:
                memory = f"  \u00b7  {self.memory_estimates.short(info)}"
                details = f"Trance  \u00b7  {info['parameters']/1e6:.1f}M parameters{memory}  \u00b7  {info['context_length']:,} token context"
                entries.append({"path":info["path"],"title":friendly(info["path"]),"details":details,"tags":["Trance", "CUDA"]})
            gguf = info.get("kind") == "gguf"
            need = self.memory_estimates.estimate(info, context, self._load_options(info).cache_type) if gguf else self.memory_estimates.estimate(info)
            entries[-1]["fits"] = memory_use.fits(need, gpu_only=not gguf)[0] in ("gpu", "ram")
            entries[-1]["runtime_installed"] = not missing if gguf else native_available
            if not gguf and not native_available: entries[-1]["tags"].append("Engine missing")
        return entries

    def _refresh_model_ui(self, *, opening=False):
        """Bring the model button and the picker's list in line with what is loaded or loading."""
        loaded, loading = self.active_model, self._loading_model
        if loading: self.model_button.set_label(f"Loading {self._model_name(loading)}\u2026")
        elif loaded: self.model_button.set_label(self._model_name(loaded))
        else: self.model_button.set_label("Select a model", placeholder=True)
        if opening or self.model_picker.isVisible():
            self.model_picker.set_models(self._model_entries(), loaded, can_eject=self._can_eject(), loading=bool(loading))
        self._update_welcome()

    def _can_eject(self):
        return bool(self.engine.loaded_model) and not (self._busy or self.engine.busy) and not self.training_active

    def _save_favorites(self, paths):
        self.preferences["favorite_models"] = list(paths)
        self._save_preferences()

    def _model_load_progress(self, percent, stage):
        if self.operation != "load" or not self._loading_model or not 0 <= percent <= 100: return
        if self.load_meter.maximum() and percent < self.load_meter.value(): return
        self.load_meter.setRange(0, 100)
        self.load_meter.setValue(percent)
        self.load_stage = f"{stage} · {percent}%" if percent < 100 else "Weights loaded · Initializing…"
        self.load_meter.setToolTip(self.load_stage)
        self._update_loading_feedback()

    def _update_loading_feedback(self):
        active = bool(self._loading_model and self.operation == "load")
        self.load_cancel.setVisible(active)
        self.load_meter.setVisible(active)
        if not active:
            self.load_timer.stop()
            self.load_meter.setRange(0, 0)
            self.load_meter.setToolTip("")
            return
        if not self.load_timer.isActive():
            self.load_start = time.monotonic()
            self.load_stage = "Loading model…"
            self.load_memory = ""
            info = self._library_info(self._loading_model)
            if info:
                if info.get("kind") == "gguf":
                    context = self._chosen_context(info["path"], info["context_length"], estimate=True)
                    memory = self.memory_estimates.short(info, context, self._load_options(info).cache_type)
                else: memory = self.memory_estimates.short(info)
                self.load_memory = " · " + memory
            self.load_timer.start()
        seconds = int(time.monotonic() - self.load_start)
        self.statusBar().showMessage(f"{self.load_stage} · {seconds}s{self.load_memory}")

    def _open_model_picker(self):
        if (self._busy and not self._loading_model) or self.training_active: return      # while a model loads the picker opens to offer Cancel
        self._refresh_model_ui(opening=True)
        self.model_picker.open()

    def _picker_closed(self):
        if self.pages.currentIndex() == 0: self.composer.setFocus()

    def _load_model(self, path, *, offer_runtime=True, reload=False):
        """Load a model now, unloading the one in memory. Returns False when nothing was started.

        A GGUF model with no llama.cpp runtime installed opens the install popup (unless `offer_runtime` is False, as
        for the launch default, which must not greet the person with a dialog)."""
        if not path or self.engine.busy or self.flow.active or self.training_active: return False
        if str(Path(path).resolve()) == self.engine.loaded_model and not reload: return True      # already loaded
        if backend_kind(path) == "gguf":
            _, info = self._gguf_info(path)
            if info and info.get("architecture") in capabilities.DICTATION_ENGINES:
                self.statusBar().showMessage(capabilities.DICTATION_NOTICES[info["architecture"]])
                return False
            if self.runtimes.resolve() is None:
                self.statusBar().showMessage(NO_RUNTIME)
                if offer_runtime: self._offer_runtime(path)
                return False
            self._prepare_gguf(path)
        self._loading_model, self.operation, self._engine_error = path, "load", False
        self._set_busy(True)
        try: self.engine.load(path, force=True) if reload else self.engine.load(path)
        except RuntimeError as error:
            self._loading_model, self.operation = "", None
            self._set_busy(False); self.statusBar().showMessage(str(error)); return False
        return True

    def _offer_runtime(self, path):
        """Tell the person a runtime is needed and offer the recommended one, remembering which model to load afterwards."""
        if self._closing: return
        self._runtime_model = path
        name = self._model_name(path)
        flavor = next((f for f in self.runtimes.flavors if f.id == self.runtimes.recommended()), None)
        if flavor is None and self.runtimes.flavors: flavor = self.runtimes.flavors[0]
        self._offered_flavor = flavor.id if flavor else ""
        self.runtime_prompt.offer(name, flavor=flavor.label if flavor else "", size_mb=flavor.approx_mb if flavor else 0)
        if self.runtimes.installing: self.runtime_prompt.set_installing()      # already downloading (started in Settings): just wait for it
        self.runtime_prompt.open()

    def _install_runtime_for_model(self):
        self.runtime_prompt.set_installing()
        self.runtimes.start_install(self._offered_flavor)

    def _close_anyway(self):
        self._close_confirmed = True; self.close()

    def _runtimes_changed(self):
        self._refresh_model_ui()                                                # the "Needs runtime" tags follow what is installed
        prompt = self.runtime_prompt
        if (prompt.isVisible() and not prompt.installing and self._runtime_model
                and self._offered_flavor != self.runtimes.recommended()):
            self._offer_runtime(self._runtime_model)
        if prompt.installing and not self.runtimes.installing and self.runtimes.resolve() is not None:
            path = self._runtime_model
            prompt.finish()                                                     # installed: close, then load what was picked
            if path: self._load_model(path)

    def _load_default_model(self):
        path = self.preferences.get("default_model","")
        if self._closing or not path or self.engine.loaded_model or self.engine.busy or self.training_active: return
        if not any(m["path"] == path for m in self.models):
            self.statusBar().showMessage(f"Default model not found: {Path(path).name}"); return
        self._load_model(path, offer_runtime=False)

    def _refresh_default_card(self):
        if "settings_page" not in vars(self): return
        self.settings_page.set_models([(m["path"],model_label(m)) for m in self.models if m.get("architecture") not in capabilities.DICTATION_ENGINES],
                                      self.preferences.get("default_model",""))

    def _refresh_speech_card(self):
        if "runtimes_page" not in vars(self): return
        self.runtimes_page.speech_card.refresh(self.preferences, [
            (m["path"], model_label(m), self.speech.abilities(m)) for m in self.models if m.get("kind") == "gguf"
        ], self.models)

    def _choose_default_model(self):
        """Settings asked to choose the launch default: show the model picker in its "choose a default" form."""
        self._refresh_model_ui(opening=True)
        self.model_picker.open(mode="default", default=self.preferences.get("default_model",""))

    def _set_default_model(self, path):
        self.preferences["default_model"] = path
        self._save_preferences()
        self._refresh_default_card()
        self.statusBar().showMessage(f"Default model: {self._model_name(path)}" if path else "No default model: the app will start with nothing loaded")

    def _browse_model(self, load=True, make_default=False):
        path, _ = QFileDialog.getOpenFileName(self,"Choose a model",str(storage.ROOT/"Models"),"Models (*.bin *.gguf);;Trance models (*.bin);;GGUF models (*.gguf)")
        if not path: return
        try:
            if backend_kind(path) == "gguf":
                info = read_gguf_info(Path(path))
                self._forget_added(info["path"], keep_default=True)       # adding it again must not change which model starts up
                self.preferences["gguf_paths"] = self.preferences.get("gguf_paths", []) + [str(Path(path).absolute())]   # as picked: a link stays a link
                self._save_preferences()
            else: info = model_info(Path(path))
            self.models.append(info); self.refresh_models()
            if info.get("architecture") in capabilities.DICTATION_ENGINES:
                self.statusBar().showMessage(capabilities.DICTATION_NOTICES[info["architecture"]])
                return
            if make_default: self._set_default_model(info["path"])      # choosing a file while picking the launch default makes it the default
            if load: self._select_model(info["path"])         # choosing a file in the picker loads it, like choosing from the list
        except (OSError,ValueError) as error: self.statusBar().showMessage(str(error))

    def _forget_added(self, path, listed=None, *, keep_default=False):
        """Drop a model from the list of files the person added (by whichever spelling was saved), and from being the default.
        `listed` is the link the model was added by, which no longer resolves to `path` once the link itself has been deleted."""
        def same(saved):
            if listed and saved == listed: return True
            try: return str(Path(saved).resolve()) == path
            except OSError: return saved == path
        self.preferences["gguf_paths"] = [p for p in self.preferences.get("gguf_paths", []) if not same(p)]
        if not keep_default and self.preferences.get("default_model") == path: self.preferences["default_model"] = ""

    def _deletion_plan(self, info):
        """Bind confirmation to the listed entries, their source and their identity on disk."""
        plan = deletion_plan(info)
        locations = ModelLocations(self.speech_packages.root / "Models", self.download_folder,
                                   self.preferences.get("gguf_paths", ()))
        listed = Path(info.get("listed_path") or info["path"])
        if listed.exists() and listed.resolve() != Path(info["path"]).resolve():
            raise ValueError("The model location changed. Refresh My models and try again.")
        identities = []
        for path in plan["files"]:
            stat = path.lstat()
            identities.append((path, path.parent.resolve(), locations.classify(path), stat.st_dev, stat.st_ino,
                               stat.st_size, stat.st_mtime_ns))
        plan["identities"] = identities
        plan["external"] = any(not location[1] for _, _, location, *_ in identities)
        if plan["external"]:
            source = locations.classify(listed)[0]
            plan["links_only"] = all(path.is_symlink() for path in plan["files"])
            if source in ("LM Studio", "Hugging Face cache"):
                warning = f"This also removes the listed files from {source}. Other apps may need to download the model again."
            else:
                warning = "This deletes the listed files from their original location. Other apps using them may lose access."
            plan["notes"].insert(0, warning)
        return plan

    def _delete_blocked(self, info, plan):
        """Why this model cannot be deleted right now, or "" when it can."""
        path = info["path"]
        if path == self.active_model: return "Eject this model before deleting it"
        if self._loading_model and str(Path(self._loading_model).resolve()) == path: return "Wait for this model to finish loading, or cancel it, before deleting it"
        if self.operation == "compare": return "Wait for the comparison to finish before deleting a model"
        if self.training_active and info.get("kind") not in ("gguf", "piper"): return "Stop training before deleting a Trance model"
        if "find_models_page" in vars(self) and self.find_models_page.is_downloading_into(plan["files"]): return "Wait for the download from this model's repository to finish"
        return ""

    def _ask_delete_model(self, path):
        info = self._library_info(path)
        if info is None: return
        try: plan = self._deletion_plan(info)
        except (OSError, ValueError, RuntimeError) as error:
            self.statusBar().showMessage(f"Could not read the model's files: {error}"); return
        if not plan["files"]:                        # already gone: just bring the list up to date
            if info in self.models: self.models.remove(info)
            self.refresh_models(); return
        blocked = self._delete_blocked(info, plan)
        if blocked: self.statusBar().showMessage(blocked); return
        if info.get("kind") not in ("gguf", "piper") and self._is_resume_checkpoint(path):
            plan["notes"].insert(0, "This is the saved checkpoint from your last stopped training run. If you delete it, that run can no longer be resumed.")
        for feature in ("dictation", "read_aloud"):
            engine = engine_for(self.preferences, feature)
            if self.preferences.get(model_key(feature, engine)) == path:
                plan["notes"].append(f"This will clear the selected {feature.replace('_', ' ')} model.")
        self.delete_prompt.ask(path, info.get("title") or self._model_name(path), plan)

    def _is_resume_checkpoint(self, path):
        status = read_json(self.training_dir/"status.json", {}) if self.training_dir else {}
        checkpoint = status.get("checkpoint")
        try: return status.get("status") == "stopped" and bool(checkpoint) and str((storage.ROOT/checkpoint).resolve()) == path
        except OSError: return False

    def _delete_model(self, path, plan):
        info = self._library_info(path)
        if info is None: return
        try: current = self._deletion_plan(info)
        except (OSError, ValueError, RuntimeError) as error:
            self.statusBar().showMessage(f"Could not verify the model files. {error}"); return
        if current["identities"] != plan.get("identities") or current["files"] != plan["files"]:
            self.statusBar().showMessage("The model files or location changed. Review them again before deleting.")
            self.refresh_models()
            return
        plan = current
        blocked = self._delete_blocked(info, plan)   # things may have changed while the question was open
        if blocked: self.statusBar().showMessage(blocked); return
        if path == self.speech.model: self.speech.release()
        name = info.get("title") or self._model_name(path)
        models_dir = self.speech_packages.root / "Models"
        error = delete_files(plan["files"], tidy=[] if plan["external"] else [models_dir, self.download_folder], keep=default_model_folders())
        if not error:
            if info in self.models: self.models.remove(info)
            if info.get("kind") != "piper": self._forget_added(path, info.get("listed_path"))
            for key in ("whisper_model", "moonshine_model", "piper_model", "dictation_model", "read_aloud_model"):
                if self.preferences.get(key) == path: self.preferences[key] = ""
            package = self.speech_packages.package_for_path(info.get("listed_path") or path)
            if package:
                self.downloads_page.remove(package.key)
                self.speech_packages.message = ""
                self.speech_packages.changed.emit()
            self._save_preferences()
            self._refresh_speech_card()
        self.refresh_models()
        if "find_models_page" in vars(self): self.find_models_page.files_changed()
        self.downloads_page.files_changed()
        self.statusBar().showMessage(error or f"Deleted {name} and freed {format_size(plan['size'])}")

    def _model_name(self, path):
        info = next((m for m in self.models if m["path"] == path), None)
        if info and info.get("kind") == "gguf": return info["title"]
        return friendly(path) if backend_kind(path) == "trance" else Path(path).stem

    def _eject_model(self):
        if self._loading_model:                      # while a model is loading the picker's button reads Cancel loading
            self.engine.cancel(); return
        if not self._can_eject(): return
        name = self._model_name(self.engine.loaded_model)
        def released():
            self._set_busy(False)
            self.statusBar().showMessage(f"Ejected {name}; its memory is free")
        self._set_busy(True)
        self.engine.release(after=released)

    def _update_eject(self):
        self.model_picker.set_eject_state(self._can_eject(), bool(self._loading_model))

    def _model_unloaded(self):
        self._update_eject(); self._update_status(); self._active_model_changed()

    def _model_loaded(self, info):
        name = friendly(info["model"]) if backend_kind(info["model"]) == "trance" else Path(info["model"]).stem
        size = f" \u00b7 {info['parameters']/1e6:.2f}M parameters" if info.get("parameters") else ""
        if backend_kind(info["model"]) == "gguf" and info.get("context_length"): self._engine_context[info["model"]] = info["context_length"]
        if self.operation == "load":                 # a model picked on purpose is now ready
            path = info["model"]
            recent = [path] + [p for p in self.model_picker.recent if p != path][:19]
            self.model_picker.recent = recent
            self.preferences["recent_models"] = recent
            self._save_preferences()
            self.operation, self._loading_model = None, ""
            self._set_busy(False)
        self.statusBar().showMessage(f"Loaded {name}{size}")
        self._update_eject(); self._update_status(); self._active_model_changed()

    def _set_llama_path(self, value):
        self.speech.runtime_changed()
        self.preferences["llama_server_path"] = value; self._save_preferences()

    def _set_llama_runtime(self, value):
        self.speech.runtime_changed()
        self.preferences["llama_runtime"] = value; self._save_preferences()

    def _set_runtime_latest(self, value):
        """Keep the newest build a check found (or forget it), so the Runtimes page still knows it after a restart."""
        if value: self.preferences["runtime_latest"] = value
        else: self.preferences.pop("runtime_latest", None)
        self._save_preferences()

    def _set_runtime_channel(self, value):
        self.preferences["runtime_channel"] = value; self._save_preferences()

    def _active_model_changed(self):
        """The loaded model changed (or there is none): refresh everything that depends on it."""
        path = self.active_model
        self._update_welcome()
        info = next((m for m in self.models if m["path"]==path),None)
        kind = backend_kind(path) if path else "trance"
        if info and info.get("kind") == "gguf":
            quant = f" \u00b7 {info['quantization']}" if info.get("quantization") else ""
            self.model_button.setToolTip(f"GGUF ({info['architecture']}) \u00b7 {info['context_length']:,} token context{quant} \u00b7 {human_size(info['size_bytes'])}")
        elif info:
            self.model_button.setToolTip(f"{info['parameters']/1e6:.2f}M parameters · {info['context_length']:,} token context · Step {info['step']:,}")
        elif path: self.model_button.setToolTip(path)
        else: self.model_button.setToolTip("Choose a model to load. Only one chat model is loaded at a time.")
        if hasattr(self,"setting_rows"): self._show_model_settings()
        if hasattr(self,"max_tokens"):
            context = (self._engine_context.get(path) if kind == "gguf" else 0) or (info["context_length"] if info else 0)
            self._apply_max_tokens(kind, context-1 if context else (131071 if kind=="gguf" else 1023))
        if hasattr(self,"think_button"): self._update_think_button()
        if hasattr(self,"attach_button"): self._update_media_controls()
        if hasattr(self,"context_label"): self._update_context()
        self._refresh_model_ui()
        if "my_models_page" in vars(self): self._refresh_library()

    def _thinking_info(self, model):
        """(has a thinking mode, its levels, can be switched off) for a GGUF model's chat template, read once per file then remembered."""
        if backend_kind(model) != "gguf": return False, (), False
        try: stamp = Path(model).stat().st_mtime
        except OSError: return False, (), False
        cached = self._think_cache.get(model)
        if cached is None or cached.stamp != stamp:
            cached = self._think_cache[model] = template_info(model, stamp, read_chat_template)
        return cached.thinking, cached.levels, cached.can_off

    def _chosen_thinking_level(self, levels, can_off):
        """The level to use with a model that has these levels: the one picked on the button, or the remembered one."""
        choices = levels + (ThinkButton.OFF,) if can_off else levels
        for level in (self.think_button.level(), self.preferences.get("thinking_level")):
            if level in choices: return level
        return "medium" if "medium" in levels else levels[len(levels) // 2]

    def _update_think_button(self):
        model = self.active_model
        supported, levels, can_off = self._thinking_info(model) if model else (False, (), False)
        if not model: enabled, tip = False, "Thinking mode, for models that support it. Load a model first."
        elif backend_kind(model) == "trance": enabled, tip = False, "Trance models do not have a thinking mode."
        elif levels: enabled, tip = True, "Choose how much this model thinks before it answers. The reasoning is shown in a fold above the reply."
        elif supported: enabled, tip = True, "Let the model think before it answers. The reasoning is shown in a fold above the reply."
        else: enabled, tip = False, "This model does not have a thinking mode."
        self.think_button.blockSignals(True)                      # picking a model is not the person changing a setting
        if levels and enabled: self.think_button.set_levels(levels, self._chosen_thinking_level(levels, can_off), can_off)   # reads "Think: Medium" and so on
        elif self.think_button.has_levels():                      # back to a plain toggle: it shows the person's own on/off choice again
            self.think_button.set_levels(()); self.think_button.setChecked(self.preferences.get("thinking", False) is True)
        self.think_button.blockSignals(False)
        self.think_button.setEnabled(enabled); self.think_button.setToolTip(tip)
        if hasattr(self,"think_combo"): self._sync_thinking_combo()
