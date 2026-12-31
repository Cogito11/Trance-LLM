"""One level of local model delegation. The original ToolSession stays in memory."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from uuid import NAMESPACE_URL, uuid4, uuid5

from . import capabilities, storage
from .activity import final_output
from .auto_review import Review
from .agent_tools import CONSULT_LIMIT, Outcome, Question, RESULT_CHARS, clean_title
from .utilities import ToolError


@dataclass
class Proposal:
    action: str
    chat_id: str
    title: str
    model: str
    prompt: str
    return_response: bool
    role: str = ""
    request_id: str = field(default_factory=lambda: uuid4().hex)
    answer: list = field(default_factory=list)


class ChatTools:
    def __init__(self, window):
        self.w = window
        self.pending = self.active = None
        self.consultations = 0
        self.cancel_requested = False

    @staticmethod
    def _id(path):
        # Local identity is independent of title, discovery order and chat.
        return "m_" + uuid5(NAMESPACE_URL, path).hex[:16]

    def _eligible(self, info):
        if info.get("architecture") in capabilities.DICTATION_ENGINES: return False
        if info.get("kind") in ("piper", "whisper", "moonshine"): return False
        if info["path"] != self.w.active_model:
            speech = capabilities.speech_tasks(info.get("title"), info.get("name"), info.get("architecture"))
            if speech == {capabilities.TTS} or speech == {capabilities.STT}: return False
        return bool(self.w._abilities_of(info).get("text_out"))

    def _model_details(self, info):
        w = self.w
        path = info["path"]
        gguf = info.get("kind") == "gguf"
        native = info.get("context_length") or 0
        context = w._chosen_context(path, native, estimate=True) if gguf else native
        cache = w._load_options(info).cache_type if gguf else "f16"
        memory = w.memory_estimates.estimate(info, context, cache)
        caps = w._abilities_of(info)
        abilities = ["text"] + [key for key in ("vision", "audio_in", "audio_out") if caps.get(key)]
        template = w._think_cache.get(path)
        if template and template.thinking: abilities.append("thinking")
        if template and template.mentions_tools: abilities.append("tools")
        return dict(model_id=self._id(path), name=w._model_name(path)[:120],
                    format="GGUF" if gguf else "Trance", loaded=path == w.active_model,
                    parameters=info.get("parameters") or info.get("size_label") or None,
                    quantization=info.get("quantization"), capabilities=abilities,
                    max_context=native or None, estimated_context=context or None,
                    estimated_memory_mib=round(memory / 2**20, 1))

    def _select_model(self, selection, caller, chat):
        if selection is None:
            return (chat or {}).get("model") or caller
        if not isinstance(selection, str) or not selection.strip():
            raise ToolError("Use a model ID, an exact name, or omit model.")
        if selection == "current": return caller
        matches = []
        for info in self.w.models:
            path = info["path"]
            if self._id(path) == selection: return path
            title = info.get("title") if info.get("kind") == "gguf" else self.w._model_name(path)
            if title == selection and self._eligible(info): matches.append(path)
        if len(matches) == 1: return matches[0]
        if matches: raise ToolError("Several models have that name. Use a model_id from list_models.")
        raise ToolError("Unknown model. Use a model_id from list_models or omit model.")

    def prepare(self, name, args, caller):
        w = self.w
        if name in ("list_chats", "list_models"):
            start = args.get("offset", 0)
            if type(start) is not int or start < 0: raise ToolError("Use a nonnegative offset.")
            if name == "list_models":
                key = "models"
                items = [m for m in w.models if self._eligible(m)]
                rows = [self._model_details(m) for m in items[start:start+10]]
            else:
                key = "chats"
                items = w.chats
                rows = [dict(chat_id=c["id"], title=c.get("title", "")[:120], current=c is w.reply_chat)
                        for c in items[start:start+30]]
            end = start + len(rows)
            result = {key: rows, "next_offset": end if end < len(items) else None}
            return Outcome("Listed " + key, json.dumps(result, ensure_ascii=False)), ""
        chat = None
        if name in ("send_message", "get_response"):
            key = args.get("chat_id")
            if key == w.reply_chat["id"]: raise ToolError("Choose a different chat.")
            chat = w._chat_by_id(key)
            if not chat: raise ToolError("Choose an existing chat ID from list_chats.")
            if name == "get_response":
                requested = args.get("request_id")
                for message in reversed(chat["messages"]):
                    if message["role"] != "assistant" or (requested is not None and message.get("request_id") != requested):
                        continue
                    if message.get("status") != "complete": raise ToolError("No completed answer for this request.")
                    text = final_output(message)
                    start = args.get("offset", 0)
                    if type(start) is not int or not 0 <= start <= len(text):
                        raise ToolError(f"Give a character offset between 0 and {len(text)}.")
                    end = start + RESULT_CHARS
                    page = text[start:end]
                    if end < len(text): page += f"\n[Continue with offset={end}]"
                    return Outcome("Read reply from " + chat["title"], page), ""
                raise ToolError("No matching reply.")
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
            raise ToolError("Supply a prompt up to 12,000 characters.")
        return_response = args.get("return_response", True)
        review = name == "consult_model"
        if type(return_response) is not bool or (review and not return_response): raise ToolError("Invalid return_response.")
        if review and self.consultations >= CONSULT_LIMIT:
            raise ToolError("Consultation limit reached. Finish this turn with the answers already available.")
        role = args.get("role", "") if review else ""
        if not isinstance(role, str) or len(role) > 500:
            raise ToolError("Use a role of at most 500 characters.")
        role = role.strip()
        model = self._select_model(args.get("model"), caller, chat)
        if model != caller and not self._available(model):
            raise ToolError("The destination model is unavailable. Specify a listed chat model.")
        title = chat["title"] if chat else ("Second opinion" if review else clean_title(args.get("title") or prompt))
        target = chat["id"] if chat else "" if review else uuid4().hex
        self.pending = Proposal(name, target, title, model, prompt, return_response, role)
        if review and model == caller:
            return Outcome("Consulting current model", status="consult"), ""
        kind = "Independent answer · No chat history" if review else ("Existing chat" if chat else "New chat") + " · " + title
        mode = "Return the answer here" if return_response else "Save the answer there and return only a receipt"
        note = f"{kind}\n{w._model_name(model)} · No tools\n{mode}"
        if role: note += "\nRole · " + role
        if model != caller: note += "\nSwitch models, then reload " + w._model_name(caller) + "."
        return Outcome("Review prompt", status="question", question=Question(prompt, ())), note

    def _target(self, p):
        if p.action == "create_chat":
            chat = storage.new_chat(p.model)
            chat.update(id=p.chat_id, title=p.title, named=True)
            self.w.chats.insert(0, chat)
            return chat
        return self.w._chat_by_id(p.chat_id)

    def _available(self, model):
        return any(m["path"] == model and self._eligible(m) for m in self.w.models)

    def start(self):
        p, self.pending = self.pending, None
        w = self.w
        if p.model != w.active_model and not self._available(p.model):
            return self._error("The selected model is no longer available.")
        chat = w._chat_by_id(p.chat_id) if p.action == "send_message" else None
        if p.action == "send_message" and not chat:
            return self._error("Destination chat unavailable.")
        prompt = [{"role": m["role"], "content": m.get("content", "")}
                  for m in storage.prompt_messages(chat["messages"] if chat else [], p.prompt)]
        if p.action == "consult_model":
            self.consultations += 1
            # Some local templates accept only alternating user and assistant roles.
            if p.role: prompt[0]["content"] = f"Role: {p.role}\n\n{p.prompt}"
        settings = w._generation_settings(p.model, base=w._sampling_for(p.model))
        w.statusBar().showMessage(f"Waiting for {w._model_name(p.model)}…")
        self.generate(p, p.model, prompt, settings)

    def generate(self, request, model, prompt, settings):
        self.active = request
        self.cancel_requested = False
        try:
            self.w.engine.generate(model, prompt, settings)
        except (RuntimeError, OSError) as error:
            self.finish(error=str(error))

    def _error(self, reason):
        self.w.flow.child_done(Outcome("Request failed", reason, "error"))

    def finish(self, *, error="", event=None):
        p, self.active = self.active, None
        w = self.w
        event = event or {}
        if self.cancel_requested or event.get("reason") == "cancelled":
            caller = w.flow._model
            w.flow.abort()
            if w.active_model != caller and not w._closing:
                w._load_model(caller, offer_runtime=False)
            return
        answer = "".join(p.answer).strip()
        if isinstance(p, Review):
            w.flow.review_done(p.change, answer, event, error)
            return
        if error or not answer:
            self._error(error or "The model returned no text.")
            return
        result = answer[:RESULT_CHARS]
        if len(answer) > RESULT_CHARS: result += "\n[Answer truncated]"
        title = "Consulted " + w._model_name(p.model)
        if p.chat_id:
            chat = self._target(p)
            if not chat:
                self._error("Destination chat no longer exists.")
                return
            chat["model"] = p.model
            chat["messages"].extend([{"role": "user", "content": p.prompt},
                                     {"role": "assistant", "content": answer, "status": "complete",
                                      "model_name": w._model_name(p.model), "request_id": p.request_id}])
            saved = w._save_chats(chat)
            w._refresh_chats()
            if chat is w.current_chat: w.transcript.render(chat["messages"])
            title = "Reply from " + p.title
            if not p.return_response: result = "Reply saved in the destination chat."
            result = f"chat_id={p.chat_id} request_id={p.request_id}\n" + result
            if not saved: result = "Could not save chat to disk.\n" + result
        w.flow.child_done(Outcome(title, result))
