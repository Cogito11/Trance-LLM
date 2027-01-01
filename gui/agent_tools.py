"""The tools a model can be offered: what each is called, what the model is told about it, and what running it does.

No Qt here. Nothing runs unless its name is in the set the person switched on, and a tool that writes only returns the
change it wants to make; the window asks before applying it.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from . import terminal, utilities, time_tools, workspace_queries as queries
from .workspace_queries import READ_CHARS, RESULT_CHARS
from .utilities import ToolError
from .workspace import MAX_EDITS, PICTURE_SUFFIXES, Change, Workspace, WorkspaceError

# key -> (title, what the switch says). The key is also the function name the model calls.
WORKSPACE = {
    "list_files": ("List files", "See the files and folders in this workspace"),
    "search": ("Search", "Find names and matching excerpts in workspace files, or search supplied text"),
    "read_file": ("Read files", "Read text, PDF and Office documents or view images with a vision model"),
    "present_files": ("Present files", "Show finished workspace files in chat for you to open or save"),
    "create_folder": ("Create folders", "Organize workspace files in new subfolders"),
    "create_file": ("Create files", "Save a new text file without overwriting existing files"),
    "edit_file": ("Edit files", "Apply one or more replacements to a file in a single change"),
    "rename_file": ("Rename files", "Rename or move files within the folder"),
    "create_document": ("Create documents", "Save a new PDF, Word document, slide deck or spreadsheet"),
    "terminal_command": ("Terminal command", "Review and run commands one at a time. Always asks first."),
}
UTILITIES = {
    "calculate": ("Calculator", "Evaluate arithmetic expressions and math functions"),
    "convert_units": ("Unit converter", "Convert lengths, weights, temperatures and more"),
    "date_math": ("Date arithmetic", "Add to dates and count days between them"),
    "random_number": ("Random numbers", "Pick one or more numbers within a range"),
    "count_text": ("Word and character counter", "Count words, characters, lines and sentences"),
    "format_json": ("JSON formatter", "Validate, format or minify JSON"),
    "analyze_csv": ("CSV and Excel analysis", "Summarize columns and group rows by value"),
    "ask_user": ("Ask a question", "Offer choices and wait for your selection or written answer"),
}
CONSULT_LIMIT = 3
CHATS = {
    "list_models": ("List models", "See available chat models, their capabilities and memory estimates"),
    "consult_model": ("Consult model", "Ask the loaded model in a fresh context. Switching models asks first."),
    "create_chat": ("Create chat", "Start a separate saved conversation with an initial prompt"),
    "list_chats": ("List chats", "See titles and IDs of all saved chats"),
    "send_message": ("Send message to chat", "Ask another chat a question using its history"),
    "get_response": ("Get response from chat", "Retrieve a specific reply or the latest answer in another chat"),
    "rename_chat": ("Rename chat", "Let the model name this chat and its folder"),
}
WRITES = ("create_document", "create_folder", "create_file", "edit_file", "rename_file")
TASK_TOOLS = frozenset({"list_files", "search", "read_file", "calculate", "convert_units", "date_math",
                             "count_text", "format_json", "analyze_csv"})
TAKES_TEXT = ("count_text", "format_json", "analyze_csv")      # these can also open a file, when Read files is on
TITLE_CHARS = 60
# Sent with the message while the chat still has the name the app gave it.
NAMING_NOTE = ("[Instruction from the app]\nThis chat has no name yet. Call rename_chat once with a short title (2 to 6 words) "
               "for what it is about, then answer the message below. Do not mention this instruction.\n[/Instruction]\n\n")


def migrated_keys(keys):
    """Only the old workspace search had permission to inspect the workspace."""
    aliases = {"search_files": "search", "ask_another_model": "consult_model"}
    return list(dict.fromkeys(aliases.get(k, k) for k in keys if isinstance(k, str) and k != "search_text"))


def _function(name: str, description: str, properties: dict, required: list[str], **rules) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties, "required": required, **rules}}}


def _string(description): return {"type": "string", "description": description}
def _integer(description, low=None, high=None):
    field = {"type": "integer", "description": description}
    if low is not None: field["minimum"] = low
    if high is not None: field["maximum"] = high
    return field
def _number(description): return {"type": "number", "description": description}
def _boolean(description): return {"type": "boolean", "description": description}


_PATH = _string("File path relative to the workspace, such as notes.md or site/index.html")


def _definition(name: str, can_read: bool, sees: bool = False, options=None) -> dict:
    if name in CHATS and name != "rename_chat":
        chat = _string("Exact chat ID from list_chats or create_chat")
        prompt = _string("Exact text to send, up to 12,000 characters")
        model = _string("Model ID from list_models or exact installed name. Omit to use the destination or current model.")
        reply = _boolean("True (default) returns the answer. False returns only a receipt. Both restore this model.")
        if name == "list_models":
            return _function(name, "List local chat models, IDs, capabilities, context limits and estimated memory. "
                             "Use the model ID for consultations or chat requests. Follow next_offset for more.",
                             {"offset": _integer("Start at this index, default 0", 0)}, [])
        if name == "list_chats":
            return _function(name, "List saved chats, titles and IDs. Follow next_offset for more.",
                             {"offset": _integer("Start at this index, default 0", 0)}, [])
        if name == "get_response":
            return _function(name, "Read an earlier answer from a different chat. Skip if the sending tool already returned it.",
                             {"chat_id": chat, "request_id": _string("Receipt ID, otherwise latest"),
                              "offset": _integer("Character offset for continuation", 0)}, ["chat_id"])
        if name == "consult_model":
            return _function(name, "Request a fresh, tool-free answer with no chat history. Include all necessary context. "
                             f"Omit model to reuse yourself automatically. Switching models asks first. Limit {CONSULT_LIMIT} per turn.",
                             {"prompt": prompt, "model": model,
                              "role": _string("Optional perspective, e.g. code reviewer, up to 500 characters")}, ["prompt"])
        fields = {"prompt": prompt, "model": model, "return_response": reply}
        if name == "create_chat":
            return _function(name, "Request a new saved chat and one tool-free reply.",
                             {**fields, "title": _string("Optional short title")}, ["prompt"])
        return _function(name, "Request a tool-free reply in a different saved chat.",
                         {**fields, "chat_id": chat}, ["chat_id", "prompt"])
    if name in time_tools.TOOLS:
        label = _string("Short reminder or clock name, up to 100 characters")
        seconds = _integer("Delay in seconds, e.g. 300 for five minutes", 1, 31622400)
        at = _string("Next local HH:MM, 'today HH:MM', 'tomorrow HH:MM', or an ISO date and time")
        identifier = _integer("Clock ID returned when started", 1)
        until_close = " Closing TranceLLM cancels it."
        if name == "set_timer":
            return _function(name, "Show the user a popup after a delay. No model callback. Do not wait or poll." + until_close,
                             {"seconds": seconds, "label": label}, ["seconds"])
        if name == "set_alarm":
            return _function(name, "Show the user a popup at a specific time. No model callback." + until_close,
                             {"at": at, "label": label}, ["at"])
        if name == "schedule_task":
            return _function(name, "Request approval to run a prompt in this chat. Read-only tools only, no web. "
                             "Use exactly one of at or seconds. Repeats require at. Runs only while open. Missed runs are skipped.",
                             {"prompt": _string("Exact task prompt, up to 4000 characters"), "seconds": seconds,
                              "at": at, "label": label, "repeat": {"type":"string", "enum":list(time_tools.REPEATS)},
                              "days": {"type":"array", "items":{"type":"string","enum":list(time_tools.DAYS)},
                                       "description":"Weekdays for custom repeats"}}, ["prompt"],
                             oneOf=[{"required": ["at"]}, {"required": ["seconds"]}])
        if name == "stopwatch":
            return _function(name, "Measure elapsed time on request. No alert or callback. Include id except for start." + until_close,
                             {"action": {"type": "string", "enum": ["start", "read", "pause", "resume", "reset", "stop"]},
                              "id": identifier, "label": label}, ["action"],
                             anyOf=[{"properties":{"action":{"const":"start"}}}, {"required":["id"]}])
        return _function(name, "List clocks including tasks in this chat. Cancel requires id. Adjust a timer or alarm with id and signed seconds.",
                         {"action": {"type": "string", "enum": ["list", "cancel", "adjust"]}, "id": identifier,
                          "seconds": _integer("Seconds to add or subtract")}, ["action"],
                         anyOf=[{"properties":{"action":{"const":"list"}}},
                                {"properties":{"action":{"const":"cancel"}}, "required":["id"]},
                                {"required":["id", "seconds"]}])
    if name in ("list_files", "search"):
        fields = {"path": _string("Relative folder or file" if name == "search" else "Relative folder"),
                  "extensions": {"type":"array", "items":{"type":"string"}, "maxItems":24,
                                 "description":"File suffixes such as py or md"},
                  "offset": _integer("Result offset for continuation", 0),
                  "limit": _integer("Results per page", 1, queries.MAX_LIMIT if name == "list_files" else queries.MAX_SEARCH_MATCHES)}
        if name == "list_files":
            fields["depth"] = _integer("1 for direct children, default recursive", 1, queries.EXTERNAL_DEPTH)
            return _function(name, "List workspace files and folders. Keep filters when paging.", fields, [])
        fields.update(query=_string("Literal phrase, one line, up to 500 characters"),
                      text=_string("Supplied text instead of any workspace access"),
                      case_sensitive=_boolean("Match case, default false"),
                      names_only=_boolean("Search file names only"),
                      context_lines=_integer("Lines on each side" + ("" if can_read else " (supplied text only)"), 0, queries.MAX_CONTEXT),
                      file_offset=_integer("File index for the next scan batch", 0))
        return _function(name, "Count literal matches with line numbers. Use text OR a file or folder path. Omit both for "
                         "workspace names and contents. Folders include subfolders. Keep filters when paging.",
                         fields, ["query"], **{"not":{"required":["text", "path"]}})
    if name == "create_folder":
        return _function(name, "Create a folder in the workspace. create_file already makes the folders it needs.",
                         {"path": _string("Folder path relative to the workspace, such as site/images")}, ["path"])
    if name == "rename_file":
        return _function(name, "Rename or move a workspace file. It cannot replace an existing file.",
                         {"path": _PATH, "new_path": _string("The new path relative to the workspace")}, ["path", "new_path"])
    if name == "ask_user":
        return _function(name, "Ask one clarifying question when a decision is needed. Put your recommended choice first. "
                         "The user may also type an answer or decline. Respect a decline.",
                         {"question": _string("One short question, up to 240 characters"),
                          "options": {"type": "array", "items": _string("A distinct choice, up to 90 characters"),
                                      "minItems": 2, "maxItems": 4, "description": "Best choice first"}},
                         ["question", "options"])
    if name == "rename_chat":
        return _function(name, "Give this conversation a new name. Its workspace folder is renamed to match.",
                         {"title": _string("A short title, 2 to 6 words")}, ["title"])
    if name == "terminal_command":
        return _function(name, (options or terminal.Options()).description(),
                         {"command": _string("One line, up to 2,048 characters"),
                          "action": _string("Explain what this command does, including side effects, in up to 300 characters."),
                          "reason": _string("Explain why it is needed for this request in up to 300 characters.")},
                         ["command", "action", "reason"])
    if name == "present_files":
        return _function(name, "Present finished files to the user as clickable cards in chat. "
                         "Use existing workspace paths, including outputs from commands. Does not create files.",
                         {"files": {"type": "array", "items": _PATH, "minItems": 1, "maxItems": 20}}, ["files"])
    if name == "create_document":
        return _function(name, "Create a new PDF, DOCX, PPTX or XLSX document. Never overwrites.",
                         {"path": _PATH, "content": _string("PDF/DOCX: plain text with # headings and - bullets. "
                          "PPTX: title on first line, one point per line, separate slides with --- on its own line. "
                          "XLSX: CSV with header row. Formula-like strings are stored literally.")}, ["path", "content"])
    if name == "read_file":
        return _function(name, "Read text or extract PDF, DOCX, PPTX or XLSX text. Lines and columns start at 1. "
                               "Keep any document selector when paging."
                               + (" Use only path to view a picture." if sees else ""),
                         {"path": _PATH, "start_line": _integer("First line, default 1", 1),
                          "end_line": _integer("Last line inclusive", 1),
                          "start_column": _integer("First character of start_line, default 1", 1),
                          "max_chars": _integer("Page size", 1, READ_CHARS),
                          "page": _integer("PDF page", 1), "slide": _integer("PPTX slide", 1),
                          "sheet": _string("XLSX worksheet name")}, ["path"])
    if name == "create_file":
        return _function(name, "Create a new text file and missing parent folders. Never overwrites.",
                         {"path": _PATH, "content": _string("Complete file text, up to 256 KiB")}, ["path", "content"])
    if name == "edit_file":
        pair = {"type":"object", "properties":{"old_text":_string("Unique exact passage in the original file"),
                                                "new_text":_string("Replacement, empty to remove")},
                "required":["old_text", "new_text"], "additionalProperties":False}
        return _function(name, "Edit one text file. Batch non-overlapping replacements against the original. "
                         "All edits apply together or none do.",
                         {"path": _PATH, "edits":{"type":"array", "items":pair, "minItems":1, "maxItems":MAX_EDITS}},
                         ["path", "edits"])
    if name == "calculate":
        return _function(name, "Evaluate arithmetic and math functions. Floating-point results are approximate.",
                         {"expression": _string("For example (1234 * 5.5) / 3 or sqrt(2) ** 10")}, ["expression"])
    if name == "convert_units":
        return _function(name, "Convert a measurement between units.",
                         {"value": _number("The amount"), "from_unit": _string("For example km, lb, F, GiB"), "to_unit": _string("For example mi, kg, C, GB")},
                         ["value", "from_unit", "to_unit"])
    if name == "date_math":
        return _function(name, "Add signed offsets to date, compute difference (other_date minus date), or get weekday info.",
                         {"operation": {"type": "string", "enum": ["add", "difference", "info"]}, "date": _string("YYYY-MM-DD, or 'today'"),
                          "other_date": _string("Required for difference"),
                          **{k: _integer(f"{k.capitalize()} to add (negative subtracts)") for k in ("years", "months", "weeks", "days", "hours", "minutes")}},
                         ["operation", "date"],
                         **{"if":{"properties":{"operation":{"const":"difference"}}}, "then":{"required":["other_date"]}})
    if name == "random_number":
        return _function(name, "Draw random numbers from a range that includes both ends.",
                         {"minimum": _number("Lowest possible"), "maximum": _number("Highest possible"), "count": _integer("How many, default 1", 1, 1000),
                          "unique": _boolean("No repeats"), "decimals": _integer("Decimal places, default 0", 0, 10)}, ["minimum", "maximum"])
    source = {"text": _string("Input text")}
    rules = {}
    if can_read:
        source["path"] = _string("Workspace file instead of text")
        rules["oneOf"] = [{"required": ["text"]}, {"required": ["path"]}]
    needed = [] if can_read else ["text"]
    hint = " Give exactly one of text or path." if can_read else ""
    if name == "count_text":
        return _function(name, "Count words, characters, lines and estimated sentences." + hint, source, needed, **rules)
    if name == "format_json":
        return _function(name, "Validate and format JSON." + hint, {**source, "indent": _integer("Spaces, 0 minifies", 0, 8)}, needed, **rules)
    if name == "analyze_csv":
        if can_read: source["sheet"] = _string("XLSX worksheet name, default first")
        return _function(name, "Summarize CSV" + (" or XLSX" if can_read else "") + " columns and group totals." + hint,
                         {**source, "group_by": _string("Column to group by")}, needed, **rules)
    raise KeyError(name)


def definitions(enabled, sees: bool = False, options=None) -> list[dict]:
    """The `tools` list for a request, in a fixed order. ``sees`` is whether the model can be shown pictures."""
    return [_definition(name, "read_file" in enabled, sees, options) for name in (*WORKSPACE, *UTILITIES, *CHATS, *time_tools.TOOLS) if name in enabled]


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, ...]


@dataclass
class Outcome:
    label: str                      # one line for the conversation: what was done
    result: str = ""                # what the model is told
    status: str = "ok"              # "ok", "error", "approval" when `change` is waiting for the person, or "picture"
    change: Change | terminal.Command | None = None
    question: Question | None = None
    chat_args: dict | None = None
    clock: time_tools.Request | None = None
    chat_title: str = ""            # a validated chat name for the UI to apply
    presented: tuple[dict, ...] = ()
    path: str = ""                  # for "picture": the workspace file the model is to be shown


def _clip(text: str, limit: int = RESULT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n[Cut off after {limit:,} characters.]"


def _short(value, limit=60) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit - 1] + "\u2026"


def parse_arguments(raw: str) -> dict:
    try: arguments = json.loads(raw) if raw.strip() else {}
    except (ValueError, RecursionError): raise ToolError("The arguments were not valid JSON.") from None
    if not isinstance(arguments, dict): raise ToolError("The arguments must be a JSON object.")
    return arguments


def clean_title(value) -> str:
    """A chat name from a model: one line, no control or text-reordering characters, no wrapping quotes."""
    text = "".join(c for c in " ".join(str(value or "").split()) if c.isprintable()).strip(" \"'`*#\u201c\u201d\u2018\u2019")
    if not text: raise ToolError("Give a 'title' of a few words.")
    return text if len(text) <= TITLE_CHARS else text[:TITLE_CHARS].rstrip()


def _need(arguments: dict, name: str, kind=str):
    value = arguments.get(name)
    if not isinstance(value, kind): raise ToolError(f"'{name}' is required.")
    return value


def _question(arguments):
    def line(value, limit):
        if not isinstance(value, str): raise ToolError("Use plain text for the question and choices.")
        text = " ".join(value.split())
        if not text or not text.isprintable() or len(text) > limit:
            raise ToolError(f"Use between 1 and {limit} printable characters.")
        return text

    text = line(arguments.get("question"), 240)
    options = _need(arguments, "options", list)
    if not 2 <= len(options) <= 4: raise ToolError("Give 2 to 4 choices, recommended first.")
    choices = tuple(line(option, 90) for option in options)
    if len(set(option.casefold() for option in choices)) != len(choices):
        raise ToolError("Offer distinct choices.")
    return Outcome("Asked " + _short(text), status="question", question=Question(text, choices))


def _source(arguments: dict, enabled, workspace, *, analyze=False) -> str:
    """The text a utility works on: given directly, or a workspace file if the model may read files."""
    path, text = arguments.get("path"), arguments.get("text")
    if "read_file" in enabled and ("text" in arguments) == ("path" in arguments):
        raise ToolError("Give exactly one source: 'text' or 'path'.")
    if "sheet" in arguments and (not analyze or not isinstance(path, str) or not path.lower().endswith(".xlsx")):
        raise ToolError("Use 'sheet' only with an XLSX path.")
    if "path" in arguments:
        if "read_file" not in enabled: raise ToolError("Reading files is turned off. Pass the text itself as 'text'.")
        if analyze and isinstance(path, str) and path.strip().lower().endswith(".xlsx"):
            return workspace().read(path, csv_sheet=arguments.get("sheet") or "")
        return workspace().read(path)
    if isinstance(text, (dict, list)): text = json.dumps(text, ensure_ascii=False)         # models often send JSON as JSON
    if not isinstance(text, str): raise ToolError("Give the 'text' to work on.")
    if len(text) > 500_000: raise ToolError("That text is too long.")
    return text


def prepare(name: str, raw_arguments: str, enabled, workspace, sees: bool = False, options=None) -> Outcome:
    """Run one call. ``workspace`` is a function returning this chat's Workspace, called only if a file is needed.
    For a rename, the caller applies the validated title on the UI thread.

    Never raises: whatever goes wrong becomes an answer the model can read and react to.
    """
    title = {**WORKSPACE, **UTILITIES, **CHATS, **time_tools.TOOLS}.get(name, (None,))[0]
    if title is None:
        return Outcome(f"Unknown tool {_short(name, 40)}", f"Error: there is no tool named '{_short(name, 40)}'.", "error")
    if name not in enabled:
        return Outcome(f"{title} is turned off", f"Error: the user has not turned on '{name}'.", "error")
    try:
        arguments = parse_arguments(raw_arguments)
        if name in CHATS and name != "rename_chat": return Outcome(title, status="chat", chat_args=arguments)
        if name in time_tools.TOOLS:
            return Outcome(title, status="clock", clock=time_tools.request(name, arguments))
        if name == "ask_user": return _question(arguments)
        if name == "rename_chat":
            return Outcome("Naming chat", status="name", chat_title=clean_title(arguments.get("title")))
        if name == "search":
            body = queries.search(workspace, arguments, "read_file" in enabled)
            return Outcome(f"Searched for “{_short(arguments['query'], 30)}”", body)
        if name == "list_files":
            return Outcome("Listed workspace files", queries.listing(workspace(), arguments))
        if name == "present_files":
            paths = arguments.get("files")
            if not isinstance(paths, list) or not 1 <= len(paths) <= 20:
                raise ToolError("Give 'files' as a list of 1 to 20 workspace paths.")
            folder, files = workspace(), {}
            for item in paths:
                _, entry = folder.presented_file(item)
                files[entry["path"]] = entry
            label = f"Presented {len(files)} files" if len(files) != 1 else "Presented " + _short(next(iter(files)))
            return Outcome(label, "Presented in chat: " + ", ".join(files), presented=tuple(files.values()))
        if name == "read_file":
            path = _need(arguments, "path")
            if path.strip().lower().endswith(PICTURE_SUFFIXES):
                if not sees: raise ToolError("That is a picture, and this model cannot see pictures.")
                if set(arguments) != {"path"}: raise ToolError("For pictures provide only path.")
                shown = workspace().picture(path)[1]
                return Outcome(f"Viewed {_short(shown)}", status="picture", path=shown)
            return Outcome(f"Read {_short(path)}", queries.read_range(workspace(), path, arguments))
        if name == "terminal_command":
            command = terminal.prepare(workspace(), _need(arguments, "command"), _need(arguments, "action"),
                                       _need(arguments, "reason"), options)
            return Outcome(describe(command), status="approval", change=command)
        if name in WRITES:
            path = _need(arguments, "path")
            if name == "create_document": change = workspace().plan_document(path, arguments.get("content"))
            elif name == "create_file": change = workspace().plan_create(path, arguments.get("content"))
            elif name == "edit_file":
                if "edits" in arguments:
                    if "old_text" in arguments or "new_text" in arguments:
                        raise ToolError("Put all replacements inside 'edits'.")
                    change = workspace().plan_edits(path, arguments["edits"])
                else:  # Prior model turns can still contain a single replacement.
                    change = workspace().plan_edit(path, arguments.get("old_text"), arguments.get("new_text"))
            elif name == "create_folder": change = workspace().plan_folder(path)
            else: change = workspace().plan_rename(path, _need(arguments, "new_path"))
            return Outcome(describe(change), status="approval", change=change)
        if name == "calculate":
            result = utilities.calculate(arguments.get("expression"))
            return Outcome(f"Calculated {_short(result)}", result)
        if name == "convert_units":
            result = utilities.convert_units(arguments.get("value"), arguments.get("from_unit"), arguments.get("to_unit"))
            return Outcome(f"Converted {_short(result)}", result)
        if name == "date_math":
            if arguments.get("operation") == "difference" and not arguments.get("other_date"):
                raise ToolError("Give 'other_date' as the second date for difference, e.g. 2026-06-30.")
            result = utilities.date_math(arguments.get("operation"), arguments.get("date"), arguments.get("other_date"),
                                         **{k: arguments[k] for k in ("years", "months", "weeks", "days", "hours", "minutes") if arguments.get(k) is not None})
            return Outcome("Worked out a date", result)
        if name == "random_number":
            result = utilities.random_number(arguments.get("minimum"), arguments.get("maximum"), arguments.get("count", 1),
                                             arguments.get("unique", False), arguments.get("decimals", 0))
            return Outcome(f"Drew {_short(result, 40)}", result)
        text = _source(arguments, enabled, workspace, analyze=name == "analyze_csv")
        where = f" in {_short(arguments['path'], 40)}" if arguments.get("path") else ""
        if name == "count_text": return Outcome(f"Counted text{where}", utilities.count_text(text))
        if name == "format_json": return Outcome(f"Checked JSON{where}", _clip(utilities.format_json(text, arguments.get("indent", 2))))
        source = "sheet" if str(arguments.get("path", "")).lower().endswith(".xlsx") else "CSV"
        return Outcome(f"Analyzed {source}{where}", _clip(utilities.analyze_csv(text, arguments.get("group_by", ""))))
    except (ToolError, WorkspaceError) as error:
        return Outcome(f"{title} failed", f"Error: {error}", "error")
    except Exception as error:                  # a model's odd arguments must never take the app down
        return Outcome(f"{title} failed", f"Error: the tool could not run ({type(error).__name__}).", "error")


def renamed(title, problem):
    return Outcome(f"Renamed chat to “{_short(title)}”",
                   f'The chat is now called "{title}". ' + (problem + " " if problem else "") + "Now answer the user's message.")


def describe(change: Change | terminal.Command) -> str:
    """"edit notes.md", "rename a.txt to b.txt": the change in words, for labels."""
    if change.kind == "command": return "run " + _short(change.command)
    if change.kind == "edit" and len(change.edits) > 1: return f"edit {change.path} ({len(change.edits)} changes)"
    if change.kind == "rename": return f"rename {change.path} to {change.new_path}"
    return f"{'create folder' if change.kind == 'folder' else change.kind} {change.path}"


def apply(change: Change, workspace: Workspace) -> Outcome:
    """Make a change the person approved."""
    try: workspace.apply(change)
    except WorkspaceError as error: return Outcome(f"Could not {describe(change)}", f"Error: {error}", "error")
    if change.kind == "rename": done, result = f"Renamed {change.path} to {change.new_path}", ""
    elif change.kind == "folder": done, result = f"Created folder {change.path}", ""
    else:
        done = f"{'Created' if change.kind == 'create' else 'Edited'} {change.path}"
        if len(change.edits) > 1: done += f" · {len(change.edits)} changes"
        result = f"{done} ({len(change.after):,} bytes)."
    return Outcome(done, result or done + ".")
