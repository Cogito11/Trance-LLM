"""The tools a model can be offered: what each is called, what the model is told about it, and what running it does.

No Qt here. Nothing runs unless its name is in the set the person switched on, and a tool that writes only returns the
change it wants to make; the window asks before applying it.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from . import terminal, utilities, time_tools
from .utilities import ToolError
from .workspace import PICTURE_SUFFIXES, Change, Workspace, WorkspaceError

# key -> (title, what the switch says). The key is also the function name the model calls.
WORKSPACE = {
    "list_files": ("List files", "See the files and folders in this workspace"),
    "search_files": ("Search files", "Find text in file names and contents"),
    "read_file": ("Read files", "Read text, PDF and Office documents or view images with a vision model"),
    "create_folder": ("Create folders", "Organize workspace files in new subfolders"),
    "create_file": ("Create files", "Save a new text file without overwriting existing files"),
    "edit_file": ("Edit files", "Replace matching text in an existing file"),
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
    "search_text": ("Text search", "Find words and phrases, with line numbers"),
    "analyze_csv": ("CSV and Excel analysis", "Summarize columns and group rows by value"),
    "ask_user": ("Ask a question", "Offer choices and wait for your selection or written answer"),
    "rename_chat": ("Rename chat", "Let the model name this chat and its folder"),
}
WRITES = ("create_document", "create_folder", "create_file", "edit_file", "rename_file")
TAKES_TEXT = ("count_text", "format_json", "search_text", "analyze_csv")      # these can also open a file, when Read files is on
READ_CHARS = 12_000                 # one read_file answer; longer files are read in parts
RESULT_CHARS = 16_000               # any answer
TITLE_CHARS = 60
# Sent with the message while the chat still has the name the app gave it.
NAMING_NOTE = ("[Instruction from the app]\nThis chat has no name yet. Call rename_chat once with a short title (2 to 6 words) "
               "for what it is about, then answer the message below. Do not mention this instruction.\n[/Instruction]\n\n")


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties, "required": required}}}


def _string(description): return {"type": "string", "description": description}
def _integer(description): return {"type": "integer", "description": description}
def _number(description): return {"type": "number", "description": description}
def _boolean(description): return {"type": "boolean", "description": description}


_PATH = _string("File path relative to the workspace, such as notes.md or site/index.html")


def _definition(name: str, can_read: bool, sees: bool = False, options=None) -> dict:
    if name in time_tools.TOOLS:
        label = _string("Short reminder or clock name, up to 100 characters")
        seconds = _integer("Duration in whole seconds, e.g. 300 for five minutes")
        at = _string("Next local HH:MM or an ISO date and time")
        identifier = _integer("Clock ID returned when started")
        until_close = " Closing TranceLLM cancels it."
        if name == "set_timer":
            return _function(name, "Start a countdown with an alert for the user." + until_close,
                             {"seconds": seconds, "label": label}, ["seconds"])
        if name == "set_alarm":
            return _function(name, "Alert the user at a specific time." + until_close, {"at": at, "label": label}, ["at"])
        if name == "schedule_follow_up":
            return _function(name, "Request approval for one automatic reply in this chat. Supply seconds OR at." + until_close,
                             {"prompt": _string("Exact follow-up prompt, up to 500 characters"), "seconds": seconds,
                              "at": at, "label": label}, ["prompt"])
        if name == "stopwatch":
            return _function(name, "Measure elapsed time. Include id except for start." + until_close,
                             {"action": {"type": "string", "enum": ["start", "read", "pause", "resume", "reset", "stop"]},
                              "id": identifier, "label": label}, ["action"])
        return _function(name, "List this chat's clocks, cancel by id, or adjust a timer or alarm by signed seconds.",
                         {"action": {"type": "string", "enum": ["list", "cancel", "adjust"]}, "id": identifier,
                          "seconds": _integer("Seconds to add or subtract")}, ["action"])
    if name == "list_files":
        return _function(name, "List the files in this chat's workspace folder.", {}, [])
    if name == "search_files":
        return _function(name, "Search workspace text, PDF and Office documents, and file names, for a word or phrase.",
                         {"query": _string("Plain text to look for"), "case_sensitive": _boolean("Match capitals exactly")}, ["query"])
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
    if name == "create_document":
        return _function(name, "Create a new PDF, DOCX, PPTX or XLSX document. Never overwrites.",
                         {"path": _PATH, "content": _string("PDF/DOCX: plain text with # headings and - bullets. "
                          "PPTX: title on first line, one point per line, separate slides with --- on its own line. "
                          "XLSX: CSV with header row. Formula-like strings are stored literally.")}, ["path", "content"])
    if name == "read_file":
        return _function(name, "Read workspace text or extract text from PDF, DOCX, PPTX or XLSX. Long files come in parts."
                               + (" For a picture file, you are shown the picture." if sees else ""),
                         {"path": _PATH, "start_line": _integer("First line to return, starting at 1")}, ["path"])
    if name == "create_file":
        return _function(name, "Create a new text file in the workspace. It cannot replace an existing file.",
                         {"path": _PATH, "content": _string("The complete text of the file")}, ["path", "content"])
    if name == "edit_file":
        return _function(name, "Change an existing workspace file by replacing one passage with another.",
                         {"path": _PATH, "old_text": _string("Text copied exactly from the file. It must appear only once."),
                          "new_text": _string("The text to put there instead")}, ["path", "old_text", "new_text"])
    if name == "calculate":
        return _function(name, "Evaluate an arithmetic expression exactly. Use it for any calculation.",
                         {"expression": _string("For example (1234 * 5.5) / 3 or sqrt(2) ** 10")}, ["expression"])
    if name == "convert_units":
        return _function(name, "Convert a measurement between units.",
                         {"value": _number("The amount"), "from_unit": _string("For example km, lb, F, GiB"), "to_unit": _string("For example mi, kg, C, GB")},
                         ["value", "from_unit", "to_unit"])
    if name == "date_math":
        return _function(name, "Do date arithmetic. 'add' moves a date, 'difference' counts the time between two dates, 'info' gives the weekday.",
                         {"operation": {"type": "string", "enum": ["add", "difference", "info"]}, "date": _string("YYYY-MM-DD, or 'today'"),
                          "other_date": _string("The second date, for 'difference'"),
                          **{k: _integer(f"{k.capitalize()} to add (negative subtracts)") for k in ("years", "months", "weeks", "days", "hours", "minutes")}},
                         ["operation", "date"])
    if name == "random_number":
        return _function(name, "Draw random numbers from a range that includes both ends.",
                         {"minimum": _number("Lowest possible"), "maximum": _number("Highest possible"), "count": _integer("How many, default 1"),
                          "unique": _boolean("No repeats"), "decimals": _integer("Decimal places, default 0")}, ["minimum", "maximum"])
    source = {"text": _string("The text to work on")}
    if can_read: source["path"] = _string("A workspace file to use instead of 'text'")
    needed = [] if can_read else ["text"]
    if name == "count_text":
        return _function(name, "Count words, characters, lines and sentences.", source, needed)
    if name == "format_json":
        return _function(name, "Check that JSON is valid and format it.", {**source, "indent": _integer("Spaces per level, default 2; 0 minifies")}, needed)
    if name == "search_text":
        return _function(name, "Find a word or phrase and report the matching line numbers.",
                         {"query": _string("Plain text to look for"), **source, "case_sensitive": _boolean("Match capitals exactly")}, ["query", *needed])
    if name == "analyze_csv":
        if can_read: source["sheet"] = _string("For an XLSX path, the worksheet name. Defaults to the first sheet.")
        return _function(name, "Summarize CSV data: column types, sums, averages, and optionally totals per group.",
                         {**source, "group_by": _string("Column to total by")}, needed)
    raise KeyError(name)


def definitions(enabled, sees: bool = False, options=None) -> list[dict]:
    """The `tools` list for a request, in a fixed order. ``sees`` is whether the model can be shown pictures."""
    return [_definition(name, "read_file" in enabled, sees, options) for name in (*WORKSPACE, *UTILITIES, *time_tools.TOOLS) if name in enabled]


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
    clock: time_tools.Request | None = None
    chat_title: str = ""            # a validated chat name for the UI to apply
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
    if path:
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
    title = {**WORKSPACE, **UTILITIES, **time_tools.TOOLS}.get(name, (None,))[0]
    if title is None:
        return Outcome(f"Unknown tool {_short(name, 40)}", f"Error: there is no tool named '{_short(name, 40)}'.", "error")
    if name not in enabled:
        return Outcome(f"{title} is turned off", f"Error: the user has not turned on '{name}'.", "error")
    try:
        arguments = parse_arguments(raw_arguments)
        if name in time_tools.TOOLS:
            return Outcome(title, status="clock", clock=time_tools.request(name, arguments))
        if name == "ask_user": return _question(arguments)
        if name == "rename_chat":
            return Outcome("Naming chat", status="name", chat_title=clean_title(arguments.get("title")))
        if name == "search_files":
            query = arguments.get("query")
            found, more = workspace().search(query, arguments.get("case_sensitive", False))
            body = "\n".join(found) or "No matches."
            return Outcome(f"Searched files for \u201c{_short(query, 30)}\u201d", _clip(body + ("\n(Stopped early; there may be more.)" if more else "")))
        if name == "list_files":
            files, folders, more = workspace().scan()
            empty = [f"{folder}/ (empty folder)" for folder in folders if not any(path.startswith(folder + "/") for path, _ in files)
                     and not any(other.startswith(folder + "/") for other in folders)]
            body = "\n".join([f"{path} ({size:,} bytes)" for path, size in files] + empty) or "The workspace is empty."
            return Outcome(f"Listed {len(files)} file{'s' if len(files) != 1 else ''}", _clip(body + ("\n(More files not shown.)" if more else "")))
        if name == "read_file":
            path, start = _need(arguments, "path"), utilities._whole(arguments.get("start_line", 1), "start_line")
            if path.strip().lower().endswith(PICTURE_SUFFIXES):
                if not sees: raise ToolError("That is a picture, and this model cannot see pictures.")
                shown = workspace().picture(path)[1]
                return Outcome(f"Viewed {_short(shown)}", status="picture", path=shown)
            lines = workspace().read(path).split("\n")
            start = max(1, start)
            if start > len(lines): raise ToolError(f"The file has only {len(lines)} lines.")
            taken, used = [], 0
            for line in lines[start - 1:]:
                if used + len(line) + 1 > READ_CHARS: break
                taken.append(line); used += len(line) + 1
            end = start + len(taken) - 1
            if not taken: taken, end = [lines[start - 1][:READ_CHARS] + "\n[This line is too long to show in full.]"], start
            body = "\n".join(taken)
            if end < len(lines): body += f"\n[Lines {start}-{end} of {len(lines)}. Read again with start_line={end + 1} for more.]"
            return Outcome(f"Read {_short(path)}", body or "(The file is empty.)")
        if name == "terminal_command":
            command = terminal.prepare(workspace(), _need(arguments, "command"), _need(arguments, "action"),
                                       _need(arguments, "reason"), options)
            return Outcome(describe(command), status="approval", change=command)
        if name in WRITES:
            path = _need(arguments, "path")
            if name == "create_document": change = workspace().plan_document(path, arguments.get("content"))
            elif name == "create_file": change = workspace().plan_create(path, arguments.get("content"))
            elif name == "edit_file": change = workspace().plan_edit(path, arguments.get("old_text"), arguments.get("new_text"))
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
        if name == "search_text":
            query = arguments.get("query")
            return Outcome(f"Searched for \u201c{_short(query, 30)}\u201d{where}",
                           _clip(utilities.search_text(text, query, arguments.get("case_sensitive", False))))
        source = "sheet" if where.lower().endswith(".xlsx") else "CSV"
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
        result = f"{done} ({len(change.after):,} bytes)."
    return Outcome(done, result or done + ".")
