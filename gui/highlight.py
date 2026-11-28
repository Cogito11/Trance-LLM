"""Small, dependency-free syntax colouring for the code blocks in chat replies.

This is deliberately *one generic lexer*, not a grammar per language. It colours the things that look the same
almost everywhere (comments, strings, numbers, keywords, function calls, types) and only varies three cheap
things by language: which comment syntax applies, whether keywords are matched case-insensitively (SQL), and a
few extras that are worth having for very common output (JSON keys, diffs, shell flags, HTML tags).

Two rules keep it from making a mess of text that is not really code:

* A block with **no language** gets only the safe colours (strings, numbers, comments). Keyword and function
  colouring would otherwise paint ordinary words in directory trees, program output and prose.
* A block labelled as plain text, output or a log is not coloured at all.

Everything is HTML-escaped here, and the colours come from the theme tokens, so a theme change recolours code too.
"""
from __future__ import annotations

import html
import re
from functools import lru_cache

from .theme import COLORS as C

MAX_HIGHLIGHT = 60_000                     # beyond this the block is shown uncoloured, so a huge paste cannot stall the UI

# --- naming ------------------------------------------------------------------------------------------------------

_NAMES = {
    "python": "Python", "py": "Python", "python3": "Python", "py3": "Python",
    "javascript": "JavaScript", "js": "JavaScript", "node": "JavaScript", "mjs": "JavaScript", "cjs": "JavaScript",
    "typescript": "TypeScript", "ts": "TypeScript", "jsx": "JSX", "tsx": "TSX",
    "bash": "Bash", "sh": "Shell", "shell": "Shell", "zsh": "Zsh", "fish": "Fish", "console": "Terminal",
    "terminal": "Terminal", "shell-session": "Terminal", "shellsession": "Terminal",
    "powershell": "PowerShell", "ps1": "PowerShell", "pwsh": "PowerShell", "bat": "Batch", "cmd": "Batch",
    "json": "JSON", "jsonc": "JSON", "json5": "JSON5", "jsonl": "JSON Lines", "yaml": "YAML", "yml": "YAML",
    "toml": "TOML", "ini": "INI", "cfg": "Config", "conf": "Config", "env": "Env", "properties": "Properties",
    "xml": "XML", "html": "HTML", "htm": "HTML", "svg": "SVG", "css": "CSS", "scss": "SCSS", "sass": "Sass", "less": "Less",
    "sql": "SQL", "mysql": "SQL", "postgresql": "SQL", "postgres": "SQL", "sqlite": "SQL", "plsql": "SQL",
    "c": "C", "h": "C", "cpp": "C++", "c++": "C++", "cc": "C++", "cxx": "C++", "hpp": "C++", "cuda": "CUDA", "cu": "CUDA",
    "csharp": "C#", "cs": "C#", "c#": "C#", "java": "Java", "kotlin": "Kotlin", "kt": "Kotlin", "scala": "Scala",
    "swift": "Swift", "objc": "Objective-C", "objectivec": "Objective-C", "dart": "Dart", "groovy": "Groovy",
    "go": "Go", "golang": "Go", "rust": "Rust", "rs": "Rust", "zig": "Zig", "nim": "Nim", "v": "V",
    "ruby": "Ruby", "rb": "Ruby", "php": "PHP", "perl": "Perl", "pl": "Perl", "lua": "Lua", "r": "R", "julia": "Julia",
    "matlab": "MATLAB", "octave": "Octave", "haskell": "Haskell", "hs": "Haskell", "elixir": "Elixir", "erlang": "Erlang",
    "clojure": "Clojure", "clj": "Clojure", "lisp": "Lisp", "scheme": "Scheme", "racket": "Racket", "ocaml": "OCaml",
    "fsharp": "F#", "fs": "F#", "vb": "Visual Basic", "vba": "VBA", "pascal": "Pascal", "fortran": "Fortran",
    "asm": "Assembly", "assembly": "Assembly", "nasm": "Assembly", "wasm": "WebAssembly", "glsl": "GLSL", "hlsl": "HLSL",
    "dockerfile": "Dockerfile", "docker": "Dockerfile", "makefile": "Makefile", "make": "Makefile", "cmake": "CMake",
    "nginx": "Nginx", "terraform": "Terraform", "tf": "Terraform", "hcl": "HCL", "graphql": "GraphQL", "gql": "GraphQL",
    "proto": "Protobuf", "protobuf": "Protobuf", "regex": "Regex", "diff": "Diff", "patch": "Diff", "git": "Git",
    "markdown": "Markdown", "md": "Markdown", "latex": "LaTeX", "tex": "LaTeX", "csv": "CSV", "tsv": "TSV",
    "text": "Text", "txt": "Text", "plaintext": "Text", "plain": "Text", "output": "Output", "log": "Log", "logs": "Log",
}
_PLAIN = {"text", "txt", "plaintext", "plain", "output", "log", "logs", "markdown", "md", "csv", "tsv", "latex", "tex", "regex", "git"}
_HASH = {"python", "py", "python3", "py3", "bash", "sh", "shell", "zsh", "fish", "console", "terminal", "shell-session", "shellsession",
         "ruby", "rb", "perl", "pl", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "properties", "dockerfile", "docker",
         "makefile", "make", "cmake", "r", "julia", "nginx", "terraform", "tf", "hcl", "powershell", "ps1", "pwsh", "elixir",
         "nim", "php", "proto", "protobuf", "graphql", "gql", "diff", "patch"}
_SLASH = {"javascript", "js", "node", "mjs", "cjs", "typescript", "ts", "jsx", "tsx", "java", "kotlin", "kt", "scala", "swift",
          "go", "golang", "rust", "rs", "zig", "c", "h", "cpp", "c++", "cc", "cxx", "hpp", "cuda", "cu", "csharp", "cs", "c#",
          "dart", "groovy", "objc", "objectivec", "php", "json5", "jsonc", "css", "scss", "less", "glsl", "hlsl", "v", "proto",
          "protobuf", "terraform", "tf", "hcl", "sass", "fsharp", "fs", "wasm"}
_DASH = {"sql", "mysql", "postgresql", "postgres", "sqlite", "plsql", "lua", "haskell", "hs", "elm", "vhdl"}
_SEMI = {"lisp", "scheme", "clojure", "clj", "racket", "asm", "assembly", "nasm", "ini", "wasm"}
_SHELL = {"bash", "sh", "shell", "zsh", "fish", "console", "terminal", "shell-session", "shellsession", "dockerfile", "docker"}
_JSON = {"json", "jsonc", "json5", "jsonl"}
_HTML = {"html", "htm", "xml", "svg"}
_KEYED = {"yaml", "yml", "toml", "ini", "cfg", "conf", "env", "properties"}
_SQL = {"sql", "mysql", "postgresql", "postgres", "sqlite", "plsql"}
_DIFF = {"diff", "patch"}
_BACKTICK = {"javascript", "js", "node", "mjs", "cjs", "typescript", "ts", "jsx", "tsx", "go", "golang", "sql", "mysql", "postgresql",
             "postgres", "sqlite", "kotlin", "kt", "scala", "swift", "dart", "groovy", "php", "perl", "ruby", "rb", "bash", "sh", "shell", "zsh"}


def parse_language(info: str) -> tuple[str, str]:
    """The (key, label) for a fence's info string. ``key`` is lower-case ("" when none was given); ``label`` is what the
    code block's top bar shows ("Code" when no language was given). Handles ```python, ```Python title="x.py",
    ```{.python .numberLines}, ```language-js and ```python:main.py.
    """
    text = (info or "").strip()
    if text.startswith("{"):
        found = re.search(r"\.([\w+#-]+)", text)
        text = found.group(1) if found else ""
    word = re.split(r"[\s,{}]", text, maxsplit=1)[0] if text else ""
    word = re.split(r"[:=]", word, maxsplit=1)[0]
    word = re.sub(r"^(?:language|lang)[-_]", "", word, flags=re.IGNORECASE).strip(".")
    key = word.lower()
    if not key:
        return "", "Code"
    return key, _NAMES.get(key, word if len(word) <= 24 else word[:24] + "\u2026")


# --- vocabulary --------------------------------------------------------------------------------------------------

_KEYWORDS = frozenset("""
abstract as assert async await break case catch class const continue def default defer del delete do elif else enum
except export extends extern final finally fn for from func function global goto if impl implements import in
inline instanceof interface is lambda let loop match module mod mut namespace new nonlocal not of or and override
package pass private protected pub public raise readonly ref return sealed select static struct super switch
template then throw trait try type typedef typeof union unsafe use using var virtual void volatile where while with
yield begin end elsif unless until when fi done esac local
""".split())
_LITERALS = frozenset("true false True False null None nil NULL undefined NaN Infinity this self cls".split())
_TYPES = frozenset("""
int float str bool string char double long short byte void usize isize i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64
dict list set tuple map any object number boolean bytes Array Map Set String Number Boolean Object Promise Vec Option
Result Self size_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t
""".split())
_SQL_WORDS = frozenset("""
select from where group by order having limit offset insert into values update set delete create table alter drop index
view join inner outer left right full cross on as and or not in is null like between exists distinct union all case
when then else end primary key foreign references default unique constraint with returning asc desc count sum avg min max
if begin commit rollback transaction database schema grant revoke
""".split())

_NUMBER = r"\b(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)[a-zA-Z]{0,2}\b"
_IDENT = r"[A-Za-z_$][\w$]*"
_STRING_BASE = r'"""[\s\S]*?(?:"""|\Z)|\'\'\'[\s\S]*?(?:\'\'\'|\Z)|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\''
_STRING_TICK = r"|`(?:\\[\s\S]|[^`\\])*`"
_COMMENTS = {
    "hash": r"#[^\n]*",
    "slash": r"//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)",
    "dash": r"--[^\n]*|/\*[\s\S]*?(?:\*/|\Z)",
    "semi": r";[^\n]*",
    # unknown or unlabelled: "# " and "//" only count as comments where they cannot be something else (#include, #fff, urls)
    "auto": r"(?:(?<=\s)|(?<=^))#(?=\s)[^\n]*|(?<![:\w])//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)",
    "html": r"<!--[\s\S]*?(?:-->|\Z)",
}


def _comment_pattern(key: str) -> str:
    """Which comment syntax applies. Several can: PHP and Terraform accept both ``#`` and ``//``."""
    if key in _HTML: return _COMMENTS["html"]
    parts = [_COMMENTS[name] for name, group in (("hash", _HASH), ("slash", _SLASH), ("dash", _DASH), ("semi", _SEMI)) if key in group]
    return "|".join(parts) if parts else _COMMENTS["auto"]          # unknown or unlabelled: only the unambiguous forms


@lru_cache(maxsize=64)
def _lexer(key: str):
    """The compiled pattern for a language key. The name of the group that matched says what the text is."""
    parts = [f"(?P<comment>{_comment_pattern(key)})"]
    if key in _HTML:
        parts += [r"(?P<tag></?[A-Za-z][\w:.-]*|/?>)", r"(?P<attr>[A-Za-z_:@][\w:.@-]*(?=\s*=))", f"(?P<string>{_STRING_BASE})"]
    else:
        parts.append(f"(?P<string>{_STRING_BASE + (_STRING_TICK if key in _BACKTICK else '')})")
        if key in _KEYED: parts.append(r"(?P<key>(?m:^)[ \t-]*[\w.\-]+(?=[ \t]*[:=]))")
        if key in _SHELL: parts += [r"(?P<flag>(?<![\w-])--?[A-Za-z][\w-]*)", r"(?P<var>\$\{?[A-Za-z_]\w*\}?)", r"(?P<prompt>(?m:^)[ \t]*\$(?= ))"]
        number = (r"#[0-9a-fA-F]{3,8}\b|" if key == "css" else "") + _NUMBER      # css colour literals count as numbers
        parts += [f"(?P<number>{number})", r"(?P<deco>@[A-Za-z_][\w.]*)", f"(?P<ident>{_IDENT})"]
    return re.compile("|".join(parts))


def _colors() -> dict[str, str]:
    return {"keyword": C["important"], "string": C["success"], "number": C["warning"], "comment": C["text_muted"],
            "function": C["info"], "type": C["accent_hi"], "literal": C["warning"], "key": C["info"], "tag": C["important"],
            "attr": C["info"], "flag": C["info"], "var": C["accent_hi"], "prompt": C["text_muted"], "deco": C["accent_hi"]}


def _span(kind: str, text: str, colors: dict[str, str]) -> str:
    extra = ";font-style:italic" if kind == "comment" else ""
    return f'<span style="color:{colors[kind]}{extra}">{html.escape(text, quote=False)}</span>'


_COLON = re.compile(r"\s*:")
_CALL = re.compile(r"[ \t]*\(")
_COMMAND_PREFIX = re.compile(r"\s*(?:\$ )?(?:(?:sudo|time|env|nohup|exec)\s+)*")


def _starts_command(text: str, start: int) -> bool:
    """In shell text: is the word at ``start`` the program being run (the first word of a command)?"""
    line = text.rfind("\n", 0, start) + 1
    before = text[line:start]
    if _COMMAND_PREFIX.fullmatch(before): return True
    return before.rstrip().endswith(("|", "&&", ";", "||", "(", "`"))


def _diff(code: str, colors: dict[str, str]) -> str:
    out = []
    for line in code.split("\n"):
        escaped = html.escape(line, quote=False)
        if line.startswith(("+++", "---", "diff ", "index ")): out.append(f'<span style="color:{C["text_muted"]}">{escaped}</span>')
        elif line.startswith("@@"): out.append(f'<span style="color:{C["info"]}">{escaped}</span>')
        elif line.startswith("+"): out.append(f'<span style="color:{C["success"]}">{escaped}</span>')
        elif line.startswith("-"): out.append(f'<span style="color:{C["danger"]}">{escaped}</span>')
        else: out.append(escaped)
    return "\n".join(out)


def highlight_html(code: str, key: str = "") -> str:
    """The code as HTML for a ``<pre>`` (newlines kept as they are; the caller sets ``white-space:pre-wrap``)."""
    return _highlight(code.expandtabs(4), key, tuple(sorted(_colors().items())))


@lru_cache(maxsize=256)
def _highlight(code: str, key: str, color_items: tuple) -> str:
    colors = dict(color_items)
    if key in _PLAIN or len(code) > MAX_HIGHLIGHT:
        return html.escape(code, quote=False)
    if key in _DIFF:
        return _diff(code, colors)
    light = key == ""                                     # unlabelled: strings, numbers and comments only
    json_like, sql, shell = key in _JSON, key in _SQL, key in _SHELL
    out, last = [], 0
    for match in _lexer(key).finditer(code):
        kind, text = match.lastgroup, match.group()
        if kind == "ident":
            if light: continue
            word = text.lower() if sql else text
            if text in _LITERALS and not sql: kind = "literal"
            elif (word in _SQL_WORDS) if sql else (text in _KEYWORDS): kind = "keyword"
            elif text in _TYPES: kind = "type"
            elif _CALL.match(code, match.end()): kind = "function"
            elif shell and _starts_command(code, match.start()): kind = "function"
            elif text[0].isupper() and len(text) > 1 and not text.isupper() and "_" not in text: kind = "type"
            else: continue
        elif kind == "deco" and light: continue
        elif kind == "string" and json_like and _COLON.match(code, match.end()): kind = "key"
        if match.start() > last: out.append(html.escape(code[last:match.start()], quote=False))
        if kind == "key" and not json_like:
            lead = len(text) - len(text.lstrip(" \t-"))                         # keep the indent and dashes uncoloured
            out.append(html.escape(text[:lead], quote=False)); out.append(_span("key", text[lead:], colors))
        else:
            out.append(_span(kind, text, colors))
        last = match.end()
    out.append(html.escape(code[last:], quote=False))
    return "".join(out)
