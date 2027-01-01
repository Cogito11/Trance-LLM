"""Small, dependency-free syntax colouring for the code blocks in chat replies.

This is *one* lexer driven by per-language tables, not a grammar per language. It colours what a reader scans for
(comments, strings, numbers, keywords, built-in names, function calls, types) and each language says which words,
comment forms and string forms are its own, so that a word which is a keyword in one language stays plain in another.

Two rules keep it from making a mess of text that is not really code:

* A block with **no language** gets only the safe colours (strings, numbers, comments). Keyword and function
  colouring would otherwise paint ordinary words in directory trees, program output and prose.
* A block labelled as plain text, output or a log is not coloured at all.

A language that is not in the tables gets a general list of common keywords. Everything is HTML-escaped here, and the
colours come from the theme tokens, so a theme change recolours code too.
"""
from __future__ import annotations

import html
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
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
    "proto": "Protobuf", "protobuf": "Protobuf", "regex": "Regex", "mm": "Objective-C++", "metal": "Metal", "sol": "Solidity", "solidity": "Solidity",
    "verilog": "Verilog", "systemverilog": "SystemVerilog", "sv": "SystemVerilog", "vhdl": "VHDL", "vhd": "VHDL", "elm": "Elm", "vue": "Vue",
    "svelte": "Svelte", "coffee": "CoffeeScript", "coffeescript": "CoffeeScript", "tcl": "Tcl", "crystal": "Crystal", "cr": "Crystal", "d": "D",
    "cobol": "COBOL", "cbl": "COBOL", "ada": "Ada", "adb": "Ada", "prolog": "Prolog", "apex": "Apex", "ahk": "AutoHotkey", "awk": "AWK",
    "sed": "sed", "vim": "Vim script", "gradle": "Gradle", "jinja": "Jinja", "jinja2": "Jinja", "diff": "Diff", "patch": "Diff", "git": "Git",
    "markdown": "Markdown", "md": "Markdown", "latex": "LaTeX", "tex": "LaTeX", "csv": "CSV", "tsv": "TSV",
    "text": "Text", "txt": "Text", "plaintext": "Text", "plain": "Text", "output": "Output", "log": "Log", "logs": "Log",
}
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

def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


@dataclass(frozen=True)
class Language:
    keywords: frozenset = frozenset()
    types: frozenset = frozenset()
    builtins: frozenset = frozenset()                # names every program in the language can use; coloured like calls
    literals: frozenset = frozenset()
    comments: tuple = ()                             # names of entries in _COMMENTS
    strings: tuple = ("double", "single")            # names of entries in _STRINGS
    extras: tuple = ()                               # names of entries in _EXTRAS
    ignore_case: bool = False                        # words match in any case (SQL, Pascal, ...)
    ident: str = r"[A-Za-z_$][\w$]*"
    capitals: bool = True                            # a CapitalisedWord is a type


_COMMENTS = {
    "hash": r"#[^\n]*",
    "slash": r"//[^\n]*", "block": r"/\*[\s\S]*?(?:\*/|\Z)",
    "dash": r"--[^\n]*",
    "semi": r";[^\n]*",
    "percent": r"%[^\n]*",
    "bang": r"![^\n]*",
    "quote": r"'[^\n]*",
    "ml": r"\(\*[\s\S]*?(?:\*\)|\Z)",                                    # (* OCaml, F#, Pascal *)
    "braces": r"\{[^}]*+(?:\}|\Z)",                                       # { Pascal }
    "haskell": r"\{-[\s\S]*?(?:-\}|\Z)",
    "lua": r"--\[\[[\s\S]*?(?:\]\]|\Z)",
    "powershell": r"<#[\s\S]*?(?:#>|\Z)",
    "julia": r"#=[\s\S]*?(?:=#|\Z)",
    "batch": r"(?m:^)[ \t]*(?:@?[Rr][Ee][Mm]\b|::)[^\n]*",
    "vim": r'(?m:^)[ \t]*"[^\n]*',
    "cobol": r"\*>[^\n]*",
    "jinja": r"\{#[\s\S]*?(?:#\}|\Z)",
    # unknown or unlabelled: "# " and "//" only count as comments where they cannot be something else (#include, #fff, urls)
    "auto": r"(?:(?<=\s)|(?<=^))#(?=\s)[^\n]*|(?<![:\w])//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)",
    "html": r"<!--[\s\S]*?(?:-->|\Z)",
}
_STRINGS = {
    "triple": r'"""[\s\S]*?(?:"""|\Z)|' + r"\'\'\'[\s\S]*?(?:\'\'\'|\Z)",
    "double": r'"(?:\\.|[^"\\\n])*"',
    "single": r"'(?:\\.|[^'\\\n])*'",
    "char": r"'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^'\\\n])'",            # one character: lifetimes and primes stay plain
    "backtick": r"`(?:\\[\s\S]|[^`\\])*`",
    "raw": r'(?<![\w])(?:[rR]#*+"[\s\S]*?(?:"#*|\Z)|@"(?:""|[^"])*+(?:"|\Z))',                        # Rust r"..", C# @".."
    "prefixed": r'(?<![\w])[rRbBfFuU]{1,2}(?:"""[\s\S]*?(?:"""|\Z)|' + r"\'\'\'[\s\S]*?(?:\'\'\'|\Z)" + r'|"(?:\\.|[^"\\\n])*"|' + r"'(?:\\.|[^'\\\n])*')",
    "doubled": r'"(?:""|[^"\n])*"',                                                   # VB and SQL double a quote to escape it
    "doubled_single": r"'(?:''|[^'])*'",
    "longbracket": r"\[\[[\s\S]*?(?:\]\]|\Z)",
}
_EXTRAS = {
    "decorator": ("deco", r"@[A-Za-z_][\w.]*"),
    "preprocessor": ("keyword", r"(?m:^)[ \t]*#[ \t]*(?:include|define|undef|ifdef|ifndef|if|elif|else|endif|pragma|error|warning|import|region|endregion)\b"),
    "include": ("string", r"(?<=include )<[^>\n]+>|(?<=include)<[^>\n]+>"),
    "key": ("key", r"(?m:^)[ \t-]*[\w.\-]+(?=[ \t]*[:=])"),
    "section": ("tag", r"(?m:^)[ \t]*+\[\[?[^\]\n]{1,200}\]\]?[ \t]*+(?=(?m:$)|[#;])"),
    "flag": ("flag", r"(?<![\w-])--?[A-Za-z][\w-]*"),
    "variable": ("var", r"\$\{[^}\n]{0,200}\}|\$[A-Za-z_]\w*|\$[0-9@#?*!$-]"),
    "batch_variable": ("var", r"%%?~?[A-Za-z0-9_]+%?|![A-Za-z_]\w*!"),
    "prompt": ("prompt", r"(?m:^)[ \t]*\$(?= )"),
    "symbol": ("literal", r"(?<![\w:]):[A-Za-z_]\w*[?!]?"),
    "instance": ("var", r"@@?[A-Za-z_]\w*"),
    "lifetime": ("type", r"'[a-z_]\w*\b(?!')"),
    "macro": ("function", r"\b[A-Za-z_]\w*!(?=\s*[\(\[\{])"),
    "cmdlet": ("function", r"\b[A-Z][a-z]+-[A-Z]\w*\b"),
    "parameter": ("flag", r"(?<![\w-])-[A-Za-z]\w*"),
    "css_property": ("key", r"(?<![\w-])-{0,2}[a-zA-Z][\w-]{0,60}+(?=\s*:[^\n{;}]{0,200}(?:;|\}|$))"),
    "at_rule": ("keyword", r"@[a-zA-Z-]+"),
    "css_color": ("number", r"#[0-9a-fA-F]{3,8}\b"),
    "css_selector": ("type", r"(?<![\w-])[.#][A-Za-z_-][\w-]{0,60}+(?=[^;{}\n]{0,200}\{)"),
    "css_number": ("number", r"(?<![\w-])-?\d*\.?\d+(?:px|em|rem|%|vh|vw|vmin|vmax|pt|s|ms|deg|fr|ch)?(?![\w-])"),
    "directive": ("keyword", r"(?m:^)[ \t]*\.[A-Za-z_]\w*"),
    "label": ("function", r"(?m:^)[ \t]*[A-Za-z_.$][\w.$]*:"),
    "jinja_tag": ("keyword", r"\{%-?|-?%\}|\{\{-?|-?\}\}"),
}

_C_TYPES = """int float double char short long void signed unsigned bool size_t ssize_t ptrdiff_t wchar_t char8_t char16_t char32_t
    uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t uintptr_t intptr_t FILE"""
_C_WORDS = """auto break case const continue default do else enum extern for goto if inline register restrict return sizeof static struct switch
    typedef union volatile while _Alignas _Alignof _Atomic _Bool _Generic _Noreturn _Static_assert _Thread_local"""
_CPP_WORDS = _C_WORDS + """ alignas alignof and and_eq asm bitand bitor catch class co_await co_return co_yield compl concept consteval constexpr
    constinit const_cast decltype delete dynamic_cast explicit export final friend mutable namespace new noexcept not not_eq operator or or_eq
    override private protected public reinterpret_cast requires static_assert static_cast template thread_local throw try typeid typename
    using virtual xor xor_eq import module"""
_CPP_TYPES = _C_TYPES + """ string wstring string_view vector array map unordered_map set unordered_set deque list pair tuple optional variant
    shared_ptr unique_ptr weak_ptr function thread mutex span std"""
_JS_WORDS = """async await break case catch class const continue debugger default delete do else export extends finally for from function get
    if import in instanceof let new of return set static super switch throw try typeof var void while with yield as"""
_JS_BUILTINS = """console window document Math JSON Object Array String Number Boolean Promise Date RegExp Map Set WeakMap WeakSet Symbol
    Proxy Reflect Intl Error TypeError RangeError SyntaxError parseInt parseFloat isNaN isFinite encodeURIComponent decodeURIComponent
    setTimeout setInterval clearTimeout clearInterval fetch require module exports process Buffer localStorage sessionStorage navigator
    globalThis structuredClone queueMicrotask"""
_JAVA_WORDS = """abstract assert break case catch class const continue default do else enum extends final finally for goto if implements import
    instanceof interface native new package private protected public return static strictfp super switch synchronized throw throws transient
    try volatile while var record sealed permits yield non-sealed module requires exports opens provides uses"""
_SQL_WORDS = """select from where group by order having limit offset insert into values update set delete create table alter drop index view
    join inner outer left right full cross natural on using as and or not in is like ilike between exists distinct union intersect except all
    any some case when then else end primary key foreign references default unique constraint check with recursive returning asc desc nulls
    first last if begin commit rollback savepoint transaction database schema grant revoke trigger procedure function returns declare cursor
    fetch open close for each row before after instead of loop while return language temporary temp replace truncate explain analyze vacuum
    pragma partition over window rows range unbounded preceding following current conflict do nothing lateral pivot top"""
_SHELL_WORDS = """if then else elif fi for while until do done case esac in function select time coproc return exit break continue local
    export readonly declare typeset unset shift trap source eval exec set"""
_SHELL_BUILTINS = """echo printf cd pwd ls cat grep sed awk find xargs sort uniq head tail cut tr wc mkdir rmdir rm cp mv ln touch chmod chown
    tar zip unzip curl wget ssh scp rsync git sudo apt apt-get yum dnf brew pacman pip pip3 python python3 node npm npx yarn pnpm docker
    kubectl make cmake gcc g++ clang cargo go java javac read test kill ps top df du env which man less more tee diff patch systemctl
    journalctl service alias history jobs wait sleep date whoami uname"""
_GENERAL = Language(
    keywords=_words("""abstract as assert async await break case catch class const continue def default defer del delete do elif else end enum
        except export extends extern final finally fn for from func function global goto if impl implements import in inline instanceof
        interface is lambda let loop match module mod mut namespace new nonlocal not of or and override package pass private protected pub
        public raise readonly ref return sealed select static struct super switch template then throw trait try type typedef typeof union
        unsafe use using var virtual void volatile where while with yield begin elsif unless until when fi done esac local"""),
    types=_words("int float str bool string char double long short byte void number boolean object"),
    literals=_words("true false True False null None nil NULL undefined NaN Infinity this self"),
    comments=("auto",), extras=("decorator",))


def _language(keywords="", types="", builtins="", literals="true false", comments=("slash", "block"), strings=("double", "single"),
              extras=(), **options) -> Language:
    return Language(_words(keywords), _words(types), _words(builtins), _words(literals), comments, strings, extras, **options)


def _build() -> dict[str, Language]:
    table: dict[str, Language] = {}

    def add(keys: str, language: Language):
        for key in keys.split(): table[key] = language

    add("python py python3 py3", _language(
        """and as assert async await break case class continue def del elif else except finally for from global if import in is lambda match
           nonlocal not or pass raise return try type while with yield""",
        "int float complex str bytes bytearray bool list dict set frozenset tuple object type range slice memoryview Any Optional Union Callable Iterable Iterator Sequence Mapping",
        """abs aiter all anext any ascii bin breakpoint callable chr classmethod compile delattr dir divmod enumerate eval exec filter format
           getattr globals hasattr hash help hex id input isinstance issubclass iter len locals map max min next oct open ord pow print
           property repr reversed round setattr sorted staticmethod sum super vars zip __import__ __name__ __init__ __main__
           Exception ValueError TypeError KeyError IndexError AttributeError RuntimeError OSError StopIteration ImportError FileNotFoundError""",
        "True False None self cls NotImplemented Ellipsis", ("hash",), ("prefixed", "triple", "double", "single"), ("decorator",)))
    js = dict(literals="true false null undefined NaN Infinity this", strings=("double", "single", "backtick"), extras=("decorator",))
    add("javascript js node mjs cjs jsx", _language(_JS_WORDS, "", _JS_BUILTINS, **js))
    add("typescript ts tsx", _language(
        _JS_WORDS + " abstract declare enum implements interface is keyof infer namespace module private protected public readonly type satisfies override asserts unique",
        "string number boolean bigint symbol any unknown never void object Record Partial Required Readonly Pick Omit Exclude Extract ReturnType Parameters Awaited",
        _JS_BUILTINS, **js))
    add("vue svelte", _language(_JS_WORDS, "", _JS_BUILTINS, "true false null undefined this", ("html", "slash", "block"), ("double", "single", "backtick")))
    add("java", _language(_JAVA_WORDS, "int long short byte float double boolean char void String Integer Long Double Float Boolean Character Object List Map Set ArrayList HashMap HashSet Optional Stream",
                          "System Math Thread Arrays Collections Objects", "true false null this", strings=("triple", "double", "single"), extras=("decorator",)))
    add("apex", _language(_JAVA_WORDS + " trigger on insert update delete upsert undelete global without sharing", "Integer String Boolean Id SObject List Map Set",
                          literals="true false null this", extras=("decorator",), ignore_case=True))
    add("groovy gradle", _language(_JAVA_WORDS + " def in trait as", "int long boolean String List Map", "println task dependencies plugins repositories apply",
                                   "true false null this it", strings=("triple", "double", "single"), extras=("decorator", "variable")))
    add("kotlin kt", _language(
        """abstract actual annotation as break by catch class companion const constructor continue crossinline data do else enum expect external
           final finally for fun get if import in infix init inline inner interface internal is lateinit noinline object open operator out override
           package private protected public reified return sealed set super suspend tailrec throw try typealias val value var vararg when where while""",
        "Int Long Short Byte Float Double Boolean Char String Unit Any Nothing List MutableList Map MutableMap Set Array Pair Sequence",
        "println print listOf mapOf setOf mutableListOf arrayOf require check error let run apply also", "true false null this it", strings=("triple", "double", "single"), extras=("decorator",)))
    add("scala", _language(
        """abstract case catch class def do else enum export extends final finally for given if implicit import lazy match new object override
           package private protected return sealed then throw trait try type val var while with yield using extension""",
        "Int Long Float Double Boolean Char String Unit Any AnyRef Nothing Option Some List Seq Map Set Vector Future Either",
        "println print require assert", "true false null this None Nil", strings=("triple", "double", "char"), extras=("decorator",)))
    add("swift", _language(
        """actor any as associatedtype async await break case catch class continue convenience default defer deinit do dynamic else enum extension
           fallthrough fileprivate final for func guard if import in indirect init inout internal is lazy let mutating nonisolated nonmutating open
           operator optional override postfix precedencegroup prefix private protocol public repeat required rethrows return some static struct
           subscript super switch throw throws try typealias unowned var weak where while willSet didSet get set""",
        "Int Int8 Int16 Int32 Int64 UInt Float Double Bool String Character Array Dictionary Set Optional Result Void Any AnyObject Self",
        "print debugPrint assert precondition fatalError min max abs zip stride", "true false nil self", strings=("triple", "double"), extras=("decorator",)))
    add("c h", _language(_C_WORDS, _C_TYPES, "printf scanf fprintf sprintf snprintf malloc calloc realloc free memcpy memset memmove strlen strcpy strncpy strcmp fopen fclose fread fwrite exit assert",
                         "true false NULL EOF stdin stdout stderr", extras=("preprocessor", "include"), capitals=False))
    add("cpp c++ cc cxx hpp ino arduino", _language(_CPP_WORDS, _CPP_TYPES, "cout cin cerr endl printf move forward make_shared make_unique sort find",
                                                    "true false nullptr NULL this", strings=("raw", "double", "single"), extras=("preprocessor", "include")))
    add("cuda cu metal", _language(_CPP_WORDS + " __global__ __device__ __host__ __shared__ __constant__ __restrict__ __launch_bounds__ kernel device threadgroup constant",
                                   _CPP_TYPES + " float2 float3 float4 int2 int3 int4 dim3 half cudaError_t __m128 __m256 __half",
                                   "cudaMalloc cudaFree cudaMemcpy cudaDeviceSynchronize cudaGetLastError atomicAdd threadIdx blockIdx blockDim gridDim __syncthreads",
                                   "true false nullptr NULL this", extras=("preprocessor", "include")))
    add("objc objectivec mm", _language(_CPP_WORDS + " in out id instancetype nonatomic atomic strong weak copy assign readonly readwrite",
                                        _C_TYPES + " BOOL NSString NSArray NSDictionary NSNumber NSObject NSInteger NSUInteger CGFloat", "NSLog alloc init",
                                        "YES NO nil NULL true false self super", extras=("preprocessor", "include", "decorator")))
    add("csharp cs c#", _language(
        """abstract as async await base break case catch checked class const continue default delegate do else enum event explicit extern finally
           fixed for foreach get goto if implicit in init interface internal is lock namespace new operator out override params partial private
           protected public readonly record ref required return sealed set sizeof stackalloc static struct switch throw try typeof unchecked
           unsafe using virtual volatile when where while with yield global var""",
        "bool byte sbyte char decimal double float int uint nint long ulong short ushort object string void dynamic Task List Dictionary IEnumerable Action Func",
        "Console Math String Convert DateTime Guid Enumerable", "true false null this value", strings=("raw", "triple", "double", "single"), extras=("preprocessor",)))
    add("d", _language(_C_WORDS + " alias class delegate foreach import mixin module pure nothrow immutable shared template unittest version scope", _C_TYPES + " string ubyte uint ulong",
                       "writeln writefln", "true false null this", strings=("double", "char", "backtick")))
    add("dart", _language(
        """abstract as assert async await base break case catch class const continue covariant default deferred do else enum export extends extension
           external factory final finally for get hide if implements import in interface is late library mixin new on operator part required
           rethrow return sealed set show static super switch sync throw try typedef var when while with yield""",
        "int double num bool String List Map Set Future Stream Object dynamic void Widget", "print setState runApp", "true false null this",
        strings=("triple", "double", "single"), extras=("decorator",)))
    add("go golang", _language(
        "break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var",
        "bool byte rune int int8 int16 int32 int64 uint uint8 uint16 uint32 uint64 uintptr float32 float64 complex64 complex128 string error any comparable",
        "append cap clear close complex copy delete imag len make max min new panic print println real recover fmt", "true false nil iota",
        strings=("double", "char", "backtick")))
    add("rust rs", _language(
        """as async await break const continue crate dyn else enum extern fn for if impl in let loop match mod move mut pub ref return static struct
           super trait type union unsafe use where while yield macro_rules""",
        "i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f32 f64 bool char str String Vec Option Result Box Rc Arc Cell RefCell HashMap HashSet Self",
        "println print format vec panic assert", "true false self Some None Ok Err", strings=("raw", "double", "char"), extras=("macro", "lifetime")))
    add("zig", _language(
        """addrspace align allowzero and anyframe anytype asm async await break callconv catch comptime const continue defer else enum errdefer error
           export extern fn for if inline linksection noalias noinline nosuspend or orelse packed pub resume return struct suspend switch
           test threadlocal try union unreachable usingnamespace var volatile while""",
        "i8 i16 i32 i64 i128 isize u8 u16 u32 u64 u128 usize f16 f32 f64 f128 bool void type anyerror noreturn comptime_int comptime_float",
        "std", "true false null undefined", ("slash",), ("double", "char"), ("decorator",)))
    add("nim", _language(
        """addr and as asm bind block break case cast concept const continue converter defer discard distinct div do elif else end enum except
           export finally for from func if import in include interface is isnot iterator let macro method mixin mod not notin object of or out
           proc ptr raise ref return shl shr static template try tuple type using var when while xor yield""",
        "int int8 int16 int32 int64 uint float float32 float64 bool char string seq array set cstring", "echo len add", "true false nil result",
        ("hash",), ("triple", "double", "char")))
    add("solidity sol", _language(
        """abstract anonymous as assembly break catch constant constructor continue contract delete do else emit enum error event external fallback
           for function if immutable import indexed interface internal is library mapping memory modifier new override payable pragma private
           public pure receive return returns storage struct throw try type unchecked using view virtual while calldata""",
        "address bool string bytes bytes32 int int256 uint uint8 uint256", "require assert revert msg block tx keccak256", "true false this wei gwei ether"))
    add("php", _language(
        """abstract and array as break callable case catch class clone const continue declare default do echo else elseif empty enddeclare endfor
           endforeach endif endswitch endwhile enum extends final finally fn for foreach function global goto if implements include include_once
           instanceof insteadof interface isset list match namespace new or print private protected public readonly require require_once return
           static switch throw trait try unset use var while xor yield""",
        "int float string bool array object void mixed iterable never", "strlen count explode implode array_map array_filter in_array var_dump json_encode json_decode preg_match",
        "true false null TRUE FALSE NULL this self parent", ("hash", "slash", "block"), extras=("variable",)))
    ruby = """alias and begin break case class def defined do else elsif end ensure for if in module next not or redo rescue retry return super
        then undef unless until when while yield require require_relative include extend attr_reader attr_writer attr_accessor private protected public"""
    add("ruby rb", _language(ruby, "", "puts print p raise lambda proc loop format sprintf gets", "true false nil self", ("hash",),
                             ("double", "single", "backtick"), ("symbol", "instance")))
    add("crystal cr", _language(ruby + " abstract annotation enum fun lib macro struct", "Int32 Int64 Float64 String Bool Array Hash Nil", "puts print",
                                "true false nil self", ("hash",), ("double", "char"), ("symbol", "instance")))
    add("elixir ex exs", _language(
        """after alias and case catch cond def defcallback defdelegate defexception defguard defimpl defmacro defmodule defoverridable defp defprotocol
           defstruct do else end fn for if import in not or quote raise receive require rescue try unless unquote use when with""",
        "", "IO Enum Map List String Kernel Process GenServer Agent Task", "true false nil", ("hash",), ("triple", "double", "single"), ("symbol", "decorator")))
    add("erlang erl", _language(
        "after and andalso band begin bnot bor bsl bsr bxor case catch cond div end fun if let not of or orelse receive rem try when xor",
        "", "lists io maps spawn self", "true false ok error undefined", ("percent",)))
    add("perl pl pm", _language(
        "bless chomp chop die do else elsif eq for foreach given gt if last le local lt my ne next no our package print printf redo require return say sub unless until use when while",
        "", "open close push pop shift unshift keys values each grep map sort join split sprintf length defined exists delete ref scalar", "undef",
        ("hash",), ("double", "single", "backtick"), ("variable",)))
    add("lua", _language("and break do else elseif end for function goto if in local not or repeat return then until while",
                         "", "print pairs ipairs type tostring tonumber require pcall error assert select setmetatable getmetatable table string math io os coroutine",
                         "true false nil self", ("lua", "dash"), ("double", "single", "longbracket")))
    add("r", _language("if else for in while repeat break next function return", "",
                       "c list vector matrix data.frame factor length names paste paste0 print cat library require seq rep sapply lapply apply mean median sum sd plot ggplot aes",
                       "TRUE FALSE NULL NA NaN Inf T F", ("hash",), ident=r"[A-Za-z_.][\w.]*", capitals=False))
    add("julia jl", _language(
        """abstract baremodule begin break catch const continue do else elseif end export finally for function global if import in isa let local
           macro module mutable primitive quote return struct try type using where while""",
        "Int Int8 Int16 Int32 Int64 UInt Float16 Float32 Float64 Bool Char String Vector Matrix Array Dict Set Tuple Any Nothing Symbol",
        "println print push! pop! length size zeros ones rand map filter reduce sum", "true false nothing missing", ("julia", "hash"), ("triple", "double", "char"), ("symbol", "decorator")))
    add("matlab octave", _language(
        "break case catch classdef continue else elseif end for function global if methods otherwise parfor persistent properties return spmd switch try while",
        "double single int8 int16 int32 int64 uint8 logical char cell struct", "disp fprintf sprintf zeros ones size length numel plot figure linspace rand sum mean max min",
        "true false pi Inf NaN", ("percent",), ("double", "char"), capitals=False))
    add("haskell hs elm", _language(
        "as case class data default deriving do else family forall foreign hiding if import in infix infixl infixr instance let module newtype of qualified then type where port alias exposing",
        "Int Integer Float Double Bool Char String Maybe Either IO List", "map filter foldr foldl show print putStrLn getLine return pure mapM_ concat length head tail",
        "True False Nothing Just Left Right", ("haskell", "dash"), ("double", "char"), ident=r"[A-Za-z_][\w']*"))
    add("ocaml ml mli", _language(
        """and as assert begin class constraint do done downto else end exception external for fun function functor if in include inherit initializer
           lazy let match method module mutable new nonrec object of open or private rec sig struct then to try type val virtual when while with""",
        "int float bool char string unit list array option result", "print_endline print_string printf List Array String Hashtbl failwith raise",
        "true false None Some", ("ml",), ("double", "char"), ident=r"[A-Za-z_][\w']*"))
    add("fsharp fs f#", _language(
        """abstract and as assert base begin class default delegate do done downcast downto elif else end exception extern finally fixed for fun
           function global if in inherit inline interface internal lazy let match member module mutable namespace new not of open or override
           private public rec return select static struct then to try type upcast use val void when while with yield async""",
        "int float bool char string unit list array option seq Map Set", "printfn printf sprintf failwith List Seq Array", "true false null None Some",
        ("ml", "slash"), ("triple", "double", "char"), ident=r"[A-Za-z_][\w']*"))
    lisp_ident = r"[A-Za-z_*+!?<>=/-][\w*+!?<>=/.-]*"
    add("lisp elisp", _language("defun defvar defparameter defconstant defmacro defstruct defclass lambda let let* if cond when unless case loop do dolist dotimes progn setf setq quote function return",
                                "", "car cdr cons list append mapcar apply funcall format print eq equal not and or", "t nil", ("semi",), ("double",), ident=lisp_ident, capitals=False))
    add("scheme racket", _language("define define-syntax define-struct lambda let let* letrec if cond case when unless begin do set! quote quasiquote unquote require provide struct match",
                                   "", "car cdr cons list map filter foldl foldr apply display newline eq? equal? not and or", "#t #f null empty", ("semi",), ("double",), ident=lisp_ident, capitals=False))
    add("clojure clj cljs edn", _language("def defn defn- defmacro defprotocol defrecord deftype defmulti defmethod fn let if if-let when when-let cond condp case do loop recur for doseq dotimes try catch finally throw ns require import quote var",
                                          "", "map filter reduce apply assoc dissoc get conj cons first rest seq vec hash-map println str atom swap! reset!",
                                          "true false nil", ("semi",), ("double",), ("symbol",), ident=lisp_ident, capitals=False))
    add("prolog", _language("is mod not dynamic discontiguous module use_module", "", "write writeln nl assert asserta assertz retract findall member append length",
                            "true false fail", ("percent", "block")))
    add("tcl", _language("after break catch continue else elseif error eval exec for foreach if incr lappend lindex list llength package proc return set switch unset uplevel upvar while",
                         "", "puts gets expr string array dict format open close", "true false", ("hash",), ("double",), ("variable",)))
    add("ada adb ads", _language("abort abs abstract accept access aliased all and array at begin body case constant declare delay delta digits do else elsif end entry exception exit for function generic goto if in interface is limited loop mod new not null of or others out overriding package pragma private procedure protected raise range record rem renames requeue return reverse select separate some subtype synchronized tagged task terminate then type until use when while with xor",
                                 "Integer Natural Positive Float Boolean Character String", "Put Put_Line Get", "True False", ("dash",), ("doubled", "char"), ignore_case=True))
    add("pascal delphi pas", _language("and array as asm begin case class const constructor destructor div do downto else end except file finally for function goto if implementation in inherited interface is label mod nil not object of on or out packed procedure program property raise record repeat set shl shr string then to try type unit until uses var while with xor",
                                       "integer real boolean char byte word longint double single cardinal", "writeln write readln read length inc dec", "true false nil",
                                       ("slash", "ml", "braces"), ("doubled_single",), ignore_case=True))
    add("fortran f90 f95 f03", _language("allocatable allocate call case contains cycle deallocate dimension do else elseif end enddo endif exit function if implicit in inout intent interface module none out parameter pointer print program read recursive result return save select stop subroutine target then type use where while write",
                                         "integer real complex logical character double precision", "abs sqrt sin cos exp log sum size mod max min", ".true. .false.",
                                         ("bang",), ("doubled", "doubled_single"), ignore_case=True, capitals=False))
    add("cobol cbl", _language("accept add call close compute continue data delete display divide division else end end-if end-perform evaluate exit identification environment procedure section if initialize inspect into move multiply open perform pic picture program-id read rewrite search set sort start stop string subtract until value when working-storage write run to from giving by thru using",
                               "", "", "zero zeros space spaces", ("cobol",), ("doubled", "doubled_single"), ignore_case=True, ident=r"[A-Za-z][\w-]*", capitals=False))
    add("vb vba vbnet vbscript", _language("addhandler and andalso as byref byval call case catch class const dim do each else elseif end enum exit finally for friend function get goto handles if implements imports in inherits interface is isnot let lib loop me mod module namespace new next not of on option or orelse overrides private property protected public readonly redim return select set shared static step structure sub then throw to try until wend while with",
                                           "boolean byte char date decimal double integer long object short single string variant", "msgbox inputbox len mid left right instr split join ubound lbound cstr cint debug print",
                                           "true false nothing", ("quote",), ("doubled",), ignore_case=True))
    add("sql mysql postgresql postgres sqlite plsql tsql", _language(
        _SQL_WORDS, "int integer smallint bigint tinyint decimal numeric real float double precision char varchar nvarchar text blob boolean date time timestamp datetime interval json jsonb uuid serial",
        "count sum avg min max coalesce nullif cast convert concat substring length lower upper trim round abs now current_date current_timestamp date_trunc extract row_number rank dense_rank lag lead",
        "true false null", ("dash", "block"), ("doubled_single", "double", "backtick"), ignore_case=True, capitals=False))
    shell = _language(_SHELL_WORDS, "", _SHELL_BUILTINS, "true false", ("hash",), ("double", "single", "backtick"), ("flag", "variable", "prompt"), capitals=False,
                      ident=r"[A-Za-z_][\w+-]*")
    add("bash sh shell zsh fish console terminal shell-session shellsession", shell)
    add("awk", _language("BEGIN END break continue delete do else exit for function getline if in next return while", "", "print printf split sub gsub length substr index match sprintf toupper tolower",
                         "NR NF FS OFS RS ORS FILENAME", ("hash",), ("double", "single"), ("variable",), capitals=False))
    add("sed", _language("", comments=("hash",)))
    add("powershell ps1 pwsh", _language("begin break catch class continue data do dynamicparam else elseif end enum exit filter finally for foreach from function if in param process return switch throw trap try until using while",
                                         "string int long bool double array hashtable datetime pscustomobject", "echo cd ls dir cat copy move del", "true false null",
                                         ("powershell", "hash"), ("double", "single"), ("cmdlet", "variable", "parameter"), ignore_case=True, capitals=False))
    add("bat cmd batch", _language("call cd chdir cls copy del dir echo else endlocal equ errorlevel exist exit for geq goto gtr if in leq lss md mkdir move neq not pause popd pushd ren rename rmdir set setlocal shift start title type where defined do",
                                   "", "find findstr more sort xcopy robocopy attrib tasklist taskkill ipconfig ping", "on off nul",
                                   ("batch",), ("double",), ("batch_variable",), ignore_case=True, capitals=False))
    add("ahk autohotkey", _language("if else loop while return break continue global local static for in class", "", "MsgBox Send Sleep Run WinActivate Click InputBox", "true false", ("semi", "block"), ignore_case=True))
    add("vim viml vimscript", _language("if else elseif endif for endfor while endwhile function endfunction let unlet set setlocal call return map nmap imap vmap noremap nnoremap inoremap vnoremap autocmd augroup command syntax highlight source execute",
                                        "", "", "v:true v:false", ("vim",), ("single", "double")))
    add("dockerfile docker", _language("FROM RUN CMD LABEL MAINTAINER EXPOSE ENV ADD COPY ENTRYPOINT VOLUME USER WORKDIR ARG ONBUILD STOPSIGNAL HEALTHCHECK SHELL AS " + _SHELL_WORDS,
                                       "", _SHELL_BUILTINS, "true false", ("hash",), ("double", "single"), ("flag", "variable"), capitals=False, ident=r"[A-Za-z_][\w+-]*"))
    add("makefile make mk", _language("include define endef ifeq ifneq ifdef ifndef else endif export unexport override private vpath", "", _SHELL_BUILTINS, "",
                                      ("hash",), ("double", "single"), ("label", "variable"), capitals=False, ident=r"[A-Za-z_][\w+-]*"))
    add("cmake", _language("if elseif else endif foreach endforeach while endwhile function endfunction macro endmacro return break continue set unset option include project cmake_minimum_required add_executable add_library target_link_libraries target_include_directories target_compile_definitions target_compile_options find_package add_subdirectory message install",
                           "", "", "ON OFF TRUE FALSE", ("hash",), ("double",), ("variable",), ignore_case=True, capitals=False))
    add("nginx", _language("server location listen server_name root index proxy_pass proxy_set_header upstream include return rewrite try_files if set ssl_certificate ssl_certificate_key error_page access_log error_log worker_processes events http gzip",
                           "", "", "on off", ("hash",), ("double", "single"), ("variable",), capitals=False))
    add("terraform tf hcl", _language("resource data variable output locals module provider terraform backend for_each count depends_on lifecycle dynamic for in if",
                                      "string number bool list map set object tuple any", "lookup merge concat join split format length file templatefile toset tolist jsonencode",
                                      "true false null", ("hash", "slash", "block"), ("double",)))
    add("graphql gql", _language("query mutation subscription fragment on type interface union enum input scalar schema extend directive implements repeatable",
                                 "Int Float String Boolean ID", "", "true false null", ("hash",), ("triple", "double"), ("decorator", "variable")))
    add("proto protobuf", _language("syntax package import option message enum service rpc returns repeated optional required oneof map reserved extend stream public",
                                    "double float int32 int64 uint32 uint64 sint32 sint64 fixed32 fixed64 sfixed32 sfixed64 bool string bytes"))
    add("glsl hlsl wgsl shader", _language(_C_WORDS + " uniform attribute varying in out inout layout precision highp mediump lowp discard cbuffer register fn let var override",
                                           _C_TYPES + " vec2 vec3 vec4 mat2 mat3 mat4 sampler2D float2 float3 float4 float4x4 uint Texture2D SamplerState",
                                           "texture mix clamp dot cross normalize length max min pow sin cos smoothstep step fract mod lerp saturate mul", "true false",
                                           extras=("preprocessor",)))
    add("asm assembly nasm masm s", _language("mov add sub mul imul div idiv inc dec push pop call ret jmp je jne jz jnz jg jge jl jle ja jb cmp test and or xor not shl shr sar lea nop int syscall loop rep movsb enter leave ldr str stp ldp bl b beq bne adr li lw sw addi jal jr",
                                              "eax ebx ecx edx esi edi esp ebp rax rbx rcx rdx rsi rdi rsp rbp r8 r9 r10 r11 r12 r13 r14 r15 al bl cl dl ax bx cx dx xmm0 xmm1 ymm0 x0 x1 x2 sp lr pc",
                                              "section global extern db dw dd dq resb resw equ org bits", "", ("semi", "hash"), ("double", "single"), ("label", "directive"),
                                              ignore_case=True, capitals=False))
    add("wasm wat", _language("module func param result local global memory data table elem export import type start call if else then end block loop br br_if return",
                              "i32 i64 f32 f64 v128 funcref externref", "", "", ("semi",), ("double",), ident=r"[A-Za-z_$][\w.$]*", capitals=False))
    hdl_types = "wire reg logic integer bit byte int real time std_logic std_logic_vector signed unsigned boolean natural"
    add("verilog systemverilog sv", _language("always always_comb always_ff always_latch assign begin case casex casez default else end endcase endfunction endgenerate endmodule endtask for function generate genvar if initial inout input localparam module negedge output parameter posedge task while typedef enum struct packed interface endinterface class endclass",
                                              hdl_types, "$display $monitor $finish $time", "", strings=("double",), capitals=False))
    add("vhdl vhd", _language("architecture array begin block case component configuration constant downto else elsif end entity exit for function generate generic if in inout is library loop map of others out package port procedure process range record return signal subtype then to type until use variable wait when while with and or not nand nor xor",
                              hdl_types, "rising_edge falling_edge to_integer to_unsigned", "true false", ("dash",), ("double", "char"), ignore_case=True, capitals=False))
    data = dict(comments=("hash",), strings=("double", "single"), capitals=False)
    add("yaml yml", _language(literals="true false null yes no on off True False Null", extras=("key",), **data))
    add("toml", _language(literals="true false", comments=("hash",), strings=("triple", "double", "single"), extras=("section", "key"), capitals=False))
    add("ini cfg conf env properties editorconfig desktop service", _language(literals="true false yes no on off", comments=("hash", "semi"), extras=("section", "key"), capitals=False))
    add("jinja jinja2 j2 twig liquid", _language("for endfor if elif else endif block endblock extends include import from macro endmacro set in not and or is raw endraw with endwith filter endfilter",
                                                 literals="true false none True False None", comments=("jinja", "html"), extras=("jinja_tag",)))
    add("css", _language(literals="", comments=("block",), extras=("at_rule", "css_selector", "css_property", "css_color", "css_number"), capitals=False, ident=r"[A-Za-z_-][\w-]*"))
    add("scss sass less", _language(literals="", comments=("slash", "block"), extras=("at_rule", "css_selector", "css_property", "css_color", "css_number", "variable"), capitals=False, ident=r"[A-Za-z_-][\w-]*"))
    add("json jsonc json5 jsonl ndjson ipynb", _language(literals="true false null", comments=("slash", "block"), capitals=False))
    return table


LANGUAGES = _build()
_PLAIN = _words("text txt plaintext plain output log logs markdown md csv tsv latex tex regex git")
_HTML = _words("html htm xml svg xhtml xsd xsl plist xaml rss")
_JSON = _words("json jsonc json5 jsonl ndjson ipynb")
_DIFF = _words("diff patch")
_SHELL = _words("bash sh shell zsh fish console terminal shell-session shellsession dockerfile docker")

_NUMBER = r"\b(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)[a-zA-Z]{0,3}(?:\d{1,3})?\b"


@lru_cache(maxsize=96)
def _lexer(key: str):
    """The compiled pattern for a language key, and each group's colour kind. The group that matched says what the text is."""
    kinds: dict[str, str] = {}
    parts: list[str] = []

    def add(kind: str, pattern: str):
        name = f"g{len(parts)}"
        kinds[name] = kind
        parts.append(f"(?P<{name}>{pattern})")

    if key in _HTML:
        add("comment", _COMMENTS["html"])
        add("tag", r"<[!?]?/?[A-Za-z][\w:.-]*|[/?]?>")
        add("attr", r"[A-Za-z_:@#\[(*][\w:.@\-\])]{0,80}(?=\s{0,20}=)")
        add("string", _STRINGS["double"] + "|" + _STRINGS["single"])
        add("literal", r"&#?\w+;")
    else:
        language = LANGUAGES.get(key, _GENERAL)
        early = [name for name in language.extras if name in ("preprocessor", "include", "section", "batch_variable", "css_color", "css_selector", "lifetime")]
        for name in early:
            if name != "lifetime": add(*_EXTRAS[name])
        if language.comments: add("comment", "|".join(_COMMENTS[name] for name in language.comments))
        add("string", "|".join(_STRINGS[name] for name in language.strings))
        for name in language.extras:
            if name not in early or name == "lifetime": add(*_EXTRAS[name])
        if not language.extras or "css_number" not in language.extras: add("number", _NUMBER)
        add("ident", language.ident)
    return re.compile("|".join(parts)), kinds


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


# Streamed code can produce hundreds of distinct versions of the same block.
# Limit the retained source and expanded HTML by size as well as entry count.
_CACHE_BYTES = 8 * 1024 * 1024
_cache = OrderedDict()
_cache_bytes = 0


def highlight_html(code: str, key: str = "") -> str:
    """The code as HTML for a ``<pre>`` (newlines kept as they are; the caller sets ``white-space:pre-wrap``)."""
    global _cache_bytes
    code = code.expandtabs(4)
    if key in _PLAIN or len(code) > MAX_HIGHLIGHT:
        return html.escape(code, quote=False)
    cache_key = (code, key, tuple(sorted(_colors().items())))
    if cache_key in _cache:
        _cache.move_to_end(cache_key)
        return _cache[cache_key][0]
    result = _highlight(*cache_key)
    size = sys.getsizeof(code) + sys.getsizeof(key) + sys.getsizeof(result)
    if size <= _CACHE_BYTES:
        while len(_cache) >= 256 or _cache_bytes + size > _CACHE_BYTES:
            _cache_bytes -= _cache.popitem(last=False)[1][1]
        _cache[cache_key] = result, size
        _cache_bytes += size
    return result


def _highlight(code: str, key: str, color_items: tuple) -> str:
    colors = dict(color_items)
    if key in _DIFF:
        return _diff(code, colors)
    light = key == ""                                     # unlabelled: strings, numbers and comments only
    language = LANGUAGES.get(key, _GENERAL)
    json_like, shell = key in _JSON, key in _SHELL
    pattern, kinds = _lexer(key)
    out, last = [], 0
    for match in pattern.finditer(code):
        kind, text = kinds[match.lastgroup], match.group()
        if match.lastgroup and kind == "ident":
            if light: continue
            word = text.lower() if language.ignore_case else text
            has = lambda words: word in words or (language.ignore_case and text.upper() in words)
            if has(language.literals): kind = "literal"
            elif has(language.keywords): kind = "keyword"
            elif has(language.types): kind = "type"
            elif has(language.builtins) and not code.startswith(("=", " ="), match.end()): kind = "function"
            elif _CALL.match(code, match.end()): kind = "function"
            elif shell and _starts_command(code, match.start()): kind = "function"
            elif language.capitals and text[0].isupper() and len(text) > 1 and not text.isupper() and "_" not in text: kind = "type"
            else: continue
        elif light and kind not in ("comment", "string", "number", "tag", "attr"): continue
        elif kind == "string" and json_like and _COLON.match(code, match.end()): kind = "key"
        if match.start() > last: out.append(html.escape(code[last:match.start()], quote=False))
        if kind == "key" or (kind == "tag" and text[:1] in " \t"):
            lead = len(text) - len(text.lstrip(" \t-"))                         # keep the indent and dashes uncoloured
            if kind == "key" and json_like: lead = 0
            out.append(html.escape(text[:lead], quote=False)); out.append(_span(kind, text[lead:], colors))
        else:
            out.append(_span(kind, text, colors))
        last = match.end()
    out.append(html.escape(code[last:], quote=False))
    return "".join(out)
