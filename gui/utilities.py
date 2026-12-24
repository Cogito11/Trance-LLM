"""Small offline tools a model can call: the same input always gives the same answer (random numbers aside). No Qt here.

Arguments come from a model, so each function checks types and bounds its work before doing it.
"""
from __future__ import annotations

import ast
import calendar
import csv
from collections import Counter
from datetime import date, datetime, timedelta
import io
import json
import math
import operator
import random
import re
import statistics


class ToolError(ValueError):
    """Why a tool could not do what was asked, in words the model can act on."""


def number_text(value) -> str:
    if isinstance(value, int): return str(value)
    if not math.isfinite(value): raise ToolError("The result is not a finite number.")
    if value.is_integer() and abs(value) < 1e15: return str(int(value))
    return format(value, ".15g")


# ---- calculator ------------------------------------------------------------------------------------------------------
_MAX_BITS = 10_000


def _power(base, exponent):
    if abs(exponent) > _MAX_BITS: raise ToolError("That exponent is too large.")
    if isinstance(base, int) and isinstance(exponent, int) and abs(base).bit_length() * abs(exponent) > _MAX_BITS:
        raise ToolError("That result would be too large.")
    return base ** exponent


def _bounded(function, limit=1000):
    def call(*args):
        if any(not isinstance(a, int) or not 0 <= a <= limit for a in args):
            raise ToolError(f"Use whole numbers from 0 to {limit}.")
        return function(*args)
    return call


def _round(value, digits=None):
    if digits is None: return round(value)
    if not isinstance(digits, int) or not -100 <= digits <= 100: raise ToolError("Round to between -100 and 100 places.")
    return round(value, digits)


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: _power}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {name: getattr(math, name) for name in ("sqrt", "exp", "log", "log10", "log2", "sin", "cos", "tan", "asin", "acos", "atan",
                                                      "atan2", "sinh", "cosh", "tanh", "floor", "ceil", "radians", "degrees", "hypot")}
_FUNCTIONS.update(abs=abs, round=_round, min=min, max=max, gcd=math.gcd,
                  factorial=_bounded(math.factorial, 500), comb=_bounded(math.comb), perm=_bounded(math.perm))
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.Name) and node.id in _CONSTANTS:
        value = _CONSTANTS[node.id]
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        value = _BINARY[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        value = _UNARY[type(node.op)](_evaluate(node.operand))
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        value = _FUNCTIONS[node.func.id](*[_evaluate(a) for a in node.args])
    else:
        raise ToolError("Only numbers, + - * / // % **, parentheses, pi, e, tau and functions such as sqrt() or log() are allowed. "
                        "Write numbers without thousands separators.")
    if isinstance(value, complex): raise ToolError("The result is not a real number.")
    if isinstance(value, int) and value.bit_length() > _MAX_BITS: raise ToolError("That result would be too large.")
    return value


def calculate(expression: str) -> str:
    if not isinstance(expression, str) or not expression.strip(): raise ToolError("Give an 'expression', such as (2 + 3) * 4.")
    if len(expression) > 500: raise ToolError("That expression is too long.")
    text = expression.strip().replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/").replace("\u2212", "-")
    try:
        return f"{expression.strip()} = {number_text(_evaluate(ast.parse(text, mode='eval').body))}"
    except ToolError: raise
    except ZeroDivisionError: raise ToolError("Division by zero.") from None
    except SyntaxError: raise ToolError("That is not a valid expression.") from None
    except (ArithmeticError, ValueError, TypeError, RecursionError, MemoryError) as error:
        raise ToolError(f"Could not calculate that: {error}") from None


# ---- unit converter --------------------------------------------------------------------------------------------------
# category -> {symbol: (size in the category's base unit, other names)}
_UNITS = {
    "length": {"mm": (.001, "millimeter millimetre"), "cm": (.01, "centimeter centimetre"), "m": (1, "meter metre"), "km": (1000, "kilometer kilometre"),
               "in": (.0254, "inch inches"), "ft": (.3048, "foot feet"), "yd": (.9144, "yard"), "mi": (1609.344, "mile"), "nmi": (1852, "nautical_mile")},
    "mass": {"mg": (1e-6, "milligram"), "g": (.001, "gram"), "kg": (1, "kilogram kilo"), "t": (1000, "tonne metric_ton"),
             "oz": (.028349523125, "ounce"), "lb": (.45359237, "pound lbs"), "st": (6.35029318, "stone")},
    "volume": {"ml": (.001, "milliliter millilitre"), "l": (1, "liter litre"), "m3": (1000, "cubic_meter cubic_metre"),
               "tsp": (.00492892159375, "teaspoon"), "tbsp": (.01478676478125, "tablespoon"), "floz": (.0295735295625, "fl_oz fluid_ounce"),
               "cup": (.2365882365, ""), "pt": (.473176473, "pint"), "qt": (.946352946, "quart"), "gal": (3.785411784, "gallon")},
    "area": {"cm2": (1e-4, "square_centimeter square_centimetre"), "m2": (1, "square_meter square_metre sqm"), "ha": (1e4, "hectare"),
             "km2": (1e6, "square_kilometer square_kilometre"), "in2": (.00064516, "square_inch square_inches"),
             "ft2": (.09290304, "square_foot square_feet sqft"), "yd2": (.83612736, "square_yard"), "acre": (4046.8564224, ""),
             "mi2": (2589988.110336, "square_mile")},
    "speed": {"m/s": (1, "mps meters_per_second"), "km/h": (1 / 3.6, "kmh kph kilometers_per_hour"), "mph": (.44704, "miles_per_hour mi/h"),
              "knot": (1852 / 3600, "kn kt"), "ft/s": (.3048, "fps feet_per_second")},
    "time": {"ms": (.001, "millisecond"), "s": (1, "sec second"), "min": (60, "minute"), "h": (3600, "hr hour"), "day": (86400, "d"),
             "week": (604800, "wk"), "year": (31557600, "yr")},
    "data": {"bit": (.125, ""), "byte": (1, "b"), "kb": (1e3, "kilobyte"), "mb": (1e6, "megabyte"), "gb": (1e9, "gigabyte"), "tb": (1e12, "terabyte"),
             "kib": (1024, "kibibyte"), "mib": (1024**2, "mebibyte"), "gib": (1024**3, "gibibyte"), "tib": (1024**4, "tebibyte"),
             "kbit": (125, "kilobit"), "mbit": (125000, "megabit"), "gbit": (1.25e8, "gigabit")},
    "pressure": {"pa": (1, "pascal"), "kpa": (1000, "kilopascal"), "bar": (1e5, ""), "atm": (101325, "atmosphere"),
                 "psi": (6894.757293168, ""), "mmhg": (133.322387415, "")},
    "energy": {"j": (1, "joule"), "kj": (1000, "kilojoule"), "cal": (4.184, "calorie"), "kcal": (4184, "kilocalorie"),
               "wh": (3600, "watt_hour"), "kwh": (3.6e6, "kilowatt_hour"), "btu": (1055.05585262, "")},
    "temperature": {"c": (0, "celsius centigrade degc"), "f": (0, "fahrenheit degf"), "k": (0, "kelvin")},
}
# Where capitals carry meaning.
_EXACT = {"Kb": "kbit", "Mb": "mbit", "Gb": "gbit", "Cal": "kcal"}
_NAMES = {}
for _category, _table in _UNITS.items():
    for _symbol, (_size, _others) in _table.items():
        for _name in (_symbol, *_others.split()): _NAMES[_name] = (_category, _symbol)


def _unit(name):
    if not isinstance(name, str) or not name.strip(): raise ToolError("Give both units, such as 'km' and 'mi'.")
    text = name.strip().replace("\u00b2", "2").replace("\u00b3", "3").replace("^", "").replace("\u00b0", "")
    if text in _EXACT: return _NAMES[_EXACT[text]]
    text = re.sub(r"^degrees?\s+", "", text.casefold())
    text = re.sub(r"[\s-]+", "_", text)
    found = _lookup(text)
    parts = re.split(r"_per_|_?/_?", text)
    if not found and len(parts) == 2:           # "km per hour", "meters/second"
        top, bottom = map(_lookup, parts)
        if top and bottom: found = _NAMES.get(f"{top[1]}/{bottom[1]}")
    if found: return found
    raise ToolError(f"Unknown unit '{name}'. Supported kinds: {', '.join(_UNITS)}.")


def _lookup(text):
    for candidate in (text, text[:-1] if text.endswith("s") else text,
                      re.sub(r"^(\w+?)s_", r"\1_", text), re.sub(r"(?<=inch)es$|(?<=feet)s$", "", text)):
        if candidate in _NAMES: return _NAMES[candidate]


def convert_units(value, from_unit: str, to_unit: str) -> str:
    if isinstance(value, str):
        try: value = float(value)
        except ValueError: raise ToolError("'value' must be a number.") from None
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e100: raise ToolError("'value' must be a number.")
    (kind_a, a), (kind_b, b) = _unit(from_unit), _unit(to_unit)
    if kind_a != kind_b: raise ToolError(f"Cannot convert {kind_a} ({from_unit}) to {kind_b} ({to_unit}).")
    if kind_a == "temperature":
        celsius = value if a == "c" else (value - 32) * 5 / 9 if a == "f" else value - 273.15
        result = celsius if b == "c" else celsius * 9 / 5 + 32 if b == "f" else celsius + 273.15
    else:
        result = value * _UNITS[kind_a][a][0] / _UNITS[kind_a][b][0]
    note = " (US measure)" if {a, b} & {"tsp", "tbsp", "floz", "cup", "pt", "qt", "gal"} else ""
    return f"{number_text(value)} {a} = {format(float(result), '.10g')} {b}{note}"


# ---- date arithmetic -------------------------------------------------------------------------------------------------
def _moment(text) -> tuple[datetime, bool]:
    """(the moment, whether a clock time was given)."""
    if not isinstance(text, str) or not text.strip(): raise ToolError("Give a date as YYYY-MM-DD, or 'today'.")
    value = text.strip()
    if value.casefold() == "today": return datetime.combine(date.today(), datetime.min.time()), False
    if value.casefold() == "now": return datetime.now().replace(microsecond=0), True
    try: return datetime.fromisoformat(value), len(value) > 10
    except ValueError: raise ToolError(f"'{value}' is not a date. Use YYYY-MM-DD or YYYY-MM-DD HH:MM.") from None


def _shift_months(moment: datetime, months: int) -> datetime:
    year, month = divmod(moment.year * 12 + moment.month - 1 + months, 12)
    return moment.replace(year=year, month=month + 1, day=min(moment.day, calendar.monthrange(year, month + 1)[1]))


def _whole(value, name, limit=1_000_000) -> int:
    if isinstance(value, float) and value.is_integer(): value = int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*[+-]?\d{1,9}\s*", value): value = int(value)
    if type(value) is not int or abs(value) > limit: raise ToolError(f"'{name}' must be a whole number.")
    return value


def _show(moment: datetime, timed: bool) -> str:
    return f"{moment:%A}, {moment.isoformat(sep=' ') if timed else moment.date().isoformat()}"


def date_math(operation: str, date_value, other=None, **offsets) -> str:
    try:
        start, timed = _moment(date_value)
        if operation == "add":
            amounts = {k: _whole(offsets.get(k, 0), k) for k in ("years", "months", "weeks", "days", "hours", "minutes")}
            if not any(amounts.values()): raise ToolError("Say how much to add: years, months, weeks, days, hours or minutes (negative to subtract).")
            result = _shift_months(start, amounts["years"] * 12 + amounts["months"])
            result += timedelta(weeks=amounts["weeks"], days=amounts["days"], hours=amounts["hours"], minutes=amounts["minutes"])
            timed = timed or bool(amounts["hours"] or amounts["minutes"])
            return f"Result: {_show(result, timed)}"
        if operation == "difference":
            end, end_timed = _moment(other)
            if (start.tzinfo is None) != (end.tzinfo is None): raise ToolError("Give a time zone offset on both dates or on neither.")
            sign = 1 if end >= start else -1
            first, last = (start, end) if sign > 0 else (end, start)
            months = (last.year - first.year) * 12 + last.month - first.month
            if _shift_months(first, months) > last: months -= 1
            remainder = (last - _shift_months(first, months)).days
            total = last - first
            text = (f"From {_show(start, timed)} to {_show(end, end_timed)}: {sign * total.days} days "
                    f"({total.days // 7} weeks and {total.days % 7} days; or {months // 12} years, {months % 12} months, {remainder} days)")
            if total.seconds: text += f", plus {total.seconds // 3600} h {total.seconds % 3600 // 60} min"
            return text + ("." if sign > 0 else ". The second date is earlier.")
        if operation == "info":
            week = start.isocalendar()
            return f"{_show(start, timed)}: day {start.timetuple().tm_yday} of the year, ISO week {week[1]} of {week[0]}."
        raise ToolError("'operation' must be 'add', 'difference' or 'info'.")
    except (OverflowError, ValueError) as error:
        if isinstance(error, ToolError): raise
        raise ToolError("That date is out of range.") from None


# ---- random numbers --------------------------------------------------------------------------------------------------
_RANDOM = random.SystemRandom()


def random_number(minimum, maximum, count=1, unique=False, decimals=0) -> str:
    for value in (minimum, maximum):
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e15:
            raise ToolError("'minimum' and 'maximum' must be numbers.")
    count, decimals = _whole(count, "count", 1000), _whole(decimals, "decimals", 10)
    if count < 1 or decimals < 0: raise ToolError("'count' is 1 to 1000 and 'decimals' is 0 to 10.")
    if minimum > maximum: raise ToolError("'minimum' is larger than 'maximum'.")
    scale = 10 ** decimals
    low, high = math.ceil(minimum * scale), math.floor(maximum * scale)       # draw whole steps, so both ends are possible
    if low > high: raise ToolError("There is no number of that precision in the range.")
    if unique in (True, "true"):
        if count > high - low + 1: raise ToolError("The range does not hold that many different numbers.")
        chosen = set()
        if count * 2 > high - low + 1: chosen = _RANDOM.sample(range(low, high + 1), count)
        else:
            picked = []
            while len(picked) < count:
                value = _RANDOM.randint(low, high)
                if value not in chosen: chosen.add(value); picked.append(value)
            chosen = picked
    else:
        chosen = [_RANDOM.randint(low, high) for _ in range(count)]
    return ", ".join(f"{n / scale:.{decimals}f}" if decimals else str(n) for n in chosen)


# ---- text ------------------------------------------------------------------------------------------------------------
def count_text(text: str) -> str:
    words = re.findall(r"[^\W_]+(?:['\u2019.\-][^\W_]+)*", text)
    sentences = [s for s in re.split(r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+|\n\s*\n", text.strip()) if re.search(r"\w", s)]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    return (f"Words: {len(words)}\nCharacters: {len(text)}\nCharacters without spaces: {sum(not c.isspace() for c in text)}\n"
            f"Lines: {len(text.splitlines())}\nSentences: {len(sentences)}\nParagraphs: {len(paragraphs)}")


def format_json(text: str, indent=2) -> str:
    indent = _whole(indent, "indent", 8)
    def reject(constant): raise ToolError(f"Not valid JSON: {constant} is not allowed.")
    try: value = json.loads(text.lstrip("\ufeff"), parse_constant=reject)
    except json.JSONDecodeError as error:
        raise ToolError(f"Not valid JSON: {error.msg} at line {error.lineno}, column {error.colno}.") from None
    except RecursionError: raise ToolError("The JSON is nested too deeply.") from None
    out = json.dumps(value, ensure_ascii=False, indent=indent or None, separators=None if indent > 0 else (",", ":"))
    return "Valid JSON:\n" + out


def search_text(text: str, query: str, case_sensitive=False) -> str:
    """Plain text search, not patterns: a model-written regular expression could freeze the app."""
    if not isinstance(query, str) or not query or len(query) > 500: raise ToolError("Give a 'query' of up to 500 characters.")
    exact = case_sensitive in (True, "true")
    needle = query if exact else query.casefold()
    found, total = [], 0
    for number, line in enumerate(text.splitlines(), 1):
        hits = (line if exact else line.casefold()).count(needle)
        if not hits: continue
        total += hits
        if len(found) < 50: found.append(f"Line {number}: {line.strip()[:200]}")
    if not total: return f"No matches for '{query}'."
    more = "" if len(found) < 50 else "\n(Only the first 50 matching lines are shown.)"
    return f"{total} match{'es' if total != 1 else ''} for '{query}':\n" + "\n".join(found) + more


# ---- CSV -------------------------------------------------------------------------------------------------------------
def _cell_number(text: str):
    value = text.strip()
    if re.fullmatch(r"[+-]?[$\u20ac\u00a3]?\d{1,3}(,\d{3})+(\.\d+)?%?", value): value = value.replace(",", "")
    value = value.replace("$", "").replace("\u20ac", "").replace("\u00a3", "").removesuffix("%")
    try: number = float(value)
    except ValueError: return None
    return number if math.isfinite(number) else None


def _figures(values: list[float]) -> str:
    return (f"sum {format(math.fsum(values), '.10g')}, mean {format(statistics.fmean(values), '.10g')}, "
            f"median {format(statistics.median(values), '.10g')}, min {format(min(values), '.10g')}, max {format(max(values), '.10g')}")


def analyze_csv(text: str, group_by: str = "") -> str:
    text = text.lstrip("\ufeff").strip("\n")
    if not text.strip(): raise ToolError("There is no CSV data.")
    try:
        try: delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
        except csv.Error: delimiter = ","
        rows = [row for row in csv.reader(io.StringIO(text), delimiter=delimiter, skipinitialspace=True) if any(c.strip() for c in row)]
    except csv.Error as error: raise ToolError(f"Could not read the CSV: {error}") from None
    if len(rows) < 2: raise ToolError("The CSV needs a header row and at least one data row.")
    header, data = [h.strip() or f"column {i + 1}" for i, h in enumerate(rows[0])], rows[1:]
    if len(header) > 100: raise ToolError("At most 100 columns can be analyzed.")
    columns = {i: [row[i].strip() if i < len(row) else "" for row in data] for i in range(len(header))}
    numbers = {}
    lines = [f"{len(data)} data rows, {len(header)} columns."]
    for i, name in enumerate(header):
        filled = [v for v in columns[i] if v]
        empty = len(data) - len(filled)
        parsed = [_cell_number(v) for v in filled]
        if filled and all(p is not None for p in parsed):
            numbers[i] = True
            summary = f"numbers, {_figures(parsed)}"
        else:
            common = Counter(filled).most_common(3)
            summary = f"text, {len(set(filled))} different values" + (", most common: " + ", ".join(f"{v[:40]} ({n})" for v, n in common) if common else "")
        lines.append(f"- {name}: {summary}" + (f", {empty} empty" if empty else ""))
    ragged = sum(len(row) != len(header) for row in data)
    if ragged: lines.append(f"{ragged} rows have a different number of fields than the header.")
    if group_by:
        matches = [i for i, h in enumerate(header) if h.casefold() == str(group_by).strip().casefold()]
        if not matches: raise ToolError(f"There is no column named '{group_by}'. Columns: {', '.join(header)}.")
        key = matches[0]
        groups: dict[str, list[int]] = {}
        for n, value in enumerate(columns[key]): groups.setdefault(value or "(empty)", []).append(n)
        lines.append(f"\nGrouped by {header[key]}:")
        for value, members in list(groups.items())[:50]:
            sums = [f"{header[i]} sum {format(math.fsum(_cell_number(columns[i][n]) for n in members if columns[i][n]), '.10g')}"
                    for i in numbers if i != key]
            lines.append(f"- {value[:60]}: {len(members)} rows" + (", " + ", ".join(sums) if sums else ""))
        if len(groups) > 50: lines.append("(Only the first 50 groups are shown.)")
    return "\n".join(lines)
