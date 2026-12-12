from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache

_NAME = r"[A-Za-z_$][\w$]*"
_IDENTIFIER = re.compile(_NAME)
_LEVELS = 3
_NAMES_CAP = 64
_KEYWORDS = frozenset((
    "await async break case catch class const continue debugger default delete do else export extends finally for "
    "function if import in instanceof let new of return super switch this throw try typeof var void while with yield"
).split())
_GLOBALS = frozenset("Array BigInt Boolean Number Object String Symbol isFinite isNaN parseFloat parseInt".split())
_REGEX_AFTER = frozenset("(,=:[!&|?{};+-*%<>~^")
_REGEX_WORDS = frozenset("return typeof case do else in of new delete void throw yield await instanceof".split())
_CONTINUES = frozenset("+-*/%=&|^!?:<>,.")
_LEADS = frozenset(".?:+-*/%=&|^<>,")

_TOKEN = re.compile(r"//|/\*|['\"`/]")
_STRINGS = {"'": re.compile(r"'(?:[^'\\\n]|\\[\s\S])*'"), '"': re.compile(r'"(?:[^"\\\n]|\\[\s\S])*"')}
_TEXT = re.compile(r"[^\n]")
_BRACKETS = re.compile(r"[()\[\]{}]")
_FUNCTION = re.compile(r"\bfunction\b\s*\*?\s*(" + _NAME + r")?\s*\(")
_ARROW = re.compile(r"=>")
_METHOD = re.compile(r"(?<![\w$.])(" + _NAME + r")\s*\(")
_BOUND = re.compile(r"(?<![\w$.])(" + _NAME + r")\s*(?::|=(?![=>]))\s*(?:async\s+)?$")
_DECLARED_FUNCTION = re.compile(r"\bfunction\s*\*?\s*$")
_LOOP = re.compile(r"\b(?:for|while)\s*\(|\bdo\b")
_RETURN = re.compile(r"\breturn\b")
_ARGUMENTS = re.compile(r"(?<![\w$.])arguments\b")
_MAIN = re.compile(r"\bfunction\s+__asset\w*\s*\(")
_EXPORT = re.compile(r"\bexport\s+default\s+function\b\s*\*?\s*(?:" + _NAME + r"\s*)?\(")
_CALLEE = re.compile(r"(\.\s*)?(" + _NAME + r")\s*$")
_CALL = re.compile(r"(" + _NAME + r")\s*\(")
_DEFAULT = re.compile(r"\s*=(?![=>])")
_MESH = re.compile(r"new\s+(?:THREE\s*\.\s*)?(?:Mesh|InstancedMesh|Points|Line|LineSegments|LineLoop)\s*\(")
_VECTOR = re.compile(r"new\s+(?:THREE\s*\.\s*)?Vector3\s*\(")
_KEEPS_RATIO = re.compile(r"\.\s*(setScalar|multiplyScalar|divideScalar)\s*\(")
_MATRIX_OPS = re.compile(r"\.\s*(makeScale|compose|scale)\s*\(")
_GEOMETRY_OPS = re.compile(r"\.\s*(scale|applyMatrix4)\s*\(")
_CHILDREN_WRITE = re.compile(r"\s*(?:\.\s*(?:push|unshift|splice)\s*\(|=(?![=>])|\[[^\]\n]*\]\s*=(?![=>]))")
_ASSIGN = re.compile(r"\s*(=|\*=|/=|\+=|-=)(?![=>])")
_COMPARED = re.compile(r"[=!<>]\s*=\s*$")
_ASSIGNED = r"\s*=(?![=>])"
_VECTOR_CHANGE = (r"\s*\.\s*(?:[xyz]\s*[-+*/]?=(?![=>])|(?:set\w*|copy|from\w+|multiply\w*|divide\w*|add\w*|sub\w*"
                  r"|apply\w*|lerp\w*|normalize|negate|clamp\w*|max|min|round|floor|ceil|cross\w*|project\w*|reflect)\s*\()")
_NUMBER = re.compile(r"\s*(?:(0[xX][0-9a-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(\*\*|[-+*/%(),])|("
                     + _NAME + r"(?:\s*\.\s*" + _NAME + r")*))\s*")
_MATH = {"Math.PI": math.pi, "Math.E": math.e, "Math.SQRT2": math.sqrt(2.0), "Math.SQRT1_2": math.sqrt(0.5),
         "Math.LN2": math.log(2.0), "Math.LN10": math.log(10.0)}
_MATH_CALLS = {"Math.sqrt": math.sqrt, "Math.abs": abs, "Math.cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
               "THREE.MathUtils.degToRad": math.radians, "MathUtils.degToRad": math.radians}
_AXIS_SETTERS = {"setX": "x", "setY": "y", "setZ": "z"}
_VECTOR_WRITES = frozenset("copy fromArray multiply divide add sub".split())
_RATIO_WRITES = frozenset((
    "setScalar multiplyScalar divideScalar addScalar subScalar negate normalize setLength round floor ceil roundToZero "
    "clampScalar clampLength").split())
_OTHER_WRITES = frozenset((
    "applyMatrix3 applyMatrix4 applyNormalMatrix applyQuaternion applyEuler applyAxisAngle lerp lerpVectors max min clamp "
    "multiplyVectors addVectors subVectors addScaledVector setFromMatrixScale setFromMatrixPosition setFromMatrixColumn "
    "setFromMatrix3Column setFromSpherical setFromSphericalCoords setFromCylindrical setFromCylindricalCoords setFromEuler "
    "setFromColor cross crossVectors projectOnVector projectOnPlane reflect transformDirection project unproject random "
    "randomDirection").split())
_ONE = ("n", 1.0)
_ZERO = ("n", 0.0)
_FACTORY_ADDS = frozenset("add repeat ring group seam".split())
_RECEIVER = re.compile(r"(?<![\w$.])(" + _NAME + r")\s*$")

Span = tuple[int, int]


def stretches_whole_object(raw: str) -> bool:
    if not raw:
        return False
    try:
        return _Module(raw).stretched()
    except Exception:
        return False


@lru_cache(maxsize=4096)
def _use(name: str, suffix: str) -> re.Pattern[str]:
    return re.compile(r"(?<![\w$.])" + re.escape(name) + r"(?![\w$])" + suffix)


def _blank(text: str) -> str:
    return _TEXT.sub(" ", text)


def _template_end(text: str, start: int) -> int:
    n, j, stack = len(text), start + 1, [0]
    while j < n:
        c = text[j]
        if stack[-1] == 0:
            if c == "\\":
                j += 2
                continue
            if c == "`":
                stack.pop()
                if not stack:
                    return j + 1
            elif c == "$" and text.startswith("{", j + 1):
                stack.append(1)
                j += 1
        elif c == "`":
            stack.append(0)
        elif c in "'\"":
            found = _STRINGS[c].match(text, j)
            j = found.end() if found else j + 1
            continue
        elif c == "{":
            stack[-1] += 1
        elif c == "}":
            stack[-1] -= 1
            if stack[-1] == 0:
                stack.pop()
        j += 1
    return n


def _regex_end(text: str, start: int) -> int | None:
    n, j, in_class = len(text), start + 1, False
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "\n":
            return None
        if in_class:
            in_class = c != "]"
        elif c == "[":
            in_class = True
        elif c == "/":
            j += 1
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            return j
        j += 1
    return None


def _mask(text: str) -> str:
    pieces: list[str] = []
    i, n, last = 0, len(text), ""
    while i < n:
        found = _TOKEN.search(text, i)
        if found is None:
            break
        start, token = found.start(), found.group()
        code = text[i:start]
        pieces.append(code)
        if code.strip():
            last = code.rstrip()[-24:]
        if token in ("//", "/*"):
            end = text.find("\n" if token == "//" else "*/", start + 2)
            end = n if end < 0 else end + (0 if token == "//" else 2)
            pieces.append(_blank(text[start:end]))
        elif token in "'\"":
            match = _STRINGS[token].match(text, start)
            line = text.find("\n", start)
            end = match.end() if match else (n if line < 0 else line)
            pieces.append(token + _blank(text[start + 1:end]))
            last = '"'
        elif token == "`":
            end = _template_end(text, start)
            pieces.append(token + _blank(text[start + 1:end]))
            last = '"'
        else:
            word = re.search(_NAME + "$", last)
            regex = not last or last[-1] in _REGEX_AFTER or bool(word and word.group() in _REGEX_WORDS)
            regex_end = _regex_end(text, start) if regex else None
            if regex_end is None:
                pieces.append("/")
                last += "/"
                i = start + 1
                continue
            end = regex_end
            pieces.append(token + _blank(text[start + 1:end]))
            last = '"'
        i = end
    pieces.append(text[i:])
    return "".join(pieces)


def _pairs(code: str) -> dict[int, int]:
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for found in _BRACKETS.finditer(code):
        k = found.start()
        if code[k] in "([{":
            stack.append(k)
        elif stack:
            opened = stack.pop()
            pairs[opened] = k
            pairs[k] = opened
    return pairs


@dataclass(eq=False)
class _Func:
    name: str
    params: tuple[str, ...]
    defaults: tuple[Span | None, ...]
    start: int
    end: int
    method: bool = False
    expression: bool = False
    parent: _Func | None = None
    loose: bool = False


@dataclass
class _Object:
    names: list[tuple[_Func, str, int]] = field(default_factory=list)
    made: list[tuple[_Func, int, int]] = field(default_factory=list)
    meshes: list[tuple[_Func, int, int]] = field(default_factory=list)
    open: bool = False
    calls: dict[int, list[tuple[_Func, list[Span]]]] = field(default_factory=dict)
    followed: set[tuple[int, int, int]] = field(default_factory=set)
    weak: list[tuple[_Func, str]] = field(default_factory=list)


class _Module:
    def __init__(self, text: str) -> None:
        self.text = text
        self.code = _mask(text)
        self.pairs = _pairs(self.code)
        self.funcs = self._functions()
        self.named: dict[str, list[_Func]] = {}
        for func in self.funcs[1:]:
            if func.name:
                self.named.setdefault(func.name, []).append(func)
        self.loops = self._loops()
        self.param_names = {p.lstrip(".") for func in self.funcs for p in func.params}
        self._declares: dict[tuple[int, str], bool] = {}
        self._constants: dict[str, float | None] = {}
        self._factories: dict[str, bool] = {}

    def factory(self, name: str) -> bool:
        if name not in self._factories:
            self._factories[name] = bool(re.search(r"(?<![\w$.])" + re.escape(name) + r"\s*=\s*factory404\s*\(", self.code))
        return self._factories[name]

    def next(self, k: int) -> int:
        n = len(self.code)
        while k < n and self.code[k].isspace():
            k += 1
        return k

    def prev(self, k: int) -> int:
        while k >= 0 and self.code[k].isspace():
            k -= 1
        return k

    def trim(self, start: int, end: int) -> Span:
        while start < end and self.code[start].isspace():
            start += 1
        while end > start and self.code[end - 1].isspace():
            end -= 1
        return start, end

    def expression_end(self, k: int) -> int:
        code, n, start = self.code, len(self.code), k
        while k < n:
            c = code[k]
            if c in "([{":
                close = self.pairs.get(k)
                if close is None:
                    return n
                k = close + 1
                continue
            if c in ",;)]}":
                return k
            if c == "\n":
                head = code[start:k].rstrip()
                after = self.next(k)
                if head and head[-1] not in _CONTINUES and (after >= n or code[after] not in _LEADS):
                    return k
            k += 1
        return n

    def split(self, opened: int, close: int) -> list[Span]:
        code, spans, start, k = self.code, [], opened + 1, opened + 1
        while k < close:
            c = code[k]
            if c in "([{" and k in self.pairs:
                k = self.pairs[k] + 1
                continue
            if c == ",":
                spans.append(self.trim(start, k))
                start = k + 1
            k += 1
        spans.append(self.trim(start, close))
        if spans and spans[-1][0] == spans[-1][1]:
            spans.pop()
        return spans

    def args(self, opened: int) -> list[Span] | None:
        close = self.pairs.get(opened)
        return self.split(opened, close) if close is not None and self.code[opened] == "(" else None

    def opener(self, k: int) -> int | None:
        while k >= 0:
            c = self.code[k]
            if c in ")]}":
                opened = self.pairs.get(k)
                if opened is None:
                    return None
                k = opened - 1
                continue
            if c in "([{":
                return k
            k -= 1
        return None

    def at_top(self, start: int, k: int) -> bool:
        while start < k:
            if self.code[start] in "([{" and start in self.pairs:
                close = self.pairs[start]
                if close >= k:
                    return False
                start = close + 1
            else:
                start += 1
        return True

    def _params(self, opened: int, close: int) -> tuple[tuple[str, ...], tuple[Span | None, ...]]:
        names, defaults = [], []
        for start, end in self.split(opened, close):
            rest = self.code.startswith("...", start)
            name = _IDENTIFIER.match(self.code, self.next(start + 3) if rest else start, end)
            default = _DEFAULT.match(self.code, name.end(), end) if name and not rest else None
            names.append(("..." if rest else "") + name.group() if name else "")
            defaults.append(self.trim(default.end(), end) if default else None)
        return tuple(names), tuple(defaults)

    def _bound(self, header: int) -> str:
        found = _BOUND.search(self.code, max(0, header - 80), header)
        return found.group(1) if found and found.group(1) not in _KEYWORDS else ""

    def _functions(self) -> list[_Func]:
        code, pairs, n = self.code, self.pairs, len(self.code)
        found: dict[int, _Func] = {}
        for match in _FUNCTION.finditer(code):
            opened = match.end() - 1
            close = pairs.get(opened)
            brace = self.next(close + 1) if close is not None else n
            if brace < n and code[brace] == "{" and brace in pairs:
                name = match.group(1) or self._bound(match.start())
                method = not match.group(1) and bool(re.search(r":\s*$", code[max(0, match.start() - 40):match.start()]))
                found.setdefault(brace, _Func(name, *self._params(opened, close), brace, pairs[brace] + 1, method))
        for match in _ARROW.finditer(code):
            at = self.prev(match.start() - 1)
            if at < 0:
                continue
            if code[at] == ")":
                opened = pairs.get(at)
                if opened is None:
                    continue
                header, (params, defaults) = opened, self._params(opened, at)
            else:
                word = re.search(_NAME + "$", code[max(0, at - 64):at + 1])
                if word is None:
                    continue
                header, params, defaults = at + 1 - len(word.group()), (word.group(),), (None,)
            body = self.next(match.end())
            if body >= n:
                continue
            expression = not (code[body] == "{" and body in pairs)
            end = self.expression_end(body) if expression else pairs[body] + 1
            name = self._bound(header)
            method = bool(name) and bool(re.search(r":\s*(?:async\s+)?$", code[max(0, header - 40):header]))
            found.setdefault(body, _Func(name, params, defaults, body, end, method, expression))
        for match in _METHOD.finditer(code):
            if match.group(1) in _KEYWORDS or _DECLARED_FUNCTION.search(code, max(0, match.start() - 16), match.start()):
                continue
            opened = match.end() - 1
            close = pairs.get(opened)
            if close is None:
                continue
            brace = close + 1
            while brace < n and code[brace] in " \t":
                brace += 1
            if brace < n and code[brace] == "{" and brace in pairs:
                found.setdefault(brace, _Func(match.group(1), *self._params(opened, close), brace, pairs[brace] + 1, True))
        module = _Func("", (), (), 0, n + 1)
        funcs = [module, *sorted(found.values(), key=lambda f: (f.start, -f.end))]
        stack: list[_Func] = []
        for func in funcs:
            while stack and stack[-1].end <= func.start:
                stack.pop()
            func.parent = stack[-1] if stack else None
            func.loose = any(p.startswith("...") for p in func.params) or (
                func is not module and bool(_ARGUMENTS.search(code, func.start, func.end)))
            stack.append(func)
        return funcs

    def _loops(self) -> list[Span]:
        code, n, spans = self.code, len(self.code), []
        for match in _LOOP.finditer(code):
            if match.group().startswith("do"):
                body = self.next(match.end())
            else:
                close = self.pairs.get(match.end() - 1)
                if close is None:
                    continue
                body = self.next(close + 1)
            if body >= n or code[body] == ";":
                continue
            if code[body] == "{" and body in self.pairs:
                spans.append((body, self.pairs[body] + 1))
            else:
                end = body
                while end < n and code[end] != ";":
                    end = self.pairs[end] + 1 if code[end] in "([{" and end in self.pairs else end + 1
                spans.append((body, end + 1))
        return spans

    def innermost(self, k: int) -> _Func:
        best = self.funcs[0]
        for func in self.funcs:
            if func.start > k:
                break
            if k < func.end:
                best = func
        return best

    def in_loop(self, func: _Func, k: int) -> bool:
        return any(func.start <= start <= k < end for start, end in self.loops)

    def declares(self, func: _Func, name: str) -> bool:
        key = (id(func), name)
        if key not in self._declares:
            declared = re.compile(r"\b(?:const|let|var|function|class)\s+" + re.escape(name) + r"(?![\w$])|"
                                  r"\b(?:const|let|var)\s*[\[{][^=;]*(?<![\w$.])" + re.escape(name) + r"(?![\w$])[^=;]*[\]}]\s*=")
            self._declares[key] = (name in func.params or "..." + name in func.params
                                   or bool(declared.search(self.code, func.start, func.end)))
        return self._declares[key]

    def visible(self, func: _Func, name: str, k: int) -> bool:
        inner: _Func | None = self.innermost(k)
        while inner is not None and inner is not func:
            if self.declares(inner, name):
                return False
            inner = inner.parent
        return inner is func

    def owner(self, func: _Func, name: str) -> _Func:
        scope: _Func | None = func
        while scope is not None:
            if self.declares(scope, name):
                return scope
            scope = scope.parent
        return self.funcs[0]

    def uses(self, func: _Func, name: str, suffix: str) -> list[re.Match[str]]:
        return [m for m in _use(name, suffix).finditer(self.code, func.start, func.end) if self.visible(func, name, m.start())]

    def single_value(self, func: _Func, name: str) -> Span | None:
        assigned = self.uses(func, name, _ASSIGNED)
        if len(assigned) != 1 or self.uses(func, name, _VECTOR_CHANGE):
            return None
        return assigned[0].end(), self.expression_end(assigned[0].end())

    def resolve(self, name: str, k: int) -> _Func | None:
        best, depth = None, -1
        for func in self.named.get(name, ()):
            scope = func.parent
            if func.method or scope is None or not scope.start <= k < scope.end:
                continue
            if scope.start >= depth:
                best, depth = func, scope.start
        return best

    def returns(self, func: _Func) -> list[Span]:
        if func.expression:
            return [self.trim(func.start, func.end)]
        spans = []
        for match in _RETURN.finditer(self.code, func.start, func.end):
            if self.innermost(match.start()) is func:
                start = self.next(match.end())
                span = self.trim(start, self.expression_end(start))
                if span[0] < span[1]:
                    spans.append(span)
        return spans

    def number(self, text: str, depth: int = 0) -> float | None:
        tokens: list[object] = []
        k, n = 0, len(text)
        while k < n:
            match = _NUMBER.match(text, k)
            if match is None or match.end() == k:
                return None
            number, operator, name = match.groups()
            if number is not None:
                tokens.append(float(int(number, 16)) if number[:2] in ("0x", "0X") else float(number))
            elif operator is not None:
                tokens.append(operator)
            elif name is not None:
                tokens.append(("name", re.sub(r"\s+", "", name)))
            k = match.end()
        position = [0]

        def peek() -> object:
            return tokens[position[0]] if position[0] < len(tokens) else None

        def take() -> object:
            position[0] += 1
            return tokens[position[0] - 1]

        def expression() -> float:
            value = term()
            while peek() in ("+", "-"):
                value = value + term() if take() == "+" else value - term()
            return value

        def term() -> float:
            value = unary()
            while peek() in ("*", "/", "%"):
                operator, right = take(), unary()
                value = value * right if operator == "*" else value / right if operator == "/" else math.fmod(value, right)
            return value

        def unary() -> float:
            if peek() in ("-", "+"):
                return -unary() if take() == "-" else unary()
            value = atom()
            if peek() == "**":
                take()
                value = value ** unary()
            return value

        def atom() -> float:
            token = take()
            if isinstance(token, float):
                return token
            if token == "(":
                value = expression()
                if take() != ")":
                    raise ValueError
                return value
            if isinstance(token, tuple):
                name = token[1]
                if name in _MATH:
                    return _MATH[name]
                if name in _MATH_CALLS and take() == "(":
                    value = expression()
                    if take() != ")":
                        raise ValueError
                    return float(_MATH_CALLS[name](value))
                if "." not in name:
                    value = self.constant(name, depth)
                    if value is not None:
                        return value
            raise ValueError

        try:
            value = expression()
            if position[0] != len(tokens) or isinstance(value, complex) or not math.isfinite(value):
                return None
            return float(value)
        except (ValueError, ZeroDivisionError, OverflowError, IndexError, TypeError):
            return None

    def constant(self, name: str, depth: int) -> float | None:
        if depth >= 3 or name in self.param_names:
            return None
        if name not in self._constants:
            self._constants[name] = None
            declared = list(re.finditer(r"\b(?:const|let|var)\s+" + re.escape(name) + _ASSIGNED, self.code))
            assigned = re.findall(r"(?<![\w$.])" + re.escape(name) + r"\s*(?:[-+*/%]?=(?![=>])|\+\+|--)", self.code)
            if len(declared) == 1 and len(assigned) == 1:
                start = declared[0].end()
                self._constants[name] = self.number(self.text[start:self.expression_end(start)], depth + 1)
        return self._constants[name]

    def key(self, func: _Func, start: int, end: int, calls: dict, depth: int = 0) -> tuple[str, object]:
        text = self.text[start:end].strip()
        if depth < 2 and text in func.params and re.fullmatch(_NAME, text) and calls.get(id(func)):
            index, found = func.params.index(text), set()
            for caller, args in calls[id(func)]:
                if index < len(args):
                    found.add(self.key(caller, *args[index], calls, depth + 1))
                elif func.defaults[index] is not None:
                    found.add(self.key(func, *func.defaults[index], calls, depth + 1))
                else:
                    found.add(("t", "undefined"))
            if len(found) == 1:
                return found.pop()
        value = self.number(text)
        return ("n", round(value, 9)) if value is not None else ("t", re.sub(r"\s+", "", text))

    def same(self, func: _Func, spans: list[Span], calls: dict) -> bool:
        return len({self.key(func, start, end, calls) for start, end in spans}) == 1

    def vector(self, func: _Func, start: int, end: int, depth: int = 0) -> tuple[_Func, list[Span]] | None:
        start, end = self.trim(start, end)
        text = self.code[start:end]
        if text.startswith("[") and self.pairs.get(start) == end - 1:
            items = self.split(start, end - 1)
            return (func, items) if len(items) == 3 else None
        made = _VECTOR.match(text)
        if made:
            opened = start + made.end() - 1
            close = self.pairs.get(opened)
            if close is None:
                return None
            items = self.split(opened, close) or [(close, close)] * 3
            rest = self.trim(close + 1, end)
            if rest[0] < rest[1]:
                ratio = _KEEPS_RATIO.match(self.code, rest[0])
                tail = self.pairs.get(ratio.end() - 1) if ratio else None
                if ratio is None or tail is None or tail != rest[1] - 1:
                    return None
                if ratio.group(1) == "setScalar":
                    items = [self.trim(ratio.end(), tail)] * 3
            return (func, items) if len(items) == 3 else None
        if depth == 0 and re.fullmatch(_NAME, text):
            scope = self.owner(func, text)
            value = self.single_value(scope, text)
            if value is not None:
                return self.vector(scope, *value, depth + 1)
        return None

    def uneven(self, func: _Func, start: int, end: int, calls: dict) -> bool:
        found = self.vector(func, start, end)
        return found is not None and not self.same(*found, calls)

    def matrix_scales(self, func: _Func, start: int, end: int, calls: dict, depth: int = 0) -> bool:
        start, end = self.trim(start, end)
        for match in _MATRIX_OPS.finditer(self.code, start, end):
            args = self.args(match.end() - 1)
            if not args:
                continue
            if match.group(1) == "makeScale":
                if len(args) == 3 and not self.same(func, args, calls):
                    return True
            elif len(args) == (3 if match.group(1) == "compose" else 1) and self.uneven(func, *args[-1], calls):
                return True
        name = self.code[start:end]
        if depth == 0 and re.fullmatch(_NAME, name):
            scope = self.owner(func, name)
            for match in self.uses(scope, name, _ASSIGNED):
                if self.matrix_scales(scope, match.end(), self.expression_end(match.end()), calls, 1):
                    return True
            for match in self.uses(scope, name, r"(?=\s*\.\s*(?:makeScale|compose|scale)\s*\()"):
                if self.matrix_scales(scope, match.start(), self.expression_end(match.start()), calls, 1):
                    return True
        return False

    def gather(self, func: _Func, spans: list[Span], calls: dict | None = None) -> _Object:
        obj, todo, seen = _Object(calls={key: list(value) for key, value in (calls or {}).items()}), [], set()
        for start, end in spans:
            self.follow(obj, func, start, end, 0, todo)
        while todo:
            func, name, hops = todo.pop()
            if (id(func), name) in seen:
                continue
            if len(seen) >= _NAMES_CAP:
                obj.open = True
                break
            seen.add((id(func), name))
            obj.names.append((func, name, hops))
            for match in self.uses(func, name, _ASSIGNED):
                self.follow(obj, func, match.end(), self.expression_end(match.end()), hops, todo)
            for match in self.uses(func, name, r"\s*(?=[;,)\]}\n]|$)"):
                before = self.prev(match.start() - 1)
                if before < 0 or self.code[before] != "=" or _COMPARED.search(self.code, max(0, before - 2), before + 1):
                    continue
                alias = _BOUND.search(self.code, max(0, before - 80), before + 1)
                if alias and alias.group(1) not in _KEYWORDS:
                    scope = self.owner(self.innermost(match.start()), alias.group(1))
                    if len(self.uses(scope, alias.group(1), _ASSIGNED)) == 1:
                        todo.append((scope, alias.group(1), hops))
                    elif (scope, alias.group(1)) not in obj.weak:
                        obj.weak.append((scope, alias.group(1)))
            self.passed(obj, func, name, hops, todo)
        return obj

    def bind(self, obj: _Object, target: _Func, caller: _Func, args: list[Span]) -> None:
        bound = (caller, args)
        if bound not in obj.calls.setdefault(id(target), []):
            obj.calls[id(target)].append(bound)

    def follow(self, obj: _Object, func: _Func, start: int, end: int, hops: int, todo: list) -> None:
        start, end = self.trim(start, end)
        text = self.code[start:end]
        if not text or (id(func), start, end) in obj.followed:
            return
        if len(obj.followed) >= 4 * _NAMES_CAP:
            obj.open = True
            return
        obj.followed.add((id(func), start, end))
        if re.fullmatch(_NAME, text):
            if text in _KEYWORDS:
                return
            scope = self.owner(func, text)
            todo.append((scope, text, hops))
            if text in scope.params:
                index = scope.params.index(text)
                for caller, args in list(obj.calls.get(id(scope), ())):
                    if index < len(args):
                        self.follow(obj, caller, *args[index], hops, todo)
            return
        obj.made.append((func, start, end))
        mesh = _MESH.match(text)
        if mesh:
            args = self.args(start + mesh.end() - 1)
            if args:
                obj.meshes.append((func, *args[0]))
            return
        call = _CALL.match(text)
        if call is None or call.group(1) in _KEYWORDS or self.pairs.get(start + call.end() - 1) != end - 1:
            return
        target = self.resolve(call.group(1), start)
        if target is None or hops >= _LEVELS:
            obj.open = obj.open or call.group(1) not in _GLOBALS
            return
        self.bind(obj, target, func, self.args(start + call.end() - 1) or [])
        for r_start, r_end in self.returns(target):
            self.follow(obj, target, r_start, r_end, hops + 1, todo)

    def passed(self, obj: _Object, func: _Func, name: str, hops: int, todo: list) -> None:
        code = self.code
        for match in self.uses(func, name, r"(?=\s*[,)\]}])"):
            k = match.start()
            before = self.prev(k - 1)
            if before < 0 or code[before] not in "(,[{:":
                continue
            opened = self.opener(k - 1)
            if opened is None:
                continue
            if code[opened] != "(":
                obj.open = True
                continue
            close = self.pairs.get(opened)
            head = _CALLEE.search(code, max(0, opened - 80), opened)
            after = self.next(close + 1) if close is not None else len(code)
            if (close is None or head is None or head.group(2) in _KEYWORDS
                    or _DECLARED_FUNCTION.search(code, max(0, head.start() - 16), head.start())
                    or (after < len(code) and (code[after] == "{" or code.startswith("=>", after)))):
                continue
            args = self.split(opened, close)
            index = next((i for i, (a, b) in enumerate(args) if a <= k < b), None)
            if index is None:
                continue
            callee = head.group(2)
            if head.group(1):
                receiver = _RECEIVER.search(code, max(0, head.start() - 80), head.start())
                if index == 0 and callee in _FACTORY_ADDS and receiver and self.factory(receiver.group(1)):
                    obj.open = True
                    continue
                if callee in ("add", "attach"):
                    continue
                methods = [f for f in self.named.get(callee, ()) if f.method]
                if len(methods) != 1:
                    continue
                target = methods[0]
            else:
                target = self.resolve(callee, opened)
                if target is None:
                    obj.open = obj.open or callee not in _GLOBALS
                    continue
            params = target.params
            param = params[index] if index < len(params) else ""
            if (hops >= _LEVELS or target.loose or not param or param.startswith("...")
                    or any(p.startswith("...") for p in params[:index])):
                obj.open = True
                continue
            self.bind(obj, target, func, args)
            todo.append((target, param, hops + 1))

    def children(self, obj: _Object) -> list[tuple[_Func, int, int]] | None:
        if obj.open or any(self.attaches(scope, name) for scope, name in obj.weak):
            return None
        kids = []
        for func, name, _ in obj.names:
            for match in self.uses(func, name, r"\s*\.\s*(add|attach|copy|children)\b"):
                if match.group(1) == "children":
                    if _CHILDREN_WRITE.match(self.code, match.end()):
                        return None
                    continue
                opened = self.next(match.end())
                if opened >= len(self.code) or self.code[opened] != "(":
                    continue
                args = self.args(opened)
                if (args is None or match.group(1) == "copy" or name in func.params or self.innermost(match.start()) is not func
                        or self.in_loop(func, match.start())):
                    return None
                for start, end in args:
                    if self.code.startswith("...", start):
                        return None
                    kids.append((func, start, end))
        return kids

    def attaches(self, func: _Func, name: str) -> bool:
        if self.uses(func, name, r"\s*\.\s*(?:add|attach|copy)\s*\("):
            return True
        if any(_CHILDREN_WRITE.match(self.code, m.end()) for m in self.uses(func, name, r"\s*\.\s*children\b")):
            return True
        probe = _Object()
        self.passed(probe, func, name, _LEVELS, [])
        return probe.open

    def scaled(self, obj: _Object) -> bool:
        axes: list[tuple[str, str, tuple[str, object]]] = []
        others: set[tuple[str, object]] = set()
        calls = obj.calls
        for func, name, _ in obj.names:
            for match in self.uses(func, name, r"\s*\.\s*scale\s*\.\s*(" + _NAME + r")"):
                op = match.group(1)
                if op in ("x", "y", "z"):
                    assign = _ASSIGN.match(self.code, match.end())
                    if assign:
                        k = assign.end()
                        chain = _use(name, r"\s*\.\s*scale\s*\.\s*[xyz]" + _ASSIGN.pattern)
                        while (link := chain.match(self.code, self.next(k))) is not None and link.group(1) == "=":
                            k = link.end()
                        axes.append((op, assign.group(1), self.key(func, *self.trim(k, self.expression_end(k)), calls)))
                    continue
                opened = self.next(match.end())
                if opened >= len(self.code) or self.code[opened] != "(":
                    continue
                args = self.args(opened)
                if args is None:
                    return True
                if op == "set":
                    if len(args) != 3 or any(self.code.startswith("...", a) for a, _ in args) or not self.same(func, args, calls):
                        return True
                    others.add(self.key(func, *args[0], calls))
                elif op in _AXIS_SETTERS:
                    if len(args) != 1:
                        return True
                    axes.append((_AXIS_SETTERS[op], "=", self.key(func, *args[0], calls)))
                elif op == "setComponent":
                    index = self.number(self.text[args[0][0]:args[0][1]]) if len(args) == 2 else None
                    if index not in (0.0, 1.0, 2.0):
                        return True
                    axes.append(("xyz"[int(index)], "=", self.key(func, *args[1], calls)))
                elif op in _VECTOR_WRITES:
                    found = self.vector(func, *args[0]) if len(args) == 1 else None
                    if found is None or not self.same(*found, calls):
                        return True
                    others.add(self.key(found[0], *found[1][0], calls) if op in ("copy", "fromArray") else ("rel", op))
                elif op == "setScalar" and len(args) == 1:
                    others.add(self.key(func, *args[0], calls))
                elif op in _RATIO_WRITES:
                    others.add(("rel", op))
                elif op in _OTHER_WRITES:
                    return True
            for match in self.uses(func, name, r"\s*\.\s*applyMatrix4\s*\("):
                args = self.args(match.end() - 1)
                if args and self.matrix_scales(func, *args[0], calls):
                    return True
            for match in self.uses(func, name, r"\s*\.\s*matrix(?=\s*\.\s*(?:makeScale|compose|scale)\s*\()"):
                if self.matrix_scales(func, match.start(), self.expression_end(match.start()), calls, 1):
                    return True
        live = [(axis, op, value) for axis, op, value in axes
                if not (op in ("*=", "/=") and value == _ONE) and not (op in ("+=", "-=") and value == _ZERO)]
        if not live:
            return False
        groups = {(op, value) for _, op, value in live}
        if len(groups) == 1 and {axis for axis, _, _ in live} == {"x", "y", "z"}:
            return False
        if len(groups) == 1:
            op, value = groups.pop()
            if op == "=" and (others == {value} or (not others and value == _ONE)):
                return False
        return True

    def geometry_op(self, func: _Func, op: str, opened: int, calls: dict) -> bool:
        args = self.args(opened)
        if not args:
            return False
        if op == "scale":
            return len(args) == 3 and not self.same(func, args, calls)
        return len(args) == 1 and self.matrix_scales(func, *args[0], calls)

    def mesh_stretched(self, obj: _Object) -> bool:
        spans = list(obj.meshes)
        for func, name, _ in obj.names:
            for match in self.uses(func, name, r"\s*\.\s*geometry\s*(?:\.\s*(scale|applyMatrix4)\s*\(|=(?![=>]))"):
                if match.group(1) is None:
                    spans.append((func, match.end(), self.expression_end(match.end())))
                elif self.geometry_op(func, match.group(1), match.end() - 1, obj.calls):
                    return True
        for func, start, end in spans:
            geometry = self.gather(func, [(start, end)], obj.calls)
            for scope, made_start, made_end in geometry.made:
                for op in _GEOMETRY_OPS.finditer(self.code, made_start, made_end):
                    if self.at_top(made_start, op.start()) and self.geometry_op(scope, op.group(1), op.end() - 1, geometry.calls):
                        return True
            for scope, name, _ in geometry.names:
                for match in self.uses(scope, name, r"\s*\.\s*(scale|applyMatrix4)\s*\("):
                    if self.geometry_op(scope, match.group(1), match.end() - 1, geometry.calls):
                        return True
        return False

    def main(self) -> _Func | None:
        match = _MAIN.search(self.code) or _EXPORT.search(self.code)
        close = self.pairs.get(match.end() - 1) if match else None
        if close is None:
            return None
        brace = self.next(close + 1)
        return next((func for func in self.funcs if func.start == brace), None)

    def stretched(self) -> bool:
        main = self.main()
        if main is None:
            return False
        obj = self.gather(main, self.returns(main))
        for level in range(_LEVELS + 1):
            if self.scaled(obj):
                return True
            kids = self.children(obj)
            if kids is None or len(kids) > 1:
                return False
            if not kids:
                return self.mesh_stretched(obj)
            if level == _LEVELS or obj.meshes:
                return False
            func, start, end = kids[0]
            obj = self.gather(func, [(start, end)], obj.calls)
        return False


EDIT_FLAG_RATIO = 1.05
_EDIT_ORDER = ("flag", "grey", "unknown", "remap", "region", "partial", "mirror", "uniform")
_EDIT_TINY = 1e-6
_EDIT_CONDITIONS = 6
_EDIT_ALTERNATIVES = 16
_FOR_OF = re.compile(r"\bfor\s*\(\s*(?:const|let|var)\s+(" + _NAME + r")\s+of\b")
_FOR_COUNT = re.compile(r"for\s*\(\s*(?:let|var)\s+(" + _NAME + r")\s*=\s*([^;,]*?)\s*(?:,[^;]*)?;\s*\1\s*(<=?)\s*([^;]+?)\s*;"
                        r"\s*([^)]*?)\s*\)")
_KEYWORD = re.compile(r"(if|for|while|switch|with)\b\s*\(|(do|try|else)\b|(function)\b\s*\*?\s*" + _NAME + r"\s*\(|(return|"
                      r"continue|break)\b")
_DECLARATION = re.compile(r"(?:const|let|var)\b\s*")
_TRAVERSE = r"\s*\.\s*traverse(?:Visible)?\s*\("
_EACH = r"\s*\.\s*children\s*(?:\.\s*(?:slice|concat)\s*\(\s*\)\s*)?\.\s*(?:forEach|map)\s*\("
_CHILDREN_COPY = (r"(?:{n}\s*\.\s*children(?:\s*\.\s*(?:slice|concat)\s*\(\s*\))?|\[\s*\.\.\.\s*{n}\s*\.\s*children\s*\]"
                  r"|Array\s*\.\s*from\s*\(\s*{n}\s*\.\s*children\s*\)|{n}\s*\.\s*children\s*\.\s*filter\s*\((?P<f>.*)\))")
_SPREAD_EACH = re.compile(r"(?:Array\s*\.\s*from\s*\(\s*|\[\s*\.\.\.\s*)(" + _NAME + r")\s*\.\s*children\s*[\])]\s*\.\s*"
                          r"(?:forEach|map)\s*\(")
_PRESENCE = re.compile(r"\.(?:isMesh|isLine|isLineSegments|isLineLoop|isPoints|isSkinnedMesh|isSprite|isObject3D|isGroup|isScene"
                       r"|isLight|isCamera|isBufferGeometry|geometry|material|visible|attributes|position|count)$")
_TERM = re.compile(r"\s*(?:(?P<num>0[xX][0-9a-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>" + _NAME + r"(?:\s*\.\s*"
                   + _NAME + r")*)|(?P<op>\*\*|[-+*/%()\[\],?:]))")
_AXIS_WRITES = {"setX": 0, "setY": 1, "setZ": 2}
_AXES = "xyz"
_SET_MADE = re.compile(r"new\s+(?:Weak)?(?:Set|Map)\s*\(")
_MATRIX_SETS = (r"(?=\s*\.\s*(?:make\w*|compose|scale|multiply|premultiply|multiplyMatrices|copy|set|identity|invert|fromArray"
                r"|lookAt|extractRotation|setPosition)\s*\()")
_VECTOR_READS = frozenset("clone length lengthSq manhattanLength distanceTo distanceToSquared dot equals toArray getComponent "
                          "angleTo".split())
_NO_AXES = {"x": None, "y": None, "z": None}
_EDIT_SITES = 16
_EDIT_DEPTH = 150
_COMPOUND = r"(?:\s*(?:\*\*|<<|>>>?|&&|\|\||\?\?|[-+*/%&|^])=(?!=)|\s*(?:\+\+|--))"
_EMPTY_SET = re.compile(r"\s*new\s+(?:Weak)?Set\s*\(\s*(?:\[\s*\]\s*)?\)")
_CLEAR = re.compile(r"(?:(?<![\w$])(" + _NAME + r")\s*)?\.\s*clear\s*\(\s*\)|\.\s*children\s*\.\s*length\s*=(?!=)")
_NOT_NODES = frozenset("position scale rotation quaternion up matrix matrixWorld min max center color emissive offset repeat"
                       .split())
_NOT_NODE_MADE = re.compile(r"\s*(?:new\s+(?:THREE\s*\.\s*)?(?:Vector[234]|Color|Euler|Quaternion|Matrix[34]|Box[23]|Sphere"
                            r"|Spherical|Plane|Ray)\s*\(|[^;\n]*\.\s*(?:getCenter|getSize|getWorldPosition|getWorldScale"
                            r"|getWorldDirection)\s*\()")
_CHAINED_AXIS = re.compile(r"\s*" + _NAME + r"(?:\s*\.\s*" + _NAME + r")*\s*\.\s*scale\s*\.\s*[xyz]\s*=(?![=>])")
_HAS_KIND = frozenset("isMesh isSkinnedMesh isObject3D isBufferGeometry geometry material attributes position visible count"
                      .split())
_LACKS_KIND = frozenset("isGroup isScene isLight isCamera isLine isLineSegments isLineLoop isPoints isSprite".split())


class _TooDeep(Exception):
    pass


def _bounded(method):
    def bounded(self, *args):
        self._depth += 1
        try:
            if self._depth > _EDIT_DEPTH:
                raise _TooDeep
            return method(self, *args)
        finally:
            self._depth -= 1
    bounded.__doc__ = method.__doc__
    return bounded


@dataclass
class _Edit:
    at: int
    factors: list[tuple[float, float, float]] | None
    note: str = ""
    guards: list[tuple[str, bool]] = field(default_factory=list)
    presence: bool = False


@dataclass
class _Loop:
    kind: str
    at: int
    owner: _Func
    end: int
    lo: int
    hi: int
    part: str
    callback: bool
    reach: str
    names: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    fill: int | None = None


@dataclass
class EditCase:
    verdict: str
    kind: str
    line: int
    ratio: float | None = None
    factors: tuple[float, float, float] | None = None
    why: str = ""
    alternatives: tuple = ()

    def text(self) -> str:
        factors = "" if self.factors is None else " (" + ", ".join(f"{v:.4g}" for v in self.factors) + ")"
        ratio = "" if self.ratio is None else f" ratio {self.ratio:.4g}"
        return f"{self.verdict} {self.kind} L{self.line}{factors}{ratio}" + (f": {self.why}" if self.why else "")


def edit_report(raw: str) -> list[EditCase]:
    if not raw:
        return []
    try:
        cases = _Edits(raw).cases()
    except Exception:
        return []
    return sorted(cases, key=lambda case: (_EDIT_ORDER.index(case.verdict), case.line))


def stretches_by_edits(raw: str) -> bool:
    return any(case.verdict == "flag" for case in edit_report(raw))


class _Edits(_Module):
    def __init__(self, text: str) -> None:
        super().__init__(text)
        self._attaching: dict[int, bool] = {}
        self._single: dict[tuple[int, str], Span | None] = {}
        self._entries: dict[tuple[int, int, int, int], int | None] = {}
        self._depth = 0

    def single_value(self, func: _Func, name: str) -> Span | None:
        key = (id(func), name)
        if key not in self._single:
            value = super().single_value(func, name)
            if value is not None and (self.uses(func, name, _COMPOUND) or self.stepped(func, name)):
                value = None
            self._single[key] = value
        return self._single[key]

    def constant(self, name: str, depth: int) -> float | None:
        if re.search(r"(?:\+\+|--)\s*" + re.escape(name) + r"(?![\w$])", self.code):
            return None
        return super().constant(name, depth)

    def stepped(self, func: _Func, name: str) -> bool:
        pattern = re.compile(r"(?:\+\+|--)\s*(" + re.escape(name) + r")(?![\w$])")
        return any(self.visible(func, name, m.start(1)) for m in pattern.finditer(self.code, func.start, func.end))

    def cases(self) -> list[EditCase]:
        main = self.main()
        if main is None:
            return []
        obj = self.gather(main, self.returns(main))
        chain = [obj]
        for _ in range(_LEVELS):
            kids = None if obj.meshes else self.children(obj)
            if kids is None or len(kids) != 1:
                break
            func, start, end = kids[0]
            obj = self.gather(func, [(start, end)], obj.calls)
            chain.append(obj)
        cases, seen = [], set()
        for holder in chain:
            for loop in self.part_loops(holder):
                if (loop.at, loop.lo) in seen:
                    continue
                seen.add((loop.at, loop.lo))
                sites = holder.calls.get(id(loop.owner), [])
                if loop.owner is main or not 2 <= len(sites) <= _EDIT_SITES:
                    case = self.loop_case(main, holder, loop)
                    if case is not None:
                        cases.append(case)
                    continue
                for caller, args in sites:
                    calls = {key: list(value) for key, value in holder.calls.items()}
                    calls[id(loop.owner)] = [(caller, args)]
                    case = self.loop_case(main, holder, loop, calls)
                    if case is not None:
                        at = args[0][0] if args else loop.at
                        case.why = "; ".join(filter(None, [case.why, f"run by the call at L{self.text.count(chr(10), 0, at) + 1}"]))
                        cases.append(case)
        last = chain[-1]
        if last.meshes and self.children(last) == []:
            cases += self.sole_cases(last)
        together = self.together(cases)
        return cases + ([together] if together is not None else [])

    def together(self, cases: list[EditCase]) -> EditCase | None:
        whole = [case for case in cases if case.verdict in ("flag", "grey") and case.factors is not None]
        if len(whole) < 2:
            return None
        options = [list(case.alternatives) or [case.factors] for case in whole]
        if math.prod(len(o) for o in options) > 4 * _EDIT_ALTERNATIVES:
            options = [[case.factors] for case in whole]
        lowest, lowest_factors = math.inf, None
        for combo in itertools.product(*options):
            f = [1.0, 1.0, 1.0]
            for triple in combo:
                f = [a * b for a, b in zip(f, triple)]
            ratio = self.ratio(f)
            if ratio < lowest:
                lowest, lowest_factors = ratio, tuple(round(v, 6) for v in f)
        if lowest_factors is None or lowest <= 1 + _EDIT_TINY:
            return None
        verdict = "flag" if lowest >= EDIT_FLAG_RATIO - 1e-9 else "grey"
        return EditCase(verdict, "loops together", min(case.line for case in whole), round(lowest, 6), lowest_factors,
                        f"{len(whole)} loops, each over every part, multiplied")

    @_bounded
    def statement_end(self, k: int, hi: int) -> int:
        code, n = self.code, min(hi, len(self.code))
        if k >= n:
            return n
        if code[k] == "{":
            close = self.pairs.get(k)
            return min(close + 1, n) if close is not None else n
        match = _KEYWORD.match(code, k)
        if match and match.group(1):
            close = self.pairs.get(match.end() - 1)
            if close is None:
                return n
            end = self.statement_end(self.next(close + 1), hi)
            if match.group(1) == "if":
                after = self.next(end)
                if self.word_at(after, "else"):
                    return self.statement_end(self.next(after + 4), hi)
            return end
        if match and match.group(2):
            end = self.statement_end(self.next(k + len(match.group(2))), hi)
            if match.group(2) == "do":
                tail = re.compile(r"\s*while\s*\(").match(code, end)
                close = self.pairs.get(tail.end() - 1) if tail else None
                return close + 1 if close is not None else end
            if match.group(2) == "try":
                while True:
                    tail = re.compile(r"\s*(?:catch\s*(?:\([^)]*\))?\s*|finally\s*)\{").match(code, end)
                    close = self.pairs.get(tail.end() - 1) if tail else None
                    if close is None:
                        break
                    end = close + 1
            return end
        if match and match.group(3):
            brace = code.find("{", match.end())
            close = self.pairs.get(brace) if brace >= 0 else None
            return close + 1 if close is not None else n
        j = k
        while j < n:
            c = code[j]
            if c in "([{":
                close = self.pairs.get(j)
                if close is None:
                    return n
                j = close + 1
                continue
            if c == ";":
                return j + 1
            if c in ")]}":
                return j
            if c == "\n":
                head = code[k:j].rstrip()
                after = self.next(j)
                if head and head[-1] not in _CONTINUES and (after >= n or code[after] not in _LEADS):
                    return j
            j += 1
        return n

    def word_at(self, k: int, word: str) -> bool:
        end = k + len(word)
        code = self.code
        return code.startswith(word, k) and not (end < len(code) and (code[end].isalnum() or code[end] in "_$"))

    def statements(self, lo: int, hi: int) -> list[Span]:
        out, k = [], self.next(lo)
        while k < hi:
            if self.code[k] in ";,":
                k = self.next(k + 1)
                continue
            if self.code[k] in ")]}":
                break
            end = max(self.statement_end(k, hi), k + 1)
            out.append((k, end))
            k = self.next(end)
        return out

    @_bounded
    def walk(self, lo: int, hi: int, conds: list, out: list, callback: bool, inner: bool) -> None:
        conds = list(conds)
        for s0, s1 in self.statements(lo, hi):
            code = self.code
            if code[s0] == "{":
                self.walk(s0 + 1, s1 - 1, conds, out, callback, inner)
                continue
            match = _KEYWORD.match(code, s0)
            word = (match.group(1) or match.group(2) or (match.group(3) and "function") or match.group(4)) if match else None
            if word == "if":
                close = self.pairs.get(match.end() - 1)
                if close is None:
                    continue
                cond = (match.end(), close)
                body = self.next(close + 1)
                end = self.statement_end(body, s1)
                self.walk_one(body, end, conds + [(cond, True)], out, callback, inner)
                after = self.next(end)
                otherwise = self.word_at(after, "else") and after < s1
                if otherwise:
                    self.walk_one(self.next(after + 4), s1, conds + [(cond, False)], out, callback, inner)
                if not otherwise and self.leaves(body, end, callback, inner):
                    conds = conds + [(cond, False)]
                continue
            if word in ("for", "while", "with", "do"):
                if word == "do":
                    body = self.next(s0 + 2)
                else:
                    close = self.pairs.get(match.end() - 1)
                    if close is None:
                        continue
                    body = self.next(close + 1)
                out.append((s0, body, conds))
                self.walk_one(body, self.statement_end(body, s1), conds, out, callback, inner or word != "with")
                continue
            if word == "try":
                block = self.next(s0 + 3)
                if block < s1 and self.code[block] == "{" and block in self.pairs:
                    self.walk(block + 1, self.pairs[block], conds, out, callback, inner)
                    rest = self.next(self.pairs[block] + 1)
                    if rest < s1:
                        out.append((rest, s1, conds + [((rest, rest), True)]))
                    continue
            if word in ("switch", "try", "else"):
                out.append((s0, s1, conds + [((s0, s0), True)]))
                continue
            if word == "function":
                continue
            out.append((s0, s1, conds))

    def walk_one(self, lo: int, hi: int, conds: list, out: list, callback: bool, inner: bool) -> None:
        if lo < hi and self.code[lo] == "{":
            self.walk(lo + 1, hi - 1, conds, out, callback, inner)
        else:
            self.walk(lo, hi, conds, out, callback, inner)

    @_bounded
    def leaves(self, lo: int, hi: int, callback: bool, inner: bool) -> bool:
        if lo < hi and self.code[lo] == "{":
            parts = self.statements(lo + 1, hi - 1)
            return bool(parts) and self.leaves(*parts[-1], callback, inner)
        match = re.compile(r"(return|continue|break)\b").match(self.code, lo)
        if not match:
            return False
        return match.group(1) == "return" or not inner

    def guards_at(self, out: list, k: int) -> list | None:
        code = self.code
        for s0, s1, conds in out:
            if not s0 <= k < s1:
                continue
            found, left, j = list(conds), s0, s0
            while j < k:
                c = code[j]
                if c in "([{" and j in self.pairs:
                    if self.pairs[j] >= k:
                        break
                    j = self.pairs[j] + 1
                    continue
                if code.startswith("&&", j) or code.startswith("||", j):
                    found.append(((left, j), code[j] == "&"))
                    j += 2
                    left = j
                    continue
                if c == "?" and not code.startswith("?.", j) and not code.startswith("??", j):
                    colon = self.ternary(j + 1, s1)
                    found.append(((left, j), colon is None or k < colon))
                    if colon is not None and k > colon:
                        j = colon + 1
                    else:
                        j += 1
                    left = j
                    continue
                if c == "=" and not code.startswith("==", j) and code[j - 1] not in "=!<>" and not code.startswith("=>", j):
                    left = j + 1
                j += 1
            return found
        return None

    def ternary(self, start: int, end: int) -> int | None:
        k, depth = start, 0
        while k < end:
            c = self.code[k]
            if c in "([{" and k in self.pairs:
                k = self.pairs[k] + 1
                continue
            if c == "?" and not self.code.startswith("?.", k):
                depth += 1
            elif c == ":":
                if depth == 0:
                    return k
                depth -= 1
            k += 1
        return None

    def atoms(self, start: int, end: int, negated: bool = False) -> list[tuple[str, bool]]:
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        code, cuts, k = self.code, [], start
        while k < end:
            c = code[k]
            if c in "([{" and k in self.pairs:
                k = self.pairs[k] + 1
                continue
            if code.startswith("&&", k) or code.startswith("||", k):
                cuts.append(k)
                k += 2
                continue
            k += 1
        if cuts:
            out, last = [], start
            for cut in cuts:
                out += self.atoms(last, cut, negated)
                last = cut + 2
            return out + self.atoms(last, end, negated)
        while start < end and code[start] == "!" and not code.startswith("!=", start):
            negated = not negated
            start = self.next(start + 1)
        if start < end and code[start] == "(" and self.pairs.get(start) == end - 1:
            return self.atoms(start + 1, end - 1, negated)
        return [(re.sub(r"\s+", "", self.text[start:end]), negated)] if start < end else []

    def condition(self, span: Span, holders: list[str], dedup: set[str], plain: tuple[str, ...] = (),
                  polarity: bool | None = None) -> tuple[str | None, bool, bool]:
        if span[0] == span[1]:
            return f"@{span[0]}", False, False
        atoms = self.atoms(*span)
        if polarity is not None and len(atoms) == 1:
            atom, negated = atoms[0]
            kind = self.kind_test(atom, holders, dedup, plain)
            if kind is not None:
                if (polarity != negated) == (kind == "has"):
                    return None, True, False
                return atom, False, negated
        tests, presence = [], False
        for atom, negated in atoms:
            if atom in plain or self.is_presence(atom, holders, dedup):
                presence = True
                continue
            tests.append((atom, negated))
        if not tests:
            return None, presence, False
        holder = "(?:" + "|".join(re.escape(h) for h in holders) + ")"
        if len(tests) == 1:
            atom, negated = tests[0]
            return ("inst" if re.fullmatch(holder + r"\.isInstancedMesh", atom) else atom), presence, negated
        return "&".join(sorted(("!" if n else "") + a for a, n in tests)), presence, False

    @staticmethod
    def is_presence(test: str, holders: list[str], dedup: set[str]) -> bool:
        holder = "(?:" + "|".join(re.escape(h) for h in holders) + ")"
        if re.fullmatch(holder + r"(?:\.[A-Za-z_$][\w$]*)+", test) and _PRESENCE.search(test):
            return True
        if re.fullmatch(r"Array\.isArray\(" + holder + r"\.material\)", test):
            return True
        if re.fullmatch(holder + r"\.type(?:===|==|!==|!=)(['\"])\w*\1", test):
            return True
        found = re.fullmatch(r"(" + _NAME + r")\.has\(.*\)", test)
        return bool(found and found.group(1) in dedup)

    @staticmethod
    def kind_test(test: str, holders: list[str], dedup: set[str], plain: tuple[str, ...]) -> str | None:
        if test in plain:
            return "has"
        holder = "(?:" + "|".join(re.escape(h) for h in holders) + ")"
        found = re.fullmatch(holder + r"((?:\.[A-Za-z_$][\w$]*)+)", test)
        if found:
            props = found.group(1).split(".")[1:]
            if props == ["count"]:
                return "lacks"
            return "has" if props[-1] in _HAS_KIND else "lacks" if props[-1] in _LACKS_KIND else None
        typed = re.fullmatch(holder + r"\.type(===|==|!==|!=)(['\"])(\w*)\2", test)
        if typed:
            mesh = typed.group(3) in ("Mesh", "SkinnedMesh")
            return "has" if mesh != typed.group(1).startswith("!") else "lacks"
        found = re.fullmatch(r"(" + _NAME + r")\.has\(.*\)", test)
        return "lacks" if found and found.group(1) in dedup else None

    def values(self, func: _Func, start: int, end: int, calls: dict, depth: int = 0) -> set[float] | None:
        start, end = self.trim(start, end)
        if start >= end:
            return None
        value = self.number(self.text[start:end])
        if value is not None:
            return {round(value, 9)}
        if depth >= 4:
            return None
        code = self.code
        if code[start] == "(" and self.pairs.get(start) == end - 1:
            return self.values(func, start + 1, end - 1, calls, depth + 1)
        ask = self.top_question(start, end)
        if ask is not None:
            colon = self.ternary(ask + 1, end)
            if colon is None:
                return None
            a = self.values(func, ask + 1, colon, calls, depth + 1)
            b = self.values(func, colon + 1, end, calls, depth + 1)
            return a | b if a is not None and b is not None else None
        word = code[start:end]
        if re.fullmatch(_NAME, word):
            scope = self.owner(self.innermost(start) if func is None else func, word)
            if word in scope.params:
                index = scope.params.index(word)
                found: set[float] = set()
                for caller, args in calls.get(id(scope), ()):
                    if index < len(args):
                        got = self.values(caller, *args[index], calls, depth + 1)
                    elif scope.defaults[index] is not None:
                        got = self.values(scope, *scope.defaults[index], calls, depth + 1)
                    else:
                        got = None
                    if got is None:
                        return None
                    found |= got
                return found or None
            single = self.single_value(scope, word)
            return self.values(scope, *single, calls, depth + 1) if single is not None else None
        pieces, last = [], start
        for match in re.finditer(r"(?<![\w$.])" + _NAME + r"(?![\w$])", code[start:end]):
            k, name = start + match.start(), match.group()
            after = self.next(k + len(name))
            if name in _KEYWORDS or (after < end and code[after] in ".(["):
                continue
            if name == "Math" or self.text[k:k + len(name)] in ("PI", "E"):
                continue
            got = self.values(func, k, k + len(name), calls, depth + 1)
            if got is None or len(got) != 1:
                return None
            pieces += [self.text[last:k], "(" + repr(next(iter(got))) + ")"]
            last = k + len(name)
        if not pieces:
            return None
        value = self.number("".join(pieces) + self.text[last:end])
        return {round(value, 9)} if value is not None else None

    def top_question(self, start: int, end: int) -> int | None:
        k = start
        while k < end:
            c = self.code[k]
            if c in "([{" and k in self.pairs:
                k = self.pairs[k] + 1
                continue
            if c == "?" and not self.code.startswith("?.", k) and not self.code.startswith("??", k):
                return k
            k += 1
        return None

    def triples(self, func: _Func, spans: list[Span], calls: dict) -> list[tuple[float, float, float]] | None:
        if len(spans) != 3:
            return None
        got = [self.values(func, *span, calls) for span in spans]
        if any(g is None for g in got) or math.prod(len(g) for g in got) > _EDIT_ALTERNATIVES:
            return None
        return [tuple(t) for t in itertools.product(*got)]

    def matrix_factors(self, func: _Func, start: int, end: int, calls: dict, depth: int = 0, within: Span | None = None,
                       at: int | None = None):
        start, end = self.trim(start, end)
        code = self.code
        name = code[start:end]
        if re.fullmatch(_NAME, name) and name not in _KEYWORDS:
            return self.matrix_variable(func, name, calls, depth, within, start if at is None else at)
        found = []
        head = re.compile(r"(" + _NAME + r")\s*\.\s*clone\s*\(\s*\)").match(code, start)
        if head and head.group(1) not in _KEYWORDS:
            found.append(self.matrix_variable(func, head.group(1), calls, depth, None, start))
        for match in re.finditer(r"\.\s*(makeScale|compose|scale|multiply|premultiply|multiplyMatrices)\s*\(", code[start:end]):
            opened = start + match.end() - 1
            if self.opener(opened - 1) is not None and self.opener(opened - 1) >= start:
                continue
            if match.group(1) in ("makeScale", "compose", "scale"):
                found.append(self.matrix_call(func, match.group(1), opened, calls))
            else:
                found += [self.matrix_factors(func, *span, calls, depth + 1, at=span[0]) for span in self.args(opened) or []]
        if "unknown" in found:
            return "unknown"
        return self.product([f for f in found if f])

    def matrix_call(self, func: _Func, method: str, opened: int, calls: dict):
        args = self.args(opened)
        if not args:
            return None
        if method == "makeScale":
            scope, spans = func, args if len(args) == 3 else None
        else:
            vector = self.vector(func, *args[-1]) if len(args) == (3 if method == "compose" else 1) else None
            scope, spans = vector if vector else (func, None)
        triple = self.triples(scope, spans, calls) if spans else None
        return "unknown" if triple is None else triple

    def matrix_variable(self, func: _Func, name: str, calls: dict, depth: int, within: Span | None, at: int):
        if depth >= 3:
            return None
        code, scope = self.code, self.owner(func, name)
        if name in scope.params and calls.get(id(scope)):
            index, found = scope.params.index(name), []
            for caller, args in calls[id(scope)]:
                got = self.matrix_factors(caller, *args[index], calls, depth + 1) if index < len(args) else None
                if got == "unknown":
                    return got
                found += got or [(1.0, 1.0, 1.0)]
            return [tuple(t) for t in dict.fromkeys(found)] if any(t != (1.0, 1.0, 1.0) for t in found) else None
        sets = [*self.uses(scope, name, r"\s*=(?![=>])"), *self.uses(scope, name, _MATRIX_SETS)]
        if within is not None and any(within[0] <= m.start() < within[1] for m in sets):
            sets = [m for m in sets if within[0] <= m.start() < within[1]]
        sets = sorted((m for m in sets if m.start() < at), key=lambda m: m.start()) or sorted(sets, key=lambda m: m.start())
        steps = []
        for match in sets:
            if code[match.end() - 1] == "=":
                piece = (match.end(), self.expression_end(match.end()))
                steps.append((True, self.matrix_factors(scope, *piece, calls, depth + 1, at=piece[0])))
                continue
            method = re.compile(r"\s*\.\s*(" + _NAME + r")\s*\(").match(code, match.end())
            if method is None:
                continue
            word, opened = method.group(1), method.end() - 1
            if word in ("makeScale", "compose"):
                steps.append((True, self.matrix_call(scope, word, opened, calls)))
            elif word == "scale":
                steps.append((False, self.matrix_call(scope, word, opened, calls)))
            elif word in ("multiply", "premultiply", "multiplyMatrices", "copy"):
                parts = [self.matrix_factors(scope, *span, calls, depth + 1, at=span[0]) for span in self.args(opened) or []]
                steps.append((word in ("multiplyMatrices", "copy"), "unknown" if "unknown" in parts else
                              self.product([p for p in parts if p])))
            elif word == "invert":
                steps.append((False, "invert"))
            elif word == "makeShear":
                steps.append((True, "unknown"))
            elif word != "setPosition":
                steps.append((True, None))
        last = max((i for i, (replaces, _) in enumerate(steps) if replaces), default=0)
        found: list = []
        for _, factors in steps[last:]:
            if factors == "unknown":
                return factors
            if factors == "invert":
                found = [[tuple(1.0 / v if v else 0.0 for v in triple) for triple in alternatives] for alternatives in found]
            elif factors:
                found.append(factors)
        return self.product(found)

    @staticmethod
    def product(found: list):
        if not found:
            return None
        product = [(1.0, 1.0, 1.0)]
        for alternatives in found:
            product = [tuple(round(a * b, 9) for a, b in zip(p, alt)) for p in product for alt in alternatives]
            product = list(dict.fromkeys(product))[:_EDIT_ALTERNATIVES]
        return None if product == [(1.0, 1.0, 1.0)] else product

    def vertex_edits(self, func: _Func, lo: int, hi: int, geometries: list[str], calls: dict) -> list[_Edit]:
        code, raw = self.code, self.text
        geometry = "(?:" + "|".join(geometries) + ")"
        attribute = [geometry + r"\s*\.\s*attributes\s*\.\s*position(?![\w$])",
                     geometry + r"""\s*\.\s*attributes\s*\[\s*['"]position['"]\s*\]""",
                     geometry + r"""\s*\.\s*getAttribute\s*\(\s*['"]position['"]\s*\)"""]
        names: set[str] = set()
        for pattern in attribute:
            for match in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*=(?![=>])\s*" + pattern + r"(?!\s*[.\[])", raw[lo:hi]):
                if code[lo + match.start(1)] == raw[lo + match.start(1)]:
                    names.add(match.group(1))
        handle = "(?:" + "|".join([*attribute, *(r"(?<![\w$.])" + re.escape(a) + r"(?![\w$])" for a in sorted(names))]) + ")"
        arrays: set[str] = set()
        for match in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*=(?![=>])\s*" + handle + r"\s*\.\s*array(?![\w$])", raw[lo:hi]):
            if code[lo + match.start(1)] == raw[lo + match.start(1)]:
                arrays.add(match.group(1))
        if not names and not arrays and not re.search(handle, raw[lo:hi]):
            return []
        edits = []
        for head in re.finditer(r"\bfor\s*\(", code[lo:hi]):
            at = lo + head.start()
            close = self.pairs.get(lo + head.end() - 1)
            loop = _FOR_COUNT.match(code, at)
            if close is None or loop is None or loop.end() != close + 1 or close >= hi:
                continue
            body = self.next(close + 1)
            end = self.statement_end(body, hi)
            if not re.search(r"\.\s*(?:setX|setY|setZ|setXYZ|setComponent|fromBufferAttribute)\s*\(|\]\s*[-+*/]?=(?!=)",
                             code[body:end]):
                continue
            index, first, less = loop.group(1), raw[loop.start(2):loop.end(2)].strip(), loop.group(3)
            bound = re.sub(r"\s+", "", raw[loop.start(4):loop.end(4)])
            step = re.sub(r"\s+", "", raw[loop.start(5):loop.end(5)])
            ctx = {"func": self.innermost(body), "calls": calls, "index": index, "handle": handle, "arrays": arrays,
                   "stride": False, "offset": 0}
            whole = self.counts_vertices(bound, handle, arrays, at) and less == "<"
            if step in (index + "+=3",) and any(bound == a + ".length" for a in arrays):
                start = self.number(first)
                ctx["stride"], ctx["offset"] = True, int(start) if start in (0.0, 1.0, 2.0) else 0
                whole = whole and start in (0.0, 1.0, 2.0)
            elif step in (index + "++", "++" + index, index + "+=1"):
                whole = whole and self.number(first) == 0.0
            else:
                whole = False
            edit = self.vertex_writes(body, end, ctx)
            if edit is None:
                continue
            if not whole and edit.factors is not None:
                edit.factors, edit.note = None, "region: the loop does not visit every vertex"
            edit.at = at
            edits.append(edit)
        return edits

    def counts_vertices(self, bound: str, handle: str, arrays: set[str], at: int) -> bool:
        if re.fullmatch(handle + r"\.count", bound):
            return True
        if any(bound in (a + ".length", a + ".length/3") for a in arrays):
            return True
        if re.fullmatch(_NAME, bound):
            single = self.single_value(self.owner(self.innermost(at), bound), bound)
            if single is not None:
                return bool(re.fullmatch(handle + r"\.count", re.sub(r"\s+", "", self.text[single[0]:single[1]])))
        return False

    def vertex_writes(self, body: int, end: int, ctx: dict) -> _Edit | None:
        code = self.code
        lo, hi = (body + 1, end - 1) if code[body] == "{" else (body, end)
        out: list = []
        self.walk(lo, hi, [], out, False, False)
        env: dict = {}
        factors: list[float | None] = [None, None, None]
        note, first = "", None
        writer = re.compile(r"(?:" + ctx["handle"] + r")\s*\.\s*(?P<method>setX|setY|setZ|setXYZ|setComponent)\s*\(")
        index = re.escape(ctx["index"])
        ctx["bases"] = re.findall(r"(?:const|let|var)\s+(" + _NAME + r")\s*=\s*(?:" + index + r"\s*\*\s*3|3\s*\*\s*" + index +
                                  r")\s*[;,\n]", code[lo:hi])
        element = re.compile(r"(?<![\w$.])(" + ("|".join(re.escape(a) for a in sorted(ctx["arrays"])) or "(?!x)x") + r")\s*\[")
        for s0, s1, conds in out:
            write = writer.match(self.text, s0)
            item = element.match(code, s0)
            if write:
                first = s0 if first is None else first
                args = self.args(write.end() - 1) or []
                if conds:
                    note = note or "region: some vertices only"
                    continue
                if not args or re.sub(r"\s+", "", code[args[0][0]:args[0][1]]) != ctx["index"]:
                    note = note or "remap: not written at the loop's vertex"
                    continue
                method = write.group("method")
                if method == "setXYZ":
                    targets = list(enumerate(args[1:4])) if len(args) == 4 else []
                elif method == "setComponent":
                    axis = self.number(self.text[args[1][0]:args[1][1]]) if len(args) == 3 else None
                    targets = [(int(axis), args[2])] if axis in (0.0, 1.0, 2.0) else []
                else:
                    targets = [(_AXIS_WRITES[method], args[1])] if len(args) == 2 else []
                if not targets:
                    note = note or "remap: a write that cannot be read"
                for axis, span in targets:
                    factor, problem = self.axis_factor(self.linear(span[0], span[1], env, ctx), axis)
                    if factor is None:
                        note = note or self.problem(problem, axis)
                        continue
                    factors[axis] = factor if factors[axis] is None else factors[axis] * factor
                continue
            if item:
                first = s0 if first is None else first
                opened = item.end() - 1
                close = self.pairs.get(opened)
                assign = re.compile(r"\s*([-+*/]?=)(?![=>])").match(code, close + 1) if close is not None else None
                if assign is None:
                    continue
                axis = self.element(item.group(1), opened, close, ctx)
                if conds:
                    note = note or "region: some vertices only"
                    continue
                if axis is None:
                    note = note or "remap: an array write that cannot be read"
                    continue
                rest = self.trim(assign.end(), s1)
                rest = (rest[0], rest[1] - 1) if code[rest[1] - 1] == ";" else rest
                op = assign.group(1)
                if op in ("*=", "/=", "+=", "-="):
                    form = self.linear(*rest, env, ctx)
                    constant = form is not None and all(key == "c" or abs(v) < 1e-12 for key, v in form.items())
                    value = form.get("c", 0.0) if constant else None
                    if not constant:
                        factor, problem = None, "remap"
                    elif op in ("+=", "-="):
                        factor, problem = 1.0, ""
                    elif value != value:
                        factor, problem = None, "unresolved"
                    elif abs(value) < 1e-12:
                        factor, problem = None, "remap"
                    else:
                        factor, problem = (value if op == "*=" else 1.0 / value), ""
                else:
                    factor, problem = self.axis_factor(self.linear(*rest, env, ctx), axis)
                if factor is None:
                    note = note or self.problem(problem, axis)
                    continue
                factors[axis] = factor if factors[axis] is None else factors[axis] * factor
                continue
            self.track(s0, s1, conds, env, ctx)
            self.forget_passed(s0, s1, env)
        if first is None:
            return None
        if note:
            return _Edit(first, None, note)
        if all(f is None for f in factors):
            return None
        return _Edit(first, [tuple(1.0 if f is None else round(f, 9) for f in factors)])

    def track(self, s0: int, s1: int, conds: list, env: dict, ctx: dict) -> None:
        code = self.code
        declared = _DECLARATION.match(code, s0)
        if declared:
            for d0, d1 in self.declarators(declared.end(), s1):
                name = re.match(_NAME, code[d0:d1])
                if not name:
                    continue
                eq = re.compile(r"\s*=(?![=>])").match(code, d0 + name.end())
                env[name.group()] = None if (eq is None or conds) else ("lazy", eq.end(), d1, dict(env))
                env.pop(name.group() + ".#", None)
                if eq is not None and not conds and re.fullmatch(r"new(?:THREE\.)?Vector3\(\)",
                                                                  re.sub(r"\s+", "", code[eq.end():d1])):
                    env[name.group() + ".#"] = dict(_NO_AXES)
            return
        step = re.compile(r"(" + _NAME + r")\s*\.\s*(" + _NAME + r")").match(code, s0)
        if step and (step.group(2) == "fromBufferAttribute" or step.group(1) + ".#" in env):
            self.vector_chain(step.group(1), step.end(1), s1, conds, env, ctx)
            return
        assigned = re.compile(r"(" + _NAME + r")\s*([-+*/]?=)(?![=>])").match(code, s0)
        if assigned and assigned.group(1) in env:
            rest = self.trim(assigned.end(), s1)
            rest = (rest[0], rest[1] - 1) if code[rest[1] - 1] == ";" else rest
            name = assigned.group(1)
            value = None if conds else self.linear(*rest, env, ctx)
            env[name] = None if conds else self.combine(self.force(env, name, ctx), assigned.group(2), value)
            return
        for name in re.findall(r"(?<![\w$.])(" + _NAME + r")\s*(?:[-+*/]?=(?![=>])|\+\+|--)", code[s0:s1]):
            if name in env:
                env[name] = None
        for name in re.findall(r"(?<![\w$.])(" + _NAME + r")\s*\.\s*[xyz]\s*[-+*/]?=(?![=>])", code[s0:s1]):
            if name + ".#" in env:
                env[name + ".#"] = dict(_NO_AXES)

    def vector_chain(self, name: str, k: int, s1: int, conds: list, env: dict, ctx: dict) -> None:
        code = self.code
        if conds:
            env[name + ".#"] = dict(_NO_AXES)
            return
        vec, first = dict(env.get(name + ".#", _NO_AXES)), True
        while True:
            match = re.compile(r"\s*\.\s*(" + _NAME + r")").match(code, k)
            if match is None:
                break
            method = match.group(1)
            if method in _AXES and first:
                assign = re.compile(r"\s*([-+*/]?=)(?![=>])").match(code, match.end())
                if assign is not None:
                    rest = self.trim(assign.end(), s1)
                    rest = (rest[0], rest[1] - 1) if code[rest[1] - 1] == ";" else rest
                    vec[method] = self.combine(vec.get(method), assign.group(1), self.linear(*rest, env, ctx))
                break
            opened = self.next(match.end())
            if opened >= len(code) or code[opened] != "(" or opened not in self.pairs or method in _VECTOR_READS:
                break
            vec = self.vector_method(vec, method, self.args(opened) or [], env, ctx)
            k, first = self.pairs[opened] + 1, False
        env[name + ".#"] = vec

    def vector_method(self, vec: dict, method: str, args: list[Span], env: dict, ctx: dict) -> dict:
        def scaled(factors):
            return {a: self.combine(v, "*=", {"c": f}) for (a, v), f in zip(vec.items(), factors)}

        def one(span):
            got = self.values(ctx["func"], *span, ctx["calls"])
            return next(iter(got)) if got and len(got) == 1 else None

        if method == "fromBufferAttribute" and len(args) == 2:
            if re.fullmatch(ctx["handle"], self.text[args[0][0]:args[0][1]].strip()) and \
                    re.sub(r"\s+", "", self.code[args[1][0]:args[1][1]]) == ctx["index"]:
                return {"x": {"x": 1.0}, "y": {"y": 1.0}, "z": {"z": 1.0}}
        elif method == "set" and len(args) == 3:
            return {axis: self.linear(*span, env, ctx) for axis, span in zip(_AXES, args)}
        elif method in ("multiplyScalar", "divideScalar") and len(args) == 1:
            s = one(args[0])
            if s:
                return scaled((s if method == "multiplyScalar" else 1.0 / s,) * 3)
        elif method == "multiply" and len(args) == 1:
            vector = self.vector(ctx["func"], *args[0])
            triple = self.triples(*vector, ctx["calls"]) if vector else None
            if triple and len(triple) == 1:
                return scaled(triple[0])
        elif method == "applyMatrix4" and len(args) == 1:
            got = self.matrix_factors(ctx["func"], *args[0], ctx["calls"])
            if isinstance(got, list) and len(got) == 1:
                return scaled(got[0])
        return dict(_NO_AXES)

    def forget_passed(self, s0: int, s1: int, env: dict) -> None:
        for key in [key for key in env if key.endswith(".#")]:
            if re.search(r"[(,]\s*" + re.escape(key[:-2]) + r"\s*[,)]", self.code[s0:s1]):
                env[key] = dict(_NO_AXES)

    @staticmethod
    def combine(current: dict | None, op: str, value: dict | None) -> dict | None:
        if value is None:
            return None
        if op == "=":
            return dict(value)
        if current is None:
            return None
        if op in ("*=", "/=") and all(k == "c" or abs(v) < 1e-12 for k, v in value.items()):
            s = value.get("c", 0.0)
            if op == "/=":
                if abs(s) < 1e-12:
                    return None
                s = 1.0 / s
            return {k: v * s for k, v in current.items()}
        if op in ("+=", "-="):
            sign = 1.0 if op == "+=" else -1.0
            return {k: current.get(k, 0.0) + sign * value.get(k, 0.0) for k in set(current) | set(value)}
        return None

    def declarators(self, lo: int, hi: int) -> list[Span]:
        out, start, k, code = [], lo, lo, self.code
        while k < hi:
            c = code[k]
            if c in "([{" and k in self.pairs:
                k = self.pairs[k] + 1
                continue
            if c in ",;":
                out.append(self.trim(start, k))
                start = k + 1
                if c == ";":
                    return [span for span in out if span[0] < span[1]]
            k += 1
        out.append(self.trim(start, hi))
        return [span for span in out if span[0] < span[1]]

    def linear(self, start: int, end: int, env: dict, ctx: dict) -> dict | None:
        code, tokens, k = self.code, [], start
        end = self.trim(start, end)[1]
        while k < end:
            match = _TERM.match(code, k)
            if match is None or match.end() == k:
                if not code[k:end].strip():
                    break
                return None
            kind = match.lastgroup
            tokens.append((kind, re.sub(r"\s+", "", match.group(kind)), match.start(kind), match.end(kind)))
            k = match.end()
        at = [0]

        def peek():
            return tokens[at[0]] if at[0] < len(tokens) else (None, None, end, end)

        def take():
            at[0] += 1
            return tokens[at[0] - 1]

        def flat(value):
            return all(key == "c" or abs(v) < 1e-12 for key, v in value.items())

        def times(value, s):
            return {key: v * s for key, v in value.items()}

        def plus(a, b, sign):
            return {key: a.get(key, 0.0) + sign * b.get(key, 0.0) for key in set(a) | set(b)}

        def expression():
            value = term()
            while peek()[1] in ("+", "-"):
                sign = 1.0 if take()[1] == "+" else -1.0
                value = plus(value, term(), sign)
            return value

        def term():
            value = unary()
            while peek()[1] in ("*", "/", "%"):
                op, right = take()[1], unary()
                if op == "*" and flat(right):
                    value = times(value, right.get("c", 0.0))
                elif op == "*" and flat(value):
                    value = times(right, value.get("c", 0.0))
                elif op == "/" and flat(right) and (math.isnan(right.get("c", 0.0)) or abs(right.get("c", 0.0)) > 1e-12):
                    value = times(value, math.nan if math.isnan(right["c"]) else 1.0 / right["c"])
                else:
                    raise ValueError
            return value

        def unary():
            if peek()[1] in ("-", "+"):
                sign = take()[1]
                inner = unary()
                return times(inner, -1.0) if sign == "-" else inner
            value = atom()
            if peek()[1] == "**":
                raise ValueError
            return value

        def skip_to(close):
            while at[0] < len(tokens) and tokens[at[0]][2] <= close:
                at[0] += 1

        def atom():
            kind, text, a, b = take()
            if kind == "num":
                return {"c": float(int(text, 16)) if text[:2] in ("0x", "0X") else float(text)}
            if text == "(":
                value = expression()
                if take()[1] != ")":
                    raise ValueError
                return value
            if kind != "name":
                raise ValueError
            following = peek()
            if following[1] in ("(", "["):
                opened = following[2]
                close = self.pairs.get(opened)
                if close is None:
                    raise ValueError
                skip_to(close)
                axis = (self.coordinate(a, text, opened, close, ctx) if following[1] == "("
                        else self.element(text, opened, close, ctx))
                if axis is not None:
                    return {_AXES[axis]: 1.0}
                if following[1] == "(":
                    got = self.values(ctx["func"], a, close + 1, ctx["calls"])
                    if got is not None and len(got) == 1:
                        return {"c": next(iter(got))}
                    if not self.mentions_vertex(opened, close, env, ctx):
                        return {"c": math.nan}
                raise ValueError
            if text in env:
                value = self.force(env, text, ctx)
                if value is None:
                    raise ValueError
                return dict(value)
            head, _, tail = text.rpartition(".")
            if head and head + ".#" in env and tail in _AXES:
                value = env[head + ".#"].get(tail)
                if value is None:
                    raise ValueError
                return dict(value)
            got = self.values(ctx["func"], a, b, ctx["calls"])
            if got is not None and len(got) == 1:
                return {"c": next(iter(got))}
            if "." in text and text.split(".", 1)[0] in env:
                raise ValueError
            return {"c": math.nan}

        try:
            value = expression()
        except (ValueError, IndexError, ZeroDivisionError, OverflowError):
            return None
        return value if at[0] == len(tokens) else None

    def force(self, env: dict, name: str, ctx: dict) -> dict | None:
        value = env[name]
        if isinstance(value, tuple):
            _, start, end, known = value
            value = env[name] = self.linear(start, end, known, ctx)
        return value

    def mentions_vertex(self, opened: int, close: int, env: dict, ctx: dict) -> bool:
        inner = self.code[opened + 1:close]
        if re.search(r"\.\s*(?:getX|getY|getZ|getComponent)\s*\(", inner):
            return True
        if re.search(ctx["handle"], self.text[opened + 1:close]):
            return True
        names = {key.split(".")[0] for key in env}
        return any(re.search(r"(?<![\w$.])" + re.escape(name) + r"(?![\w$])", inner) for name in names) or \
            any(re.search(r"(?<![\w$.])" + re.escape(a) + r"\s*\[", inner) for a in ctx["arrays"])

    def coordinate(self, at: int, text: str, opened: int, close: int, ctx: dict) -> int | None:
        found = re.fullmatch(r"(.+)\.(getX|getY|getZ|getComponent)", text)
        if not found or not re.fullmatch(ctx["handle"], found.group(1)):
            return None
        args = self.split(opened, close)
        if not args or re.sub(r"\s+", "", self.code[args[0][0]:args[0][1]]) != ctx["index"]:
            return None
        if found.group(2) == "getComponent":
            axis = self.number(self.text[args[1][0]:args[1][1]]) if len(args) == 2 else None
            return int(axis) if axis in (0.0, 1.0, 2.0) else None
        return "XYZ".index(found.group(2)[-1])

    def element(self, text: str, opened: int, close: int, ctx: dict) -> int | None:
        if text not in ctx["arrays"]:
            return None
        inner, index = re.sub(r"\s+", "", self.code[opened + 1:close]), re.escape(ctx["index"])
        bases = "".join("|" + re.escape(base) for base in ctx.get("bases", ()))
        found = re.fullmatch(r"(?:" + index + r"\*3|3\*" + index + bases + r")(?:\+([012]))?", inner)
        if found:
            return int(found.group(1) or 0)
        if ctx["stride"]:
            found = re.fullmatch(index + r"(?:\+([012]))?", inner)
            if found and ctx["offset"] + int(found.group(1) or 0) < 3:
                return ctx["offset"] + int(found.group(1) or 0)
        return None

    @staticmethod
    def axis_factor(form: dict | None, axis: int) -> tuple[float | None, str]:
        if form is None:
            return None, "remap"
        own = _AXES[axis]
        if any(key not in ("c", own) and (v != v or abs(v) > 1e-12) for key, v in form.items()):
            return None, "remap"
        k = form.get(own, 0.0)
        if k != k:
            return None, "unresolved"
        return (k, "") if abs(k) > 1e-12 else (None, "remap")

    @staticmethod
    def problem(problem: str, axis: int) -> str:
        if problem == "unresolved":
            return f"unresolved: the factor of {_AXES[axis]} cannot be read"
        return f"remap: {_AXES[axis]} is not its own coordinate times a constant"

    def part_loops(self, obj: _Object) -> list[_Loop]:
        code, loops = self.code, []
        for func, name, _ in obj.names:
            for match in self.uses(func, name, _TRAVERSE):
                loop = self.callback_loop("traverse", match.start(), match.end() - 1, "descendants")
                if loop is not None:
                    loops.append(loop)
                    loops += self.array_loops(loop, "descendants")
            for match in self.uses(func, name, _EACH):
                loop = self.callback_loop("children", match.start(), match.end() - 1, "children")
                if loop is not None:
                    loops.append(loop)
            for match in _SPREAD_EACH.finditer(code, func.start, func.end):
                if match.group(1) == name and self.visible(func, name, match.start(1)):
                    loop = self.callback_loop("children", match.start(), match.end() - 1, "children")
                    if loop is not None:
                        loops.append(loop)
            copy = re.compile(r"\s*(?:" + _CHILDREN_COPY.format(n=re.escape(name)) + r")\s*$")
            for match in _FOR_OF.finditer(code, func.start, func.end):
                opened = code.find("(", match.start())
                close = self.pairs.get(opened)
                if close is None:
                    continue
                iterable = copy.match(code, match.end(), close)
                if iterable is None or not self.visible(func, name, match.end() + code[match.end():close].find(name)):
                    continue
                loop = self.statement_loop("children", match.start(), close, match.group(1), "children")
                if loop is not None:
                    if iterable.group("f") is not None:
                        self.filtered(loop, iterable.start("f"), iterable.end("f"))
                    loops.append(loop)
            for match in self.uses(func, name, r"\s*\.\s*children\s*\.\s*length\b"):
                loop = self.indexed_loop(match.start(), name, "children", "children")
                if loop is not None:
                    loops.append(loop)
            for match in self.uses(func, name, r"\s*\.\s*children\s*\.\s*(?:slice|filter|concat)\s*\("):
                loops += self.copied_loops(match.start(), name)
            spread = r"(?:\[\s*\.\.\.\s*|Array\s*\.\s*from\s*\(\s*)(" + re.escape(name) + r")\s*\.\s*children\s*[\])]"
            for match in re.finditer(spread, code[func.start:func.end]):
                k = func.start + match.start()
                if self.visible(func, name, func.start + match.start(1)):
                    loops += self.copied_loops(k, name)
        return loops

    def callback_loop(self, kind: str, at: int, opened: int, reach: str) -> _Loop | None:
        args = self.args(opened)
        if not args:
            return None
        callback = self.function_at(*args[0])
        if callback is None or not callback.params or not callback.params[0] or callback.params[0].startswith("..."):
            return None
        close = self.pairs.get(opened)
        part = r"(?<![\w$.])" + re.escape(callback.params[0]) + r"(?![\w$])"
        return _Loop(kind, at, self.innermost(at), close + 1, callback.start, callback.end, part, True, reach,
                     [callback.params[0]])

    def statement_loop(self, kind: str, at: int, close: int, var: str, reach: str) -> _Loop | None:
        body = self.next(close + 1)
        end = self.statement_end(body, len(self.code))
        if body >= end:
            return None
        part = r"(?<![\w$.])" + re.escape(var) + r"(?![\w$])"
        return _Loop(kind, at, self.innermost(at), end, body, end, part, False, reach, [var])

    def indexed_loop(self, k: int, name: str, kind: str, reach: str, array: str | None = None) -> _Loop | None:
        opened = self.opener(k - 1)
        if opened is None or self.code[opened] != "(":
            return None
        head = re.compile(r"\bfor\s*$").search(self.code, max(0, opened - 8), opened)
        loop = _FOR_COUNT.match(self.code, head.start()) if head else None
        if loop is None:
            return None
        close = self.pairs.get(opened)
        index = loop.group(1)
        if re.sub(r"\s+", "", self.code[loop.start(4):loop.end(4)]) != (name + ".children.length" if array is None
                                                                        else array + ".length"):
            return None
        source = (re.escape(name) + r"\s*\.\s*children") if array is None else re.escape(array)
        element = r"(?<![\w$.])" + source + r"\s*\[\s*" + re.escape(index) + r"\s*\]"
        body = self.next(close + 1)
        end = self.statement_end(body, len(self.code))
        names = re.findall(r"(?<![\w$.])(" + _NAME + r")\s*=(?![=>])\s*" + element + r"(?!\s*[.\[(])", self.code[body:end])
        part = "(?:" + "|".join([element, *(r"(?<![\w$.])" + re.escape(n) + r"(?![\w$])" for n in names)]) + ")"
        element_name = (name + ".children" if array is None else array) + "[" + index + "]"
        result = _Loop(kind, head.start(), self.innermost(head.start()), end, body, end, part, False, reach,
                       [element_name, *names])
        if self.number(self.text[loop.start(2):loop.end(2)]) != 0.0 or loop.group(3) != "<" or \
                re.sub(r"\s+", "", loop.group(5)) not in (index + "++", "++" + index, index + "+=1"):
            result.notes.append("the loop skips some parts (its index range)")
        return result

    def array_loops(self, fill: _Loop, reach: str) -> list[_Loop]:
        code, loops = self.code, []
        out: list = []
        self.walk(fill.lo + 1 if code[fill.lo] == "{" else fill.lo, fill.hi - 1 if code[fill.lo] == "{" else fill.hi,
                  [], out, True, False)
        for match in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*\.\s*push\s*\(\s*(" + _NAME + r")\s*\)", code[fill.lo:fill.hi]):
            k = fill.lo + match.start()
            if not re.fullmatch(fill.part, match.group(2)):
                continue
            conds = self.guards_at(out, k) or []
            if any(self.condition(span, fill.names, set(), (), polarity)[0] is not None for span, polarity in conds):
                continue
            array = match.group(1)
            scope = self.owner(self.innermost(k), array)
            loops += self.over_array(scope, array, fill.end, reach)
        return loops

    def copied_loops(self, k: int, name: str) -> list[_Loop]:
        code = self.code
        before = self.prev(k - 1)
        if before < 0 or code[before] != "=" or code[before - 1:before + 1] in ("==", "!=", "<=", ">=", "=>"):
            return []
        bound = re.compile(r"(?<![\w$.])(" + _NAME + r")\s*$").search(code, max(0, before - 80), before)
        if bound is None:
            return []
        array = bound.group(1)
        scope = self.owner(self.innermost(k), array)
        if len(self.uses(scope, array, r"\s*=(?![=>])")) != 1:
            return []
        end = self.expression_end(k)
        loops = self.over_array(scope, array, end, "children")
        rest = code[k:end]
        found = re.search(r"\.\s*filter\s*\(", rest)
        if found:
            opened = k + found.end() - 1
            close = self.pairs.get(opened)
            for loop in loops:
                if close is not None:
                    self.filtered(loop, opened + 1, close)
        return loops

    def over_array(self, scope: _Func, array: str, filled: int, reach: str) -> list[_Loop]:
        code, loops = self.code, []
        for match in self.uses(scope, array, r"\s*\.\s*(?:forEach|map)\s*\("):
            if match.start() < filled:
                continue
            loop = self.callback_loop("array", match.start(), match.end() - 1, reach)
            if loop is not None:
                loop.end = max(loop.end, filled)
                loops.append(self.fill_end(loop, filled))
        for match in _FOR_OF.finditer(code, scope.start, scope.end):
            opened = code.find("(", match.start())
            close = self.pairs.get(opened)
            if close is None or match.start() < filled:
                continue
            if re.sub(r"\s+", "", code[match.end():close]) != array or \
                    not self.visible(scope, array, match.end() + code[match.end():close].find(array)):
                continue
            loop = self.statement_loop("array", match.start(), close, match.group(1), reach)
            if loop is not None:
                loops.append(self.fill_end(loop, filled))
        for match in self.uses(scope, array, r"\s*\.\s*length\b"):
            if match.start() < filled:
                continue
            loop = self.indexed_loop(match.start(), array, "array", reach, array)
            if loop is not None:
                loops.append(self.fill_end(loop, filled))
        return loops

    @staticmethod
    def fill_end(loop: _Loop, filled: int) -> _Loop:
        loop.fill = filled
        return loop

    def filtered(self, loop: _Loop, lo: int, hi: int) -> None:
        callback = self.function_at(lo, hi)
        if callback is None or not callback.params:
            loop.notes.append("the children are filtered")
            return
        test = (callback.start, callback.end) if callback.expression else None
        if test is None:
            returns = self.returns(callback)
            test = returns[0] if len(returns) == 1 else None
        if test is None or self.condition(test, [callback.params[0]], set(), (), True)[0] is not None:
            loop.notes.append("only some children are visited (a filter)")

    def function_at(self, start: int, end: int) -> _Func | None:
        start, end = self.trim(start, end)
        text = self.code[start:end]
        if re.fullmatch(_NAME, text):
            return self.resolve(text, start)
        if not re.match(r"(?:async\s+)?(?:function\b|\(|" + _NAME + r"\s*=>)", text):
            return None
        best = None
        for func in self.funcs:
            if start <= func.start < end and (best is None or func.start < best.start):
                best = func
        return best

    def part_edits(self, loop: _Loop, calls: dict, depth: int = 0) -> list[_Edit]:
        code, lo, hi, part = self.code, loop.lo, loop.hi, loop.part
        func = self.innermost(lo) if code[lo] == "{" or loop.callback else loop.owner
        aliases: list[str] = []
        for _ in range(2):
            source = "(?:" + "|".join([r"(?:" + part + r")\s*\.\s*geometry",
                                       *(r"(?<![\w$.])" + re.escape(a) for a in aliases)]) + ")"
            for match in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*=(?![=>])\s*" + source +
                                     r"(\s*\.\s*clone\s*\(\s*\))?(?![\w$]|\s*[.\[(])", code[lo:hi]):
                alias = match.group(1)
                if alias in aliases or (match.group(2) and not re.search(
                        r"(?:" + part + r")\s*\.\s*geometry\s*=(?![=>])\s*" + re.escape(alias) + r"(?![\w$])", code[lo:hi])):
                    continue
                aliases.append(alias)
        geometries = [r"(?:" + part + r")\s*\.\s*geometry(?![\w$])",
                      *(r"(?<![\w$.])" + re.escape(a) + r"(?![\w$])" for a in aliases)]
        if loop.reach == "geometries":
            geometries = [part]
        geometry = "(?:" + "|".join(geometries) + ")"
        plain = set(aliases)
        for match in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*=(?![=>])\s*" + geometry + r"(?:\s*\.\s*[A-Za-z_$][\w$]*"
                                 r"|\s*\[[^\]\n]*\]|\s*\(\s*['\"][^'\"]*['\"]\s*\))*\s*(?=[;,\n)])", self.text[lo:hi]):
            if code[lo + match.start(1)] == self.text[lo + match.start(1)]:
                plain.add(match.group(1))
        edits: list[_Edit] = []
        for match in re.finditer(geometry + r"\s*\??\.\s*(?P<op>scale|applyMatrix4)\s*\(", code[lo:hi]):
            k = lo + match.start()
            args = self.args(lo + match.end() - 1)
            if not args:
                continue
            scope = self.innermost(k)
            if match.group("op") == "scale":
                three = self.three(scope, args)
                if three is None:
                    continue
                triple = self.scale_factors(three, calls)
                edits.append(_Edit(k, triple, "" if triple else "unresolved: geometry.scale factors"))
            else:
                own = re.fullmatch(r"(?:" + part + r")\s*\.\s*matrix(?:World)?", code[args[0][0]:args[0][1]].strip())
                if len(args) != 1 or own:
                    continue
                got = self.matrix_factors(scope, *args[0], calls, within=(lo, hi), at=k)
                if got is not None:
                    edits.append(self.matrix_edit(k, got, "matrix scale"))
        for match in re.finditer(r"(?:" + part + r")\s*\.\s*applyMatrix4\s*\(", code[lo:hi]):
            k = lo + match.start()
            args = self.args(lo + match.end() - 1)
            if args and len(args) == 1:
                got = self.matrix_factors(self.innermost(k), *args[0], calls, within=(lo, hi), at=k)
                if got is not None:
                    edits.append(self.matrix_edit(k, got, "part matrix scale"))
        edits += self.vertex_edits(func, lo, hi, geometries, calls)
        for match in re.finditer(r"(?:" + part + r")\s*\.\s*scale\s*\.\s*(?P<op>set|x|y|z|setX|setY|setZ|multiply)\b",
                                 code[lo:hi]):
            edit = self.node_scale(lo + match.start(), lo + match.end(), match.group("op"), calls)
            if edit is not None:
                edits.append(edit)
        for match in re.finditer(r"(?:" + part + r")\s*\.\s*setMatrixAt\s*\(", code[lo:hi]):
            edits += self.instance_edits(lo + match.start(), lo + match.end() - 1, lo, hi, calls)
        if depth < 2:
            edits += self.helper_edits(loop, geometries, calls, depth)
        edits = [edit for edit in edits if edit.factors is None or any(t != (1.0, 1.0, 1.0) for t in edit.factors)]
        out: list = []
        self.walk(lo + 1 if code[lo] == "{" else lo, hi - 1 if code[lo] == "{" else hi, [], out, loop.callback, False)
        dedup = {name for name in re.findall(r"(?<![\w$.])(" + _NAME + r")\s*\.\s*add\s*\(", code[lo:hi])
                 if self.fresh_set(name, lo, hi)}
        holders = [*loop.names, *aliases]
        for edit in edits:
            if not lo <= edit.at < hi:
                continue
            conds = self.guards_at(out, edit.at) or []
            for span, polarity in conds:
                test, presence, flip = self.condition(span, holders, dedup, tuple(plain), polarity)
                edit.presence = edit.presence or presence
                if test is not None:
                    edit.guards.append((test, polarity != flip))
        return edits

    def fresh_set(self, name: str, lo: int, hi: int) -> bool:
        scope = self.owner(self.innermost(lo), name)
        assigned = self.uses(scope, name, _ASSIGNED)
        if len(assigned) != 1 or not _EMPTY_SET.match(self.code, assigned[0].end()):
            return False
        return all(lo <= match.start() < hi for match in self.uses(scope, name, r"\s*\.\s*add\s*\("))

    def three(self, scope: _Func, args: list[Span]) -> tuple[_Func, list[Span] | None] | None:
        if len(args) == 3:
            return scope, args
        if len(args) == 1 and self.code.startswith("...", args[0][0]):
            found = self.vector(scope, self.next(args[0][0] + 3), args[0][1])
            return found if found is not None else (scope, None)
        return None

    def scale_factors(self, three: tuple[_Func, list[Span] | None] | None, calls: dict) -> list | None:
        if three is None or not three[1]:
            return None
        triple = self.triples(*three, calls)
        if triple is None and self.same(three[0], three[1], calls):
            return [(1.0, 1.0, 1.0)]
        return triple

    @staticmethod
    def matrix_edit(k: int, got, what: str) -> _Edit:
        return _Edit(k, None, "unresolved: " + what) if got == "unknown" else _Edit(k, got)

    def node_scale(self, k: int, after: int, op: str, calls: dict) -> _Edit | None:
        scope = self.innermost(k)
        if op in _AXES:
            assign = re.compile(r"\s*([*/]?=)(?![=>])").match(self.code, after)
            if assign is None:
                return None
            start = assign.end()
            while (link := _CHAINED_AXIS.match(self.code, start)) is not None:
                start = link.end()
            end = self.expression_end(start)
            got = self.values(scope, start, end, calls)
            if got is None:
                return _Edit(k, None, "unresolved: part scale")
            axis = _AXES.index(op)
            alternatives = []
            for value in got:
                f = value if assign.group(1) != "/=" else (1.0 / value if value else 0.0)
                triple = [1.0, 1.0, 1.0]
                triple[axis] = f
                alternatives.append(tuple(triple))
            return _Edit(k, alternatives)
        opened = self.next(after)
        args = self.args(opened) if opened < len(self.code) and self.code[opened] == "(" else None
        if not args:
            return None
        if op == "set":
            triple = self.scale_factors(self.three(scope, args), calls)
            return _Edit(k, triple, "" if triple else "unresolved: part scale")
        if op == "multiply":
            vector = self.vector(scope, *args[0]) if len(args) == 1 else None
            triple = self.triples(*vector, calls) if vector else None
            return _Edit(k, triple, "" if triple else "unresolved: part scale")
        got = self.values(scope, *args[0], calls) if len(args) == 1 else None
        if got is None:
            return _Edit(k, None, "unresolved: part scale")
        axis = "XYZ".index(op[-1])
        return _Edit(k, [tuple(v if i == axis else 1.0 for i in range(3)) for v in got])

    def instance_edits(self, k: int, opened: int, lo: int, hi: int, calls: dict) -> list[_Edit]:
        args = self.args(opened)
        if not args or len(args) != 2:
            return []
        scope = self.innermost(k)
        text = self.code[args[1][0]:args[1][1]].strip()
        found = []
        inline = re.match(r"(" + _NAME + r")\s*\.\s*(?:premultiply|multiply)\s*\(", text)
        names = [inline.group(1)] if inline else ([text] if re.fullmatch(_NAME, text) else [])
        spans = []
        if inline:
            inner = self.args(args[1][0] + inline.end() - 1)
            spans += inner or []
        for name in names:
            pattern = r"(?<![\w$.])" + re.escape(name) + r"\s*\.\s*(?:premultiply|multiply|multiplyMatrices)\s*\("
            for match in re.finditer(pattern, self.code[lo:hi]):
                inner = self.args(lo + match.end() - 1)
                spans += inner or []
        for span in spans:
            got = self.matrix_factors(scope, *span, calls, within=(lo, hi), at=span[0])
            if got is not None:
                found.append(self.matrix_edit(k, got, "instance scale"))
        return found

    def helper_edits(self, loop: _Loop, geometries: list[str], calls: dict, depth: int) -> list[_Edit]:
        code, edits = self.code, []
        lo, hi = loop.lo, loop.hi
        target = "(?:" + "|".join([loop.part, *geometries]) + ")"
        for match in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*\(", code[lo:hi]):
            name = match.group(1)
            if name in _KEYWORDS:
                continue
            k = lo + match.start()
            helper = self.resolve(name, k)
            if helper is None or helper.loose:
                continue
            args = self.args(lo + match.end() - 1) or []
            for index, (a, b) in enumerate(args):
                if index >= len(helper.params) or not helper.params[index] or not re.fullmatch(target, code[a:b].strip()):
                    continue
                param = helper.params[index]
                bound = {key: list(value) for key, value in calls.items()}
                bound.setdefault(id(helper), []).append((self.innermost(k), args))
                is_part = re.fullmatch(loop.part, code[a:b].strip()) is not None
                part = r"(?<![\w$.])" + re.escape(param) + r"(?![\w$])"
                inner = _Loop(loop.kind, k, helper, helper.end, helper.start, helper.end,
                              part if is_part else r"(?!x)x", True, loop.reach, [param])
                found = self.part_edits(inner, bound, depth + 1) if is_part else []
                if not is_part:
                    for op in re.finditer(r"(?<![\w$.])" + re.escape(param) + r"\s*\.\s*(scale|applyMatrix4)\s*\(",
                                          code[helper.start:helper.end]):
                        at = helper.start + op.start()
                        inner_args = self.args(helper.start + op.end() - 1)
                        if not inner_args:
                            continue
                        three = self.three(helper, inner_args) if op.group(1) == "scale" else None
                        if three is not None:
                            triple = self.scale_factors(three, bound)
                            found.append(_Edit(at, triple, "" if triple else "unresolved: geometry.scale factors"))
                        elif op.group(1) == "applyMatrix4" and len(inner_args) == 1:
                            got = self.matrix_factors(helper, *inner_args[0], bound)
                            if got is not None:
                                found.append(self.matrix_edit(at, got, "matrix scale"))
                    found += self.vertex_edits(helper, helper.start, helper.end,
                                               [r"(?<![\w$.])" + re.escape(param) + r"(?![\w$])"], bound)
                    out: list = []
                    self.walk(helper.start + 1, helper.end - 1, [], out, True, False)
                    for edit in found:
                        for span, polarity in self.guards_at(out, edit.at) or []:
                            test, presence, flip = self.condition(span, [param], set(), (), polarity)
                            edit.presence = edit.presence or presence
                            if test is not None:
                                edit.guards.append((test, polarity != flip))
                for edit in found:
                    edit.at = k
                edits += found
        return edits

    def loop_case(self, main: _Func, obj: _Object, loop: _Loop, calls: dict | None = None) -> EditCase | None:
        edits = self.part_edits(loop, obj.calls if calls is None else calls)
        if not edits:
            return None
        line = self.text.count("\n", 0, loop.at) + 1
        notes = list(loop.notes)
        itself = {name for _, name, _ in obj.names}
        for edit in edits:
            edit.guards = [guard for guard in edit.guards if not self.skips_itself(guard, loop.names, itself)]
        if all(("inst", True) in edit.guards for edit in edits):
            notes.append("only the instanced parts")
        selective = sorted({test for edit in edits for test, _ in edit.guards if test != "inst"})
        if len(selective) > _EDIT_CONDITIONS:
            notes.append("too many conditions")
        else:
            for values in itertools.product((False, True), repeat=len(selective)):
                truth = dict(zip(selective, values))
                if not any(all(test == "inst" or truth[test] == polarity for test, polarity in edit.guards) for edit in edits):
                    notes.append("only some parts: " + " / ".join(selective)[:80])
                    break
        where = self.entry(loop.owner, loop.fill or loop.end, main)
        if where is None:
            notes.append("not run from the asset function")
        else:
            own = [(loop.at, loop.end)]
            later = self.attachments(main, where, main.end, own)
            if loop.owner is not main:
                later += self.attachments(loop.owner, loop.fill or loop.end, loop.owner.end, own)
            if later:
                notes.append(f"parts are added after it ({later})")
        if loop.reach == "children" and any(edit.presence for edit in edits) and \
                not re.search(r"(?:" + loop.part + r")\s*\.\s*traverse", self.code[loop.lo:loop.hi]) and self.nested(obj):
            notes.append("groups among the children: their parts are not reached")
        return self.verdict(edits, notes, loop.kind, line)

    def verdict(self, edits: list[_Edit], notes: list[str], kind: str, line: int) -> EditCase:
        unreadable = [edit for edit in edits if edit.factors is None]
        if unreadable:
            note = unreadable[0].note
            verdict = "partial" if notes else self.unreadable(note)
            return EditCase(verdict, kind, line, None, None, "; ".join([note, *notes]))
        tests = sorted({test for edit in edits for test, _ in edit.guards})
        lowest, highest, lowest_factors = math.inf, 0.0, None
        weighed: dict[tuple[float, float, float], float] = {}
        if len(tests) <= _EDIT_CONDITIONS + 1:
            for values in itertools.product((False, True), repeat=len(tests)):
                truth = dict(zip(tests, values))
                enabled = [edit for edit in edits if all(truth[test] == polarity for test, polarity in edit.guards)]
                if not enabled:
                    continue
                for combo in itertools.islice(itertools.product(*(edit.factors for edit in enabled)), 64):
                    f = [1.0, 1.0, 1.0]
                    for triple in combo:
                        f = [a * b for a, b in zip(f, triple)]
                    ratio = self.ratio(f)
                    weighed.setdefault(tuple(round(v, 6) for v in f), ratio)
                    if ratio < lowest:
                        lowest, lowest_factors = ratio, tuple(round(v, 6) for v in f)
                    highest = max(highest, ratio)
        alternatives = tuple(sorted(weighed, key=lambda t: (weighed[t], t))[:_EDIT_ALTERNATIVES])
        if lowest_factors is None:
            return EditCase("unknown", kind, line, None, None, "; ".join(["too many conditions", *notes]))
        mirrored = any(v < 0 for v in lowest_factors)
        if notes:
            verdict = "partial"
        elif highest < 1 + _EDIT_TINY:
            verdict = "mirror" if mirrored else "uniform"
        elif lowest >= EDIT_FLAG_RATIO - 1e-9:
            verdict = "flag"
        elif lowest > 1 + _EDIT_TINY:
            verdict = "grey"
        else:
            verdict = "partial"
            notes.append("some parts keep their proportions")
        return EditCase(verdict, kind, line, round(lowest, 6), lowest_factors, "; ".join(notes), alternatives)

    @staticmethod
    def unreadable(note: str) -> str:
        return "region" if note.startswith("region") else "remap" if note.startswith("remap") else "unknown"

    @staticmethod
    def skips_itself(guard: tuple[str, bool], parts: list[str], itself: set[str]) -> bool:
        test, polarity = guard
        found = re.fullmatch(r"(" + _NAME + r")(===|==|!==|!=)(" + _NAME + r")", test)
        if not found:
            return False
        a, op, b = found.groups()
        if not ((a in parts and b in itself) or (b in parts and a in itself)):
            return False
        return polarity == op.startswith("!")

    @staticmethod
    def ratio(f: list[float]) -> float:
        sizes = [abs(v) for v in f]
        return max(sizes) / min(sizes) if min(sizes) > 0 else math.inf

    def sole_cases(self, obj: _Object) -> list[EditCase]:
        spans = list(obj.meshes)
        for func, name, _ in obj.names:
            for match in self.uses(func, name, r"\s*\.\s*geometry\s*=(?![=>])"):
                spans.append((func, match.end(), self.expression_end(match.end())))
        cases, seen = [], set()
        targets = []
        for func, start, end in spans:
            geometry = self.gather(func, [(start, end)], obj.calls)
            for scope, name, _ in geometry.names:
                targets.append((scope, name, "", geometry.calls))
                pattern = r"(?<![\w$.])" + re.escape(name) + r"(?![\w$])"
                for edit in self.vertex_edits(scope, scope.start, scope.end, [pattern], geometry.calls):
                    if edit.at in seen or not self.visible(scope, name, edit.at):
                        continue
                    seen.add(edit.at)
                    cases.append(self.sole_case(edit.at, edit.factors, edit.note))
            for scope, made_start, made_end in geometry.made:
                cases += self.merge_cases(scope, made_start, made_end, geometry.calls)
        for func, name, _ in obj.names:
            targets.append((func, name, r"\s*\.\s*geometry", obj.calls))
            pattern = r"(?<![\w$.])" + re.escape(name) + r"\s*\.\s*geometry(?![\w$])"
            for edit in self.vertex_edits(func, func.start, func.end, [pattern], obj.calls):
                if edit.at in seen or not self.visible(func, name, edit.at):
                    continue
                seen.add(edit.at)
                cases.append(self.sole_case(edit.at, edit.factors, edit.note))
        for scope, name, via, calls in targets:
            for match in self.uses(scope, name, via + r"\s*\.\s*(scale|applyMatrix4)\s*\("):
                opened = match.end() - 1
                if match.start() in seen or self.geometry_op(scope, match.group(1), opened, calls):
                    continue
                args = self.args(opened) or []
                if match.group(1) == "scale":
                    three = self.three(scope, args) if len(args) == 1 else None
                    if three is None:
                        continue
                    factors = self.scale_factors(three, calls)
                    note = "" if factors else "unresolved: geometry.scale factors"
                else:
                    if len(args) != 1 or re.fullmatch(re.escape(name) + r"\s*\.\s*matrix(?:World)?",
                                                      self.code[args[0][0]:args[0][1]].strip()):
                        continue
                    got = self.matrix_factors(scope, *args[0], calls, at=match.start())
                    if got is None:
                        continue
                    factors, note = (None, "unresolved: matrix scale") if got == "unknown" else (got, "")
                seen.add(match.start())
                cases.append(self.sole_case(match.start(), factors, note))
        return cases

    def sole_case(self, at: int, factors: list | None, note: str) -> EditCase:
        line = self.text.count("\n", 0, at) + 1
        if factors is None:
            return EditCase(self.unreadable(note), "sole geometry", line, None, None, note)
        ratio, f = min((self.ratio(list(triple)), tuple(triple)) for triple in factors)
        verdict = ("flag" if ratio >= EDIT_FLAG_RATIO - 1e-9 else "grey" if ratio > 1 + _EDIT_TINY
                   else "mirror" if any(v < 0 for v in f) else "uniform")
        return EditCase(verdict, "sole geometry", line, round(ratio, 6), tuple(round(v, 6) for v in f), "",
                        tuple(tuple(round(v, 6) for v in triple) for triple in factors[:_EDIT_ALTERNATIVES]))

    def merge_cases(self, func: _Func, start: int, end: int, calls: dict) -> list[EditCase]:
        code, cases = self.code, []
        for merge in re.finditer(r"(?<![\w$])(" + _NAME + r")\s*\(", code[start:end]):
            if "merge" not in merge.group(1).lower():
                continue
            for a, b in self.args(start + merge.end() - 1) or []:
                array = code[a:b].strip()
                if not re.fullmatch(_NAME, array) or array in ("THREE",):
                    continue
                scope = self.owner(func, array)
                at = start + merge.start()
                for loop in self.over_array(scope, array, scope.start, "geometries"):
                    if loop.end > at and self.innermost(loop.at) is self.innermost(at):
                        continue
                    edits = self.part_edits(loop, calls)
                    if not edits:
                        continue
                    notes = list(loop.notes)
                    later = re.findall(r"(?<![\w$.])" + re.escape(array) + r"\s*(?:\.\s*(?:push|unshift|splice|concat)\s*\(|"
                                       r"\[[^\]\n]*\]\s*=(?!=))", code[loop.end:at])
                    if later:
                        notes.append(f"geometries join the list after it ({len(later)})")
                    line = self.text.count("\n", 0, loop.at) + 1
                    cases.append(self.verdict(edits, notes, "merged list", line))
        return cases

    def entry(self, func: _Func, pos: int, main: _Func, depth: int = 0) -> int | None:
        if func is main:
            return pos
        if depth >= 4 or func.parent is None:
            return None
        key = (id(func), pos, id(main), depth)
        if key in self._entries:
            return self._entries[key]
        best = None
        for caller, end in self.call_sites(func):
            got = self.entry(caller, end, main, depth + 1)
            if got is not None and (best is None or got > best):
                best = got
        self._entries[key] = best
        return best

    def header(self, func: _Func) -> int | None:
        code = self.code
        k = self.prev(func.start - 1)
        if k > 0 and code[k] == ">" and code[k - 1] == "=":
            k = self.prev(k - 2)
            if k >= 0 and code[k] == ")":
                opened = self.pairs.get(k)
                return opened
            word = re.search(_NAME + "$", code[max(0, k - 64):k + 1])
            return k + 1 - len(word.group()) if word else None
        if k >= 0 and code[k] == ")":
            opened = self.pairs.get(k)
            if opened is None:
                return None
            word = re.compile(r"\bfunction\b\s*\*?\s*(?:" + _NAME + r")?\s*$").search(code, max(0, opened - 80), opened)
            return word.start() if word else None
        return None

    def call_sites(self, func: _Func) -> list[tuple[_Func, int]]:
        code = self.code
        head = self.header(func)
        if head is not None:
            before = self.prev(head - 1)
            if before >= 0 and code[before] in "(,":
                opened = self.opener(head - 1)
                if opened is not None and code[opened] == "(" and opened in self.pairs:
                    callee = _CALLEE.search(code, max(0, opened - 80), opened)
                    if callee and callee.group(2) not in _KEYWORDS:
                        return [(self.innermost(opened), self.pairs[opened] + 1)]
        if not func.name or func.method:
            return []
        sites = []
        for match in re.finditer(r"(?<![\w$.])" + re.escape(func.name) + r"\s*\(", code):
            k = match.start()
            if _DECLARED_FUNCTION.search(code, max(0, k - 16), k) or func.start <= k < func.end:
                continue
            close = self.pairs.get(match.end() - 1)
            if close is None or self.resolve(func.name, k) is not func:
                continue
            after = self.next(close + 1)
            if after < len(code) and code[after] == "{":
                continue
            sites.append((self.innermost(k), close + 1))
        return sites

    def attachments(self, func: _Func, lo: int, hi: int, skip: list[Span] | None = None, depth: int = 0) -> int:
        code, count = self.code, 0
        skip = [*(skip or []), *((f.start, f.end) for f in self.funcs[1:]
                                 if f is not func and lo <= f.start < hi and f.name and self.declared(f))]
        skip += self.rebuilds(lo, hi)
        adds = (r"(?<![\w$])(" + _NAME + r")\s*\.\s*(?:add|attach)\s*(?:\.\s*(?:apply|call)\s*)?\(|\.\s*children\s*\.\s*"
                r"(?:push|unshift|splice)\s*\(")
        for match in re.finditer(adds, code[lo:hi]):
            k = lo + match.start()
            if any(a <= k < b for a, b in skip):
                continue
            receiver = match.group(1)
            if receiver and (self.is_set(receiver, k) or self.not_a_node(receiver, k)):
                continue
            count += 1
        for match in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*\.\s*(?:repeat|ring|group|seam)\s*\(", code[lo:hi]):
            if self.factory(match.group(1)) and not any(a <= lo + match.start() < b for a, b in skip):
                count += 1
        if depth < 3:
            found = [(lo + m.start(1), m.group(1), False) for m in re.finditer(r"(?<![\w$.])(" + _NAME + r")\s*\(", code[lo:hi])]
            found += [(lo + m.start(1), m.group(1), True) for m in re.finditer(r"\.\s*(" + _NAME + r")\s*\(", code[lo:hi])
                      if any(f.method for f in self.named.get(m.group(1), ()))]
            for k, name, method in sorted(found):
                if name in _KEYWORDS or any(a <= k < b for a, b in skip) or _DECLARED_FUNCTION.search(code, max(0, k - 16), k):
                    continue
                if method:
                    methods = [f for f in self.named.get(name, ()) if f.method]
                    target = methods[0] if len(methods) == 1 else None
                else:
                    target = self.resolve(name, k)
                if target is None or target is func:
                    continue
                if id(target) not in self._attaching:
                    self._attaching[id(target)] = False
                    self._attaching[id(target)] = not self.rebuilder(target) and \
                        self.attachments(target, target.start, target.end, None, depth + 1) > 0
                if self._attaching[id(target)]:
                    count += 1
        return count

    def rebuilds(self, lo: int, hi: int) -> list[Span]:
        code, spans = self.code, []
        removal = re.compile(r"\.\s*(?:remove|removeFromParent)\s*\(|\.\s*children\s*\.\s*(?:length\s*=(?!=)|splice\s*\()")
        for match in re.finditer(r"\b(?:for|while)\s*\(", code[lo:hi]):
            k = lo + match.start()
            close = self.pairs.get(lo + match.end() - 1)
            if close is None:
                continue
            body = self.next(close + 1)
            end = self.statement_end(body, hi)
            if removal.search(code, body, end):
                spans.append((k, end))
        for func in self.funcs[1:]:
            if lo <= func.start < hi and not (func.name and self.declared(func)) and removal.search(code, func.start, func.end):
                spans.append((func.start, func.end))
        for clear in _CLEAR.finditer(code, lo, hi):
            if clear.group(1) and self.is_set(clear.group(1), clear.start()):
                continue
            spans.append((clear.start(), hi))
            break
        return spans

    def not_a_node(self, name: str, k: int) -> bool:
        before = self.prev(k - 1)
        if before >= 0 and self.code[before] == ".":
            return name in _NOT_NODES
        scope = self.owner(self.innermost(k), name)
        assigned = self.uses(scope, name, _ASSIGNED)
        return bool(assigned) and all(_NOT_NODE_MADE.match(self.code, match.end()) for match in assigned)

    def rebuilder(self, func: _Func) -> bool:
        code = self.code
        removes = re.compile(r"\.\s*(?:remove|removeFromParent|clear)\s*\(").search(code, func.start, func.end)
        visits = re.compile(r"\.\s*children\b|\.\s*traverse(?:Visible)?\s*\(").search(code, func.start, func.end)
        return bool(removes and visits)

    def declared(self, func: _Func) -> bool:
        head = self.header(func)
        if head is None:
            return True
        before = self.prev(head - 1)
        return before < 0 or self.code[before] not in "(,"

    def is_set(self, name: str, k: int) -> bool:
        scope = self.owner(self.innermost(k), name)
        single = self.single_value(scope, name)
        if single is not None:
            return bool(_SET_MADE.match(self.code, self.next(single[0])))
        return bool(re.search(r"(?<![\w$.])" + re.escape(name) + r"\s*=\s*" + _SET_MADE.pattern, self.code))

    def nested(self, obj: _Object) -> bool:
        for func, name, _ in obj.names:
            for match in self.uses(func, name, r"\s*\.\s*add\s*\("):
                for start, end in self.args(match.end() - 1) or []:
                    text = self.code[start:end].strip()
                    scope = self.innermost(start)
                    if re.fullmatch(_NAME, text):
                        if self.attaches(self.owner(scope, text), text):
                            return True
                    elif not _MESH_START.match(text):
                        child = self.gather(scope, [(start, end)], obj.calls)
                        if any(self.attaches(f, n) for f, n, _ in child.names):
                            return True
        return False


_MESH_START = re.compile(r"new\s+(?:THREE\s*\.\s*)?(?:Mesh|InstancedMesh|Points|Line|LineSegments|LineLoop)\s*\(")
