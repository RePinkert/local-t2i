import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

TOOL_VERSION = "4"

CODE_EXTENSIONS = {
    ".py": "python",
    ".js": "js",
    ".mjs": "js",
    ".cjs": "js",
    ".jsx": "js",
    ".ts": "js",
    ".tsx": "js",
    ".ps1": "powershell",
    ".psm1": "powershell",
    ".vbs": "vbs",
    ".cmd": "cmd",
    ".bat": "cmd",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".java": "cstyle",
    ".c": "cstyle",
    ".cc": "cstyle",
    ".cpp": "cstyle",
    ".h": "cstyle",
    ".hpp": "cstyle",
    ".xml": "xml",
    ".yaml": "hashline",
    ".yml": "hashline",
    ".toml": "hashline",
    ".ipynb": "ipynb",
    ".r": "hashline",
    ".fish": "hashline",
    ".sh": "hashline",
}

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".cache",
    ".eggs",
    ".tox",
    "dist",
}

JS_REGEX_KEYWORDS = frozenset(
    [
        "return",
        "throw",
        "case",
        "delete",
        "void",
        "typeof",
        "new",
        "in",
        "of",
        "yield",
        "await",
        "else",
        "do",
        "instanceof",
    ]
)
JS_REGEX_PRECEDING = frozenset("([{,:;=!?&|+-*%^~<>")
JS_WHITE = frozenset(" \t\r\n")

DIRECTIVE_PREFIXES = ("#requires",)
PRIVATE_DIRS = frozenset()
PRIVATE_MARKER = ""


def read_text(path):
    return path.read_text(encoding="utf-8", errors="surrogateescape")


def write_text(path, text):
    path.write_text(text, encoding="utf-8", errors="surrogateescape", newline="")


def load_patterns(path):
    if not path.is_file():
        return []
    out = []
    for raw in read_text(path).splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            out.append(re.compile(line))
    return out


def matches_any(rel, patterns):
    return any(p.search(rel) for p in patterns)


def is_private(root, full):
    try:
        rel = full.relative_to(root)
    except ValueError:
        return False
    if rel.parts and rel.parts[0] in PRIVATE_DIRS:
        return True
    return PRIVATE_MARKER != "" and (rel.parent / PRIVATE_MARKER).is_file()


def collect_files(root):
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-c", "-o", "--exclude-standard", "-z"],
            capture_output=True,
            check=False,
        )
    except OSError:
        proc = None
    if proc is not None and proc.returncode == 0:
        out = []
        for name in proc.stdout.decode("utf-8", "replace").split("\0"):
            if not name:
                continue
            full = root / name
            if full.is_file() and not is_private(root, full):
                out.append((full, name))
        if out:
            return out
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if not is_private(root, full):
                out.append((full, full.relative_to(root).as_posix()))
    return out


def is_code_file(path):
    return path.suffix.lower() in CODE_EXTENSIONS or (
        not path.suffix and path.parent.name == "hooks"
    )


def iter_files(root, patterns):
    for full, rel in collect_files(root):
        if matches_any(rel, patterns):
            continue
        if is_code_file(full):
            yield full, rel


def python_docstring_spans(text, spans, rewrite=False):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        if not rewrite:
            raise
        return
    lines = text.splitlines(keepends=True)
    starts = []
    total = 0
    for line in lines:
        starts.append(total)
        total += len(line)
    starts.append(total)

    def to_offset(lineno, byte_col):
        line = lines[lineno - 1]
        col = len(line.encode("utf-8")[:byte_col].decode("utf-8", "ignore"))
        return starts[lineno - 1] + col

    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list) or not body:
            continue
        if not isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        first = body[0]
        if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)):
            continue
        if not isinstance(first.value.value, str):
            continue
        if not hasattr(first, "end_lineno") or first.end_lineno is None:
            continue
        start = to_offset(first.lineno, first.col_offset)
        end = to_offset(first.end_lineno, first.end_col_offset)
        spans.append((start, end, "pass" if rewrite and len(body) == 1 else ""))


def python_spans(text, rewrite=False):
    spans = []
    stream = io.StringIO(text)
    for tok in tokenize.generate_tokens(stream.readline):
        if tok.type == tokenize.COMMENT:
            start = _offset(text, tok.start)
            end = _offset(text, tok.end)
            spans.append((start, end, ""))
    python_docstring_spans(text, spans, rewrite)
    return spans


def _offset(text, pos):
    line, col = pos
    if line <= 1:
        return col
    idx = 0
    count = 1
    while count < line:
        nxt = text.find("\n", idx)
        if nxt < 0:
            return len(text)
        idx = nxt + 1
        count += 1
    return idx + col


def js_spans(text):
    n = len(text)
    i = 0
    spans = []
    if text.startswith("#!"):
        end = text.find("\n")
        spans.append((0, n if end < 0 else end, ""))
        i = 0 if end < 0 else end + 1
    mode = "code"
    return_mode = "code"
    brace_depth = 0
    stack = []
    regex_ok = True
    tmpl_resume = False

    def read_ident(j):
        while j < n and (text[j].isalnum() or text[j] in "_$"):
            j += 1
        return j

    def read_num(j):
        while j < n and (text[j].isalnum() or text[j] in "._"):
            j += 1
        return j

    def scan_string(j, quote):
        while j < n:
            c = text[j]
            if c == "\\":
                j += 2
                continue
            if c == quote:
                return j + 1
            if c == "\n":
                return j
            j += 1
        return j

    def scan_template(j):
        while j < n:
            c = text[j]
            if c == "\\":
                j += 2
                continue
            if c == "`":
                return j + 1, False
            if c == "$" and j + 1 < n and text[j + 1] == "{":
                return j + 2, True
            j += 1
        return j, False

    def scan_regex(j):
        j += 1
        in_class = False
        while j < n:
            c = text[j]
            if c == "\\":
                j += 2
                continue
            if c == "\n":
                return -1
            if c == "[":
                in_class = True
            elif c == "]":
                in_class = False
            elif c == "/" and not in_class:
                j += 1
                while j < n and text[j].isalnum():
                    j += 1
                return j
            j += 1
        return -1

    while i < n:
        if mode == "line":
            end = i
            while end < n and text[end] != "\n":
                end += 1
            spans.append((i, end, ""))
            i = end
            mode = return_mode
            continue
        if mode == "block":
            end = text.find("*/", i + 2)
            if end < 0:
                spans.append((i, n, ""))
                i = n
            else:
                spans.append((i, end + 2, ""))
                i = end + 2
            mode = return_mode
            continue
        if mode == "sq":
            i = scan_string(i, "'")
            mode = return_mode
            continue
        if mode == "dq":
            i = scan_string(i, '"')
            mode = return_mode
            continue
        if mode == "tmpl":
            start = i if tmpl_resume else i + 1
            j, enter_expr = scan_template(start)
            if enter_expr:
                stack.append((mode, brace_depth))
                mode = "interp"
                brace_depth = 1
                regex_ok = True
            else:
                if stack:
                    mode, brace_depth = stack.pop()
                else:
                    mode = "code"
                    brace_depth = 0
                regex_ok = False
            i = j
            continue
        c = text[i]
        if c == "/" and i > 0 and text[i - 1] == "<":
            i += 1
            regex_ok = False
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/" and not (i > 0 and text[i - 1] == ":"):
            return_mode = mode
            mode = "line"
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            return_mode = mode
            mode = "block"
            continue
        if c == "/" and regex_ok:
            j = scan_regex(i)
            if j > 0:
                i = j
                regex_ok = False
                continue
            regex_ok = False
            i += 1
            continue
        if c == "/":
            i += 1
            regex_ok = True
            continue
        if c == "'":
            return_mode = mode
            mode = "sq"
            i += 1
            continue
        if c == '"':
            return_mode = mode
            mode = "dq"
            i += 1
            continue
        if c == "`":
            stack.append((mode, brace_depth))
            mode = "tmpl"
            tmpl_resume = False
            continue
        if mode == "interp" and c == "{":
            brace_depth += 1
            i += 1
            continue
        if mode == "interp" and c == "}":
            brace_depth -= 1
            i += 1
            if brace_depth <= 0:
                if stack:
                    mode, brace_depth = stack.pop()
                else:
                    mode = "code"
                    brace_depth = 0
                tmpl_resume = mode == "tmpl"
                regex_ok = False
            continue
        if c.isalpha() or c in "_$":
            j = read_ident(i)
            regex_ok = text[i:j] in JS_REGEX_KEYWORDS
            i = j
            continue
        if c.isdigit():
            i = read_num(i)
            regex_ok = False
            continue
        if c in JS_WHITE:
            i += 1
            continue
        if c in JS_REGEX_PRECEDING:
            regex_ok = True
        elif c in ")]":
            regex_ok = False
        elif c == "}":
            regex_ok = True
        else:
            regex_ok = False
        i += 1

    return spans


def at_here_start(text, i):
    j = i - 1
    while j >= 0 and text[j] in " \t":
        j -= 1
    return j < 0 or text[j] in "\n\r;{}()|=,"


def end_after_terminator(text, at):
    k = at
    while k < len(text) and text[k] in " \t":
        k += 1
    return k


def powershell_spans(text):
    n = len(text)
    i = 0
    spans = []

    def line_end(j):
        k = text.find("\n", j)
        return n if k < 0 else k

    def scan_here(j):
        nl = line_end(j)
        quote = text[j + 1]
        if text[j + 2 : nl].strip():
            return None
        k = nl + 1
        while k < n:
            e = line_end(k)
            body = text[k:e]
            stripped = body.lstrip(" \t")
            tail = stripped[2:].strip()
            if stripped.startswith(quote + "@") and (tail == "" or tail[0] in ");,"):
                ends_here = k + len(stripped[2:]) - len(stripped[2:].lstrip()) + 2
                return end_after_terminator(text, ends_here)
            k = e + 1
        return n

    while i < n:
        c = text[i]
        if c == "<" and i + 1 < n and text[i + 1] == "#":
            end = text.find("#>", i + 2)
            end = n if end < 0 else end + 2
            spans.append((i, end, ""))
            i = end
            continue
        if c == "#":
            end = line_end(i)
            spans.append((i, end, ""))
            i = end
            continue
        if c == "`":
            i += 2
            continue
        if c == "@" and i + 1 < n and text[i + 1] in "'\"" and i + 2 < n and text[i + 2] in "\r\n" and at_here_start(text, i):
            end = scan_here(i)
            if end is not None:
                spans.append((i, end, "keep"))
                i = end
                continue
        if c == "'":
            j = scan_single(text, n, i)
            i = j
            continue
        if c == '"':
            j = scan_double(text, n, i)
            i = j
            continue
        i += 1
    return spans


def scan_single(text, n, i):
    j = i + 1
    while j < n:
        c = text[j]
        if c == "\n":
            return j + 1
        if c == "\r" and j + 1 < n and text[j + 1] == "\n":
            return j + 1
        if c == "'":
            if j + 1 < n and text[j + 1] == "'":
                j += 2
                continue
            return j + 1
        j += 1
    return n


def scan_double(text, n, i):
    j = i + 1
    while j < n:
        c = text[j]
        if c == "`":
            j += 2
            continue
        if c == "\n":
            return j + 1
        if c == '"':
            if j + 1 < n and text[j + 1] == '"':
                j += 2
                continue
            return j + 1
        j += 1
    return n


def vbs_spans(text):
    n = len(text)
    i = 0
    spans = []
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == '"':
                    if j + 1 < n and text[j + 1] == '"':
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            i = j
            continue
        if c == "'":
            end = n
            k = text.find("\n", i)
            if k >= 0:
                end = k
            spans.append((i, end, ""))
            i = end
            continue
        if text[i : i + 3].lower() == "rem":
            before = text[i - 1] if i > 0 else "\n"
            after = text[i + 3] if i + 3 < n else "\n"
            if (
                before in "\n\r:" or (before in " \t" and _rem_at_statement_start(text, i))
            ) and after in " \t\r\n":
                end = n
                k = text.find("\n", i)
                if k >= 0:
                    end = k
                spans.append((i, end, ""))
                i = end
                continue
        i += 1
    return spans


def _rem_at_statement_start(text, i):
    j = i - 1
    while j >= 0 and text[j] in " \t":
        j -= 1
    if j < 0:
        return True
    return text[j] in "\n\r:"


def cmd_spans(text):
    out = []
    offset = 0
    lines = text.splitlines(keepends=True)
    for line in lines:
        bare = line.rstrip("\r\n")
        body = bare.lstrip()
        hit = False
        if body.startswith("::"):
            hit = True
        else:
            word = body
            if word.startswith("@"):
                word = word[1:].lstrip()
            low = word.lower()
            if low == "rem" or (low.startswith("rem") and len(low) > 3 and low[3] in " \t"):
                hit = True
        if hit:
            out.append((offset, offset + len(line), ""))
        offset += len(line)
    return out


def hashline_spans(text):
    n = len(text)
    i = 0
    spans = []
    quote = None
    while i < n:
        c = text[i]
        if quote:
            if c == "\\" and quote != "'":
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in "'\"":
            quote = c
            i += 1
            continue
        if c == "#":
            end = n
            k = text.find("\n", i)
            if k >= 0:
                end = k
            spans.append((i, end, ""))
            i = end
            continue
        i += 1
    return spans


def cstyle_spans(text):
    n = len(text)
    i = 0
    spans = []
    while i < n:
        c = text[i]
        if text.startswith('"""', i):
            end = text.find('"""', i + 3)
            i = n if end < 0 else end + 3
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    j += 1
                    break
                if text[j] == "\n":
                    break
                j += 1
            i = j
            continue
        if c == "'":
            if i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit():
                i += 1
                continue
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == "'":
                    j += 1
                    break
                if text[j] == "\n":
                    break
                j += 1
            i = j
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            end = n if end < 0 else end
            spans.append((i, end, ""))
            i = end
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            spans.append((i, end, ""))
            i = end
            continue
        i += 1
    return spans


def xml_spans(text):
    n = len(text)
    i = 0
    spans = []
    while i < n:
        start = text.find("<!--", i)
        if start < 0:
            break
        end = text.find("-->", start + 4)
        end = n if end < 0 else end + 3
        spans.append((start, end, ""))
        i = end
    return spans


def css_spans(text):
    n = len(text)
    i = 0
    spans = []
    while i < n:
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            spans.append((i, end, ""))
            i = end
            continue
        i += 1
    return spans


def html_spans(text):
    n = len(text)
    spans = []
    cursor = 0
    lower = text.lower()
    while True:
        start = lower.find("<script", cursor)
        if start < 0:
            break
        open_end = lower.find(">", start)
        if open_end < 0:
            break
        close = lower.find("</script>", open_end)
        close_end = n if close < 0 else close
        body_start = open_end + 1
        for a, b, repl in js_spans(text[body_start:close_end]):
            spans.append((body_start + a, body_start + b, repl))
        cursor = close_end
        if close < 0:
            break
        cursor = close + len("</script>")
    style_cursor = 0
    while True:
        start = lower.find("<style", style_cursor)
        if start < 0:
            break
        open_end = lower.find(">", start)
        if open_end < 0:
            break
        close = lower.find("</style>", open_end)
        close_end = n if close < 0 else close
        body_start = open_end + 1
        for a, b, repl in css_spans(text[body_start:close_end]):
            spans.append((body_start + a, body_start + b, repl))
        style_cursor = close_end
        if close < 0:
            break
        style_cursor = close + len("</style>")
    i = 0
    while True:
        start = text.find("<!--", i)
        if start < 0:
            break
        end = text.find("-->", start + 4)
        end = n if end < 0 else end + 3
        spans.append((start, end, ""))
        i = end
    spans.sort()
    return spans


DISPATCH = {
    "python": python_spans,
    "js": js_spans,
    "powershell": powershell_spans,
    "vbs": vbs_spans,
    "cmd": cmd_spans,
    "hashline": hashline_spans,
    "cstyle": cstyle_spans,
    "xml": xml_spans,
    "css": css_spans,
    "html": html_spans,
}


def code_kind(path):
    if path.suffix:
        return CODE_EXTENSIONS[path.suffix.lower()]
    return "hashline"


def is_entry(path):
    return (
        not path.suffix
        or path.parent.name == "hooks"
        or path.suffix.lower() in {".sh", ".bash"}
    )


def is_shebang(text, start):
    return text[start:].startswith("#!") and not text[:start].strip()


def find_spans(path, text, rewrite=False):
    if code_kind(path) == "ipynb":
        return []
    entry = is_entry(path)
    kind = code_kind(path)
    spans = python_spans(text, rewrite) if kind == "python" else DISPATCH[kind](text)
    spans = [
        s
        for s in spans
        if not is_directive(path, text, s[0]) and not (entry and is_shebang(text, s[0]))
    ]
    return merge_spans(spans)


def is_neutral(span):
    return span[2] in ("pass", "keep")


def is_directive(path, text, start):
    if path.suffix.lower() not in {".ps1", ".psm1"}:
        return False
    body = text[start:].lstrip().lower()
    return any(body.startswith(prefix) for prefix in DIRECTIVE_PREFIXES)


def merge_spans(spans):
    merged = []
    for start, end, repl in sorted(spans, key=lambda item: (item[0], item[1])):
        if merged and start < merged[-1][1]:
            prev_start, prev_end, prev_repl = merged[-1]
            if end > prev_end:
                merged[-1] = (prev_start, end, prev_repl if prev_repl else repl)
            continue
        merged.append((start, end, repl))
    return merged


def strip_spans(text, spans):
    cleaned = sorted(spans, key=lambda item: item[0])
    out = text
    for start, end, repl in reversed(cleaned):
        out = out[:start] + repl + out[end:]
    return out


def validate_python(text):
    try:
        ast.parse(text)
        return True
    except SyntaxError:
        return False


def validate_node(path, text):
    if shutil.which("node") is None:
        return None
    tmp = Path(os.environ.get("TEMP", ".")) / ("cc_validate_" + str(os.getpid()) + path.suffix)
    tmp.write_text(text, encoding="utf-8", newline="")
    try:
        proc = subprocess.run(
            ["node", "--check", str(tmp)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.returncode == 0
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def validate_powershell(path, text):
    exe = shutil.which("powershell") or shutil.which("powershell.exe")
    if not exe:
        return None
    tmp = Path(os.environ.get("TEMP", ".")) / ("cc_validate_" + str(os.getpid()) + ".ps1")
    tmp.write_text(text, encoding="utf-8-sig", newline="\r\n")
    escaped = str(tmp).replace("'", "''")
    script = (
        "$ErrorActionPreference='SilentlyContinue';"
        "$t=$null;$e=$null;"
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{escaped}',[ref]$t,[ref]$e);"
        "if($e.Count -gt 0){exit 1};exit 0"
    )
    try:
        proc = subprocess.run(
            [exe, "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return proc.returncode == 0
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def validate(path, original, stripped):
    kind = code_kind(path)
    if kind == "python":
        if not validate_python(original):
            return None
        return validate_python(stripped)
    if kind == "js":
        if path.suffix.lower() in {".ts", ".tsx", ".jsx"}:
            return None
        if not validate_node(path, original):
            return None
        return validate_node(path, stripped)
    if kind == "powershell":
        base = validate_powershell(path, original)
        if base is None:
            return None
        if not base:
            return None
        return validate_powershell(path, stripped)
    return None


def report(path, spans, text, limit=4):
    spans = [s for s in spans if not is_neutral(s)]
    for _idx, (start, end, _repl) in enumerate(sorted(spans, key=lambda item: item[0])[:limit]):
        lineno = text.count("\n", 0, start) + 1
        body = text[start:end].strip()
        if len(body) > 70:
            body = body[:70] + "..."
        clean_body = body.replace("\n", " ")
        print(f"  {path}:{lineno}  {clean_body}")
    if len(spans) > limit:
        print(f"  {path}  (+{len(spans) - limit} more)")


def python_cell_spans(code):
    try:
        spans = python_spans(code)
    except (SyntaxError, tokenize.TokenError):
        spans = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type == tokenize.COMMENT:
                    spans.append((_offset(code, tok.start), _offset(code, tok.end), ""))
        except tokenize.TokenError:
            pass
    return merge_spans([s for s in spans if not is_neutral(s)])


def ipynb_hits(text):
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("notebook root is not an object")
    hits = []
    for idx, cell in enumerate(data.get("cells", []), 1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", [])
        if isinstance(src, str):
            src = [src]
        code = "".join(part for part in src if isinstance(part, str))
        for start, end, _repl in python_cell_spans(code):
            lineno = code.count("\n", 0, start) + 1
            body = code[start:end].strip().replace("\n", " ")
            if len(body) > 70:
                body = body[:70] + "..."
            hits.append((idx, lineno, body))
    return hits


def run_code_check(root, patterns):
    bad = 0
    total_files = 0
    total_spans = 0
    for full, rel in iter_files(root, patterns):
        try:
            text = read_text(full)
        except OSError:
            continue
        if full.suffix.lower() == ".ipynb":
            total_files += 1
            try:
                hits = ipynb_hits(text)
            except (ValueError, SyntaxError, tokenize.TokenError) as exc:
                print(f"  {rel}  UNPARSEABLE: {exc}")
                bad += 1
                continue
            if hits:
                bad += 1
                total_spans += len(hits)
                print(f"{rel}  ({len(hits)})")
                for idx, lineno, body in hits[:4]:
                    print(f"  {rel}:cell{idx}:{lineno}  {body}")
                if len(hits) > 4:
                    print(f"  {rel}  (+{len(hits) - 4} more)")
            continue
        try:
            spans = find_spans(full, text)
        except (SyntaxError, tokenize.TokenError, ValueError) as exc:
            print(f"  {rel}  UNPARSEABLE: {exc}")
            bad += 1
            continue
        real = [s for s in spans if not is_neutral(s)]
        if real:
            bad += 1
            total_spans += len(real)
            print(f"{rel}  ({len(real)})")
            report(full.relative_to(root), real, text)
        total_files += 1
    if bad:
        print()
        print(f"NO-COMMENTS FAILED: {bad} file(s) carry comments")
        return 1
    print(f"NO-COMMENTS OK: {total_files} file(s), 0 comments")
    return 0


INSTRUCTION_BUDGETS = {
    "agents.md": 4096,
    "readme.md": 6144,
    "handover.md": 2048,
}
INSTRUCTION_FILES = set(INSTRUCTION_BUDGETS)
VERIFY_SKILL_DOC = re.compile(r"^\.agents/skills/verify-[^/]+/(SKILL\.md|features/[^/]+\.md)$")
SKILL_BUDGET_CHARS = 8192
FEATURE_BUDGET_CHARS = 4096
FEATURE_SECTIONS = ("## Sub-features", "## How to get to it", "## Driving it", "## Gotchas")


def is_verify_skill_doc(rel):
    return bool(VERIFY_SKILL_DOC.match(rel))


REPORT_BUDGET_CHARS = 65536
REPORT_DIR = "report/"


def report_markdown(rel, name):
    return rel.startswith(REPORT_DIR) and name.lower().endswith(".md")


HYGIENE_PATTERNS = (
    ("checkmark marker", re.compile(r"[✓✗✅❌]")),
    (
        "hardcoded local path",
        re.compile(
            r"(?i)(?<![a-z0-9])[a-z]:[\\/](?![\\/])|(?<![A-Za-z0-9])/(?:Users|home|mnt/[a-z])/[A-Za-z0-9]"
        ),
    ),
    (
        "device private fact",
        re.compile(
            r"(?i)\b(?:this|that) (?:tablet|phone)\b|这台|\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
        ),
    ),
)

TRACKED_TOP_DIRS = frozenset(
    {
        "artifacts",
        "runs",
        "out",
        ".scratch",
        "tools",
        "models",
        "node_modules",
        "dist",
        "__pycache__",
        ".venv",
        ".pytest_cache",
        ".ruff_cache",
    }
)
TRACKED_PREFIXES = ("public/captures/", "public/audio/")
TRACKED_ALLOW = frozenset({"models/models.manifest.json"})
SECRET_NAME = re.compile(
    r"(?i)(^|[^a-z])(cookies?|tokens?|secrets?|credentials?)([^a-z]|$)"
    r"|keystore|adbkey|id_rsa|\.pem$|\.key$"
)
SECRET_ALLOW = re.compile(
    r"(?i)^tokens?(?:[_-](?:count|counts|analysis|stats|statistics|usage|metrics|vocab|vocabulary|ids|map|table|report)s?)\.(?:json|csv|tsv|txt|parquet)$"
)
HOOK_HINTS = ("test", "pytest", "check-all")


def run_budget_check(root, patterns):
    bad = 0
    checked = 0
    for full, rel in collect_files(root):
        key = full.name.lower()
        limit = None
        if report_markdown(rel, full.name):
            limit = REPORT_BUDGET_CHARS
        elif "/" not in rel and key in INSTRUCTION_BUDGETS and not matches_any(rel, patterns):
            limit = INSTRUCTION_BUDGETS[key]
        if limit is None:
            continue
        try:
            size = len(read_text(full))
        except OSError:
            continue
        checked += 1
        if size > limit:
            bad += 1
            over = size - limit
            print(f"  {rel}  {over} characters over the {limit} character budget")
    if bad:
        print()
        print(
            f"BUDGET FAILED: {bad} file(s) too large; keep portable rules, split logs by era"
        )
        return 1
    print(f"BUDGET OK: {checked} file(s) fit in budget")
    return 0


def run_hygiene_check(root, patterns, doc_patterns=None):
    bad = 0
    checked = 0
    for full, rel in collect_files(root):
        if doc_patterns and matches_any(rel, doc_patterns):
            continue
        keep = report_markdown(rel, full.name) or is_verify_skill_doc(rel) or (
            "/" not in rel and full.name.lower() in INSTRUCTION_FILES and not matches_any(rel, patterns)
        )
        if not keep:
            continue
        try:
            text = read_text(full)
        except OSError:
            continue
        checked += 1
        hits = []
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, regex in HYGIENE_PATTERNS:
                if regex.search(line):
                    hits.append((lineno, label, line.strip()[:70]))
        if hits:
            bad += 1
            print(f"{rel}  ({len(hits)})")
            for lineno, label, snippet in hits[:4]:
                print(f"  {rel}:{lineno}  [{label}] {snippet}")
            if len(hits) > 4:
                print(f"  {rel}  (+{len(hits) - 4} more)")
    if bad:
        print()
        print(
            f"HYGIENE FAILED: {bad} file(s) carry non-portable markers or local paths"
        )
        return 1
    print(f"HYGIENE OK: {checked} markdown file(s) clean")
    return 0


def git_tracked(root):
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return [name for name in proc.stdout.decode("utf-8", "replace").split("\0") if name]


def tracked_violation(rel):
    parts = rel.split("/")
    name = parts[-1]
    if rel in TRACKED_ALLOW:
        return None
    if parts[0] in TRACKED_TOP_DIRS:
        return "generated output and vendored trees stay out of the repo"
    if rel.startswith(TRACKED_PREFIXES):
        return "generated output stays out of the repo"
    if name.lower().endswith((".log", ".pid")):
        return "logs and pid files stay out of the repo"
    if not name.endswith(".example") and SECRET_NAME.search(name) and not SECRET_ALLOW.match(name):
        return "credentials live in .secrets, repo copies are .example templates"
    return None


def run_tracked_check(root):
    names = git_tracked(root)
    if names is None:
        print("TRACKED SKIP: not a git repository")
        return 0
    if not names:
        print("TRACKED FAILED: no tracked files; make the first commit")
        return 1
    bad = 0
    for rel in sorted(names):
        reason = tracked_violation(rel)
        if reason:
            bad += 1
            print(f"  {rel}  {reason}")
    if bad:
        print()
        print(f"TRACKED FAILED: {bad} file(s) break the repo layout rulings")
        return 1
    print(f"TRACKED OK: {len(names)} tracked file(s) fit the rulings")
    return 0


def git_check_ignore(root, rel):
    proc = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "-q", "--no-index", rel],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


def run_gitignore_check(root):
    ignore = root / ".gitignore"
    if not ignore.is_file():
        print("GITIGNORE FAILED: .gitignore is missing")
        return 1
    if not (root / ".git").exists():
        print("GITIGNORE SKIP: not a git repository")
        return 0
    bad = 0
    if git_check_ignore(root, "probe.example"):
        print("  .gitignore must not ignore *.example templates")
        bad += 1
    docs = [root / name for name in ("README.md", "AGENTS.md") if (root / name).is_file()]
    mentions = (root / ".secrets").exists() or any(".secrets" in read_text(path) for path in docs)
    if mentions and not git_check_ignore(root, ".secrets/probe"):
        print("  .gitignore must ignore .secrets/")
        bad += 1
    if bad:
        print()
        print(f"GITIGNORE FAILED: {bad} finding(s)")
        return 1
    print("GITIGNORE OK: credential and template rules keep")
    return 0


def run_hook_check(root):
    hook = root / "hooks" / "pre-commit"
    if not hook.is_file():
        print("HOOK FAILED: hooks/pre-commit is missing")
        return 1
    text = read_text(hook)
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        first = re.split(r"\s+", line, maxsplit=1)[0].lower()
        if first in {"echo", "printf", "true", ":", "exit", "set"}:
            continue
        lines.append(line)
    missing = []
    if not any("check.py" in line for line in lines):
        missing.append("scripts/check.py")
    if not any(any(hint in line.lower() for hint in HOOK_HINTS) for line in lines):
        missing.append("one test command")
    if (root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "config", "--get", "core.hooksPath"],
                capture_output=True,
                check=False,
            )
        except OSError:
            proc = None
        if proc is None or proc.stdout.decode("utf-8", "replace").strip() != "hooks":
            missing.append("git core.hooksPath=hooks")
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), "ls-files", "-s", "--", "hooks/pre-commit"],
                capture_output=True,
                check=False,
            )
        except OSError:
            proc = None
        if proc is not None and proc.returncode == 0:
            fields = proc.stdout.decode("utf-8", "replace").strip().split()
            if fields and fields[0] != "100755":
                missing.append("executable hook mode 100755")
    if missing:
        print(f"HOOK FAILED: hooks/pre-commit must run {' and '.join(missing)}")
        return 1
    print("HOOK OK: pre-commit runs the check and a test")
    return 0


def run_docs_check(root, patterns, doc_patterns):
    bad = 0
    kept = 0
    for full, rel in collect_files(root):
        if not full.name.lower().endswith(".md"):
            continue
        if "/" not in rel and full.name.lower() in {"readme.md", "agents.md", "handover.md"}:
            kept += 1
            continue
        if report_markdown(rel, full.name):
            kept += 1
            continue
        if is_verify_skill_doc(rel):
            kept += 1
            continue
        if matches_any(rel, doc_patterns):
            kept += 1
            continue
        bad += 1
        print(f"  stray doc: {rel}")
    if bad:
        print()
        print(
            f"DOCS FAILED: {bad} stray document(s); only README.md, AGENTS.md, handover.md and verify skill docs are allowed"
        )
        return 1
    print(f"DOCS OK: {kept} file(s)")
    return 0


def run_skills_check(root):
    base = root / ".agents" / "skills"
    bad = 0
    checked = 0
    if not base.is_dir():
        print("SKILLS OK: 0 verify skill(s)")
        return 0
    for skill_dir in sorted(p for p in base.glob("verify-*") if p.is_dir()):
        skill = skill_dir / "SKILL.md"
        if not skill.is_file():
            print(f"  {skill_dir.relative_to(root).as_posix()}/SKILL.md missing")
            bad += 1
            continue
        checked += 1
        text = read_text(skill)
        lines = text.splitlines()
        head = []
        if lines and lines[0].strip() == "---":
            for line in lines[1:]:
                if line.strip() == "---":
                    break
                head.append(line)
        if not any(line.startswith("name:") for line in head) or not any(
            line.startswith("description:") for line in head
        ):
            print(f"  {skill.relative_to(root).as_posix()}: front matter needs name and description")
            bad += 1
        if len(text) > SKILL_BUDGET_CHARS:
            print(f"  {skill.relative_to(root).as_posix()}: over {SKILL_BUDGET_CHARS} character budget")
            bad += 1
        features = skill_dir / "features"
        index = features / "README.md"
        if not index.is_file():
            print(f"  {skill_dir.relative_to(root).as_posix()}/features/README.md missing")
            bad += 1
            continue
        index_text = read_text(index)
        actual = set()
        for feature in sorted(features.glob("*.md")):
            if feature.name.lower() == "readme.md":
                continue
            actual.add(feature.name)
            feature_text = read_text(feature)
            if len(feature_text) > FEATURE_BUDGET_CHARS:
                print(f"  {feature.relative_to(root).as_posix()}: over {FEATURE_BUDGET_CHARS} character budget")
                bad += 1
            body = feature_text
            for heading in FEATURE_SECTIONS:
                if heading not in body:
                    print(f"  {feature.relative_to(root).as_posix()}: missing section {heading}")
                    bad += 1
        listed = {
            name
            for name in re.findall(r"[A-Za-z0-9._-]+\.md", index_text)
            if name.lower() != "readme.md"
        }
        for name in sorted(actual - listed):
            print(f"  features/{name}: not listed in features/README.md")
            bad += 1
        for name in sorted(listed - actual):
            print(f"  features/README.md lists missing features/{name}")
            bad += 1
    if bad:
        print()
        print(f"SKILLS FAILED: {bad} verify skill finding(s)")
        return 1
    print(f"SKILLS OK: {checked} verify skill(s)")
    return 0


def run_strip(root, patterns):
    failed = []
    changed = 0
    skipped = []
    for full, rel in iter_files(root, patterns):
        try:
            original = read_text(full)
        except OSError:
            continue
        try:
            spans = find_spans(full, original, rewrite=True)
        except (SyntaxError, tokenize.TokenError, ValueError) as exc:
            skipped.append(f"{rel} ({exc})")
            continue
        spans = [s for s in spans if s[2] != "keep"]
        if not spans:
            continue
        cleaned = strip_spans(original, spans)
        verdict = validate(full, original, cleaned)
        if verdict is False:
            failed.append(rel)
            continue
        if cleaned != original:
            write_text(full, cleaned)
            changed += 1
    if skipped:
        print("SKIPPED (cannot parse):")
        for item in skipped:
            print("  " + item)
    if failed:
        print("STRIP ABORTED for:")
        for item in failed:
            print("  " + item)
        return 1
    print(f"STRIP OK: {changed} file(s) rewritten")
    return 0


def main(argv):
    args = [a for a in argv[1:]]
    mode = "all"
    if args and args[0] in {
        "check",
        "strip",
        "docs",
        "budget",
        "hygiene",
        "skills",
        "tracked",
        "gitignore",
        "hook",
        "all",
    }:
        mode = args.pop(0)
    root = Path(args[0]).resolve() if args else Path.cwd().resolve()
    here = Path(__file__).resolve().parent
    patterns = load_patterns(here / "no_comments_exempt.txt")
    doc_patterns = load_patterns(here / "docs_exempt.txt")
    if mode == "strip":
        return run_strip(root, patterns)
    if mode == "check":
        return run_code_check(root, patterns)
    if mode == "docs":
        return run_docs_check(root, patterns, doc_patterns)
    if mode == "budget":
        return run_budget_check(root, patterns)
    if mode == "hygiene":
        return run_hygiene_check(root, patterns, doc_patterns)
    if mode == "skills":
        return run_skills_check(root)
    if mode == "tracked":
        return run_tracked_check(root)
    if mode == "gitignore":
        return run_gitignore_check(root)
    if mode == "hook":
        return run_hook_check(root)
    code = run_code_check(root, patterns)
    docs = run_docs_check(root, patterns, doc_patterns)
    budget = run_budget_check(root, patterns)
    hygiene = run_hygiene_check(root, patterns, doc_patterns)
    tracked = run_tracked_check(root)
    gitignore = run_gitignore_check(root)
    skills = run_skills_check(root)
    hook = run_hook_check(root) if git_tracked(root) is not None else 0
    if code or docs or budget or hygiene or tracked or gitignore or skills or hook:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
