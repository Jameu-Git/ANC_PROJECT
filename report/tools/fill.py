#!/usr/bin/env python
"""fill.py - render the report sources into report/build/ (see report/README.md).

Standard library only. Reads front_matter.md, abstract.md, ch1..ch6.md and writes
build/<same name>.md, build/trace.csv and build/references.md. Never writes into the
sources. Builds in a temp folder and moves the files only if there is no error.

Placeholders:  {{n:KEY|FMT}}  {{c:KEY|FMT}}  {{lit:TEXT|REFKEY|PAGE}}  {{include:RELPATH}}
Citations:     [@key]  [@k1; @k2]        User fields: [[USER: text]]
Claim marker:  <!--C:ID-->  (removed in the build)

check.py imports this module (tokenizer, renderer, env loader).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

MINUS = "\u2212"
SOURCES = ["front_matter", "abstract", "ch1", "ch2", "ch3", "ch4", "ch5", "ch6"]
NO_CITE = {"front_matter", "abstract"}
REF_COLUMNS = ["key", "ieee_text", "verified", "verified_how", "pdf_file"]
CONST_FIELDS = ["value", "unit", "source_kind", "source", "note"]
TRACE_COLUMNS = ["file", "line", "placeholder", "key", "raw_value", "unit", "source", "rendered"]
KEY_RE = r"[A-Za-z0-9_:.\-/]+"


class ToolError(Exception):
    """Fatal problem with an input file (missing, malformed)."""


class PlaceholderError(Exception):
    """A placeholder or citation could not be resolved."""


@dataclass
class Issue:
    file: str
    line: int
    col: int | None
    msg: str
    level: str = "error"          # "error" | "warning"

    def __str__(self) -> str:
        loc = self.file
        if self.line:
            loc += f":{self.line}"
            if self.col:
                loc += f":{self.col}"
        return f"{loc}: {self.level}: {self.msg}"


# ----------------------------------------------------------------------------- env
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def read_text(p: Path) -> str:
    """UTF-8, BOM stripped, CRLF -> LF (line numbers are the same either way)."""
    return p.read_bytes().decode("utf-8").lstrip("\ufeff").replace("\r\n", "\n")


def _load_json(p: Path, what: str):
    if not p.is_file():
        raise ToolError(f"{what} not found: {p}")
    try:
        return json.loads(read_text(p))
    except json.JSONDecodeError as e:
        raise ToolError(f"{what} is not valid JSON: {p}: {e}") from e


def load_numbers(p: Path) -> dict:
    d = _load_json(p, "numbers.json")
    if not isinstance(d, dict):
        raise ToolError("numbers.json: top level must be an object (key -> entry)")
    for k, v in d.items():
        if not isinstance(v, dict) or not {"value", "unit", "source"} <= set(v):
            raise ToolError(f"numbers.json: entry {k!r} lacks value/unit/source")
    return d


def load_constants(p: Path) -> dict:
    d = _load_json(p, "constants.json")
    if not isinstance(d, dict):
        raise ToolError("constants.json: top level must be an object")
    for k, v in d.items():
        if not isinstance(v, dict) or not set(CONST_FIELDS) <= set(v):
            raise ToolError(f"constants.json: entry {k!r} lacks one of {CONST_FIELDS}")
        if v["source_kind"] not in ("json", "text", "manual"):
            raise ToolError(f"constants.json: entry {k!r}: source_kind must be json|text|manual")
    return d


def load_references(p: Path) -> dict:
    if not p.is_file():
        raise ToolError(f"references.csv not found: {p}")
    with open(p, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != REF_COLUMNS:
            raise ToolError(f"references.csv: header must be {','.join(REF_COLUMNS)}; got {rd.fieldnames}")
        refs: dict[str, dict] = {}
        for i, row in enumerate(rd, start=2):
            key = (row["key"] or "").strip()
            if not re.fullmatch(KEY_RE, key):
                raise ToolError(f"references.csv line {i}: bad key {key!r}")
            if key in refs:
                raise ToolError(f"references.csv line {i}: duplicate key {key!r}")
            refs[key] = row
    return refs


@dataclass
class Env:
    report_dir: Path
    root: Path
    numbers: dict
    constants: dict
    refs: dict
    hashes: dict

    def src(self, name: str) -> Path:
        return self.report_dir / f"{name}.md"

    @property
    def assets_dir(self) -> Path:
        return self.root / "results" / "report_assets"


def load_env(report_dir: Path, root: Path | None = None,
             numbers_path: Path | None = None) -> Env:
    report_dir = Path(report_dir).resolve()
    root = Path(root).resolve() if root else report_dir.parent
    npath = Path(numbers_path) if numbers_path else root / "results" / "report_assets" / "numbers.json"
    cpath = report_dir / "constants.json"
    rpath = report_dir / "references.csv"
    numbers = load_numbers(npath)
    constants = load_constants(cpath)
    refs = load_references(rpath)
    hashes = {"numbers.json": sha256_file(npath), "constants.json": sha256_file(cpath),
              "references.csv": sha256_file(rpath)}
    return Env(report_dir, root, numbers, constants, refs, hashes)


# ----------------------------------------------------------------------- tokenizer
_KINDS = ["fence", "esc", "claim", "comment", "icode", "dmath", "imath", "user",
          "ph", "cite", "link", "url"]
_PATTERNS = {
    "fence": r"^[ \t]{0,3}(?P<fch>`{3,}|~{3,})[^\n]*\n.*?^[ \t]{0,3}(?P=fch)[`~]*[ \t]*$",
    "esc": r"\\[$`\[\]\\]",
    "claim": r"<!--C:(?P<cid>[A-Za-z0-9_.\-]+?)-->",
    "comment": r"<!--.*?-->",
    "icode": r"(?P<bt>`+)(?!`)(?:[^\n]|\n(?![ \t]*\n))+?(?<!`)(?P=bt)(?!`)",
    "dmath": r"\$\$.+?\$\$",
    "imath": r"\$(?![\s$])(?:[^$\n\\]|\\.)+?(?<![\s\\])\$(?!\d)",
    "user": r"\[\[USER:[^\n]*?\]\]",
    "ph": r"\{\{(?P<pk>n|c|lit|include):(?P<pb>[^\n]*?)\}\}",
    "cite": r"\[@[^\]\n]*\]",
    "link": r"\]\([^)\n]*\)",
    "url": r"<https?://[^>\s]+>|https?://[^\s)>\]]+",
}
TOKEN_RE = re.compile("|".join(f"(?P<{k}>{_PATTERNS[k]})" for k in _KINDS),
                      re.MULTILINE | re.DOTALL)
PH_RE = re.compile(r"\{\{(n|c|lit|include):([^\n]*?)\}\}")
UNCLOSED_FENCE_RE = re.compile(r"^[ \t]{0,3}(```|~~~)", re.MULTILINE)


@dataclass
class Tok:
    kind: str          # "text" or one of _KINDS
    start: int
    end: int
    m: re.Match | None = None


def tokenize(text: str) -> list[Tok]:
    toks: list[Tok] = []
    pos = 0
    for m in TOKEN_RE.finditer(text):
        kind = next(k for k in _KINDS if m.group(k) is not None)
        if m.start() > pos:
            toks.append(Tok("text", pos, m.start()))
        toks.append(Tok(kind, m.start(), m.end(), m))
        pos = m.end()
    if pos < len(text):
        toks.append(Tok("text", pos, len(text)))
    return toks


class LineIndex:
    def __init__(self, text: str):
        self.starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]

    def pos(self, offset: int) -> tuple[int, int]:
        i = bisect.bisect_right(self.starts, offset) - 1
        return i + 1, offset - self.starts[i] + 1


# --------------------------------------------------------------------- formatting
def is_fraction_unit(unit: str) -> bool:
    u = (unit or "").strip()
    return u == "fraction" or u.startswith("fraction ")


_FLOAT_SPEC = re.compile(r"[+\- ]?,?(\.\d+)?[feEgG]")
_INT_SPEC = re.compile(r"[+\- ]?,?d")
_PCT_SPEC = re.compile(r"pct([012])")


def format_value(value, unit: str, fmt: str | None) -> str:
    """Render one value. Negative numbers use U+2212. No unit is appended."""
    if value is None or isinstance(value, bool):
        raise PlaceholderError(f"value {value!r} cannot be rendered (not a number or a string)")
    if isinstance(value, str):
        if fmt:
            raise PlaceholderError(f"FMT {fmt!r} given for a string value")
        return value
    if not isinstance(value, (int, float)):
        raise PlaceholderError(f"value of type {type(value).__name__} cannot be rendered")
    if isinstance(value, float) and not math.isfinite(value):
        raise PlaceholderError(f"non-finite value {value!r}")
    if not fmt:
        if isinstance(value, float):
            raise PlaceholderError("float value needs an explicit FMT (e.g. .2f, +.2f, .3g, pct1): "
                                   "the writer must choose the rounding")
        s = f"{value:,}"
    else:
        pm = _PCT_SPEC.fullmatch(fmt)
        if pm:
            if not is_fraction_unit(unit):
                raise PlaceholderError(f"FMT {fmt} is only allowed for fraction units; unit is {unit!r}")
            s = f"{value * 100:.{int(pm.group(1))}f}%"
        elif _FLOAT_SPEC.fullmatch(fmt) or (isinstance(value, int) and _INT_SPEC.fullmatch(fmt)):
            s = format(value, fmt)
        else:
            raise PlaceholderError(f"bad FMT {fmt!r} (allowed: Python float specs such as .2f, +.2f, "
                                   f".3g; {{,d}} for ints; pct0, pct1, pct2)")
    if value < 0 and not re.search(r"[1-9]", s):
        raise PlaceholderError(f"{value!r} renders as {s!r}: the sign would be lost; use more digits")
    return s.replace("-", MINUS)


# ------------------------------------------------------------------------ renderer
@dataclass
class CiteState:
    order: list = field(default_factory=list)       # cited keys, order of first appearance
    lit_refs: list = field(default_factory=list)    # REFKEYs used in {{lit:}}

    def number(self, key: str) -> int:
        if key not in self.order:
            self.order.append(key)
        return self.order.index(key) + 1


@dataclass
class Render:
    name: str
    out: str = ""
    issues: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    ph_counts: dict = field(default_factory=lambda: {"n": 0, "c": 0, "lit": 0, "include": 0})
    claims: list = field(default_factory=list)      # (id, line)
    cite_groups: int = 0
    cite_keys: list = field(default_factory=list)
    math: int = 0
    user: list = field(default_factory=list)        # (line, text)


def describe_const_source(c: dict) -> str:
    return f"{c['source_kind']}: " + json.dumps(c["source"], ensure_ascii=False, sort_keys=True)


def resolve_include(env: Env, rel: str) -> str:
    rel = rel.strip()
    if not rel:
        raise PlaceholderError("include: empty path")
    if "\\" in rel or re.match(r"^[A-Za-z]:", rel) or rel.startswith("/"):
        raise PlaceholderError(f"include path must be relative with forward slashes: {rel!r}")
    p = PurePosixPath(rel)
    if ".." in p.parts:
        raise PlaceholderError(f"include path may not contain '..': {rel!r}")
    if p.suffix != ".md":
        raise PlaceholderError(f"include must end in .md: {rel!r}")
    base = env.assets_dir.resolve()
    target = (env.root / Path(*p.parts)).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise PlaceholderError(f"include must be under results/report_assets/: {rel!r}") from None
    if not target.is_file():
        raise PlaceholderError(f"include file not found: {rel!r}")
    return target.read_bytes().decode("utf-8")


class Renderer:
    def __init__(self, env: Env, cites: CiteState):
        self.env, self.cites = env, cites

    def render(self, name: str, text: str) -> Render:
        r = Render(name)
        li = LineIndex(text)
        toks = tokenize(text)
        fname = f"{name}.md"
        out: list[str] = []

        def err(offset: int, msg: str):
            line, col = li.pos(offset)
            r.issues.append(Issue(fname, line, col, msg))

        for t in toks:
            s = text[t.start:t.end]
            if t.kind == "text":
                m = UNCLOSED_FENCE_RE.search(s)
                if m:
                    err(t.start + m.start(), "unclosed or unmatched code fence")
                out.append(s)
            elif t.kind == "claim":
                r.claims.append((t.m.group("cid"), li.pos(t.start)[0]))
            elif t.kind == "ph":
                out.append(self._ph(r, fname, li, t.start, s, t.m.group("pk"), t.m.group("pb"), err))
            elif t.kind in ("dmath", "imath"):
                r.math += 1
                out.append(PH_RE.sub(lambda m: self._ph(r, fname, li, t.start + m.start(), m.group(0),
                                                        m.group(1), m.group(2), err), s))
            elif t.kind == "cite":
                out.append(self._cite(r, name, t.start, s, err))
            elif t.kind == "user":
                r.user.append((li.pos(t.start)[0], s[len("[[USER:"):-2].strip()))
                out.append(s)
            else:  # fence, esc, comment, icode, link, url: verbatim
                out.append(s)
        r.out = "".join(out)
        return r

    # -- one {{kind:body}}
    def _ph(self, r, fname, li, offset, raw, kind, body, err) -> str:
        line = li.pos(offset)[0]
        try:
            rendered, key, rawval, unit, source = self._resolve(kind, body)
        except PlaceholderError as e:
            err(offset, f"{{{{{kind}:...}}}}: {e}")
            return raw
        r.ph_counts[kind] += 1
        r.trace.append([fname, line, raw, key, rawval, unit, source, rendered])
        return rendered

    def _resolve(self, kind: str, body: str):
        env = self.env
        if kind in ("n", "c"):
            key, _, fmt = body.partition("|")
            key, fmt = key.strip(), fmt.strip()
            if kind == "n" and key.startswith("gate_"):
                raise PlaceholderError(f"{key!r}: gate entries are validation checks; use the result key")
            table = env.numbers if kind == "n" else env.constants
            if key not in table:
                raise PlaceholderError(f"unknown {'numbers.json' if kind == 'n' else 'constants.json'} key {key!r}")
            e = table[key]
            source = e["source"] if kind == "n" else describe_const_source(e)
            if kind == "c" and e["value"] is None:
                raise PlaceholderError(f"constant {key!r} has value null ({e.get('note', '')})")
            return format_value(e["value"], e["unit"], fmt or None), key, e["value"], e["unit"], source
        if kind == "lit":
            parts = body.rsplit("|", 2)
            if len(parts) != 3:
                raise PlaceholderError("lit needs TEXT|REFKEY|PAGE")
            text, ref, page = (p.strip() for p in parts)
            if not text:
                raise PlaceholderError("lit: empty TEXT")
            if ref not in env.refs:
                raise PlaceholderError(f"lit: unknown reference key {ref!r}")
            if not page:
                raise PlaceholderError("lit: PAGE must not be empty")
            if ref not in self.cites.lit_refs:
                self.cites.lit_refs.append(ref)
            return text, ref, text, "", f"{ref} p. {page}"
        # include
        content = resolve_include(env, body)
        rel = body.strip()
        return content, rel, sha256_bytes(content.encode("utf-8")), "", f"{rel} ({len(content.encode('utf-8'))} bytes inserted verbatim)"

    # -- one [@k1; @k2]
    def _cite(self, r, name, offset, raw, err) -> str:
        r.cite_groups += 1
        inner = raw[1:-1]
        keys = []
        for part in inner.split(";"):
            m = re.fullmatch(rf"\s*@({KEY_RE})\s*", part)
            if not m:
                err(offset, f"malformed citation {raw!r} (use [@key] or [@k1; @k2])")
                return raw
            keys.append(m.group(1))
        if name in NO_CITE:
            err(offset, f"{name}.md may not contain citations ({raw})")
            return raw
        for k in keys:
            if k not in self.env.refs:
                err(offset, f"citation to unknown reference key {k!r}")
                return raw
        r.cite_keys.extend(keys)
        nums = sorted({self.cites.number(k) for k in keys})
        return ", ".join(f"[{n}]" for n in nums)


# -------------------------------------------------------------------------- build
@dataclass
class BuildResult:
    outputs: dict = field(default_factory=dict)     # name -> text (with header)
    trace: list = field(default_factory=list)
    references_md: str = ""
    cite_order: list = field(default_factory=list)
    lit_refs: list = field(default_factory=list)
    renders: dict = field(default_factory=dict)     # name -> Render
    issues: list = field(default_factory=list)

    @property
    def errors(self):
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self):
        return [i for i in self.issues if i.level == "warning"]


def header_comment(env: Env) -> str:
    h = env.hashes
    return (f"<!-- build inputs sha256: numbers.json={h['numbers.json']} "
            f"constants.json={h['constants.json']} references.csv={h['references.csv']} -->\n\n")


def build_all(env: Env) -> BuildResult:
    res = BuildResult()
    cites = CiteState()
    rd = Renderer(env, cites)
    head = header_comment(env)
    for name in SOURCES:
        p = env.src(name)
        if not p.is_file():
            res.issues.append(Issue(f"{name}.md", 0, None, "source file missing"))
            continue
        r = rd.render(name, read_text(p))
        res.renders[name] = r
        res.issues.extend(r.issues)
        res.outputs[f"{name}.md"] = head + r.out
        res.trace.extend(r.trace)
    res.cite_order = list(cites.order)
    res.lit_refs = list(cites.lit_refs)
    lines = []
    for i, key in enumerate(res.cite_order, start=1):
        txt = (env.refs[key].get("ieee_text") or "").strip()
        if not txt:
            res.issues.append(Issue("references.csv", 0, None, f"cited reference {key!r} has empty ieee_text"))
        lines.append(f"[{i}] {txt}")
    res.references_md = head + "\n".join(lines) + ("\n" if lines else "")
    for key in res.lit_refs:
        if key not in res.cite_order:
            res.issues.append(Issue("references.csv", 0, None,
                                    f"reference {key!r} is used in {{{{lit:}}}} but never cited with [@{key}]",
                                    "warning"))
    return res


def trace_csv_text(rows: list) -> str:
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(TRACE_COLUMNS)
    for row in rows:
        w.writerow(row)
    return buf.getvalue()


def write_build(env: Env, res: BuildResult) -> list[Path]:
    """Write into a temp folder first; move into build/ only when everything is written."""
    build_dir = env.report_dir / "build"
    build_dir.mkdir(exist_ok=True)
    files = dict(res.outputs)
    files["trace.csv"] = trace_csv_text(res.trace)
    files["references.md"] = res.references_md
    tmp = Path(tempfile.mkdtemp(prefix=".fill_tmp_", dir=env.report_dir))
    written: list[Path] = []
    try:
        for name, text in files.items():
            with open(tmp / name, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
        for name in files:
            dest = build_dir / name
            os.replace(tmp / name, dest)
            written.append(dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return written


def default_report_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render report sources into report/build/")
    ap.add_argument("--report-dir", type=Path, default=default_report_dir())
    ap.add_argument("--root", type=Path, default=None, help="project root (default: parent of report dir)")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        env = load_env(a.report_dir, a.root)
    except ToolError as e:
        print(f"fill: fatal: {e}", file=sys.stderr)
        return 2
    res = build_all(env)
    for i in res.issues:
        print(i)
    if res.errors:
        print(f"fill: FAILED with {len(res.errors)} error(s); nothing written to build/")
        return 1
    written = write_build(env, res)
    n_ph = sum(sum(r.ph_counts.values()) for r in res.renders.values())
    print(f"fill: OK. {len(res.renders)} sources, {n_ph} placeholders, {len(res.cite_order)} references cited, "
          f"{len(res.warnings)} warning(s); wrote {len(written)} files to {env.report_dir / 'build'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
