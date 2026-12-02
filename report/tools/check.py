#!/usr/bin/env python
"""check.py - enforce "no untraced number in the report prose" (see report/README.md).

    python report/tools/check.py --draft      # TODO-VERIFY claims are warnings
    python report/tools/check.py --final      # TODO-VERIFY claims, unverified references, TODO strings are errors

Standard library only (imports fill.py from the same folder). Writes build/check_report.txt.
Exit code 0 only on PASS.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import fill
from fill import Issue, ToolError

LEDGER_COLUMNS = ["id", "chapter", "claim", "type", "source_kind", "source_ref", "status",
                  "checked_by", "notes"]
LEDGER_TYPES = {"result", "method", "design", "literature", "external", "environment", "decision"}
LEDGER_SOURCE_KINDS = {"numbers_json", "file_line", "v11_section", "paper_page", "user_statement",
                       "evidence_file"}
LEDGER_STATUS = {"VERIFIED", "TODO-VERIFY", "DROPPED"}
DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)*")
MATH_DIGIT_RE = re.compile(r"\d+(?:\.\d+)*")       # inside math: 1-2 digit integers are allowed
YEAR_UNIT_RE = re.compile(r"\s*(?:samples|segments|boundaries|predictions|windows|streams|clips|files|"
                          r"trials|calls|taps|runs|kHz|MB|dB|Hz|ms|s)\b")


# ------------------------------------------------------------------------ allowlist
@dataclass
class Allowlist:
    patterns: list      # (id, compiled regex, reason, list_flag)
    literals: list      # (text, reason)


def load_allowlist(p: Path) -> Allowlist:
    d = fill._load_json(p, "allowlist.json")
    pats, lits = [], []
    for e in d.get("patterns", []):
        if not e.get("reason"):
            raise ToolError(f"allowlist.json: pattern {e.get('id')!r} has no reason")
        pats.append((e["id"], re.compile(e["regex"], re.MULTILINE), e["reason"], bool(e.get("list"))))
    for e in d.get("literals", []):
        if not e.get("reason"):
            raise ToolError(f"allowlist.json: literal {e.get('text')!r} has no reason")
        lits.append((e["text"], e["reason"]))
    return Allowlist(pats, lits)


def _blank(s: str) -> str:
    return re.sub(r"[^\n]", " ", s)


def scan_digits(allow: Allowlist, text: str, toks: list) -> dict:
    """Digits left in prose after removing placeholders, code, comments, math, link targets,
    citations, USER fields; then allowlisted tokens. Positions are preserved (blanking)."""
    buf = list(text)
    li = fill.LineIndex(text)
    counts: Counter = Counter()
    listed: list = []
    extra_untraced: list = []     # math digits and year-shaped counts
    code: list = []               # (kind, line, first 60 chars) for code with a digit
    for t in toks:
        if t.kind in ("text", "esc"):
            continue
        raw = text[t.start:t.end]
        if t.kind in ("dmath", "imath"):
            span = fill.PH_RE.sub(lambda m: _blank(m.group(0)), raw)   # placeholders still render
            for m in MATH_DIGIT_RE.finditer(span):
                if not re.fullmatch(r"\d{1,2}", m.group(0)):
                    line, col = li.pos(t.start + m.start())
                    extra_untraced.append((line, col, m.group(0)))
        elif t.kind in ("icode", "fence") and re.search(r"\d", raw):
            code.append(("inline" if t.kind == "icode" else "fenced", li.pos(t.start)[0],
                         re.sub(r"\s", " ", raw)[:60]))
        for i in range(t.start, t.end):
            if buf[i] != "\n":
                buf[i] = " "
    s = "".join(buf)

    for pid, rx, _reason, do_list in allow.patterns:
        def repl(m, pid=pid, do_list=do_list):
            if not m.group(0):
                return ""
            if pid == "year" and YEAR_UNIT_RE.match(s, m.end()):
                line, col = li.pos(m.start())
                extra_untraced.append((line, col, m.group(0)))
                return _blank(m.group(0))
            counts[pid] += 1
            if do_list:
                line, col = li.pos(m.start())
                listed.append((line, col, m.group(0), pid))
            return _blank(m.group(0))
        # positions must refer to the full string, so substitute via finditer
        out, last = [], 0
        for m in rx.finditer(s):
            if not m.group(0):
                continue
            out.append(s[last:m.start()])
            out.append(repl(m))
            last = m.end()
        out.append(s[last:])
        s = "".join(out)
    for lit, _reason in allow.literals:
        start = 0
        while True:
            i = s.find(lit, start)
            if i < 0:
                break
            counts[f"literal:{lit}"] += 1
            s = s[:i] + " " * len(lit) + s[i + len(lit):]
            start = i + len(lit)
    untraced = []
    for m in DIGIT_RE.finditer(s):
        line, col = li.pos(m.start())
        untraced.append((line, col, m.group(0)))
    untraced = sorted(untraced + extra_untraced)
    return {"untraced": untraced, "allow_counts": counts, "listed": listed, "code": code}


# ------------------------------------------------------------------------ constants
def _walk(data, path):
    for step in path:
        data = data[step]
    return data


def verify_constants(env: fill.Env):
    issues: list[Issue] = []
    counts: Counter = Counter()
    manual: list = []
    for key, c in env.constants.items():
        kind, src = c["source_kind"], c["source"]
        where = f"constants.json[{key}]"

        def bad(msg):
            issues.append(Issue("constants.json", 0, None, f"{key}: {msg}"))
        if not isinstance(c["unit"], str):
            bad("unit must be a string")
        try:
            if kind == "manual":
                if not src.get("who") or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(src.get("date", ""))):
                    bad("manual source needs who and date (YYYY-MM-DD)")
                counts["manual"] += 1
                manual.append((key, c["value"], c["unit"], src.get("who"), src.get("date"), c.get("note", "")))
            elif kind == "json":
                counts["json"] += 1
                p = env.root / src["file"]
                if not p.is_file():
                    bad(f"json source file not found: {src['file']}")
                    continue
                v = _walk(json.loads(fill.read_text(p)), src["path"])
                if src.get("len"):
                    got = len(v)
                elif "div" in src:
                    got = round(v / src["div"], src.get("round", 2))
                else:
                    got = v
                if c["value"] is None or got != c["value"] or isinstance(got, bool) != isinstance(c["value"], bool):
                    bad(f"json source {src['file']} {src['path']} gives {got!r}, constants.json has {c['value']!r}")
            elif kind == "text":
                counts["text"] += 1
                p = env.root / src["file"]
                if not p.is_file():
                    bad(f"text source file not found: {src['file']}")
                    continue
                lines = fill.read_text(p).split("\n")
                n = src["line"]
                if not (1 <= n <= len(lines)):
                    bad(f"{src['file']} has {len(lines)} lines; line {n} does not exist")
                elif src["contains"] not in lines[n - 1]:
                    bad(f"{src['file']}:{n} no longer contains {src['contains']!r}")
            else:
                bad(f"unknown source_kind {kind!r}")
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as e:
            bad(f"source could not be evaluated ({type(e).__name__}: {e})")
        if c["value"] is None and kind != "manual":
            bad("value is null but source_kind is not manual")
    return issues, counts, manual


# --------------------------------------------------------------------------- ledger
def load_ledger(p: Path):
    issues: list[Issue] = []
    rows: dict[str, dict] = {}
    if not p.is_file():
        return rows, [Issue("ledger.csv", 0, None, "ledger.csv not found")]
    with open(p, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != LEDGER_COLUMNS:
            return rows, [Issue("ledger.csv", 1, None, f"header must be {','.join(LEDGER_COLUMNS)}")]
        for n, row in enumerate(rd, start=2):
            rid = (row["id"] or "").strip()

            def bad(msg, n=n):
                issues.append(Issue("ledger.csv", n, None, msg))
            if not rid:
                bad("empty id")
                continue
            if rid in rows:
                bad(f"duplicate id {rid}")
            rows[rid] = row
            if row["type"] not in LEDGER_TYPES:
                bad(f"{rid}: bad type {row['type']!r}")
            if row["status"] not in LEDGER_STATUS:
                bad(f"{rid}: bad status {row['status']!r}")
            sk = row["source_kind"]
            if sk not in LEDGER_SOURCE_KINDS:
                if sk == "-" and row["status"] != "VERIFIED":
                    pass          # unset source is allowed until the row is verified
                else:
                    bad(f"{rid}: bad source_kind {sk!r}")
            if row["status"] == "VERIFIED" and (not row["source_ref"] or row["source_ref"] == "-"):
                bad(f"{rid}: VERIFIED row needs a source_ref")
    return rows, issues


# ---------------------------------------------------------------------------- main
@dataclass
class CheckResult:
    ok: bool
    text: str
    errors: list
    warnings: list
    per_file: dict = field(default_factory=dict)


def run_check(env: fill.Env, mode: str, allowlist_path: Path | None = None) -> CheckResult:
    assert mode in ("draft", "final")
    final = mode == "final"
    errors: list[Issue] = []
    warnings: list[Issue] = []

    def add(issue: Issue):
        (errors if issue.level == "error" else warnings).append(issue)

    allow = load_allowlist(allowlist_path or env.report_dir / "tools" / "allowlist.json")

    # 1. everything fill would do (placeholders, includes, citations, ...)
    res = fill.build_all(env)
    for i in res.issues:
        add(i)

    # 2. constants sources
    c_issues, c_counts, manual = verify_constants(env)
    for i in c_issues:
        add(i)

    # 3. ledger
    ledger, l_issues = load_ledger(env.report_dir / "ledger.csv")
    for i in l_issues:
        add(i)

    # 4. per-file scan
    per_file: dict = {}
    listed_all: list = []
    code_all: list = []
    user_all: list = []
    marker_refs: Counter = Counter()
    todo_hits: list = []
    n_markers = 0
    for name in fill.SOURCES:
        r = res.renders.get(name)
        p = env.src(name)
        if r is None:
            continue
        text = fill.read_text(p)
        toks = fill.tokenize(text)
        sc = scan_digits(allow, text, toks)
        fname = f"{name}.md"
        for line, col, tok in sc["untraced"]:
            add(Issue(fname, line, col, f"UNTRACED NUMBER {tok!r}: use a {{{{n:}}}}/{{{{c:}}}}/{{{{lit:}}}} placeholder or allowlist it"))
        for kind, line, tx in sc["code"]:
            code_all.append((fname, line, kind, tx))
        for line, col, tx, pid in sc["listed"]:
            listed_all.append((fname, line, col, tx, pid))
        for line, tx in r.user:
            user_all.append((fname, line, tx))
        for cid, line in r.claims:
            n_markers += 1
            marker_refs[cid] += 1
            row = ledger.get(cid)
            if row is None:
                add(Issue(fname, line, None, f"claim marker <!--C:{cid}--> is not in ledger.csv"))
            elif row["status"] == "DROPPED":
                add(Issue(fname, line, None, f"claim {cid} is DROPPED: remove the claim from the text"))
            elif row["status"] == "TODO-VERIFY":
                add(Issue(fname, line, None, f"claim {cid} is TODO-VERIFY",
                          "error" if final else "warning"))
        if final:
            for ln, s in enumerate(text.split("\n"), start=1):
                for m in re.finditer("TODO", s):
                    todo_hits.append((fname, ln, m.start() + 1))
        per_file[name] = {
            "ph": dict(r.ph_counts), "claims": len(r.claims), "cite_groups": r.cite_groups,
            "cite_unique": len(set(r.cite_keys)), "untraced": len(sc["untraced"]),
            "allow": dict(sc["allow_counts"]), "math": r.math, "user": len(r.user),
        }
    for fname, ln, col in todo_hits:
        add(Issue(fname, ln, col, "TODO string left in the sources (final mode)"))

    for rid, row in ledger.items():
        if row["chapter"] not in ("", "-") and marker_refs[rid] == 0:
            add(Issue("ledger.csv", 0, None, f"{rid} (chapter {row['chapter']}) is never referenced by a <!--C:--> marker",
                      "warning"))

    # 5. final: references must be verified
    if final:
        for key in list(dict.fromkeys(res.cite_order + res.lit_refs)):
            if (env.refs[key].get("verified") or "").strip().lower() != "yes":
                add(Issue("references.csv", 0, None,
                          f"cited reference {key!r} has verified={env.refs[key].get('verified')!r} (must be 'yes')"))

    ok = not errors
    text = _format_report(env, mode, per_file, res, c_counts, manual, listed_all, user_all, n_markers,
                          ledger, errors, warnings, ok, code_all)
    return CheckResult(ok, text, errors, warnings, per_file)


def _format_report(env, mode, per_file, res, c_counts, manual, listed_all, user_all, n_markers,
                   ledger, errors, warnings, ok, code_all=()) -> str:
    L: list[str] = []
    L.append(f"CHECK REPORT  mode={mode}")
    L.append("inputs sha256: " + "  ".join(f"{k}={v[:16]}..." for k, v in env.hashes.items()))
    L.append("")
    L.append("== per file (placeholders n/c/lit/include | claim markers | citations (groups/unique keys) | "
             "untraced numbers | math spans | USER fields) ==")
    tot = Counter()
    for name in fill.SOURCES:
        s = per_file.get(name)
        if s is None:
            L.append(f"{name}.md: MISSING")
            continue
        ph = s["ph"]
        L.append(f"{name}.md: ph n={ph['n']} c={ph['c']} lit={ph['lit']} include={ph['include']} | "
                 f"claims={s['claims']} | cites={s['cite_groups']}/{s['cite_unique']} | "
                 f"untraced={s['untraced']} | math={s['math']} | user={s['user']}")
        L.append("    allowlisted tokens by pattern: " +
                 (", ".join(f"{k}={v}" for k, v in sorted(s["allow"].items())) or "none"))
        tot["files"] += 1
        for k in ("claims", "cite_groups", "untraced", "math", "user"):
            tot[k] += s[k]
        for k, v in ph.items():
            tot["ph_" + k] += v
    L.append(f"files checked: {tot['files']} of {len(fill.SOURCES)}; placeholders checked: "
             f"{sum(v for k, v in tot.items() if k.startswith('ph_'))} "
             f"(n={tot['ph_n']}, c={tot['ph_c']}, lit={tot['ph_lit']}, include={tot['ph_include']}); "
             f"claim markers checked: {n_markers}; citations: {tot['cite_groups']}; "
             f"references cited: {len(res.cite_order)}; math spans: {tot['math']}; USER fields: {tot['user']}")
    L.append("")
    L.append(f"== constants sources checked: {sum(c_counts.values())} of {len(env.constants)} "
             f"(json={c_counts['json']}, text={c_counts['text']}, manual={c_counts['manual']}) ==")
    L.append("manual constants (not machine-checked):")
    for key, val, unit, who, date, note in manual:
        L.append(f"    {key} = {val!r} {unit}  [{who}, {date}] {note}")
    if not manual:
        L.append("    none")
    L.append("")
    L.append(f"== allowlisted years/dates listed ({len(listed_all)}) ==")
    for fname, line, col, tx, pid in listed_all:
        L.append(f"    {fname}:{line}:{col}  {tx!r}  [{pid}]")
    L.append("")
    n_in = sum(1 for c in code_all if c[2] == "inline")
    L.append(f"== code containing digits (not errors): inline spans {n_in}, fenced blocks {len(code_all) - n_in} ==")
    for fname, line, kind, tx in code_all:
        L.append(f"    {fname}:{line}  {kind}  {tx}")
    L.append("")
    L.append(f"== USER fields ({len(user_all)}) ==")
    for fname, line, tx in user_all:
        L.append(f"    {fname}:{line}  {tx}")
    L.append("")
    L.append(f"== ledger: {len(ledger)} rows; status: " +
             ", ".join(f"{k}={v}" for k, v in sorted(Counter(r['status'] for r in ledger.values()).items())) + " ==")
    L.append("")
    L.append(f"== warnings ({len(warnings)}) ==")
    L.extend("    " + str(w) for w in warnings)
    L.append(f"== errors ({len(errors)}) ==")
    L.extend("    " + str(e) for e in errors)
    L.append("")
    L.append(f"RESULT: {'PASS' if ok else 'FAIL'} ({mode} mode, {len(errors)} error(s), {len(warnings)} warning(s))")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check the report sources for untraced numbers and broken references")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--draft", action="store_true")
    g.add_argument("--final", action="store_true")
    ap.add_argument("--report-dir", type=Path, default=fill.default_report_dir())
    ap.add_argument("--root", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        env = fill.load_env(a.report_dir, a.root)
        result = run_check(env, "final" if a.final else "draft")
    except ToolError as e:
        print(f"check: fatal: {e}", file=sys.stderr)
        return 2
    build = env.report_dir / "build"
    build.mkdir(exist_ok=True)
    with open(build / "check_report.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(result.text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(result.text, end="")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
