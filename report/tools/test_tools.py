#!/usr/bin/env python
"""test_tools.py - tests for fill.py and check.py. Uses temp folders only (never the real sources),
except case 14 which reads the real numbers.json (read-only).

    D:\\Anaconda3\\envs\\anc_env\\python.exe report\\tools\\test_tools.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import check
import fill

TOOLS = Path(__file__).resolve().parent
REAL_ROOT = TOOLS.parent.parent

NUMBERS = {
    "X_INT": {"value": 4929, "unit": "clips", "source": "t.csv"},
    "X_FLOAT": {"value": 0.14179529191811352, "unit": "dB", "source": "t.csv"},
    "X_NEG": {"value": -0.2568303043498926, "unit": "dB", "source": "t.csv"},
    "X_NEGINT": {"value": -5, "unit": "count", "source": "t.csv"},
    "X_TINY": {"value": -0.0001, "unit": "dB", "source": "t.csv"},
    "X_FRAC": {"value": 0.6884987871044201, "unit": "fraction of samples from 1.015 s", "source": "t.csv"},
    "X_PCTUNIT": {"value": 0.914826498422713, "unit": "%", "source": "t.csv"},
    "X_STR": {"value": "A_06", "unit": "stream id", "source": "t.csv"},
    "X_BOOL": {"value": True, "unit": "bool", "source": "t.csv"},
    "gate_x": {"value": 1, "unit": "check", "source": "t.csv"},
}
CONST_BASE = {
    "N_TAPS": {"value": 128, "unit": "taps", "source_kind": "json",
               "source": {"file": "data.json", "path": ["filter_length"]}, "note": ""},
    "K_SMOOTH": {"value": 3, "unit": "predictions", "source_kind": "text",
                 "source": {"file": "src.py", "line": 2, "contains": "K_SMOOTH = 3"}, "note": ""},
    "RAM_TYPE": {"value": "DDR4", "unit": "", "source_kind": "manual",
                 "source": {"who": "user", "date": "2026-12-02"}, "note": ""},
    "RAM_SPEED": {"value": None, "unit": "MHz", "source_kind": "manual",
                  "source": {"who": "user", "date": "2026-12-02"}, "note": "TODO-VERIFY"},
}
REFS = [
    ["a", "A. Author, \"Paper A,\" 2020.", "yes", "read pdf", "a.pdf"],
    ["b", "B. Author, \"Paper B,\" 2021.", "yes", "read pdf", "b.pdf"],
    ["p", "P. Author, \"Paper P,\" 2022.", "no", "", ""],
]
LEDGER = [
    ["V1", "ch1", "verified claim", "result", "numbers_json", "X_FLOAT", "VERIFIED", "me", ""],
    ["T1", "ch1", "todo claim", "method", "file_line", "src.py:2", "TODO-VERIFY", "", ""],
    ["D1", "ch1", "dropped claim", "external", "v11_section", "V11 6", "DROPPED", "", ""],
    ["U1", "ch2", "never referenced", "design", "file_line", "src.py:1", "VERIFIED", "me", ""],
]


def jdump(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def make_proj(tmp: Path, files: dict | None = None, numbers=None, constants=None, refs=None, ledger=None) -> tuple:
    root = tmp
    rep = root / "report"
    (rep / "tools").mkdir(parents=True)
    shutil.copy(TOOLS / "allowlist.json", rep / "tools" / "allowlist.json")
    jdump(root / "results" / "report_assets" / "numbers.json", numbers or NUMBERS)
    (root / "results" / "report_assets" / "inc.md").write_text("| a | b |\n|---|---|\n| 1 | 2 |\n", encoding="utf-8")
    (root / "results" / "report_assets" / "x.txt").write_text("not md", encoding="utf-8")
    (root / "results" / "other.md").write_text("outside", encoding="utf-8")
    (root / "src.py").write_text("# header\nK_SMOOTH = 3   # k\n", encoding="utf-8")
    jdump(root / "data.json", {"filter_length": 128})
    jdump(rep / "constants.json", constants or CONST_BASE)
    for path, rows, cols in ((rep / "references.csv", refs if refs is not None else REFS, fill.REF_COLUMNS),
                             (rep / "ledger.csv", ledger if ledger is not None else LEDGER, check.LEDGER_COLUMNS)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(cols)
            w.writerows(rows)
    for n in fill.SOURCES:
        (rep / f"{n}.md").write_text(f"<!-- {n} stub -->\n", encoding="utf-8")
    for n, txt in (files or {}).items():
        (rep / f"{n}.md").write_text(txt, encoding="utf-8")
    return root, rep


def run_both(tmp: Path, mode="draft", **kw):
    root, rep = make_proj(tmp, **kw)
    env = fill.load_env(rep, root)
    res = fill.build_all(env)
    chk = check.run_check(env, mode)
    return env, res, chk


def errs(res):
    return [str(i) for i in res.errors] if hasattr(res, "errors") and not isinstance(res.errors, list) else \
           [str(i) for i in res.errors]


def has(lst, needle):
    return any(needle in s for s in lst)


CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


# --------------------------------------------------------------------------------- cases
@case("1 clean file using n:, c:, lit:, include:, citation, claim marker -> fill OK, check PASS")
def t1(tmp):
    text = ("The gain is {{n:X_FLOAT|+.2f}} dB with {{c:N_TAPS}} taps and {{n:X_INT}} clips; "
            "paper says {{lit:0.5 dB|p|3}} [@p] <!--C:V1-->.\n\n{{include:results/report_assets/inc.md}}\n"
            "Smoothing k = {{c:K_SMOOTH}} [@a; @b].\n")
    env, res, chk = run_both(tmp, files={"ch1": text})
    assert not res.errors, [str(i) for i in res.errors]
    out = res.outputs["ch1.md"]
    for needle in ("+0.14 dB", "128 taps", "4,929 clips", "paper says 0.5 dB [1]", "| 1 | 2 |",
                   "k = 3 [2], [3]"):
        assert needle in out, (needle, out)
    assert "<!--C:" not in out and out.startswith("<!-- build inputs sha256:")
    assert chk.ok, chk.text
    src_hash = hashlib.sha256((rep := env.report_dir / "ch1.md").read_bytes()).hexdigest()
    written = fill.write_build(env, res)
    assert len(written) == 10 and all(p.is_file() for p in written), written
    assert hashlib.sha256(rep.read_bytes()).hexdigest() == src_hash, "source was modified"
    assert (env.report_dir / "build" / "trace.csv").read_text(encoding="utf-8").startswith(
        "file,line,placeholder,key,raw_value,unit,source,rendered\n")
    return f"{len(written)} files written, placeholders {sum(sum(r.ph_counts.values()) for r in res.renders.values())}"


@case("2 bare '0.14 dB' in prose -> FAIL with file:line:col")
def t2(tmp):
    env, res, chk = run_both(tmp, files={"ch1": "The gain was 0.14 dB.\n"})
    assert not chk.ok
    assert has([str(e) for e in chk.errors], "ch1.md:1:14: error: UNTRACED NUMBER '0.14'"), chk.text
    return "ch1.md:1:14 UNTRACED NUMBER '0.14'"


@case("3 digits in code span, comment, link target, 1-2 digit integers in math -> ignored")
def t3(tmp):
    text = ("Use `0.14 dB` and <!-- 0.15 --> and [x](http://a/0.16) and $a_2 = 17$ and\n"
            "```\n0.18\n```\nand $$x=19$$ and <https://e.org/0.2> done.\n")
    env, res, chk = run_both(tmp, files={"ch1": text})
    assert chk.ok, chk.text
    assert chk.per_file["ch1"]["math"] == 2 and chk.per_file["ch1"]["untraced"] == 0
    return "untraced=0, math spans=2"


@case("4 unknown n: key -> error")
def t4(tmp):
    env, res, chk = run_both(tmp, files={"ch1": "x {{n:NOPE|.2f}} y\n"})
    assert has([str(e) for e in res.errors], "ch1.md:1:3") and has([str(e) for e in res.errors], "unknown numbers.json key 'NOPE'")
    assert not chk.ok
    return str(res.errors[0])


@case("5 float with no FMT -> error")
def t5(tmp):
    env, res, chk = run_both(tmp, files={"ch1": "x {{n:X_FLOAT}} y {{n:X_INT|.2f}} z\n"})
    es = [str(e) for e in res.errors]
    assert len(es) == 1 and "float value needs an explicit FMT" in es[0], es
    return es[0]


@case("6 pct on a non-fraction unit -> error (and pct1 on a fraction unit works)")
def t6(tmp):
    env, res, chk = run_both(tmp, files={"ch1": "a {{n:X_FLOAT|pct1}} b {{n:X_PCTUNIT|pct1}} c {{n:X_FRAC|pct1}} d {{n:X_FRAC|pct0}} {{n:X_FRAC|pct2}}\n"})
    es = [str(e) for e in res.errors]
    assert len(es) == 2 and all("only allowed for fraction units" in e for e in es), es
    r = fill.format_value(0.6884987871044201, "fraction of samples", "pct1")
    assert r == "68.8%", r
    assert fill.format_value(0.6884987871044201, "fraction", "pct0") == "69%"
    assert fill.format_value(0.6884987871044201, "fraction", "pct2") == "68.85%"
    return f"2 errors; pct1 -> {r}"


@case("7 include outside report_assets, or non-.md, or '..' / absolute -> error")
def t7(tmp):
    text = ("{{include:results/other.md}}\n{{include:results/report_assets/x.txt}}\n"
            "{{include:results/report_assets/../other.md}}\n{{include:/etc/passwd.md}}\n"
            "{{include:C:/Windows/x.md}}\n{{include:results/report_assets/missing.md}}\n")
    env, res, chk = run_both(tmp, files={"ch1": text})
    es = [str(e) for e in res.errors]
    assert len(es) == 6, es
    assert has(es, "under results/report_assets/") and has(es, "must end in .md") and has(es, "'..'")
    return f"{len(es)} errors"


@case("8 citation to unknown key -> error; any citation in abstract.md -> error")
def t8(tmp):
    env, res, chk = run_both(tmp, files={"ch1": "see [@zzz] here\n", "abstract": "see [@a] here\n"})
    es = [str(e) for e in res.errors]
    assert has(es, "ch1.md:1:5: error: citation to unknown reference key 'zzz'"), es
    assert has(es, "abstract.md:1:5: error: abstract.md may not contain citations"), es
    return f"{len(es)} errors"


@case("9 claim marker: unknown id error; DROPPED error; TODO-VERIFY warning (draft) / error (final)")
def t9(tmp):
    base = tmp / "d"
    base.mkdir()
    _, _, chk = run_both(base, files={"ch1": "claim <!--C:NOPE-->\n"})
    assert not chk.ok and has([str(e) for e in chk.errors], "<!--C:NOPE--> is not in ledger.csv")
    b2 = tmp / "e"
    b2.mkdir()
    _, _, chk = run_both(b2, files={"ch1": "claim <!--C:D1-->\n"})
    assert not chk.ok and has([str(e) for e in chk.errors], "claim D1 is DROPPED")
    b3 = tmp / "f"
    b3.mkdir()
    _, _, chk = run_both(b3, files={"ch1": "claim <!--C:T1-->\n"}, mode="draft")
    assert chk.ok and has([str(w) for w in chk.warnings], "claim T1 is TODO-VERIFY"), chk.text
    b4 = tmp / "g"
    b4.mkdir()
    _, _, chk = run_both(b4, files={"ch1": "claim <!--C:T1-->\n"}, mode="final")
    assert not chk.ok and has([str(e) for e in chk.errors], "claim T1 is TODO-VERIFY")
    # unreferenced ledger row with a chapter -> warning
    assert has([str(w) for w in chk.warnings], "U1 (chapter ch2) is never referenced")
    return "unknown=error, DROPPED=error, TODO-VERIFY=warning/error, unreferenced U1=warning"


@case("10 constants source no longer matches -> error (text line, json value)")
def t10(tmp):
    root, rep = make_proj(tmp)
    (root / "src.py").write_text("# header\nK_SMOOTH = 4   # k\n", encoding="utf-8")
    jdump(root / "data.json", {"filter_length": 64})
    env = fill.load_env(rep, root)
    issues, counts, manual = check.verify_constants(env)
    ms = [str(i) for i in issues]
    assert len(ms) == 2 and has(ms, "src.py:2 no longer contains 'K_SMOOTH = 3'") and has(ms, "gives 64"), ms
    assert dict(counts) == {"json": 1, "text": 1, "manual": 2}, counts
    return "; ".join(ms)


@case("11 negative value renders with U+2212")
def t11(tmp):
    env, res, chk = run_both(tmp, files={"ch1": "{{n:X_NEG|+.3f}} and {{n:X_NEGINT}} and {{n:X_NEG|.2f}}\n"})
    out = res.outputs["ch1.md"]
    assert "\u2212" "0.257 and \u22125 and \u22120.26" in out and "-" not in out.split("-->")[-1], out
    try:
        fill.format_value(-0.0001, "dB", ".2f")
        raise AssertionError("sign loss not caught")
    except fill.PlaceholderError:
        pass
    return out.split("-->")[-1].strip()


@case("12 IEEE numbering: [@b] then [@a; @b] -> [1] then [1], [2]; references.md order b, a")
def t12(tmp):
    env, res, chk = run_both(tmp, files={"ch1": "one [@b] two [@a; @b] three [@b; @a].\n"})
    out = res.outputs["ch1.md"].split("-->\n\n", 1)[1]
    assert out == "one [1] two [1], [2] three [1], [2].\n", repr(out)
    lines = res.references_md.split("-->\n\n", 1)[1].splitlines()
    assert lines[0].startswith("[1] B. Author") and lines[1].startswith("[2] A. Author"), lines
    return f"{out.strip()} | refs: {lines[0][:14]}..., {lines[1][:14]}..."


@case("13 years and dates are allowed and listed")
def t13(tmp):
    text = ("In 2026, on 2 December 2026 and 2026-12-02 (Table 3, Section 4.1, Figure 2.1, Week 5):\n"
            "1. first item\n2. second item\nUrbanSound8K, DDR4, IEEE 754 and log10 are fine.\n")
    env, res, chk = run_both(tmp, files={"ch1": text})
    assert chk.ok, chk.text
    listed = [l for l in chk.text.splitlines() if "[year]" in l or "[date_" in l]
    assert len(listed) == 3, listed
    j = "".join(listed)
    assert "'2026'" in j and "'2 December 2026'" in j and "'2026-12-02'" in j, j
    return "; ".join(l.strip() for l in listed)


@case("14 real data: Step 1 entries rendered with +.2f, .3f and (where allowed) pct1")
def t14(tmp):
    nums = fill.load_numbers(REAL_ROOT / "results" / "report_assets" / "numbers.json")
    assert len(nums) == 356, len(nums)
    plan = [("main_mean_diff", ["+.2f", ".3f", "pct1"]), ("main_ci95_lo", ["+.3f"]), ("main_ci95_hi", ["+.3f"]),
            ("oracle_mean_diff", ["+.2f", ".3f"]), ("cmp_periodic-one_shot_mean_diff", ["+.2f", ".3f"]),
            ("pooled_true_mu_share_periodic", [".3f", "pct1"]), ("timing_median_ms", [".2f"]),
            ("timing_share_over_15ms", ["pct1", ".4f"]), ("gate_T6_share_of_calls___15_ms_____1_dp_", [".1f", "pct1"]),
            ("main_n_segments", [None])]
    n_ok = n_err = 0
    for key, fmts in plan:
        e = nums[key]
        for fmt in fmts:
            try:
                r = fill.format_value(e["value"], e["unit"], fmt)
                n_ok += 1
                print(f"      {key} -> raw {e['value']!r} [{e['unit']}] FMT={fmt} -> {r}")
            except fill.PlaceholderError as ex:
                n_err += 1
                print(f"      {key} -> raw {e['value']!r} [{e['unit']}] FMT={fmt} -> ERROR: {ex}")
    # expected: pct1 on dB and on '%' units refused; the rest render
    assert n_err == 2 and n_ok == 15, (n_ok, n_err)
    return f"{n_ok} rendered, {n_err} refused (pct on dB / % units)"


@case("15 CLI: exit codes, no partial build, sources untouched")
def t15(tmp):
    root, rep = make_proj(tmp, files={"ch1": "ok {{n:X_INT}} [@a]\n"})
    py = sys.executable
    r = subprocess.run([py, str(TOOLS / "fill.py"), "--report-dir", str(rep)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    before = {p.name: p.read_bytes() for p in (rep / "build").iterdir()}
    assert len(before) == 10, sorted(before)
    (rep / "ch2.md").write_text("bad {{n:NOPE}}\n", encoding="utf-8")
    (rep / "ch1.md").write_text("changed {{n:X_INT}}\n", encoding="utf-8")
    r = subprocess.run([py, str(TOOLS / "fill.py"), "--report-dir", str(rep)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 1 and "ch2.md:1:5" in r.stdout, r.stdout
    after = {p.name: p.read_bytes() for p in (rep / "build").iterdir()}
    assert after == before, "partial build"
    assert not [p for p in rep.iterdir() if p.name.startswith(".fill_tmp_")], "temp folder left behind"
    r = subprocess.run([py, str(TOOLS / "check.py"), "--draft", "--report-dir", str(rep)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 1 and "RESULT: FAIL" in r.stdout
    (rep / "ch2.md").write_text("fine\n", encoding="utf-8")
    r = subprocess.run([py, str(TOOLS / "check.py"), "--draft", "--report-dir", str(rep)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and "RESULT: PASS" in r.stdout, r.stdout
    assert (rep / "build" / "check_report.txt").is_file()
    return "fill 0 / fill-with-error 1 (build untouched) / check FAIL 1 / check PASS 0"


@case("16 final mode: unverified cited reference and TODO string -> error")
def t16(tmp):
    env, res, chk = run_both(tmp, mode="final", files={"ch1": "see [@p] <!-- TODO later -->\n"})
    es = [str(e) for e in chk.errors]
    assert has(es, "reference 'p' has verified='no'") and has(es, "TODO string left"), es
    env, res, chk = run_both(tmp / "ok" if (tmp / "ok").mkdir() is None else tmp, mode="final", files={"ch1": "see [@a]\n"})
    assert chk.ok, chk.text
    return "final: unverified ref + TODO -> 2 errors; verified ref -> PASS"


@case("17 math spans: decimals/3+ digits UNTRACED; 1-2 digit ints pass; placeholder inside math renders")
def t17(tmp):
    d = tmp / "a"; d.mkdir()
    _, _, chk = run_both(d, files={"ch1": "$\Delta = 0.142$\n"})
    assert not chk.ok and has([str(e) for e in chk.errors], "UNTRACED NUMBER '0.142'"), chk.text
    d = tmp / "b"; d.mkdir()
    _, _, chk = run_both(d, files={"ch1": "$10\log_{10}(x)$ and $x_2$ and $$y_{100}$$\n"})
    errs_ = [str(e) for e in chk.errors]
    assert has(errs_, "UNTRACED NUMBER '100'") and len(errs_) == 1, errs_
    d = tmp / "c"; d.mkdir()
    _, res, chk = run_both(d, files={"ch1": "$10\log_{10}(x)$ and $x_2$ and ${{n:X_FLOAT|.2f}}$\n"})
    assert chk.ok and "$0.14$" in res.outputs["ch1.md"], chk.text
    return "0.142 UNTRACED; 100 UNTRACED; 10/_{10}/x_2 pass; ${{n:X_FLOAT|.2f}}$ -> $0.14$"


@case("18 inline code and fenced block with digits: no error, listed with count")
def t18(tmp):
    _, _, chk = run_both(tmp, files={"ch1": "Use `a = 12.5` here.\n```\nx = 7\n```\n"})
    assert chk.ok, chk.text
    assert "inline spans 1, fenced blocks 1" in chk.text and "ch1.md:1  inline  `a = 12.5`" in chk.text, chk.text
    assert "ch1.md:2  fenced" in chk.text, chk.text
    return "ok; listed 1 inline + 1 fenced"


@case("19 year followed by a unit is UNTRACED; plain year is allowed and listed")
def t19(tmp):
    d = tmp / "a"; d.mkdir()
    _, _, chk = run_both(d, files={"ch1": "We used 2000 samples and 2021 Hz.\n"})
    es = [str(e) for e in chk.errors]
    assert has(es, "UNTRACED NUMBER '2000'") and has(es, "UNTRACED NUMBER '2021'"), es
    d = tmp / "b"; d.mkdir()
    _, _, chk = run_both(d, files={"ch1": "In 2021, Luo et al.\n"})
    assert chk.ok and any("'2021'" in l and "[year]" in l for l in chk.text.splitlines()), chk.text
    return "2000 samples / 2021 Hz UNTRACED; 'In 2021, Luo' listed as year"


@case("20 {{n:gate_x}} -> error (gate entries are validation checks)")
def t20(tmp):
    _, res, chk = run_both(tmp, files={"ch1": "x {{n:gate_x}} y\n"})
    assert has([str(e) for e in res.errors], "gate entries are validation checks; use the result key"), res.errors
    assert not chk.ok
    return str(res.errors[0])


def main() -> int:
    passed = 0
    for name, fn in CASES:
        tmp = Path(tempfile.mkdtemp(prefix="p13_test_"))
        try:
            detail = fn(tmp)
            print(f"PASS  {name}\n        {detail}")
            passed += 1
        except Exception as e:   # noqa: BLE001
            print(f"FAIL  {name}\n        {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{passed}/{len(CASES)} cases passed")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
