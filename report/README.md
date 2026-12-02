# report/ — writing infrastructure (mechanics only)

Rule: **every number in the prose comes from `results/report_assets/numbers.json`, `report/constants.json`
or a cited paper page, and every claim can be traced through `ledger.csv`.** No digit in prose outside a
placeholder unless it is allowlisted (`tools/allowlist.json`).

## Layout
| Path | Purpose |
|---|---|
| `front_matter.md`, `abstract.md`, `ch1.md` … `ch6.md` | the only sources the tools read (abstract/front matter may not cite) |
| `constants.json` | design and environment values that are not in numbers.json |
| `references.csv` | `key,ieee_text,verified,verified_how,pdf_file` |
| `ledger.csv` | claim ledger, `<!--C:ID-->` markers point at its `id` |
| `inputs/`, `literature/` (+ `notes/`) | your files (template, guidebook, papers); the tools never read them |
| `evidence/` | git log, environment probe, package list |
| `tools/` | `fill.py`, `check.py`, `allowlist.json`, `test_tools.py` |
| `build/` | generated only: filled `.md`, `trace.csv`, `references.md`, `check_report.txt` |

## Placeholder syntax
| Syntax | Meaning |
|---|---|
| `{{n:KEY}}` / `{{n:KEY\|FMT}}` | value from numbers.json |
| `{{c:KEY}}` / `{{c:KEY\|FMT}}` | value from constants.json |
| `{{lit:TEXT\|REFKEY\|PAGE}}` | number quoted from a paper; renders TEXT; REFKEY must be in references.csv, PAGE non-empty |
| `{{include:RELPATH}}` | file inserted verbatim; RELPATH relative to the project root, under `results/report_assets/`, ending `.md` |
| `[@key]`, `[@k1; @k2]` | IEEE citation `[1]`, `[1], [2]`, numbered by first appearance in ch1..ch6 |
| `[[USER: text]]` | hand-filled field, kept as is and listed in the check report |
| `<!--C:ID-->` | claim marker (ledger id); removed in the build |

FMT: none = int with thousands separator (`4,929`), string as is, **float is an error** (choose the rounding);
Python float specs `.2f` `+.2f` `.3g` (and `,d` for ints); `pct0` `pct1` `pct2` = value x 100 plus `%`, only for
units that start with `fraction` (a unit already in `%` is refused). Negative numbers render with U+2212.
No unit is added automatically. Placeholders are not expanded inside code spans, fenced code or HTML comments.

## What check.py ignores before it looks for digits
Placeholders, fenced code, inline code, HTML comments, math `$...$` / `$$...$$`, link and image targets, bare URLs,
`[@...]` citations, `[[USER: ...]]`. Every other digit is an UNTRACED NUMBER unless `allowlist.json` allows it
(cross-references such as "Table 3", list markers, years, dates, "Week N", listed literals such as UrbanSound8K).
Years and dates are allowed but every occurrence is listed in `build/check_report.txt`.
Known limit: numbers written as words ("five classes") are not detected.

## How to add things
- **Constant:** add `"KEY": {"value", "unit", "source_kind", "source", "note"}` to `constants.json`. Sources:
  `json` `{"file","path":[...]}` (optional `"len": true`, or `"div": N, "round": D`), `text`
  `{"file","line","contains"}`, `manual` `{"who","date"}`. check.py re-reads json/text sources. Search numbers.json first.
- **Reference:** add a row to `references.csv`; `verified` must be `yes` (with `verified_how`) before `--final`.
- **Ledger row:** add to `ledger.csv`; `type` in result|method|design|literature|external|environment|decision,
  `source_kind` in numbers_json|file_line|v11_section|paper_page|user_statement|evidence_file, `status`
  in VERIFIED|TODO-VERIFY|DROPPED. Then put `<!--C:ID-->` after the claim in the text.

## Commands (from the project root)
```
D:\Anaconda3\envs\anc_env\python.exe report\tools\fill.py
D:\Anaconda3\envs\anc_env\python.exe report\tools\check.py --draft
D:\Anaconda3\envs\anc_env\python.exe report\tools\check.py --final
D:\Anaconda3\envs\anc_env\python.exe report\tools\test_tools.py
```
Do not run the tools with `-I` (they import each other from their own folder).

## Draft vs final
- **draft:** TODO-VERIFY claims are warnings.
- **final:** also errors: TODO-VERIFY claims, a cited reference with `verified` not `yes`, any `TODO` string in the sources.
- **both:** unknown keys, bad FMT, bad include, unknown reference, citation in abstract/front matter, unknown or
  DROPPED claim id, a constants source that no longer matches, any untraced number.
