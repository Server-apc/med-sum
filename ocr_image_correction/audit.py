"""
Audits parsed_reports.xlsx but only looks at the 5 fields that actually
matter for the summarization pipeline: patient_name, modality, body_part,
findings, conclusion. No other column (report_date, raw_scan_line,
findings_inferred, duplicates, etc.) contributes to what counts as an issue.

Usage:
    python audit_parsed_reports.py /path/to/parsed_reports.xlsx
"""

import sys
import re
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
XLSX_PATH = PROJECT_ROOT / "results/excel/parsed_reports/parsed_reports_second_fixed_findings.xlsx"
SUSPICIOUS_TXT = None  # if None, saved next to the xlsx as "needs_proper_review.txt"

CORE_FIELDS = ['patient_name', 'modality', 'body_part', 'findings', 'conclusion']

# findings/conclusion under this many characters is almost certainly a
# parsing miss (truncated / wrong section grabbed), not a real short report
SHORT_TEXT_THRESHOLD = 25

SIGNATURE_LEAK_RE = re.compile(
    r'\bDr\.?\s*[A-Z]|Consultant|Radiologist|M\.?\s?D\.?\s?\(|Regd\.?\s*No|Registration\s*No',
    re.IGNORECASE,
)


def pct(n, total):
    return f'{n} ({n / total * 100:.1f}%)' if total else f'{n}'


def main():
    xlsx_path = sys.argv[1] if len(sys.argv) > 1 else XLSX_PATH
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        print(f'File not found: {xlsx_path}')
        return

    out_txt = Path(SUSPICIOUS_TXT) if SUSPICIOUS_TXT else xlsx_path.parent / 'needs_proper_review.txt'

    df = pd.read_excel(xlsx_path, dtype=str).fillna('')
    total = len(df)
    print(f'Loaded {total} rows from {xlsx_path.name}\n')

    missing_cols = [c for c in CORE_FIELDS if c not in df.columns]
    if missing_cols:
        print(f'WARNING: expected columns not found in this file: {missing_cols}')
        print(f'Columns present: {list(df.columns)}\n')

    present_fields = [c for c in CORE_FIELDS if c in df.columns]

    # ---------------------------------------------------------------
    # Blank checks - only the 5 core fields
    # ---------------------------------------------------------------
    blank_flags = {}
    for field in present_fields:
        blank_flags[field] = df[field].str.strip() == ''

    # ---------------------------------------------------------------
    # Suspiciously short findings/conclusion (not blank, but too short
    # to be a real report body - usually a parsing miss)
    # ---------------------------------------------------------------
    short_flags = {}
    for field in ('findings', 'conclusion'):
        if field not in df.columns:
            continue
        s = df[field].str.strip()
        short_flags[field] = (s.str.len() > 0) & (s.str.len() < SHORT_TEXT_THRESHOLD)

    # ---------------------------------------------------------------
    # Doctor/signature text still leaking into conclusion
    # ---------------------------------------------------------------
    leak_flag = pd.Series([False] * total)
    if 'conclusion' in df.columns:
        leak_flag = df['conclusion'].apply(lambda t: bool(SIGNATURE_LEAK_RE.search(t)))

    # ---------------------------------------------------------------
    # Combination breakdown - which fields tend to go missing together
    # ---------------------------------------------------------------
    combo_labels = []
    for i in range(total):
        missing_here = [f for f in present_fields if blank_flags[f].iloc[i]]
        combo_labels.append(', '.join(missing_here) if missing_here else '')
    combo_counts = Counter(c for c in combo_labels if c)

    if combo_counts:
        print('=== Breakdown by combination of missing fields ===')
        for combo, n in combo_counts.most_common():
            print(f'  {pct(n, total):>14}  ->  missing: {combo}')
        print()

    # ---------------------------------------------------------------
    # Any-issue rowset: blank in any core field, OR short/signature-leak
    # in findings/conclusion specifically
    # ---------------------------------------------------------------
    any_issue = pd.Series([False] * total)
    for flag in blank_flags.values():
        any_issue = any_issue | flag.reset_index(drop=True)
    for flag in short_flags.values():
        any_issue = any_issue | flag.reset_index(drop=True)
    any_issue = any_issue | leak_flag.reset_index(drop=True)

    with open(out_txt, 'w', encoding='utf-8') as f:
        for i, has_issue in enumerate(any_issue):
            if not has_issue:
                continue
            row = df.iloc[i]
            reasons = []
            for field in present_fields:
                if blank_flags[field].iloc[i]:
                    reasons.append(f'{field} missing')
            for field in short_flags:
                if short_flags[field].iloc[i]:
                    reasons.append(f'{field} suspiciously short')
            if leak_flag.iloc[i]:
                reasons.append('signature text in conclusion')
            f.write(f"{row.get('source_file', f'row_{i}')}\t{'; '.join(reasons)}\n")

    # ---------------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------------
    print('=== SUMMARY ===')
    for field in present_fields:
        print(f'  {field:<14} missing: {pct(int(blank_flags[field].sum()), total)}')
    for field, flag in short_flags.items():
        print(f'  {field:<14} suspiciously short (not blank, likely mis-parsed): {pct(int(flag.sum()), total)}')
    print(f'  signature text still stuck in conclusion: {pct(int(leak_flag.sum()), total)}')

    n_any = int(any_issue.sum())
    print(f'\n  TOTAL files that need a proper review: {pct(n_any, total)}')
    print(f'  Full list with reasons written to: {out_txt}')


if __name__ == '__main__':
    main()